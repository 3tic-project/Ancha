//! Implicit-GEMM convolution `y[o, p] = Σ_k W[o, k] · patch[k, p]` for NCHW f32 tensors with
//! `groups == 1`: patches are gathered from the input while loading each tile, never stored.
//! A cube computes `16·R` output channels × 128 positions, `k` in steps of 8 with
//! double-buffered shared memory filled through registers. 256 units as 16×16; for `R = 8`
//! (128×128 tile matching `gemm.rs`, covering all MDX23C and major HyperACE layers) and `R = 4`,
//! `a_tile` is read as 4-wide vectors so every unit holds an 8×8 (or 4×8) register tile with
//! minimal shared-memory traffic and <= 128 registers/thread (2 cubes/SM on Pascal).
use burn_cubecl::{
    CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device_contiguous_dtype,
    tensor::CubeTensor,
};
use cubecl::prelude::*;

const POSITIONS: usize = 128;
/// Out-of-bounds sentinel for `origin_h`; small enough that `SENTINEL + ky` never overflows `u32`,
/// large enough that `(SENTINEL + ky) - pad_h >= height` for every valid tensor.
const OOB_ORIGIN: u32 = 0x7FFF_0000;

/// Kernel size, stride and padding; compile-time, so the patch index arithmetic divides by
/// constants. Models use a handful of geometries.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub struct Geometry {
    pub kernel_h: usize,
    pub kernel_w: usize,
    pub stride_h: usize,
    pub stride_w: usize,
    pub pad_h: usize,
    pub pad_w: usize,
}

#[cube(launch_unchecked)]
fn conv2d<F: Float>(
    x: &Tensor<F>,
    weight: &Tensor<Vector<F, Const<4>>>,
    bias: &Tensor<F>,
    y: &mut Tensor<F>,
    #[comptime] geometry: Geometry,
    #[comptime] rows: usize,
    #[comptime] has_bias: bool,
) {
    let channels_in = x.shape(1);
    let height = x.shape(2);
    let width = x.shape(3);
    let height_u = height as u32;
    let width_u = width as u32;
    let channels_out = y.shape(1);
    let out_w = y.shape(3);
    let positions = y.shape(2) * out_w;
    let depth = weight.shape(1);
    let plane = height * width;
    let block_rows = 16 * rows;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let unit = ty * 16 + tx;
    let p0 = CUBE_POS_X as usize * 128;
    let o0 = CUBE_POS_Y as usize * block_rows;
    let batch = CUBE_POS_Z as usize;
    let x_base = batch * x.stride(0);
    let y_base = batch * y.stride(0);

    // Per buffer: Wᵀ as [8 k][16R channels] scalars, patches as [8 k][32 position vectors].
    let mut a_tile = SharedMemory::<F>::new(2 * 8 * block_rows);
    let mut b_tile = SharedMemory::<Vector<F, Const<4>>>::new(512usize);
    let zero = Vector::<F, Const<4>>::new(F::new(0.0));

    // Weight staging: units below 2·16R load one 4-wide k chunk of one channel (all 256 units
    // when rows == 8).
    let a_row = unit / 2;
    let a_k4 = unit % 2;
    let a_loads = rows == 8 || unit < 2 * block_rows;
    let a_valid = a_loads && o0 + a_row < channels_out;
    let a_source = (o0 + a_row) * (weight.stride(0) / 4) + a_k4;
    let a_store = a_k4 * 4 * block_rows + a_row;

    // Patch staging: unit gathers k row `unit / 32` at positions `p0 + 4(unit % 32) + 0..4`.
    // Compact u32 coordinates with `OOB_ORIGIN` sentinel keep register count <= 128 even at rows=8.
    let b_k = unit / 32;
    let b_col = unit % 32;
    let mut origin_h = Array::<u32>::new(4usize);
    let mut origin_w = Array::<u32>::new(4usize);
    #[unroll]
    for u in 0..4usize {
        let p = p0 + b_col * 4 + u;
        if p < positions {
            origin_h[u] = ((p / out_w) * geometry.stride_h) as u32;
            origin_w[u] = ((p % out_w) * geometry.stride_w) as u32;
        } else {
            origin_h[u] = OOB_ORIGIN;
            origin_w[u] = 0u32;
        }
    }

    let mut a_next = zero;
    if a_valid {
        a_next = weight[a_source];
    }
    let mut b_next = gather_vec4(
        x,
        x_base,
        b_k,
        &origin_h,
        &origin_w,
        channels_in,
        plane,
        height_u,
        width_u,
        geometry,
    );
    if a_loads {
        #[unroll]
        for u in 0..4usize {
            a_tile[a_store + u * block_rows] = a_next[u];
        }
    }
    b_tile[unit] = b_next;
    sync_cube();

    let mut acc = Array::<Vector<F, Const<4>>>::new(2 * rows);
    #[unroll]
    for e in 0..2 * rows {
        acc[e] = zero;
    }

    let steps = depth / 8;
    for step in 0..steps {
        let current = step % 2;
        let more = step + 1 < steps;
        if more {
            if a_valid {
                a_next = weight[a_source + (step + 1) * 2];
            }
            b_next = gather_vec4(
                x,
                x_base,
                (step + 1) * 8 + b_k,
                &origin_h,
                &origin_w,
                channels_in,
                plane,
                height_u,
                width_u,
                geometry,
            );
        }

        let a_offset = current * 8 * block_rows;
        let b_offset = current * 256;
        if rows == 8 {
            let a_view = a_tile
                .slice(a_offset, a_offset + 1024)
                .into_vectorized()
                .with_vector_size::<Const<4>>();
            #[unroll]
            for k in 0..8usize {
                let a0 = a_view[k * 32 + ty];
                let a1 = a_view[k * 32 + 16 + ty];
                let b0 = b_tile[b_offset + k * 32 + tx];
                let b1 = b_tile[b_offset + k * 32 + 16 + tx];
                #[unroll]
                for i in 0..4usize {
                    let av0 = Vector::new(a0[i]);
                    acc[2 * i] = acc[2 * i] + av0 * b0;
                    acc[2 * i + 1] = acc[2 * i + 1] + av0 * b1;
                    let av1 = Vector::new(a1[i]);
                    acc[8 + 2 * i] = acc[8 + 2 * i] + av1 * b0;
                    acc[8 + 2 * i + 1] = acc[8 + 2 * i + 1] + av1 * b1;
                }
            }
        } else if rows == 4 {
            let a_view = a_tile
                .slice(a_offset, a_offset + 512)
                .into_vectorized()
                .with_vector_size::<Const<4>>();
            #[unroll]
            for k in 0..8usize {
                let a0 = a_view[k * 16 + ty];
                let b0 = b_tile[b_offset + k * 32 + tx];
                let b1 = b_tile[b_offset + k * 32 + 16 + tx];
                #[unroll]
                for i in 0..4usize {
                    let av0 = Vector::new(a0[i]);
                    acc[2 * i] = acc[2 * i] + av0 * b0;
                    acc[2 * i + 1] = acc[2 * i + 1] + av0 * b1;
                }
            }
        } else {
            #[unroll]
            for k in 0..8usize {
                let b0 = b_tile[b_offset + k * 32 + tx];
                let b1 = b_tile[b_offset + k * 32 + 16 + tx];
                #[unroll]
                for i in 0..rows {
                    let a = Vector::new(a_tile[a_offset + k * block_rows + ty * rows + i]);
                    acc[2 * i] = acc[2 * i] + a * b0;
                    acc[2 * i + 1] = acc[2 * i + 1] + a * b1;
                }
            }
        }

        if more {
            let next = 1 - current;
            if a_loads {
                #[unroll]
                for u in 0..4usize {
                    a_tile[next * 8 * block_rows + a_store + u * block_rows] = a_next[u];
                }
            }
            b_tile[next * 256 + unit] = b_next;
        }
        // Next buffer written / current buffer free before the following step.
        sync_cube();
    }

    if rows == 8 {
        #[unroll]
        for i in 0..8usize {
            let o = o0 + (i / 4) * 64 + ty * 4 + i % 4;
            if o < channels_out {
                let mut offset = F::new(0.0);
                if has_bias {
                    offset = bias[o];
                }
                let y_row = y_base + o * positions;
                #[unroll]
                for half in 0..2usize {
                    #[unroll]
                    for u in 0..4usize {
                        let p = p0 + half * 64 + tx * 4 + u;
                        if p < positions {
                            y[y_row + p] = acc[2 * i + half][u] + offset;
                        }
                    }
                }
            }
        }
    } else {
        #[unroll]
        for i in 0..rows {
            let o = o0 + ty * rows + i;
            if o < channels_out {
                let mut offset = F::new(0.0);
                if has_bias {
                    offset = bias[o];
                }
                let y_row = y_base + o * positions;
                #[unroll]
                for half in 0..2usize {
                    #[unroll]
                    for u in 0..4usize {
                        let p = p0 + half * 64 + tx * 4 + u;
                        if p < positions {
                            y[y_row + p] = acc[2 * i + half][u] + offset;
                        }
                    }
                }
            }
        }
    }
}

/// Gather 4 patch elements at one `k` across 4 output positions, hoisting channel/tap
/// divisions and `channel * plane` outside the 4-element loop.
#[cube]
#[allow(clippy::too_many_arguments)]
fn gather_vec4<F: Float>(
    x: &Tensor<F>,
    x_base: usize,
    k: usize,
    origin_h: &Array<u32>,
    origin_w: &Array<u32>,
    channels_in: usize,
    plane: usize,
    height: u32,
    width: u32,
    #[comptime] geometry: Geometry,
) -> Vector<F, Const<4>> {
    let mut out = Vector::<F, Const<4>>::new(F::new(0.0));
    let window = geometry.kernel_h * geometry.kernel_w;
    let channel = k / window;
    if channel < channels_in {
        let tap = k % window;
        let ky = (tap / geometry.kernel_w) as u32;
        let kx = (tap % geometry.kernel_w) as u32;
        let pad_h = geometry.pad_h as u32;
        let pad_w = geometry.pad_w as u32;
        let chan_base = x_base + channel * plane;
        let w_usize = width as usize;
        #[unroll]
        for u in 0..4usize {
            let row = origin_h[u] + ky;
            let col = origin_w[u] + kx;
            if row >= pad_h && row - pad_h < height && col >= pad_w && col - pad_w < width {
                out[u] = x[chan_base + (row - pad_h) as usize * w_usize + (col - pad_w) as usize];
            }
        }
    }
    out
}

/// Specialized stride-1 convolution when `out_w % 4 == 0`: every thread's 4 gathered positions
/// lie on one row at contiguous columns, eliminating 3/4 of coordinate checks/multiplies,
/// using zero-division incremental `(channel, tap)` stepping for 3×3 / 1×1 kernels, and writing
/// 128-bit `Vector<F, 4>` outputs directly.
#[cube(launch_unchecked)]
fn conv2d_aligned_s1<F: Float>(
    x: &Tensor<F>,
    weight: &Tensor<Vector<F, Const<4>>>,
    bias: &Tensor<F>,
    y: &mut Tensor<Vector<F, Const<4>>>,
    #[comptime] geometry: Geometry,
    #[comptime] rows: usize,
    #[comptime] has_bias: bool,
) {
    let channels_in = x.shape(1);
    let height = x.shape(2);
    let width = x.shape(3);
    let height_u = height as u32;
    let width_u = width as u32;
    let channels_out = y.shape(1);
    let out_w = y.shape(3);
    let positions = y.shape(2) * out_w;
    let positions4 = positions / 4;
    let depth = weight.shape(1);
    let plane = height * width;
    let block_rows = 16 * rows;

    let tx = UNIT_POS_X as usize;
    let ty = UNIT_POS_Y as usize;
    let unit = ty * 16 + tx;
    let p0 = CUBE_POS_X as usize * 128;
    let p0_4 = CUBE_POS_X as usize * 32;
    let o0 = CUBE_POS_Y as usize * block_rows;
    let batch = CUBE_POS_Z as usize;
    let x_base = batch * x.stride(0);
    let y_base4 = batch * (y.stride(0) / 4);

    let mut a_tile = SharedMemory::<F>::new(2 * 8 * block_rows);
    let mut b_tile = SharedMemory::<Vector<F, Const<4>>>::new(512usize);
    let zero = Vector::<F, Const<4>>::new(F::new(0.0));

    let a_row = unit / 2;
    let a_k4 = unit % 2;
    let a_loads = rows == 8 || unit < 2 * block_rows;
    let a_valid = a_loads && o0 + a_row < channels_out;
    let a_source = (o0 + a_row) * (weight.stride(0) / 4) + a_k4;
    let a_store = a_k4 * 4 * block_rows + a_row;

    let b_k = unit / 32;
    let b_col = unit % 32;
    let p_vec = p0 + b_col * 4;
    let mut origin_h0 = (p_vec / out_w) as u32;
    let mut origin_w0 = (p_vec % out_w) as u32;
    if p_vec >= positions {
        origin_h0 = OOB_ORIGIN;
        origin_w0 = 0u32;
    }

    let window = geometry.kernel_h * geometry.kernel_w;
    let mut b_chan = b_k / window;
    let mut b_tap = b_k % window;

    let mut a_next = zero;
    if a_valid {
        a_next = weight[a_source];
    }
    let mut b_next = gather_aligned_s1(
        x,
        x_base,
        b_chan,
        b_tap,
        origin_h0,
        origin_w0,
        channels_in,
        plane,
        height_u,
        width_u,
        geometry,
    );
    if a_loads {
        #[unroll]
        for u in 0..4usize {
            a_tile[a_store + u * block_rows] = a_next[u];
        }
    }
    b_tile[unit] = b_next;
    sync_cube();

    let mut acc = Array::<Vector<F, Const<4>>>::new(2 * rows);
    #[unroll]
    for e in 0..2 * rows {
        acc[e] = zero;
    }

    let steps = depth / 8;
    for step in 0..steps {
        let current = step % 2;
        let more = step + 1 < steps;
        if more {
            if a_valid {
                a_next = weight[a_source + (step + 1) * 2];
            }
            if window == 9 {
                b_tap += 8;
                if b_tap >= 9 {
                    b_tap -= 9;
                    b_chan += 1;
                }
            } else if window == 1 {
                b_chan += 8;
            } else {
                let k_next = (step + 1) * 8 + b_k;
                b_chan = k_next / window;
                b_tap = k_next % window;
            }
            b_next = gather_aligned_s1(
                x,
                x_base,
                b_chan,
                b_tap,
                origin_h0,
                origin_w0,
                channels_in,
                plane,
                height_u,
                width_u,
                geometry,
            );
        }

        let a_offset = current * 8 * block_rows;
        let b_offset = current * 256;
        if rows == 8 {
            let a_view = a_tile
                .slice(a_offset, a_offset + 1024)
                .into_vectorized()
                .with_vector_size::<Const<4>>();
            #[unroll]
            for k in 0..8usize {
                let a0 = a_view[k * 32 + ty];
                let a1 = a_view[k * 32 + 16 + ty];
                let b0 = b_tile[b_offset + k * 32 + tx];
                let b1 = b_tile[b_offset + k * 32 + 16 + tx];
                #[unroll]
                for i in 0..4usize {
                    let av0 = Vector::new(a0[i]);
                    acc[2 * i] = acc[2 * i] + av0 * b0;
                    acc[2 * i + 1] = acc[2 * i + 1] + av0 * b1;
                    let av1 = Vector::new(a1[i]);
                    acc[8 + 2 * i] = acc[8 + 2 * i] + av1 * b0;
                    acc[8 + 2 * i + 1] = acc[8 + 2 * i + 1] + av1 * b1;
                }
            }
        } else if rows == 4 {
            let a_view = a_tile
                .slice(a_offset, a_offset + 512)
                .into_vectorized()
                .with_vector_size::<Const<4>>();
            #[unroll]
            for k in 0..8usize {
                let a0 = a_view[k * 16 + ty];
                let b0 = b_tile[b_offset + k * 32 + tx];
                let b1 = b_tile[b_offset + k * 32 + 16 + tx];
                #[unroll]
                for i in 0..4usize {
                    let av0 = Vector::new(a0[i]);
                    acc[2 * i] = acc[2 * i] + av0 * b0;
                    acc[2 * i + 1] = acc[2 * i + 1] + av0 * b1;
                }
            }
        } else {
            #[unroll]
            for k in 0..8usize {
                let b0 = b_tile[b_offset + k * 32 + tx];
                let b1 = b_tile[b_offset + k * 32 + 16 + tx];
                #[unroll]
                for i in 0..rows {
                    let a = Vector::new(a_tile[a_offset + k * block_rows + ty * rows + i]);
                    acc[2 * i] = acc[2 * i] + a * b0;
                    acc[2 * i + 1] = acc[2 * i + 1] + a * b1;
                }
            }
        }

        if more {
            let next = 1 - current;
            if a_loads {
                #[unroll]
                for u in 0..4usize {
                    a_tile[next * 8 * block_rows + a_store + u * block_rows] = a_next[u];
                }
            }
            b_tile[next * 256 + unit] = b_next;
        }
        sync_cube();
    }

    if rows == 8 {
        #[unroll]
        for i in 0..8usize {
            let o = o0 + (i / 4) * 64 + ty * 4 + i % 4;
            if o < channels_out {
                let mut offset = F::new(0.0);
                if has_bias {
                    offset = bias[o];
                }
                let voffset = Vector::<F, Const<4>>::new(offset);
                let y_row4 = y_base4 + o * positions4;
                #[unroll]
                for half in 0..2usize {
                    let p4 = p0_4 + half * 16 + tx;
                    if p4 < positions4 {
                        y[y_row4 + p4] = acc[2 * i + half] + voffset;
                    }
                }
            }
        }
    } else {
        #[unroll]
        for i in 0..rows {
            let o = o0 + ty * rows + i;
            if o < channels_out {
                let mut offset = F::new(0.0);
                if has_bias {
                    offset = bias[o];
                }
                let voffset = Vector::<F, Const<4>>::new(offset);
                let y_row4 = y_base4 + o * positions4;
                #[unroll]
                for half in 0..2usize {
                    let p4 = p0_4 + half * 16 + tx;
                    if p4 < positions4 {
                        y[y_row4 + p4] = acc[2 * i + half] + voffset;
                    }
                }
            }
        }
    }
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn gather_aligned_s1<F: Float>(
    x: &Tensor<F>,
    x_base: usize,
    channel: usize,
    tap: usize,
    origin_h0: u32,
    origin_w0: u32,
    channels_in: usize,
    plane: usize,
    height: u32,
    width: u32,
    #[comptime] geometry: Geometry,
) -> Vector<F, Const<4>> {
    let mut out = Vector::<F, Const<4>>::new(F::new(0.0));
    let ky = (tap / geometry.kernel_w) as u32;
    let kx = (tap % geometry.kernel_w) as u32;
    let pad_h = geometry.pad_h as u32;
    let pad_w = geometry.pad_w as u32;
    let row = origin_h0 + ky;
    if channel < channels_in && row >= pad_h && row - pad_h < height {
        let row_base = x_base + channel * plane + (row - pad_h) as usize * (width as usize);
        let col0 = origin_w0 + kx;
        if col0 >= pad_w && col0 + 3u32 - pad_w < width {
            let base = row_base + (col0 - pad_w) as usize;
            out[0] = x[base];
            out[1] = x[base + 1];
            out[2] = x[base + 2];
            out[3] = x[base + 3];
        } else {
            #[unroll]
            for u in 0..4usize {
                let col = col0 + u as u32;
                if col >= pad_w && col - pad_w < width {
                    out[u] = x[row_base + (col - pad_w) as usize];
                }
            }
        }
    }
    out
}

/// Whether [`launch`] handles `weight [o, c, kh, kw]`: the flattened depth `c·kh·kw` must be
/// a multiple of 8.
pub fn supported(depth: usize) -> bool {
    depth > 0 && depth.is_multiple_of(8)
}

/// `conv2d(x, weight, bias)` with `groups == 1` and no dilation; `x` NCHW, `weight`
/// `[o, c·kh·kw]` (the flattened `[o, c, kh, kw]`), output `[b, o, oh, ow]`.
#[allow(clippy::too_many_arguments)]
pub fn launch<R: CubeRuntime>(
    x: CubeTensor<R>,
    weight: CubeTensor<R>,
    bias: Option<CubeTensor<R>>,
    kernel: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
) -> CubeTensor<R> {
    let shape = x.meta.shape().clone();
    let (batch, channels, height, width) = (shape[0], shape[1], shape[2], shape[3]);
    let (out_channels, depth) = (weight.meta.shape()[0], weight.meta.shape()[1]);
    assert!(
        depth == channels * kernel[0] * kernel[1] && supported(depth),
        "implicit GEMM convolution expects [o, c·kh·kw] weights with c·kh·kw % 8 == 0"
    );
    let out_h = (height + 2 * padding[0] - kernel[0]) / stride[0] + 1;
    let out_w = (width + 2 * padding[1] - kernel[1]) / stride[1] + 1;
    assert!(
        height + 2 * padding[0] < OOB_ORIGIN as usize
            && width + 2 * padding[1] < OOB_ORIGIN as usize,
        "conv2d spatial dimensions exceed u32 coordinate bound"
    );
    let (x, weight) = (into_contiguous(x), into_contiguous(weight));
    let out = empty_device_contiguous_dtype(
        x.client.clone(),
        x.device.clone(),
        [batch, out_channels, out_h, out_w].into(),
        x.dtype,
    );
    // Channels per unit: 8 (128×128 tile, matching gemm.rs) for MDX23C / wide HyperACE layers,
    // 6 (96×128) for 96/192-wide layers, 4 (64×128) / 3 (48×128) / 2 (32×128) for narrower layers.
    let rows = if out_channels.is_multiple_of(128)
        || (out_channels >= 120 && !out_channels.is_multiple_of(96))
    {
        8
    } else if out_channels.is_multiple_of(96) {
        6
    } else if out_channels.is_multiple_of(64) {
        4
    } else if out_channels.is_multiple_of(48) {
        3
    } else if out_channels <= 32 {
        2
    } else {
        4
    };
    let client = x.client.clone();
    let has_bias = bias.is_some();
    // Unused when `has_bias` is false; any valid f32 tensor binds the slot.
    let bias = bias.map(into_contiguous).unwrap_or_else(|| x.clone());
    let count = CubeCount::Static(
        (out_h * out_w).div_ceil(POSITIONS) as u32,
        out_channels.div_ceil(16 * rows) as u32,
        batch as u32,
    );
    let geometry = Geometry {
        kernel_h: kernel[0],
        kernel_w: kernel[1],
        stride_h: stride[0],
        stride_w: stride[1],
        pad_h: padding[0],
        pad_w: padding[1],
    };
    // SAFETY: every gather is bounds-checked against the input; rows / positions against the
    // output shape computed above. When stride == [1, 1] and out_w % 4 == 0, every 4-position
    // group stays on one row and `y` rows are 16-byte aligned in `Vector<F, 4>` elements.
    unsafe {
        if stride == [1, 1] && out_w.is_multiple_of(4) {
            conv2d_aligned_s1::launch_unchecked::<f32, R>(
                &client,
                count,
                CubeDim::new_2d(16, 16),
                x.into_tensor_arg(),
                weight.into_tensor_arg(),
                bias.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                geometry,
                rows,
                has_bias,
            );
        } else {
            conv2d::launch_unchecked::<f32, R>(
                &client,
                count,
                CubeDim::new_2d(16, 16),
                x.into_tensor_arg(),
                weight.into_tensor_arg(),
                bias.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                geometry,
                rows,
                has_bias,
            );
        }
    }
    out
}
