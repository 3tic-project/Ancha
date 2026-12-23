//! Hand-written CUDA normalization and axis-transpose kernels:
//! 1. NCHW `instance_norm` with warp-shuffle reduction, vectorized `Vector<F, 4>` loads/stores
//!    when `H*W % 4 == 0`, and compile-time fused SiLU / erf-GELU activation.
//! 2. 1-pass register-resident warp-shuffle `unit_norm` / `source_norm` (`x / max(||x||₂, 1e-12)`
//!    with optional learned scale) for last-axis width divisible by 4.
//! 3. Vectorized coalesced `[G, T, D] -> [T, G, D]` axis transpose for `D % 4 == 0`.
use crate::cpu_fast::NormAct;
use burn_cubecl::{
    CubeRuntime, kernel::into_contiguous, ops::numeric::empty_device_contiguous_dtype,
    tensor::CubeTensor,
};
use cubecl::prelude::*;

const THREADS: usize = 256;
const ACT_NONE: u32 = 0;
const ACT_SILU: u32 = 1;
const ACT_GELU: u32 = 2;

#[inline]
fn act_code(act: NormAct) -> u32 {
    match act {
        NormAct::None => ACT_NONE,
        NormAct::Silu => ACT_SILU,
        NormAct::Gelu => ACT_GELU,
    }
}

#[cube]
fn warp_sum<F: Float>(value: F) -> F {
    let mut v = value;
    v += plane_shuffle_xor(v, 16);
    v += plane_shuffle_xor(v, 8);
    v += plane_shuffle_xor(v, 4);
    v += plane_shuffle_xor(v, 2);
    v += plane_shuffle_xor(v, 1);
    v
}

#[cube]
fn block_sum<F: Float>(value: F, tid: usize, shared: &mut SharedMemory<F>) -> F {
    let wsum = warp_sum::<F>(value);
    let warp = tid / 32;
    let lane = tid % 32;
    if lane == 0 {
        shared[warp] = wsum;
    }
    sync_cube();
    if warp == 0 {
        let mut v = F::new(0.0);
        if lane < 8 {
            v = shared[lane];
        }
        v += plane_shuffle_xor(v, 4);
        v += plane_shuffle_xor(v, 2);
        v += plane_shuffle_xor(v, 1);
        if lane == 0 {
            shared[0] = v;
        }
    }
    sync_cube();
    let total = shared[0];
    sync_cube();
    total
}

#[cube]
fn block_sum_pair<F: Float>(
    v1: F,
    v2: F,
    tid: usize,
    shared: &mut SharedMemory<F>,
) -> (F, F) {
    let w1 = warp_sum::<F>(v1);
    let w2 = warp_sum::<F>(v2);
    let warp = tid / 32;
    let lane = tid % 32;
    if lane == 0 {
        shared[warp] = w1;
        shared[8 + warp] = w2;
    }
    sync_cube();
    if warp == 0 {
        let mut a = F::new(0.0);
        let mut b = F::new(0.0);
        if lane < 8 {
            a = shared[lane];
            b = shared[8 + lane];
        }
        a += plane_shuffle_xor(a, 4);
        a += plane_shuffle_xor(a, 2);
        a += plane_shuffle_xor(a, 1);
        b += plane_shuffle_xor(b, 4);
        b += plane_shuffle_xor(b, 2);
        b += plane_shuffle_xor(b, 1);
        if lane == 0 {
            shared[0] = a;
            shared[8] = b;
        }
    }
    sync_cube();
    let r1 = shared[0];
    let r2 = shared[8];
    sync_cube();
    (r1, r2)
}

#[cube]
fn apply_act_scalar<F: Float>(v: F, #[comptime] act: u32) -> F {
    if act == ACT_SILU {
        v / (F::new(1.0) + F::exp(F::new(0.0) - v))
    } else if act == ACT_GELU {
        v * F::new(0.5) * (F::new(1.0) + F::erf(v * F::new(core::f32::consts::FRAC_1_SQRT_2)))
    } else {
        v
    }
}

#[cube]
fn apply_act_vec4<F: Float>(v: Vector<F, Const<4>>, #[comptime] act: u32) -> Vector<F, Const<4>> {
    if act == ACT_SILU {
        let one = F::new(1.0);
        let zero = F::new(0.0);
        let mut out = v;
        #[unroll]
        for u in 0..4usize {
            let x = v[u];
            out[u] = x / (one + F::exp(zero - x));
        }
        out
    } else if act == ACT_GELU {
        let half = Vector::new(F::new(0.5));
        let one = Vector::new(F::new(1.0));
        v * half * (one + Vector::erf(v * Vector::new(F::new(core::f32::consts::FRAC_1_SQRT_2))))
    } else {
        v
    }
}

#[cube(launch_unchecked)]
fn instance_norm_scalar<F: Float>(
    x: &Tensor<F>,
    gamma: &Tensor<F>,
    beta: &Tensor<F>,
    y: &mut Tensor<F>,
    eps: f32,
    #[comptime] act: u32,
) {
    let spatial = x.shape(2) * x.shape(3);
    let channels = x.shape(1);
    let nc = CUBE_POS_X as usize;
    let channel = nc % channels;
    let base = nc * spatial;
    let tid = UNIT_POS_X as usize;
    let mut shared = SharedMemory::<F>::new(8usize);

    let mut sum = F::new(0.0);
    let mut index = tid;
    while index < spatial {
        sum += x[base + index];
        index += THREADS;
    }
    let count = F::cast_from(spatial as u32);
    let mean = block_sum::<F>(sum, tid, &mut shared) / count;

    let mut sumsq = F::new(0.0);
    index = tid;
    while index < spatial {
        let delta = x[base + index] - mean;
        sumsq += delta * delta;
        index += THREADS;
    }
    let inv = (block_sum::<F>(sumsq, tid, &mut shared) / count + F::cast_from(eps)).sqrt();
    let scale = gamma[channel] / inv;
    let shift = beta[channel] - mean * scale;

    index = tid;
    while index < spatial {
        let v = x[base + index] * scale + shift;
        y[base + index] = apply_act_scalar::<F>(v, act);
        index += THREADS;
    }
}

#[cube(launch_unchecked)]
fn instance_norm_vec4<F: Float>(
    x: &Tensor<Vector<F, Const<4>>>,
    gamma: &Tensor<F>,
    beta: &Tensor<F>,
    y: &mut Tensor<Vector<F, Const<4>>>,
    eps: f32,
    #[comptime] act: u32,
) {
    let spatial = x.shape(2) * x.shape(3);
    let spatial4 = spatial / 4;
    let channels = x.shape(1);
    let nc = CUBE_POS_X as usize;
    let channel = nc % channels;
    let base4 = nc * spatial4;
    let tid = UNIT_POS_X as usize;
    let mut shared = SharedMemory::<F>::new(16usize);

    // 8-sample anchor across the plane eliminates catastrophic cancellation in the single-pass
    // shifted variance computation, cutting DRAM reads from 3 passes down to 2 passes.
    if tid == 0 {
        let mut a = F::new(0.0);
        let step = max(spatial4 / 8, 1usize);
        #[unroll]
        for s in 0..8usize {
            let idx = (s * step) % spatial4;
            let v = x[base4 + idx];
            a += v[0] + v[1] + v[2] + v[3];
        }
        shared[0] = a * F::new(1.0 / 32.0);
    }
    sync_cube();
    let anchor = shared[0];
    let vanchor = Vector::<F, Const<4>>::new(anchor);
    sync_cube();

    let mut vsum = Vector::<F, Const<4>>::new(F::new(0.0));
    let mut vsq = Vector::<F, Const<4>>::new(F::new(0.0));
    let mut idx = tid;
    while idx < spatial4 {
        let d = x[base4 + idx] - vanchor;
        vsum += d;
        vsq += d * d;
        idx += THREADS;
    }
    let sum_d = vsum[0] + vsum[1] + vsum[2] + vsum[3];
    let sum_d2 = vsq[0] + vsq[1] + vsq[2] + vsq[3];
    let count = F::cast_from(spatial as u32);
    let (total_d, total_d2) = block_sum_pair::<F>(sum_d, sum_d2, tid, &mut shared);
    let mean_d = total_d / count;
    let mean = anchor + mean_d;
    let var = max(total_d2 / count - mean_d * mean_d, F::new(0.0));
    let inv = (var + F::cast_from(eps)).sqrt();
    let scale = gamma[channel] / inv;
    let shift = beta[channel] - mean * scale;
    let vscale = Vector::<F, Const<4>>::new(scale);
    let vshift = Vector::<F, Const<4>>::new(shift);

    idx = tid;
    while idx < spatial4 {
        let v = x[base4 + idx] * vscale + vshift;
        y[base4 + idx] = apply_act_vec4::<F>(v, act);
        idx += THREADS;
    }
}

/// `instance_norm(x)` + optional fused SiLU/GELU for contiguous NCHW `x`, affine `[1, c, 1, 1]`.
pub fn launch<R: CubeRuntime>(
    x: CubeTensor<R>,
    gamma: CubeTensor<R>,
    beta: CubeTensor<R>,
    eps: f32,
    act: NormAct,
) -> CubeTensor<R> {
    let shape = x.meta.shape().clone();
    let spatial = shape[2] * shape[3];
    let x = into_contiguous(x);
    let gamma = into_contiguous(gamma);
    let beta = into_contiguous(beta);
    let out = empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), shape, x.dtype);
    let client = x.client.clone();
    let cubes = (x.meta.shape()[0] * x.meta.shape()[1]) as u32;
    let code = act_code(act);
    // SAFETY: one cube per (n, c); threads only touch that plane, and `block_sum` synchronizes
    // warp totals before reading shared[0]. When `spatial % 4 == 0`, contiguous planes are
    // 16-byte aligned in `Vector<F, 4>` elements.
    unsafe {
        if spatial.is_multiple_of(4) {
            instance_norm_vec4::launch_unchecked::<f32, R>(
                &client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_1d(THREADS as u32),
                x.into_tensor_arg(),
                gamma.into_tensor_arg(),
                beta.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                eps,
                code,
            );
        } else {
            instance_norm_scalar::launch_unchecked::<f32, R>(
                &client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_1d(THREADS as u32),
                x.into_tensor_arg(),
                gamma.into_tensor_arg(),
                beta.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                eps,
                code,
            );
        }
    }
    out
}

/// 1-pass register-resident warp-shuffle `unit_norm` / `source_norm` for `dim <= 512, dim % 4 == 0`.
/// 1 warp (32 lanes) owns 1 row, holding up to 4 `Vector<F, 4>` per lane in registers:
/// 1 global load, 5 warp shuffles, 1 global store, zero shared memory, zero barriers.
#[cube(launch_unchecked)]
fn unit_norm_reg<F: Float>(
    x: &Tensor<Vector<F, Const<4>>>,
    scale: &Tensor<Vector<F, Const<4>>>,
    y: &mut Tensor<Vector<F, Const<4>>>,
    #[comptime] has_scale: bool,
) {
    let rows = x.shape(0);
    let dim4 = x.shape(1) / 4;
    let lane = UNIT_POS_X as usize;
    let row = CUBE_POS_X as usize * 8 + UNIT_POS_Y as usize;
    if row >= rows {
        terminate!();
    }
    let base = row * dim4;
    let zero = Vector::<F, Const<4>>::new(F::new(0.0));
    let mut vals = Array::<Vector<F, Const<4>>>::new(4usize);
    let mut sum = F::new(0.0);
    #[unroll]
    for it in 0..4usize {
        let col = it * 32 + lane;
        if col < dim4 {
            let v = x[base + col];
            vals[it] = v;
            sum += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        } else {
            vals[it] = zero;
        }
    }
    let total = warp_sum::<F>(sum);
    let denom = max(total.sqrt(), F::new(1e-12));
    let inv = Vector::<F, Const<4>>::new(F::new(1.0) / denom);
    #[unroll]
    for it in 0..4usize {
        let col = it * 32 + lane;
        if col < dim4 {
            let mut v = vals[it] * inv;
            if has_scale {
                v = v * scale[col];
            }
            y[base + col] = v;
        }
    }
}

/// General 2-pass warp-shuffle `unit_norm` / `source_norm` for `dim > 512, dim % 4 == 0`.
#[cube(launch_unchecked)]
fn unit_norm_wide<F: Float>(
    x: &Tensor<Vector<F, Const<4>>>,
    scale: &Tensor<Vector<F, Const<4>>>,
    y: &mut Tensor<Vector<F, Const<4>>>,
    #[comptime] has_scale: bool,
) {
    let rows = x.shape(0);
    let dim4 = x.shape(1) / 4;
    let lane = UNIT_POS_X as usize;
    let row = CUBE_POS_X as usize * 8 + UNIT_POS_Y as usize;
    if row >= rows {
        terminate!();
    }
    let base = row * dim4;
    let mut sum = F::new(0.0);
    let mut col = lane;
    while col < dim4 {
        let v = x[base + col];
        sum += v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        col += 32;
    }
    let total = warp_sum::<F>(sum);
    let denom = max(total.sqrt(), F::new(1e-12));
    let inv = Vector::<F, Const<4>>::new(F::new(1.0) / denom);
    col = lane;
    while col < dim4 {
        let mut v = x[base + col] * inv;
        if has_scale {
            v = v * scale[col];
        }
        y[base + col] = v;
        col += 32;
    }
}

/// `x / max(||x||₂, 1e-12)` (optionally multiplied by `scale [1, dim]`) for contiguous 2-D
/// `[rows, dim]` with `dim % 4 == 0`.
pub fn launch_unit_norm<R: CubeRuntime>(
    x: CubeTensor<R>,
    scale: Option<CubeTensor<R>>,
) -> CubeTensor<R> {
    let shape = x.meta.shape().clone();
    let (rows, dim) = (shape[0], shape[1]);
    assert!(
        rows > 0 && dim > 0 && dim.is_multiple_of(4),
        "unit_norm kernel expects [rows, dim] with dim % 4 == 0"
    );
    let x = into_contiguous(x);
    let has_scale = scale.is_some();
    let scale = scale.map(into_contiguous).unwrap_or_else(|| x.clone());
    let out = empty_device_contiguous_dtype(x.client.clone(), x.device.clone(), shape, x.dtype);
    let client = x.client.clone();
    let cubes = rows.div_ceil(8) as u32;
    // SAFETY: `row` is bounded by `rows` and every lane guards `col < dim / 4`.
    unsafe {
        if dim <= 512 {
            unit_norm_reg::launch_unchecked::<f32, R>(
                &client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_2d(32, 8),
                x.into_tensor_arg(),
                scale.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                has_scale,
            );
        } else {
            unit_norm_wide::launch_unchecked::<f32, R>(
                &client,
                CubeCount::Static(cubes, 1, 1),
                CubeDim::new_2d(32, 8),
                x.into_tensor_arg(),
                scale.into_tensor_arg(),
                out.clone().into_tensor_arg(),
                has_scale,
            );
        }
    }
    out
}

/// Coalesced 128-bit `[G, T, D] -> [T, G, D]` transpose for contiguous f32 tensors with `D % 4 == 0`.
#[cube(launch_unchecked)]
fn transpose_01_vec4<F: Float>(
    x: &Tensor<Vector<F, Const<4>>>,
    y: &mut Tensor<Vector<F, Const<4>>>,
) {
    let g_len = x.shape(0);
    let t_len = x.shape(1);
    let d4 = x.shape(2) / 4;
    let t = CUBE_POS_X as usize;
    let g = CUBE_POS_Y as usize;
    let src_base = (g * t_len + t) * d4;
    let dst_base = (t * g_len + g) * d4;
    let mut col = UNIT_POS_X as usize;
    while col < d4 {
        y[dst_base + col] = x[src_base + col];
        col += 64;
    }
}

pub fn launch_transpose_01<R: CubeRuntime>(x: CubeTensor<R>) -> CubeTensor<R> {
    let shape = x.meta.shape().clone();
    let (g, t, d) = (shape[0], shape[1], shape[2]);
    assert!(
        g > 0 && t > 0 && d > 0 && d.is_multiple_of(4),
        "transpose_01 kernel expects [g, t, d] with d % 4 == 0"
    );
    let x = into_contiguous(x);
    let out = empty_device_contiguous_dtype(
        x.client.clone(),
        x.device.clone(),
        [t, g, d].into(),
        x.dtype,
    );
    let client = x.client.clone();
    // SAFETY: grid is exact (t, g) and threads guard `col < d / 4`.
    unsafe {
        transpose_01_vec4::launch_unchecked::<f32, R>(
            &client,
            CubeCount::Static(t as u32, g as u32, 1),
            CubeDim::new_1d(64),
            x.into_tensor_arg(),
            out.clone().into_tensor_arg(),
        );
    }
    out
}
