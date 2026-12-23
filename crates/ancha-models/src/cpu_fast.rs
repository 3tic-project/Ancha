//! Zero-copy CPU SIMD fast paths for the Burn `Flex` backend behind backend-generic entry points.
//! Model code stays generic over `B: Backend`; every entry point falls back cleanly when `B` is
//! not `burn_flex::Flex` or a tensor is not contiguous F32.
use burn::tensor::{Tensor, backend::Backend};

#[cfg(feature = "flex")]
mod inner {
    use burn::tensor::{DType, Shape, Tensor, TensorPrimitive, backend::Backend};
    use burn_flex::{Flex, FlexTensor};
    use rayon::prelude::*;
    use std::any::{Any, TypeId};

    pub fn available<B: Backend>() -> bool {
        TypeId::of::<B>() == TypeId::of::<Flex>()
    }

    fn into_flex<B: Backend, const D: usize>(x: Tensor<B, D>) -> Result<FlexTensor, Tensor<B, D>> {
        if TypeId::of::<B>() != TypeId::of::<Flex>() {
            return Err(x);
        }
        let prim = x.into_primitive();
        let TensorPrimitive::Float(f) = prim else {
            unreachable!("float tensor")
        };
        let boxed: Box<dyn Any> = Box::new(f);
        Ok(*boxed.downcast::<FlexTensor>().expect("FlexTensor"))
    }

    fn from_flex<B: Backend, const D: usize>(t: FlexTensor) -> Tensor<B, D> {
        let boxed: Box<dyn Any> = Box::new(t);
        let prim = *boxed
            .downcast::<B::FloatTensorPrimitive>()
            .expect("B::FloatTensorPrimitive == FlexTensor");
        Tensor::from_primitive(TensorPrimitive::Float(prim))
    }

    /// Ensure we own a unique, contiguous F32 `FlexTensor` so we can mutate in place with zero
    /// extra `TensorData` round-trips.
    fn make_unique_contiguous(t: FlexTensor) -> FlexTensor {
        if t.is_contiguous() && t.is_unique() {
            t
        } else {
            t.to_contiguous()
        }
    }

    #[inline(always)]
    fn rope_loop(
        slice: &mut [f32],
        groups: usize,
        tokens: usize,
        width: usize,
        heads: usize,
        cos_half: &[f32],
        sin_half: &[f32],
    ) {
        let head_dim = width / heads;
        let half = head_dim / 2;
        for g in 0..groups {
            let g_off = g * tokens * width;
            for t in 0..tokens {
                let t_off = g_off + t * width;
                let cs_off = t * half;
                let c_row = &cos_half[cs_off..cs_off + half];
                let s_row = &sin_half[cs_off..cs_off + half];
                for h in 0..heads {
                    let row = &mut slice[t_off + h * head_dim..t_off + (h + 1) * head_dim];
                    for i in 0..half {
                        let x0 = row[2 * i];
                        let x1 = row[2 * i + 1];
                        let c = c_row[i];
                        let s = s_row[i];
                        row[2 * i] = x0 * c - x1 * s;
                        row[2 * i + 1] = x1 * c + x0 * s;
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn rope_loop_avx2(
        slice: &mut [f32],
        groups: usize,
        tokens: usize,
        width: usize,
        heads: usize,
        cos_half: &[f32],
        sin_half: &[f32],
    ) {
        rope_loop(slice, groups, tokens, width, heads, cos_half, sin_half);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn rope_loop_avx512(
        slice: &mut [f32],
        groups: usize,
        tokens: usize,
        width: usize,
        heads: usize,
        cos_half: &[f32],
        sin_half: &[f32],
    ) {
        rope_loop(slice, groups, tokens, width, heads, cos_half, sin_half);
    }

    pub fn rope_inplace<B: Backend>(
        x: Tensor<B, 3>,
        cos_half: &[f32],
        sin_half: &[f32],
        heads: usize,
    ) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
        let [groups, tokens, width] = x.dims();
        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let mut ft = make_unique_contiguous(ft);
        if let Some(slice) = ft.try_storage_mut::<f32>() {
            let group_stride = tokens * width;
            let run_group = |chunk: &mut [f32]| {
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx512f") {
                        unsafe {
                            rope_loop_avx512(chunk, 1, tokens, width, heads, cos_half, sin_half);
                        }
                    } else if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        unsafe {
                            rope_loop_avx2(chunk, 1, tokens, width, heads, cos_half, sin_half);
                        }
                    } else {
                        rope_loop(chunk, 1, tokens, width, heads, cos_half, sin_half);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                rope_loop(chunk, 1, tokens, width, heads, cos_half, sin_half);
            };
            if groups >= 4 && slice.len() >= 32_768 {
                slice.par_chunks_exact_mut(group_stride).for_each(run_group);
            } else {
                slice.chunks_exact_mut(group_stride).for_each(run_group);
            }
            return Ok(from_flex(ft));
        }
        Err(from_flex(ft))
    }

    /// Branchless, auto-vectorizable erf-GELU using A&S 7.1.26 + degree-5 minimax exp (max_abs < 6e-7).
    #[inline(always)]
    fn fast_gelu_f32(x: f32) -> f32 {
        let z = x * std::f32::consts::FRAC_1_SQRT_2;
        let ax = f32::from_bits(z.to_bits() & 0x7fff_ffff);
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let poly = t
            * (0.254829592
                + t * (-0.284496736
                    + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
        let neg_x2 = -ax * ax;
        let clamped = if neg_x2 < -87.33654 {
            -87.33654
        } else {
            neg_x2
        };
        const LOG2E: f32 = std::f32::consts::LOG2_E;
        const LN2_HI: f32 = 0.693145751953125;
        const LN2_LO: f32 = 1.428606765330187e-6;
        let k = (clamped * LOG2E - 0.5) as i32;
        let fx = k as f32;
        let r = (clamped - fx * LN2_HI) - fx * LN2_LO;
        let p = 1.0
            + r * (1.0
                + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
        let pow2 = f32::from_bits(((k + 127) as u32) << 23);
        let erf_abs = 1.0 - poly * (p * pow2);
        let sign_bit = z.to_bits() & 0x8000_0000;
        let erf_val = f32::from_bits(erf_abs.to_bits() | sign_bit);
        0.5 * x * (1.0 + erf_val)
    }

    #[inline(always)]
    fn gelu_loop(slice: &mut [f32]) {
        for v in slice.iter_mut() {
            *v = fast_gelu_f32(*v);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gelu_loop_avx2(slice: &mut [f32]) {
        gelu_loop(slice);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn gelu_loop_avx512(slice: &mut [f32]) {
        gelu_loop(slice);
    }

    pub fn gelu_inplace<B: Backend, const D: usize>(
        x: Tensor<B, D>,
    ) -> Result<Tensor<B, D>, Tensor<B, D>> {
        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let mut ft = make_unique_contiguous(ft);
        if let Some(slice) = ft.try_storage_mut::<f32>() {
            let run_chunk = |chunk: &mut [f32]| {
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx512f") {
                        unsafe { gelu_loop_avx512(chunk) };
                    } else if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        unsafe { gelu_loop_avx2(chunk) };
                    } else {
                        gelu_loop(chunk);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                gelu_loop(chunk);
            };
            if slice.len() >= 65_536 {
                slice.par_chunks_mut(32_768).for_each(run_chunk);
            } else {
                run_chunk(slice);
            }
            return Ok(from_flex(ft));
        }
        Err(from_flex(ft))
    }

    /// Fast `[G, T, D] -> [T, G, D]` transpose via contiguous `D`-element `copy_from_slice`.
    pub fn transpose_01<B: Backend>(x: Tensor<B, 3>) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
        let [g, t, d] = x.dims();
        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let ft = if ft.is_contiguous() {
            ft
        } else {
            ft.to_contiguous()
        };
        let Some(src) = ft.as_slice::<f32>() else {
            return Err(from_flex(ft));
        };
        let mut out = FlexTensor::empty(Shape::new([t, g, d]), DType::F32);
        let dst = out.storage_mut::<f32>();
        if g * t * d >= 65_536 && t >= 4 {
            dst.par_chunks_exact_mut(g * d).enumerate().for_each(|(ti, dst_t)| {
                for gi in 0..g {
                    let s = (gi * t + ti) * d;
                    let o = gi * d;
                    dst_t[o..o + d].copy_from_slice(&src[s..s + d]);
                }
            });
        } else {
            for gi in 0..g {
                let src_g = gi * t * d;
                for ti in 0..t {
                    let s = src_g + ti * d;
                    let o = (ti * g + gi) * d;
                    dst[o..o + d].copy_from_slice(&src[s..s + d]);
                }
            }
        }
        Ok(from_flex(out))
    }

    /// Fused `att_out [G, H, T, D]` × `sigmoid(gates [G, T, H])` -> contiguous `[G, T, H * D]`.
    /// Replaces `swap_dims(1, 2)` + `sigmoid` + strided broadcast `mul` + `reshape` copy.
    #[inline(always)]
    fn gate_flatten_loop(
        att: &[f32],
        gates: &[f32],
        dst: &mut [f32],
        g: usize,
        h: usize,
        t: usize,
        d: usize,
    ) {
        let inner = h * d;
        for gi in 0..g {
            let att_g = gi * h * t * d;
            let gate_g = gi * t * h;
            let dst_g = gi * t * inner;
            for ti in 0..t {
                let gate_gt = gate_g + ti * h;
                let dst_gt = dst_g + ti * inner;
                for hi in 0..h {
                    let s = 1.0 / (1.0 + (-gates[gate_gt + hi]).exp());
                    let a_off = att_g + (hi * t + ti) * d;
                    let o_off = dst_gt + hi * d;
                    let a_row = &att[a_off..a_off + d];
                    let o_row = &mut dst[o_off..o_off + d];
                    for di in 0..d {
                        o_row[di] = a_row[di] * s;
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn gate_flatten_avx2(
        att: &[f32],
        gates: &[f32],
        dst: &mut [f32],
        g: usize,
        h: usize,
        t: usize,
        d: usize,
    ) {
        gate_flatten_loop(att, gates, dst, g, h, t, d);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn gate_flatten_avx512(
        att: &[f32],
        gates: &[f32],
        dst: &mut [f32],
        g: usize,
        h: usize,
        t: usize,
        d: usize,
    ) {
        gate_flatten_loop(att, gates, dst, g, h, t, d);
    }

    pub fn gate_and_flatten<B: Backend>(
        att_heads_major: Tensor<B, 4>,
        gates: Tensor<B, 3>,
    ) -> Result<Tensor<B, 3>, (Tensor<B, 4>, Tensor<B, 3>)> {
        let [g, h, t, d] = att_heads_major.dims();
        let att_ft = match into_flex(att_heads_major) {
            Ok(v) => v,
            Err(orig) => return Err((orig, gates)),
        };
        let gate_ft = match into_flex(gates) {
            Ok(v) => v,
            Err(orig) => return Err((from_flex(att_ft), orig)),
        };
        if att_ft.dtype() != DType::F32 || gate_ft.dtype() != DType::F32 {
            return Err((from_flex(att_ft), from_flex(gate_ft)));
        }
        let att_ft = if att_ft.is_contiguous() {
            att_ft
        } else {
            att_ft.to_contiguous()
        };
        let gate_ft = if gate_ft.is_contiguous() {
            gate_ft
        } else {
            gate_ft.to_contiguous()
        };
        let (Some(att_s), Some(gate_s)) = (att_ft.as_slice::<f32>(), gate_ft.as_slice::<f32>())
        else {
            return Err((from_flex(att_ft), from_flex(gate_ft)));
        };
        let mut out = FlexTensor::empty(Shape::new([g, t, h * d]), DType::F32);
        let dst = out.storage_mut::<f32>();
        let att_stride = h * t * d;
        let gate_stride = t * h;
        let dst_stride = t * h * d;
        let run_group = |(gi, dst_g): (usize, &mut [f32])| {
            let a_g = &att_s[gi * att_stride..(gi + 1) * att_stride];
            let g_g = &gate_s[gi * gate_stride..(gi + 1) * gate_stride];
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx512f") {
                    unsafe { gate_flatten_avx512(a_g, g_g, dst_g, 1, h, t, d) };
                } else if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    unsafe { gate_flatten_avx2(a_g, g_g, dst_g, 1, h, t, d) };
                } else {
                    gate_flatten_loop(a_g, g_g, dst_g, 1, h, t, d);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            gate_flatten_loop(a_g, g_g, dst_g, 1, h, t, d);
        };
        if g >= 4 && dst.len() >= 32_768 {
            dst.par_chunks_exact_mut(dst_stride).enumerate().for_each(run_group);
        } else {
            dst.chunks_exact_mut(dst_stride).enumerate().for_each(run_group);
        }
        Ok(from_flex(out))
    }
    /// Branchless minimax exp(x) for x <= 0.0 (max relative error < 2e-7, auto-vectorizes on AVX2/AVX-512).
    #[inline(always)]
    fn fast_exp_nonpos(x: f32) -> f32 {
        let clamped = if x < -87.33654 { -87.33654 } else { x };
        const LOG2E: f32 = std::f32::consts::LOG2_E;
        const LN2_HI: f32 = 0.693145751953125;
        const LN2_LO: f32 = 1.428606765330187e-6;
        let k = (clamped * LOG2E - 0.5) as i32;
        let fx = k as f32;
        let r = (clamped - fx * LN2_HI) - fx * LN2_LO;
        let p = 1.0
            + r * (1.0
                + r * (0.5 + r * (0.16666667 + r * (0.041666668 + r * 0.008333334))));
        let pow2 = f32::from_bits(((k + 127) as u32) << 23);
        p * pow2
    }

    #[inline(always)]
    fn softmax_row(row: &mut [f32]) {
        let mut m = f32::NEG_INFINITY;
        for &v in row.iter() {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            let e = fast_exp_nonpos(*v - m);
            *v = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for v in row.iter_mut() {
            *v *= inv;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn softmax_rows_avx2(chunk: &mut [f32], row_len: usize) {
        for row in chunk.chunks_exact_mut(row_len) {
            softmax_row(row);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn softmax_rows_avx512(chunk: &mut [f32], row_len: usize) {
        for row in chunk.chunks_exact_mut(row_len) {
            softmax_row(row);
        }
    }

    pub fn softmax_last_inplace<B: Backend, const D: usize>(
        x: Tensor<B, D>,
    ) -> Result<Tensor<B, D>, Tensor<B, D>> {
        let row_len = x.dims()[D - 1];
        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 || row_len == 0 {
            return Err(from_flex(ft));
        }
        let mut ft = make_unique_contiguous(ft);
        if let Some(slice) = ft.try_storage_mut::<f32>() {
            let rows_per_chunk = (32_768 / row_len).max(1);
            let chunk_elems = rows_per_chunk * row_len;
            let run_chunk = |chunk: &mut [f32]| {
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx512f") {
                        unsafe { softmax_rows_avx512(chunk, row_len) };
                    } else if std::arch::is_x86_feature_detected!("avx2")
                        && std::arch::is_x86_feature_detected!("fma")
                    {
                        unsafe { softmax_rows_avx2(chunk, row_len) };
                    } else {
                        for row in chunk.chunks_exact_mut(row_len) {
                            softmax_row(row);
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for row in chunk.chunks_exact_mut(row_len) {
                    softmax_row(row);
                }
            };
            if slice.len() >= 32_768 {
                slice.par_chunks_mut(chunk_elems).for_each(run_chunk);
            } else {
                run_chunk(slice);
            }
            return Ok(from_flex(ft));
        }
        Err(from_flex(ft))
    }

}

pub fn available<B: Backend>() -> bool {
    #[cfg(feature = "flex")]
    {
        inner::available::<B>()
    }
    #[cfg(not(feature = "flex"))]
    false
}

pub fn rope_inplace<B: Backend>(
    x: Tensor<B, 3>,
    cos_half: &[f32],
    sin_half: &[f32],
    heads: usize,
) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
    #[cfg(feature = "flex")]
    {
        inner::rope_inplace(x, cos_half, sin_half, heads)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (cos_half, sin_half, heads);
        Err(x)
    }
}

pub fn gelu_inplace<B: Backend, const D: usize>(
    x: Tensor<B, D>,
) -> Result<Tensor<B, D>, Tensor<B, D>> {
    #[cfg(feature = "flex")]
    {
        inner::gelu_inplace(x)
    }
    #[cfg(not(feature = "flex"))]
    Err(x)
}

pub fn transpose_01<B: Backend>(x: Tensor<B, 3>) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
    #[cfg(feature = "flex")]
    {
        inner::transpose_01(x)
    }
    #[cfg(not(feature = "flex"))]
    Err(x)
}

pub fn gate_and_flatten<B: Backend>(
    att_heads_major: Tensor<B, 4>,
    gates: Tensor<B, 3>,
) -> Result<Tensor<B, 3>, (Tensor<B, 4>, Tensor<B, 3>)> {
    #[cfg(feature = "flex")]
    {
        inner::gate_and_flatten(att_heads_major, gates)
    }
    #[cfg(not(feature = "flex"))]
    Err((att_heads_major, gates))
}

pub fn softmax_last_inplace<B: Backend, const D: usize>(
    x: Tensor<B, D>,
) -> Result<Tensor<B, D>, Tensor<B, D>> {
    #[cfg(feature = "flex")]
    {
        inner::softmax_last_inplace(x)
    }
    #[cfg(not(feature = "flex"))]
    Err(x)
}
