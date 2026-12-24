//! Zero-copy CPU SIMD fast paths for the Burn `Flex` backend behind backend-generic entry points.
//! Model code stays generic over `B: Backend`; every entry point falls back cleanly when `B` is
//! not `burn_flex::Flex` or a tensor is not contiguous F32.
use burn::tensor::{Tensor, backend::Backend};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormAct {
    None,
    Silu,
    Gelu,
}

#[cfg(feature = "flex")]
mod inner {
    use super::NormAct;
    use burn::tensor::{DType, Shape, Tensor, TensorData, TensorPrimitive, backend::Backend};
    use burn_flex::{Flex, FlexTensor};
    use rayon::prelude::*;
    use std::any::{Any, TypeId};

    #[derive(Clone, Copy)]
    struct SendConstPtr(*const f32);
    unsafe impl Send for SendConstPtr {}
    unsafe impl Sync for SendConstPtr {}
    impl SendConstPtr {
        #[inline(always)]
        fn as_ptr(self) -> *const f32 {
            self.0
        }
    }

    #[derive(Clone, Copy)]
    struct SendMutPtr(*mut f32);
    unsafe impl Send for SendMutPtr {}
    unsafe impl Sync for SendMutPtr {}
    impl SendMutPtr {
        #[inline(always)]
        fn as_ptr(self) -> *mut f32 {
            self.0
        }
    }

    #[inline]
    fn from_f32_vec(v: Vec<f32>, shape: Shape) -> FlexTensor {
        FlexTensor::from_data(TensorData::new(v, shape))
    }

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

    fn as_flex_ref<B: Backend, const D: usize>(x: &Tensor<B, D>) -> Option<FlexTensor> {
        if TypeId::of::<B>() != TypeId::of::<Flex>() {
            return None;
        }
        let prim = x.clone().into_primitive();
        let TensorPrimitive::Float(f) = prim else {
            return None;
        };
        let boxed: Box<dyn Any> = Box::new(f);
        boxed.downcast::<FlexTensor>().ok().map(|b| *b)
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

    fn ensure_contiguous(t: FlexTensor) -> FlexTensor {
        if t.is_contiguous() {
            t
        } else {
            t.to_contiguous()
        }
    }

    // ---------- Scalar fallback math ----------

    #[inline(always)]
    fn fast_exp_f32(x: f32) -> f32 {
        let clamped = x.clamp(-87.0, 88.0);
        const LOG2E: f32 = std::f32::consts::LOG2_E;
        const LN2_HI: f32 = 0.693_145_75;
        const LN2_LO: f32 = 1.428_606_8e-6;
        let k = (clamped * LOG2E).round_ties_even() as i32;
        let fx = k as f32;
        let r = (clamped - fx * LN2_HI) - fx * LN2_LO;
        let p = 1.0
            + r * (1.0
                + r * (0.5
                    + r * (0.16666667 + r * (0.041666668 + r * (0.008333334 + r * 0.0013888889)))));
        let pow2 = f32::from_bits(((k + 127) as u32) << 23);
        p * pow2
    }

    #[inline(always)]
    fn fast_gelu_f32(x: f32) -> f32 {
        let z = x * std::f32::consts::FRAC_1_SQRT_2;
        let ax = f32::from_bits(z.to_bits() & 0x7fff_ffff);
        let t = 1.0 / (1.0 + 0.3275911 * ax);
        let poly = t
            * (0.254_829_6
                + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
        let erf_abs = 1.0 - poly * fast_exp_f32(-ax * ax);
        let erf_val = f32::from_bits(erf_abs.to_bits() | (z.to_bits() & 0x8000_0000));
        0.5 * x * (1.0 + erf_val)
    }

    #[inline(always)]
    fn fast_sigmoid_f32(x: f32) -> f32 {
        1.0 / (1.0 + fast_exp_f32(-x))
    }

    #[inline(always)]
    fn fast_silu_f32(x: f32) -> f32 {
        x * fast_sigmoid_f32(x)
    }

    #[inline(always)]
    fn fast_tanh_f32(x: f32) -> f32 {
        let ax = f32::from_bits(x.to_bits() & 0x7fff_ffff);
        let e = fast_exp_f32(-2.0 * ax);
        let y = (1.0 - e) / (1.0 + e);
        f32::from_bits(y.to_bits() | (x.to_bits() & 0x8000_0000))
    }

    // ---------- Explicit AVX2 + FMA kernels ----------

    #[cfg(target_arch = "x86_64")]
    mod avx2 {
        use super::NormAct;
        use std::arch::x86_64::*;

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn hsum256(v: __m256) -> f32 {
            let hi = _mm256_extractf128_ps(v, 1);
            let lo = _mm256_castps256_ps128(v);
            let s = _mm_add_ps(lo, hi);
            let shuf = _mm_movehdup_ps(s);
            let s = _mm_add_ps(s, shuf);
            let shuf = _mm_movehl_ps(s, s);
            _mm_cvtss_f32(_mm_add_ss(s, shuf))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        fn hmax256(v: __m256) -> f32 {
            let hi = _mm256_extractf128_ps(v, 1);
            let lo = _mm256_castps256_ps128(v);
            let m = _mm_max_ps(lo, hi);
            let shuf = _mm_movehdup_ps(m);
            let m = _mm_max_ps(m, shuf);
            let shuf = _mm_movehl_ps(m, m);
            _mm_cvtss_f32(_mm_max_ss(m, shuf))
        }

        /// Full-precision f32 exp(x) for x in [-87.0, 88.0], ~1 ULP accuracy.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub fn exp_ps(x: __m256) -> __m256 {
            let clamped = _mm256_min_ps(
                _mm256_max_ps(x, _mm256_set1_ps(-87.0)),
                _mm256_set1_ps(88.0),
            );
            let kf = _mm256_mul_ps(clamped, _mm256_set1_ps(std::f32::consts::LOG2_E));
            let ki = _mm256_cvtps_epi32(kf);
            let fx = _mm256_cvtepi32_ps(ki);
            let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_145_75), clamped);
            let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(1.428_606_8e-6), r);
            let mut p = _mm256_set1_ps(0.0013888889);
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.008333334));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666668));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
            let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
            _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits))
        }

        /// Fast exp(x) for x <= 0.0 (saves the upper clamp in softmax / GELU).
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub fn exp_nonpos_ps(x: __m256) -> __m256 {
            let clamped = _mm256_max_ps(x, _mm256_set1_ps(-87.0));
            let kf = _mm256_mul_ps(clamped, _mm256_set1_ps(std::f32::consts::LOG2_E));
            let ki = _mm256_cvtps_epi32(kf);
            let fx = _mm256_cvtepi32_ps(ki);
            let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693_145_75), clamped);
            let r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(1.428_606_8e-6), r);
            let mut p = _mm256_set1_ps(0.0013888889);
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.008333334));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.041666668));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.16666667));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
            let exp_bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
            _mm256_mul_ps(p, _mm256_castsi256_ps(exp_bits))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub fn gelu_ps(x: __m256) -> __m256 {
            let sign_mask = _mm256_set1_ps(-0.0);
            let one = _mm256_set1_ps(1.0);
            let z = _mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::FRAC_1_SQRT_2));
            let ax = _mm256_andnot_ps(sign_mask, z);
            let denom = _mm256_fmadd_ps(_mm256_set1_ps(0.3275911), ax, one);
            let t = _mm256_div_ps(one, denom);
            let mut poly = _mm256_set1_ps(1.061_405_4);
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-1.453_152_1));
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(1.421_413_8));
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(-0.284_496_72));
            poly = _mm256_fmadd_ps(poly, t, _mm256_set1_ps(0.254_829_6));
            poly = _mm256_mul_ps(poly, t);
            let neg_x2 = _mm256_fnmadd_ps(ax, ax, _mm256_setzero_ps());
            let e = exp_nonpos_ps(neg_x2);
            let erf_abs = _mm256_fnmadd_ps(poly, e, one);
            let erf_val = _mm256_or_ps(erf_abs, _mm256_and_ps(z, sign_mask));
            _mm256_mul_ps(
                _mm256_mul_ps(_mm256_set1_ps(0.5), x),
                _mm256_add_ps(one, erf_val),
            )
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub fn silu_ps(x: __m256) -> __m256 {
            let neg = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));
            let e = exp_ps(neg);
            _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0), e))
        }

        #[target_feature(enable = "avx2,fma")]
        #[inline]
        pub fn tanh_ps(x: __m256) -> __m256 {
            let sign_mask = _mm256_set1_ps(-0.0);
            let one = _mm256_set1_ps(1.0);
            let ax = _mm256_andnot_ps(sign_mask, x);
            let e = exp_nonpos_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0), ax));
            let y = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
            _mm256_or_ps(y, _mm256_and_ps(x, sign_mask))
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn softmax_rows(chunk: &mut [f32], row_len: usize) {
            unsafe {
                let n8 = row_len & !7;
                for row in chunk.chunks_exact_mut(row_len) {
                    let ptr = row.as_mut_ptr();
                    // Pass 1: vectorized max (2 accumulators for ILP)
                    let mut m0 = _mm256_set1_ps(f32::NEG_INFINITY);
                    let mut m1 = _mm256_set1_ps(f32::NEG_INFINITY);
                    let mut i = 0;
                    while i + 16 <= row_len {
                        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(ptr.add(i)));
                        m1 = _mm256_max_ps(m1, _mm256_loadu_ps(ptr.add(i + 8)));
                        i += 16;
                    }
                    if i + 8 <= row_len {
                        m0 = _mm256_max_ps(m0, _mm256_loadu_ps(ptr.add(i)));
                        i += 8;
                    }
                    let mut max_val = hmax256(_mm256_max_ps(m0, m1));
                    while i < row_len {
                        let v = *ptr.add(i);
                        if v > max_val {
                            max_val = v;
                        }
                        i += 1;
                    }

                    // Pass 2: vectorized exp(x - max) and sum
                    let vmax = _mm256_set1_ps(max_val);
                    let mut s0 = _mm256_setzero_ps();
                    let mut s1 = _mm256_setzero_ps();
                    let mut i = 0;
                    while i + 16 <= row_len {
                        let e0 = exp_nonpos_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmax));
                        let e1 =
                            exp_nonpos_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i + 8)), vmax));
                        _mm256_storeu_ps(ptr.add(i), e0);
                        _mm256_storeu_ps(ptr.add(i + 8), e1);
                        s0 = _mm256_add_ps(s0, e0);
                        s1 = _mm256_add_ps(s1, e1);
                        i += 16;
                    }
                    if i + 8 <= row_len {
                        let e0 = exp_nonpos_ps(_mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmax));
                        _mm256_storeu_ps(ptr.add(i), e0);
                        s0 = _mm256_add_ps(s0, e0);
                        i += 8;
                    }
                    let mut sum = hsum256(_mm256_add_ps(s0, s1));
                    while i < row_len {
                        let e = super::fast_exp_f32(*ptr.add(i) - max_val);
                        *ptr.add(i) = e;
                        sum += e;
                        i += 1;
                    }

                    // Pass 3: vectorized scale by 1/sum
                    let inv = 1.0 / sum;
                    let vinv = _mm256_set1_ps(inv);
                    let mut i = 0;
                    while i < n8 {
                        let v = _mm256_mul_ps(_mm256_loadu_ps(ptr.add(i)), vinv);
                        _mm256_storeu_ps(ptr.add(i), v);
                        i += 8;
                    }
                    while i < row_len {
                        *ptr.add(i) *= inv;
                        i += 1;
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn gelu_slice(slice: &mut [f32]) {
            unsafe {
                let len = slice.len();
                let ptr = slice.as_mut_ptr();
                let mut i = 0;
                while i + 16 <= len {
                    let y0 = gelu_ps(_mm256_loadu_ps(ptr.add(i)));
                    let y1 = gelu_ps(_mm256_loadu_ps(ptr.add(i + 8)));
                    _mm256_storeu_ps(ptr.add(i), y0);
                    _mm256_storeu_ps(ptr.add(i + 8), y1);
                    i += 16;
                }
                while i + 8 <= len {
                    let y0 = gelu_ps(_mm256_loadu_ps(ptr.add(i)));
                    _mm256_storeu_ps(ptr.add(i), y0);
                    i += 8;
                }
                while i < len {
                    *ptr.add(i) = super::fast_gelu_f32(*ptr.add(i));
                    i += 1;
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn tanh_slice(slice: &mut [f32]) {
            unsafe {
                let len = slice.len();
                let ptr = slice.as_mut_ptr();
                let mut i = 0;
                while i + 8 <= len {
                    let y = tanh_ps(_mm256_loadu_ps(ptr.add(i)));
                    _mm256_storeu_ps(ptr.add(i), y);
                    i += 8;
                }
                while i < len {
                    *ptr.add(i) = super::fast_tanh_f32(*ptr.add(i));
                    i += 1;
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn glu_mul_sigmoid_slice(val: &mut [f32], gate: &[f32]) {
            unsafe {
                let len = val.len();
                let vp = val.as_mut_ptr();
                let gp = gate.as_ptr();
                let one = _mm256_set1_ps(1.0);
                let sign = _mm256_set1_ps(-0.0);
                let mut i = 0;
                while i + 8 <= len {
                    let v = _mm256_loadu_ps(vp.add(i));
                    let g = _mm256_loadu_ps(gp.add(i));
                    let s = _mm256_div_ps(one, _mm256_add_ps(one, exp_ps(_mm256_xor_ps(g, sign))));
                    _mm256_storeu_ps(vp.add(i), _mm256_mul_ps(v, s));
                    i += 8;
                }
                while i < len {
                    *vp.add(i) *= super::fast_sigmoid_f32(*gp.add(i));
                    i += 1;
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn glu_mul_sigmoid_into_ptr(val: &[f32], gate: &[f32], dp: *mut f32) {
            unsafe {
                let len = val.len();
                let vp = val.as_ptr();
                let gp = gate.as_ptr();
                let one = _mm256_set1_ps(1.0);
                let sign = _mm256_set1_ps(-0.0);
                let mut i = 0;
                while i + 8 <= len {
                    let v = _mm256_loadu_ps(vp.add(i));
                    let g = _mm256_loadu_ps(gp.add(i));
                    let s = _mm256_div_ps(one, _mm256_add_ps(one, exp_ps(_mm256_xor_ps(g, sign))));
                    _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(v, s));
                    i += 8;
                }
                while i < len {
                    *dp.add(i) = *vp.add(i) * super::fast_sigmoid_f32(*gp.add(i));
                    i += 1;
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn add_scalar_inplace(slice: &mut [f32], val: f32) {
            unsafe {
                let len = slice.len();
                let ptr = slice.as_mut_ptr();
                let vv = _mm256_set1_ps(val);
                let mut i = 0;
                while i + 16 <= len {
                    _mm256_storeu_ps(ptr.add(i), _mm256_add_ps(_mm256_loadu_ps(ptr.add(i)), vv));
                    _mm256_storeu_ps(
                        ptr.add(i + 8),
                        _mm256_add_ps(_mm256_loadu_ps(ptr.add(i + 8)), vv),
                    );
                    i += 16;
                }
                while i + 8 <= len {
                    _mm256_storeu_ps(ptr.add(i), _mm256_add_ps(_mm256_loadu_ps(ptr.add(i)), vv));
                    i += 8;
                }
                while i < len {
                    *ptr.add(i) += val;
                    i += 1;
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn add_inplace_slice(dst: &mut [f32], rhs: &[f32]) {
            unsafe {
                let len = dst.len();
                let dp = dst.as_mut_ptr();
                let rp = rhs.as_ptr();
                let mut i = 0;
                while i + 16 <= len {
                    let y0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(rp.add(i)));
                    let y1 = _mm256_add_ps(
                        _mm256_loadu_ps(dp.add(i + 8)),
                        _mm256_loadu_ps(rp.add(i + 8)),
                    );
                    _mm256_storeu_ps(dp.add(i), y0);
                    _mm256_storeu_ps(dp.add(i + 8), y1);
                    i += 16;
                }
                while i + 8 <= len {
                    let y0 = _mm256_add_ps(_mm256_loadu_ps(dp.add(i)), _mm256_loadu_ps(rp.add(i)));
                    _mm256_storeu_ps(dp.add(i), y0);
                    i += 8;
                }
                while i < len {
                    *dp.add(i) += *rp.add(i);
                    i += 1;
                }
            }
        }

        /// Rotate one head slice `src -> dst` using duplicated cos/sin `[c0,c0,c1,c1,...]`.
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        unsafe fn rope_head_copy(
            src: *const f32,
            dst: *mut f32,
            c_dup: *const f32,
            s_dup: *const f32,
            head_dim: usize,
        ) {
            unsafe {
                let mut i = 0;
                while i + 8 <= head_dim {
                    let x = _mm256_loadu_ps(src.add(i));
                    let x_sw = _mm256_permute_ps(x, 0xB1);
                    let c = _mm256_loadu_ps(c_dup.add(i));
                    let s = _mm256_loadu_ps(s_dup.add(i));
                    let y = _mm256_fmaddsub_ps(x, c, _mm256_mul_ps(x_sw, s));
                    _mm256_storeu_ps(dst.add(i), y);
                    i += 8;
                }
                while i < head_dim {
                    let x0 = *src.add(i);
                    let x1 = *src.add(i + 1);
                    let c = *c_dup.add(i);
                    let s = *s_dup.add(i);
                    *dst.add(i) = x0 * c - x1 * s;
                    *dst.add(i + 1) = x1 * c + x0 * s;
                    i += 2;
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn rope_group(
            chunk: &mut [f32],
            tokens: usize,
            width: usize,
            heads: usize,
            cos_dup: &[f32],
            sin_dup: &[f32],
        ) {
            unsafe {
                let head_dim = width / heads;
                let base = chunk.as_mut_ptr();
                let cp = cos_dup.as_ptr();
                let sp = sin_dup.as_ptr();
                for t in 0..tokens {
                    let t_off = t * width;
                    let cs_off = t * head_dim;
                    for h in 0..heads {
                        let p = base.add(t_off + h * head_dim);
                        rope_head_copy(p, p, cp.add(cs_off), sp.add(cs_off), head_dim);
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn unpack_rope_qkv_group(
            packed_g: &[f32],
            q_g: &mut [f32],
            k_g: &mut [f32],
            v_g: &mut [f32],
            gates_g: &mut [f32],
            q_cos_dup: &[f32],
            q_sin_dup: &[f32],
            k_cos_dup: &[f32],
            k_sin_dup: &[f32],
            gate_bias: &[f32],
            tokens: usize,
            heads: usize,
            head_dim: usize,
        ) {
            unsafe {
                let inner = heads * head_dim;
                let stride = 3 * inner + heads;
                let pp = packed_g.as_ptr();
                let qp = q_g.as_mut_ptr();
                let kp = k_g.as_mut_ptr();
                let vp = v_g.as_mut_ptr();
                let gp = gates_g.as_mut_ptr();
                let qcp = q_cos_dup.as_ptr();
                let qsp = q_sin_dup.as_ptr();
                let kcp = k_cos_dup.as_ptr();
                let ksp = k_sin_dup.as_ptr();
                let gbp = gate_bias.as_ptr();
                for t in 0..tokens {
                    let row = pp.add(t * stride);
                    let cs = t * head_dim;
                    for h in 0..heads {
                        let dst_off = (h * tokens + t) * head_dim;
                        rope_head_copy(
                            row.add(h * head_dim),
                            qp.add(dst_off),
                            qcp.add(cs),
                            qsp.add(cs),
                            head_dim,
                        );
                        rope_head_copy(
                            row.add(inner + h * head_dim),
                            kp.add(dst_off),
                            kcp.add(cs),
                            ksp.add(cs),
                            head_dim,
                        );
                        std::ptr::copy_nonoverlapping(
                            row.add(2 * inner + h * head_dim),
                            vp.add(dst_off),
                            head_dim,
                        );
                        *gp.add(t * heads + h) = *row.add(3 * inner + h) + *gbp.add(h);
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn gate_flatten_group(
            att_g: &[f32],
            gate_g: &[f32],
            dst_g: &mut [f32],
            h: usize,
            t: usize,
            d: usize,
        ) {
            unsafe {
                let inner = h * d;
                let ap = att_g.as_ptr();
                let gp = gate_g.as_ptr();
                let dp = dst_g.as_mut_ptr();
                for ti in 0..t {
                    let gate_gt = ti * h;
                    let dst_gt = ti * inner;
                    for hi in 0..h {
                        let s = super::fast_sigmoid_f32(*gp.add(gate_gt + hi));
                        let vs = _mm256_set1_ps(s);
                        let a_row = ap.add((hi * t + ti) * d);
                        let d_row = dp.add(dst_gt + hi * d);
                        let mut di = 0;
                        while di + 16 <= d {
                            let y0 = _mm256_mul_ps(_mm256_loadu_ps(a_row.add(di)), vs);
                            let y1 = _mm256_mul_ps(_mm256_loadu_ps(a_row.add(di + 8)), vs);
                            _mm256_storeu_ps(d_row.add(di), y0);
                            _mm256_storeu_ps(d_row.add(di + 8), y1);
                            di += 16;
                        }
                        while di + 8 <= d {
                            let y0 = _mm256_mul_ps(_mm256_loadu_ps(a_row.add(di)), vs);
                            _mm256_storeu_ps(d_row.add(di), y0);
                            di += 8;
                        }
                        while di < d {
                            *d_row.add(di) = *a_row.add(di) * s;
                            di += 1;
                        }
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn unit_norm_rows(src: &[f32], dst: &mut [f32], dim: usize) {
            unsafe {
                let sp = src.as_ptr();
                let dp = dst.as_mut_ptr();
                let rows = src.len() / dim;
                for r in 0..rows {
                    let row_s = sp.add(r * dim);
                    let row_d = dp.add(r * dim);
                    let mut s0 = _mm256_setzero_ps();
                    let mut s1 = _mm256_setzero_ps();
                    let mut i = 0;
                    while i + 16 <= dim {
                        let v0 = _mm256_loadu_ps(row_s.add(i));
                        let v1 = _mm256_loadu_ps(row_s.add(i + 8));
                        s0 = _mm256_fmadd_ps(v0, v0, s0);
                        s1 = _mm256_fmadd_ps(v1, v1, s1);
                        i += 16;
                    }
                    if i + 8 <= dim {
                        let v0 = _mm256_loadu_ps(row_s.add(i));
                        s0 = _mm256_fmadd_ps(v0, v0, s0);
                        i += 8;
                    }
                    let mut sum = hsum256(_mm256_add_ps(s0, s1));
                    while i < dim {
                        let v = *row_s.add(i);
                        sum += v * v;
                        i += 1;
                    }
                    let inv = 1.0 / sum.sqrt().max(1e-12);
                    let vinv = _mm256_set1_ps(inv);
                    let mut i = 0;
                    while i + 16 <= dim {
                        let y0 = _mm256_mul_ps(_mm256_loadu_ps(row_s.add(i)), vinv);
                        let y1 = _mm256_mul_ps(_mm256_loadu_ps(row_s.add(i + 8)), vinv);
                        _mm256_storeu_ps(row_d.add(i), y0);
                        _mm256_storeu_ps(row_d.add(i + 8), y1);
                        i += 16;
                    }
                    if i + 8 <= dim {
                        let y0 = _mm256_mul_ps(_mm256_loadu_ps(row_s.add(i)), vinv);
                        _mm256_storeu_ps(row_d.add(i), y0);
                        i += 8;
                    }
                    while i < dim {
                        *row_d.add(i) = *row_s.add(i) * inv;
                        i += 1;
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn source_norm_rows_inplace(data: &mut [f32], scale: &[f32], dim: usize) {
            unsafe {
                let dp = data.as_mut_ptr();
                let sc = scale.as_ptr();
                let rows = data.len() / dim;
                for r in 0..rows {
                    let row = dp.add(r * dim);
                    let mut s0 = _mm256_setzero_ps();
                    let mut s1 = _mm256_setzero_ps();
                    let mut i = 0;
                    while i + 16 <= dim {
                        let v0 = _mm256_loadu_ps(row.add(i));
                        let v1 = _mm256_loadu_ps(row.add(i + 8));
                        s0 = _mm256_fmadd_ps(v0, v0, s0);
                        s1 = _mm256_fmadd_ps(v1, v1, s1);
                        i += 16;
                    }
                    if i + 8 <= dim {
                        let v0 = _mm256_loadu_ps(row.add(i));
                        s0 = _mm256_fmadd_ps(v0, v0, s0);
                        i += 8;
                    }
                    let mut sum = hsum256(_mm256_add_ps(s0, s1));
                    while i < dim {
                        let v = *row.add(i);
                        sum += v * v;
                        i += 1;
                    }
                    let inv = 1.0 / sum.sqrt().max(1e-12);
                    let vinv = _mm256_set1_ps(inv);
                    let mut i = 0;
                    while i + 8 <= dim {
                        let v = _mm256_loadu_ps(row.add(i));
                        let g = _mm256_loadu_ps(sc.add(i));
                        _mm256_storeu_ps(row.add(i), _mm256_mul_ps(_mm256_mul_ps(v, vinv), g));
                        i += 8;
                    }
                    while i < dim {
                        *row.add(i) = *row.add(i) * inv * *sc.add(i);
                        i += 1;
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn instance_norm_plane_inplace(
            plane: &mut [f32],
            gamma: f32,
            beta: f32,
            eps: f32,
            act: NormAct,
        ) {
            unsafe {
                let len = plane.len();
                let ptr = plane.as_mut_ptr();
                let mut s0 = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                let mut i = 0;
                while i + 16 <= len {
                    s0 = _mm256_add_ps(s0, _mm256_loadu_ps(ptr.add(i)));
                    s1 = _mm256_add_ps(s1, _mm256_loadu_ps(ptr.add(i + 8)));
                    i += 16;
                }
                if i + 8 <= len {
                    s0 = _mm256_add_ps(s0, _mm256_loadu_ps(ptr.add(i)));
                    i += 8;
                }
                let mut sum = hsum256(_mm256_add_ps(s0, s1));
                while i < len {
                    sum += *ptr.add(i);
                    i += 1;
                }
                let mean = sum / len as f32;
                let vmean = _mm256_set1_ps(mean);
                let mut v0 = _mm256_setzero_ps();
                let mut v1 = _mm256_setzero_ps();
                let mut i = 0;
                while i + 16 <= len {
                    let d0 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmean);
                    let d1 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i + 8)), vmean);
                    v0 = _mm256_fmadd_ps(d0, d0, v0);
                    v1 = _mm256_fmadd_ps(d1, d1, v1);
                    i += 16;
                }
                if i + 8 <= len {
                    let d0 = _mm256_sub_ps(_mm256_loadu_ps(ptr.add(i)), vmean);
                    v0 = _mm256_fmadd_ps(d0, d0, v0);
                    i += 8;
                }
                let mut sumsq = hsum256(_mm256_add_ps(v0, v1));
                while i < len {
                    let d = *ptr.add(i) - mean;
                    sumsq += d * d;
                    i += 1;
                }
                let scale = gamma / (sumsq / len as f32 + eps).sqrt();
                let shift = beta - mean * scale;
                let vscale = _mm256_set1_ps(scale);
                let vshift = _mm256_set1_ps(shift);
                let mut i = 0;
                match act {
                    NormAct::None => {
                        while i + 8 <= len {
                            let y = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(i)), vscale, vshift);
                            _mm256_storeu_ps(ptr.add(i), y);
                            i += 8;
                        }
                        while i < len {
                            *ptr.add(i) = *ptr.add(i) * scale + shift;
                            i += 1;
                        }
                    }
                    NormAct::Silu => {
                        while i + 8 <= len {
                            let y = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(i)), vscale, vshift);
                            _mm256_storeu_ps(ptr.add(i), silu_ps(y));
                            i += 8;
                        }
                        while i < len {
                            *ptr.add(i) = super::fast_silu_f32(*ptr.add(i) * scale + shift);
                            i += 1;
                        }
                    }
                    NormAct::Gelu => {
                        while i + 8 <= len {
                            let y = _mm256_fmadd_ps(_mm256_loadu_ps(ptr.add(i)), vscale, vshift);
                            _mm256_storeu_ps(ptr.add(i), gelu_ps(y));
                            i += 8;
                        }
                        while i < len {
                            *ptr.add(i) = super::fast_gelu_f32(*ptr.add(i) * scale + shift);
                            i += 1;
                        }
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn rope_bias_packed_inplace(
            packed: &mut [f32],
            q_cos_dup: &[f32],
            q_sin_dup: &[f32],
            k_cos_dup: &[f32],
            k_sin_dup: &[f32],
            gate_bias: &[f32],
            tokens: usize,
            heads: usize,
            head_dim: usize,
        ) {
            unsafe {
                let inner = heads * head_dim;
                let stride = 3 * inner + heads;
                let pp = packed.as_mut_ptr();
                let qcp = q_cos_dup.as_ptr();
                let qsp = q_sin_dup.as_ptr();
                let kcp = k_cos_dup.as_ptr();
                let ksp = k_sin_dup.as_ptr();
                let gbp = gate_bias.as_ptr();
                for t in 0..tokens {
                    let row = pp.add(t * stride);
                    let cs = t * head_dim;
                    for h in 0..heads {
                        let qp = row.add(h * head_dim);
                        rope_head_copy(qp, qp, qcp.add(cs), qsp.add(cs), head_dim);
                        let kp = row.add(inner + h * head_dim);
                        rope_head_copy(kp, kp, kcp.add(cs), ksp.add(cs), head_dim);
                        *row.add(3 * inner + h) += *gbp.add(h);
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn scale_tile_by_gate_inplace(
            att: *mut f32,
            att_rs: usize,
            packed: *const f32,
            packed_rs: usize,
            gate_col: usize,
            nq: usize,
            head_dim: usize,
        ) {
            unsafe {
                for qi in 0..nq {
                    let s = super::fast_sigmoid_f32(*packed.add(qi * packed_rs + gate_col));
                    let vs = _mm256_set1_ps(s);
                    let row = att.add(qi * att_rs);
                    let mut d = 0;
                    while d + 16 <= head_dim {
                        let y0 = _mm256_mul_ps(_mm256_loadu_ps(row.add(d)), vs);
                        let y1 = _mm256_mul_ps(_mm256_loadu_ps(row.add(d + 8)), vs);
                        _mm256_storeu_ps(row.add(d), y0);
                        _mm256_storeu_ps(row.add(d + 8), y1);
                        d += 16;
                    }
                    while d + 8 <= head_dim {
                        let y0 = _mm256_mul_ps(_mm256_loadu_ps(row.add(d)), vs);
                        _mm256_storeu_ps(row.add(d), y0);
                        d += 8;
                    }
                    while d < head_dim {
                        *row.add(d) *= s;
                        d += 1;
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn add_bias_gelu_inplace(
            data: &mut [f32],
            bias: Option<&[f32]>,
            rows: usize,
            cols: usize,
        ) {
            unsafe {
                let Some(b) = bias else {
                    gelu_slice(data);
                    return;
                };
                let dp = data.as_mut_ptr();
                let bp = b.as_ptr();
                for r in 0..rows {
                    let row = dp.add(r * cols);
                    let mut i = 0;
                    while i + 16 <= cols {
                        let v0 =
                            _mm256_add_ps(_mm256_loadu_ps(row.add(i)), _mm256_loadu_ps(bp.add(i)));
                        let v1 = _mm256_add_ps(
                            _mm256_loadu_ps(row.add(i + 8)),
                            _mm256_loadu_ps(bp.add(i + 8)),
                        );
                        _mm256_storeu_ps(row.add(i), gelu_ps(v0));
                        _mm256_storeu_ps(row.add(i + 8), gelu_ps(v1));
                        i += 16;
                    }
                    while i + 8 <= cols {
                        let v0 =
                            _mm256_add_ps(_mm256_loadu_ps(row.add(i)), _mm256_loadu_ps(bp.add(i)));
                        _mm256_storeu_ps(row.add(i), gelu_ps(v0));
                        i += 8;
                    }
                    while i < cols {
                        *row.add(i) = super::fast_gelu_f32(*row.add(i) + *bp.add(i));
                        i += 1;
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn add_bias_inplace(data: &mut [f32], bias: &[f32], rows: usize, cols: usize) {
            unsafe {
                let dp = data.as_mut_ptr();
                let bp = bias.as_ptr();
                for r in 0..rows {
                    let row = dp.add(r * cols);
                    let mut i = 0;
                    while i + 16 <= cols {
                        let y0 =
                            _mm256_add_ps(_mm256_loadu_ps(row.add(i)), _mm256_loadu_ps(bp.add(i)));
                        let y1 = _mm256_add_ps(
                            _mm256_loadu_ps(row.add(i + 8)),
                            _mm256_loadu_ps(bp.add(i + 8)),
                        );
                        _mm256_storeu_ps(row.add(i), y0);
                        _mm256_storeu_ps(row.add(i + 8), y1);
                        i += 16;
                    }
                    while i + 8 <= cols {
                        let y0 =
                            _mm256_add_ps(_mm256_loadu_ps(row.add(i)), _mm256_loadu_ps(bp.add(i)));
                        _mm256_storeu_ps(row.add(i), y0);
                        i += 8;
                    }
                    while i < cols {
                        *row.add(i) += *bp.add(i);
                        i += 1;
                    }
                }
            }
        }

        #[target_feature(enable = "avx2,fma")]
        pub unsafe fn add_bias_source_norm_inplace(
            data: &mut [f32],
            bias: Option<&[f32]>,
            scale: &[f32],
            rows: usize,
            cols: usize,
        ) {
            unsafe {
                let Some(b) = bias else {
                    source_norm_rows_inplace(data, scale, cols);
                    return;
                };
                let dp = data.as_mut_ptr();
                let bp = b.as_ptr();
                let sc = scale.as_ptr();
                for r in 0..rows {
                    let row = dp.add(r * cols);
                    let mut s0 = _mm256_setzero_ps();
                    let mut s1 = _mm256_setzero_ps();
                    let mut i = 0;
                    while i + 16 <= cols {
                        let v0 =
                            _mm256_add_ps(_mm256_loadu_ps(row.add(i)), _mm256_loadu_ps(bp.add(i)));
                        let v1 = _mm256_add_ps(
                            _mm256_loadu_ps(row.add(i + 8)),
                            _mm256_loadu_ps(bp.add(i + 8)),
                        );
                        _mm256_storeu_ps(row.add(i), v0);
                        _mm256_storeu_ps(row.add(i + 8), v1);
                        s0 = _mm256_fmadd_ps(v0, v0, s0);
                        s1 = _mm256_fmadd_ps(v1, v1, s1);
                        i += 16;
                    }
                    if i + 8 <= cols {
                        let v0 =
                            _mm256_add_ps(_mm256_loadu_ps(row.add(i)), _mm256_loadu_ps(bp.add(i)));
                        _mm256_storeu_ps(row.add(i), v0);
                        s0 = _mm256_fmadd_ps(v0, v0, s0);
                        i += 8;
                    }
                    let mut sum = hsum256(_mm256_add_ps(s0, s1));
                    while i < cols {
                        let v = *row.add(i) + *bp.add(i);
                        *row.add(i) = v;
                        sum += v * v;
                        i += 1;
                    }
                    let inv = 1.0 / sum.sqrt().max(1e-12);
                    let vinv = _mm256_set1_ps(inv);
                    let mut i = 0;
                    while i + 8 <= cols {
                        let v = _mm256_loadu_ps(row.add(i));
                        let g = _mm256_loadu_ps(sc.add(i));
                        _mm256_storeu_ps(row.add(i), _mm256_mul_ps(_mm256_mul_ps(v, vinv), g));
                        i += 8;
                    }
                    while i < cols {
                        *row.add(i) = *row.add(i) * inv * *sc.add(i);
                        i += 1;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn has_avx2_fma() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        false
    }

    // ---------- Scalar loop helpers ----------

    fn rope_group_scalar(
        chunk: &mut [f32],
        tokens: usize,
        width: usize,
        heads: usize,
        cos_dup: &[f32],
        sin_dup: &[f32],
    ) {
        let head_dim = width / heads;
        let half = head_dim / 2;
        for t in 0..tokens {
            let t_off = t * width;
            let cs_off = t * head_dim;
            for h in 0..heads {
                let row = &mut chunk[t_off + h * head_dim..t_off + (h + 1) * head_dim];
                for i in 0..half {
                    let x0 = row[2 * i];
                    let x1 = row[2 * i + 1];
                    let c = cos_dup[cs_off + 2 * i];
                    let s = sin_dup[cs_off + 2 * i];
                    row[2 * i] = x0 * c - x1 * s;
                    row[2 * i + 1] = x1 * c + x0 * s;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn unpack_rope_qkv_group_scalar(
        packed_g: &[f32],
        q_g: &mut [f32],
        k_g: &mut [f32],
        v_g: &mut [f32],
        gates_g: &mut [f32],
        q_cos_dup: &[f32],
        q_sin_dup: &[f32],
        k_cos_dup: &[f32],
        k_sin_dup: &[f32],
        gate_bias: &[f32],
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) {
        let inner = heads * head_dim;
        let stride = 3 * inner + heads;
        let half = head_dim / 2;
        for t in 0..tokens {
            let row = &packed_g[t * stride..(t + 1) * stride];
            let cs = t * head_dim;
            for h in 0..heads {
                let dst_off = (h * tokens + t) * head_dim;
                let qs = &row[h * head_dim..(h + 1) * head_dim];
                let qd = &mut q_g[dst_off..dst_off + head_dim];
                let ks = &row[inner + h * head_dim..inner + (h + 1) * head_dim];
                let kd = &mut k_g[dst_off..dst_off + head_dim];
                for i in 0..half {
                    let (x0, x1) = (qs[2 * i], qs[2 * i + 1]);
                    let (c, s) = (q_cos_dup[cs + 2 * i], q_sin_dup[cs + 2 * i]);
                    qd[2 * i] = x0 * c - x1 * s;
                    qd[2 * i + 1] = x1 * c + x0 * s;
                    let (y0, y1) = (ks[2 * i], ks[2 * i + 1]);
                    let (kc, ksin) = (k_cos_dup[cs + 2 * i], k_sin_dup[cs + 2 * i]);
                    kd[2 * i] = y0 * kc - y1 * ksin;
                    kd[2 * i + 1] = y1 * kc + y0 * ksin;
                }
                v_g[dst_off..dst_off + head_dim].copy_from_slice(
                    &row[2 * inner + h * head_dim..2 * inner + (h + 1) * head_dim],
                );
                gates_g[t * heads + h] = row[3 * inner + h] + gate_bias[h];
            }
        }
    }

    fn softmax_rows_scalar(chunk: &mut [f32], row_len: usize) {
        for row in chunk.chunks_exact_mut(row_len) {
            let mut m = f32::NEG_INFINITY;
            for &v in row.iter() {
                if v > m {
                    m = v;
                }
            }
            let mut sum = 0.0f32;
            for v in row.iter_mut() {
                let e = fast_exp_f32(*v - m);
                *v = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for v in row.iter_mut() {
                *v *= inv;
            }
        }
    }

    fn unit_norm_rows_scalar(src: &[f32], dst: &mut [f32], dim: usize) {
        for (sr, dr) in src.chunks_exact(dim).zip(dst.chunks_exact_mut(dim)) {
            let mut sum = 0.0f32;
            for &v in sr {
                sum += v * v;
            }
            let inv = 1.0 / sum.sqrt().max(1e-12);
            for (d, &s) in dr.iter_mut().zip(sr) {
                *d = s * inv;
            }
        }
    }

    fn source_norm_rows_scalar(data: &mut [f32], scale: &[f32], dim: usize) {
        for row in data.chunks_exact_mut(dim) {
            let mut sum = 0.0f32;
            for &v in row.iter() {
                sum += v * v;
            }
            let inv = 1.0 / sum.sqrt().max(1e-12);
            for (v, &g) in row.iter_mut().zip(scale) {
                *v = *v * inv * g;
            }
        }
    }

    fn gate_flatten_group_scalar(
        att_g: &[f32],
        gate_g: &[f32],
        dst_g: &mut [f32],
        h: usize,
        t: usize,
        d: usize,
    ) {
        let inner = h * d;
        for ti in 0..t {
            let gate_gt = ti * h;
            let dst_gt = ti * inner;
            for hi in 0..h {
                let s = fast_sigmoid_f32(gate_g[gate_gt + hi]);
                let a_off = (hi * t + ti) * d;
                let o_off = dst_gt + hi * d;
                for di in 0..d {
                    dst_g[o_off + di] = att_g[a_off + di] * s;
                }
            }
        }
    }

    fn instance_norm_plane_scalar(
        plane: &mut [f32],
        gamma: f32,
        beta: f32,
        eps: f32,
        act: NormAct,
    ) {
        let n = plane.len() as f32;
        let mean = plane.iter().copied().sum::<f32>() / n;
        let var = plane
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / n;
        let scale = gamma / (var + eps).sqrt();
        let shift = beta - mean * scale;
        match act {
            NormAct::None => {
                for v in plane.iter_mut() {
                    *v = *v * scale + shift;
                }
            }
            NormAct::Silu => {
                for v in plane.iter_mut() {
                    *v = fast_silu_f32(*v * scale + shift);
                }
            }
            NormAct::Gelu => {
                for v in plane.iter_mut() {
                    *v = fast_gelu_f32(*v * scale + shift);
                }
            }
        }
    }

    // ---------- Public Flex entry points ----------

    pub fn rope_inplace<B: Backend>(
        x: Tensor<B, 3>,
        cos_dup: &[f32],
        sin_dup: &[f32],
        heads: usize,
        parallel: bool,
    ) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
        let [groups, tokens, width] = x.dims();
        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let mut ft = make_unique_contiguous(ft);
        if let Some(slice) = ft.try_storage_mut::<f32>() {
            let group_stride = tokens * width;
            let use_avx2 = has_avx2_fma();
            let run_group = |chunk: &mut [f32]| {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2::rope_group(chunk, tokens, width, heads, cos_dup, sin_dup) };
                    return;
                }
                let _ = use_avx2;
                rope_group_scalar(chunk, tokens, width, heads, cos_dup, sin_dup);
            };
            if parallel && groups >= 4 && slice.len() >= 32_768 {
                slice.par_chunks_exact_mut(group_stride).for_each(run_group);
            } else {
                slice.chunks_exact_mut(group_stride).for_each(run_group);
            }
            return Ok(from_flex(ft));
        }
        Err(from_flex(ft))
    }

    /// Unpack `[G*T, 3*H*D + H]` packed QKV+gates, apply RoPE to Q and K, add gate bias, and
    /// produce contiguous head-major `(Q, K, V)` of `[G, H, T, D]` plus `gates [G, T, H]`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn unpack_rope_qkv_hm<B: Backend>(
        packed: Tensor<B, 2>,
        q_cos_dup: &[f32],
        q_sin_dup: &[f32],
        k_cos_dup: &[f32],
        k_sin_dup: &[f32],
        gate_bias: &[f32],
        groups: usize,
        tokens: usize,
        heads: usize,
        head_dim: usize,
        parallel: bool,
    ) -> Option<(Tensor<B, 4>, Tensor<B, 4>, Tensor<B, 4>, Tensor<B, 3>)> {
        let ft = into_flex(packed).ok()?;
        if ft.dtype() != DType::F32 {
            return None;
        }
        let ft = ensure_contiguous(ft);
        let src = ft.as_slice::<f32>()?;
        let inner = heads * head_dim;
        let stride = 3 * inner + heads;
        let qkv_len = groups * heads * tokens * head_dim;
        let g_len = groups * tokens * heads;
        let mut q_vec = vec![0.0f32; qkv_len];
        let mut k_vec = vec![0.0f32; qkv_len];
        let mut v_vec = vec![0.0f32; qkv_len];
        let mut g_vec = vec![0.0f32; g_len];
        let q_s = q_vec.as_mut_slice();
        let k_s = k_vec.as_mut_slice();
        let v_s = v_vec.as_mut_slice();
        let g_s = g_vec.as_mut_slice();
        let p_gstride = tokens * stride;
        let qkv_gstride = heads * tokens * head_dim;
        let g_gstride = tokens * heads;
        let use_avx2 = has_avx2_fma();
        let work = |((((ps, qs), ks), vs), gs)| {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    avx2::unpack_rope_qkv_group(
                        ps, qs, ks, vs, gs, q_cos_dup, q_sin_dup, k_cos_dup, k_sin_dup, gate_bias,
                        tokens, heads, head_dim,
                    );
                }
                return;
            }
            let _ = use_avx2;
            unpack_rope_qkv_group_scalar(
                ps, qs, ks, vs, gs, q_cos_dup, q_sin_dup, k_cos_dup, k_sin_dup, gate_bias, tokens,
                heads, head_dim,
            );
        };
        if parallel && groups >= 4 && src.len() >= 65_536 {
            src.par_chunks_exact(p_gstride)
                .zip(q_s.par_chunks_exact_mut(qkv_gstride))
                .zip(k_s.par_chunks_exact_mut(qkv_gstride))
                .zip(v_s.par_chunks_exact_mut(qkv_gstride))
                .zip(g_s.par_chunks_exact_mut(g_gstride))
                .for_each(work);
        } else {
            src.chunks_exact(p_gstride)
                .zip(q_s.chunks_exact_mut(qkv_gstride))
                .zip(k_s.chunks_exact_mut(qkv_gstride))
                .zip(v_s.chunks_exact_mut(qkv_gstride))
                .zip(g_s.chunks_exact_mut(g_gstride))
                .for_each(work);
        }
        Some((
            from_flex(from_f32_vec(
                q_vec,
                Shape::new([groups, heads, tokens, head_dim]),
            )),
            from_flex(from_f32_vec(
                k_vec,
                Shape::new([groups, heads, tokens, head_dim]),
            )),
            from_flex(from_f32_vec(
                v_vec,
                Shape::new([groups, heads, tokens, head_dim]),
            )),
            from_flex(from_f32_vec(g_vec, Shape::new([groups, tokens, heads]))),
        ))
    }

    pub fn gelu_inplace<B: Backend, const D: usize>(
        x: Tensor<B, D>,
        parallel: bool,
    ) -> Result<Tensor<B, D>, Tensor<B, D>> {
        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let mut ft = make_unique_contiguous(ft);
        if let Some(slice) = ft.try_storage_mut::<f32>() {
            let use_avx2 = has_avx2_fma();
            let run_chunk = |chunk: &mut [f32]| {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2::gelu_slice(chunk) };
                    return;
                }
                let _ = use_avx2;
                for v in chunk.iter_mut() {
                    *v = fast_gelu_f32(*v);
                }
            };
            if parallel && slice.len() >= 65_536 {
                slice.par_chunks_mut(32_768).for_each(run_chunk);
            } else {
                run_chunk(slice);
            }
            return Ok(from_flex(ft));
        }
        Err(from_flex(ft))
    }

    pub fn tanh_inplace<B: Backend, const D: usize>(
        x: Tensor<B, D>,
        parallel: bool,
    ) -> Result<Tensor<B, D>, Tensor<B, D>> {
        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let mut ft = make_unique_contiguous(ft);
        if let Some(slice) = ft.try_storage_mut::<f32>() {
            let use_avx2 = has_avx2_fma();
            let run_chunk = |chunk: &mut [f32]| {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2::tanh_slice(chunk) };
                    return;
                }
                let _ = use_avx2;
                for v in chunk.iter_mut() {
                    *v = fast_tanh_f32(*v);
                }
            };
            if parallel && slice.len() >= 65_536 {
                slice.par_chunks_mut(32_768).for_each(run_chunk);
            } else {
                run_chunk(slice);
            }
            return Ok(from_flex(ft));
        }
        Err(from_flex(ft))
    }

    pub fn glu_mul_sigmoid<B: Backend, const D: usize>(
        val: Tensor<B, D>,
        gate: Tensor<B, D>,
        parallel: bool,
    ) -> Result<Tensor<B, D>, (Tensor<B, D>, Tensor<B, D>)> {
        let v_ft = match into_flex(val) {
            Ok(v) => v,
            Err(orig) => return Err((orig, gate)),
        };
        let g_ft = match into_flex(gate) {
            Ok(v) => v,
            Err(orig) => return Err((from_flex(v_ft), orig)),
        };
        if v_ft.dtype() != DType::F32 || g_ft.dtype() != DType::F32 {
            return Err((from_flex(v_ft), from_flex(g_ft)));
        }
        let mut v_ft = make_unique_contiguous(v_ft);
        let g_ft = ensure_contiguous(g_ft);
        let Some(gs) = g_ft.as_slice::<f32>() else {
            return Err((from_flex(v_ft), from_flex(g_ft)));
        };
        if let Some(vs) = v_ft.try_storage_mut::<f32>() {
            let use_avx2 = has_avx2_fma();
            let run = |(vc, gc): (&mut [f32], &[f32])| {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2::glu_mul_sigmoid_slice(vc, gc) };
                    return;
                }
                let _ = use_avx2;
                for (v, &g) in vc.iter_mut().zip(gc) {
                    *v *= fast_sigmoid_f32(g);
                }
            };
            if parallel && vs.len() >= 65_536 {
                vs.par_chunks_mut(32_768)
                    .zip(gs.par_chunks(32_768))
                    .for_each(run);
            } else {
                run((vs, gs));
            }
            return Ok(from_flex(v_ft));
        }
        Err((from_flex(v_ft), from_flex(g_ft)))
    }

    pub fn add_inplace<B: Backend, const D: usize>(
        dst: Tensor<B, D>,
        rhs: &Tensor<B, D>,
        parallel: bool,
    ) -> Result<Tensor<B, D>, Tensor<B, D>> {
        let Some(r_ft) = as_flex_ref(rhs) else {
            return Err(dst);
        };
        let d_ft = into_flex(dst)?;
        if d_ft.dtype() != DType::F32 || r_ft.dtype() != DType::F32 {
            return Err(from_flex(d_ft));
        }
        let mut d_ft = make_unique_contiguous(d_ft);
        let r_ft = ensure_contiguous(r_ft);
        let Some(rs) = r_ft.as_slice::<f32>() else {
            return Err(from_flex(d_ft));
        };
        if let Some(ds) = d_ft.try_storage_mut::<f32>() {
            let use_avx2 = has_avx2_fma();
            let run = |(dc, rc): (&mut [f32], &[f32])| {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2::add_inplace_slice(dc, rc) };
                    return;
                }
                let _ = use_avx2;
                for (d, &r) in dc.iter_mut().zip(rc) {
                    *d += r;
                }
            };
            if parallel && ds.len() >= 65_536 {
                ds.par_chunks_mut(32_768)
                    .zip(rs.par_chunks(32_768))
                    .for_each(run);
            } else {
                run((ds, rs));
            }
            return Ok(from_flex(d_ft));
        }
        Err(from_flex(d_ft))
    }

    pub fn unit_norm<B: Backend, const D: usize>(
        x: &Tensor<B, D>,
        parallel: bool,
    ) -> Option<Tensor<B, D>> {
        let dims = x.dims();
        let dim = dims[D - 1];
        if dim == 0 {
            return None;
        }
        let ft = as_flex_ref(x)?;
        if ft.dtype() != DType::F32 {
            return None;
        }
        let ft = ensure_contiguous(ft);
        let src = ft.as_slice::<f32>()?;
        let mut out_vec = vec![0.0f32; src.len()];
        let dst = out_vec.as_mut_slice();
        let rows_per_chunk = (32_768 / dim).max(1);
        let chunk_elems = rows_per_chunk * dim;
        let use_avx2 = has_avx2_fma();
        let run = |(sc, dc): (&[f32], &mut [f32])| {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2::unit_norm_rows(sc, dc, dim) };
                return;
            }
            let _ = use_avx2;
            unit_norm_rows_scalar(sc, dc, dim);
        };
        if parallel && src.len() >= 32_768 {
            src.par_chunks(chunk_elems)
                .zip(dst.par_chunks_mut(chunk_elems))
                .for_each(run);
        } else {
            run((src, dst));
        }
        Some(from_flex(from_f32_vec(out_vec, Shape::new(dims))))
    }

    pub fn source_norm_inplace<B: Backend, const D: usize>(
        x: Tensor<B, D>,
        scale: &[f32],
        parallel: bool,
    ) -> Result<Tensor<B, D>, Tensor<B, D>> {
        let dim = x.dims()[D - 1];
        if dim == 0 || scale.len() != dim {
            return Err(x);
        }
        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let mut ft = make_unique_contiguous(ft);
        if let Some(slice) = ft.try_storage_mut::<f32>() {
            let rows_per_chunk = (32_768 / dim).max(1);
            let chunk_elems = rows_per_chunk * dim;
            let use_avx2 = has_avx2_fma();
            let run = |chunk: &mut [f32]| {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2::source_norm_rows_inplace(chunk, scale, dim) };
                    return;
                }
                let _ = use_avx2;
                source_norm_rows_scalar(chunk, scale, dim);
            };
            if parallel && slice.len() >= 32_768 {
                slice.par_chunks_mut(chunk_elems).for_each(run);
            } else {
                run(slice);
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
        let ft = ensure_contiguous(ft);
        let Some(src) = ft.as_slice::<f32>() else {
            return Err(from_flex(ft));
        };
        let mut out_vec = vec![0.0f32; g * t * d];
        let dst = out_vec.as_mut_slice();
        if g * t * d >= 65_536 && t >= 4 {
            dst.par_chunks_exact_mut(g * d)
                .enumerate()
                .for_each(|(ti, dst_t)| {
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
        Ok(from_flex(from_f32_vec(out_vec, Shape::new([t, g, d]))))
    }

    /// Fused `att_out [G, H, T, D]` × `sigmoid(gates [G, T, H])` -> contiguous `[G, T, H * D]`.
    pub fn gate_and_flatten<B: Backend>(
        att_heads_major: Tensor<B, 4>,
        gates: Tensor<B, 3>,
        parallel: bool,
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
        let att_ft = ensure_contiguous(att_ft);
        let gate_ft = ensure_contiguous(gate_ft);
        let (Some(att_s), Some(gate_s)) = (att_ft.as_slice::<f32>(), gate_ft.as_slice::<f32>())
        else {
            return Err((from_flex(att_ft), from_flex(gate_ft)));
        };
        let mut out_vec = vec![0.0f32; g * t * h * d];
        let dst = out_vec.as_mut_slice();
        let att_stride = h * t * d;
        let gate_stride = t * h;
        let dst_stride = t * h * d;
        let use_avx2 = has_avx2_fma();
        let run_group = |(gi, dst_g): (usize, &mut [f32])| {
            let a_g = &att_s[gi * att_stride..(gi + 1) * att_stride];
            let g_g = &gate_s[gi * gate_stride..(gi + 1) * gate_stride];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2::gate_flatten_group(a_g, g_g, dst_g, h, t, d) };
                return;
            }
            let _ = use_avx2;
            gate_flatten_group_scalar(a_g, g_g, dst_g, h, t, d);
        };
        if parallel && g >= 4 && dst.len() >= 32_768 {
            dst.par_chunks_exact_mut(dst_stride)
                .enumerate()
                .for_each(run_group);
        } else {
            dst.chunks_exact_mut(dst_stride)
                .enumerate()
                .for_each(run_group);
        }
        Ok(from_flex(from_f32_vec(out_vec, Shape::new([g, t, h * d]))))
    }

    pub fn softmax_last_inplace<B: Backend, const D: usize>(
        x: Tensor<B, D>,
        parallel: bool,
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
            let use_avx2 = has_avx2_fma();
            let run_chunk = |chunk: &mut [f32]| {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2::softmax_rows(chunk, row_len) };
                    return;
                }
                let _ = use_avx2;
                softmax_rows_scalar(chunk, row_len);
            };
            if parallel && slice.len() >= 32_768 {
                slice.par_chunks_mut(chunk_elems).for_each(run_chunk);
            } else {
                run_chunk(slice);
            }
            return Ok(from_flex(ft));
        }
        Err(from_flex(ft))
    }

    pub fn instance_norm_act_inplace<B: Backend>(
        x: Tensor<B, 4>,
        gamma: &[f32],
        beta: &[f32],
        eps: f32,
        act: NormAct,
    ) -> Result<Tensor<B, 4>, Tensor<B, 4>> {
        let [b, c, h, w] = x.dims();
        let spatial = h * w;
        if b == 0 || c == 0 || spatial == 0 || gamma.len() != c || beta.len() != c {
            return Err(x);
        }
        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let mut ft = make_unique_contiguous(ft);
        if let Some(slice) = ft.try_storage_mut::<f32>() {
            let use_avx2 = has_avx2_fma();
            let run_plane = |(nc, plane): (usize, &mut [f32])| {
                let ch = nc % c;
                let g = gamma[ch];
                let bt = beta[ch];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2::instance_norm_plane_inplace(plane, g, bt, eps, act) };
                    return;
                }
                let _ = use_avx2;
                instance_norm_plane_scalar(plane, g, bt, eps, act);
            };
            if b * c >= 4 && slice.len() >= 32_768 {
                slice
                    .par_chunks_exact_mut(spatial)
                    .enumerate()
                    .for_each(run_plane);
            } else {
                slice
                    .chunks_exact_mut(spatial)
                    .enumerate()
                    .for_each(run_plane);
            }
            return Ok(from_flex(ft));
        }
        Err(from_flex(ft))
    }

    #[derive(Default)]
    struct BlockScratch {
        x_norm: Vec<f32>,
        packed: Vec<f32>,
        scores: Vec<f32>,
        att: Vec<f32>,
        ff: Vec<f32>,
    }

    thread_local! {
        static TL_SCRATCH: std::cell::RefCell<BlockScratch> =
            std::cell::RefCell::new(BlockScratch::default());
    }

    fn with_tl_scratch<R>(f: impl FnOnce(&mut BlockScratch) -> R) -> R {
        TL_SCRATCH.with(|cell| {
            let mut s = cell.borrow_mut();
            let r = f(&mut s);
            // Cap retained thread-local scratch at ~32 MiB so huge custom chunks don't linger.
            let total_floats = s.x_norm.capacity()
                + s.packed.capacity()
                + s.scores.capacity()
                + s.att.capacity()
                + s.ff.capacity();
            if total_floats > 8 * 1024 * 1024 {
                *s = BlockScratch::default();
            }
            r
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn rope_bias_packed_scalar(
        packed: &mut [f32],
        q_cos_dup: &[f32],
        q_sin_dup: &[f32],
        k_cos_dup: &[f32],
        k_sin_dup: &[f32],
        gate_bias: &[f32],
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) {
        let inner = heads * head_dim;
        let stride = 3 * inner + heads;
        let half = head_dim / 2;
        for t in 0..tokens {
            let row = &mut packed[t * stride..(t + 1) * stride];
            let cs = t * head_dim;
            for h in 0..heads {
                let q0 = h * head_dim;
                for i in 0..half {
                    let (x0, x1) = (row[q0 + 2 * i], row[q0 + 2 * i + 1]);
                    let (c, s) = (q_cos_dup[cs + 2 * i], q_sin_dup[cs + 2 * i]);
                    row[q0 + 2 * i] = x0 * c - x1 * s;
                    row[q0 + 2 * i + 1] = x1 * c + x0 * s;
                }
                let k0 = inner + h * head_dim;
                for i in 0..half {
                    let (x0, x1) = (row[k0 + 2 * i], row[k0 + 2 * i + 1]);
                    let (c, s) = (k_cos_dup[cs + 2 * i], k_sin_dup[cs + 2 * i]);
                    row[k0 + 2 * i] = x0 * c - x1 * s;
                    row[k0 + 2 * i + 1] = x1 * c + x0 * s;
                }
                row[3 * inner + h] += gate_bias[h];
            }
        }
    }

    unsafe fn scale_tile_by_gate_scalar(
        att: *mut f32,
        att_rs: usize,
        packed: *const f32,
        packed_rs: usize,
        gate_col: usize,
        nq: usize,
        head_dim: usize,
    ) {
        unsafe {
            for qi in 0..nq {
                let s = fast_sigmoid_f32(*packed.add(qi * packed_rs + gate_col));
                let row = att.add(qi * att_rs);
                for d in 0..head_dim {
                    *row.add(d) *= s;
                }
            }
        }
    }

    fn add_bias_gelu_scalar(data: &mut [f32], bias: Option<&[f32]>, rows: usize, cols: usize) {
        if let Some(b) = bias {
            for r in 0..rows {
                let row = &mut data[r * cols..(r + 1) * cols];
                for (v, &bv) in row.iter_mut().zip(b) {
                    *v = fast_gelu_f32(*v + bv);
                }
            }
        } else {
            for v in data.iter_mut() {
                *v = fast_gelu_f32(*v);
            }
        }
    }

    fn add_bias_scalar(data: &mut [f32], bias: &[f32], rows: usize, cols: usize) {
        for r in 0..rows {
            let row = &mut data[r * cols..(r + 1) * cols];
            for (v, &bv) in row.iter_mut().zip(bias) {
                *v += bv;
            }
        }
    }

    fn add_bias_source_norm_scalar(
        data: &mut [f32],
        bias: Option<&[f32]>,
        scale: &[f32],
        rows: usize,
        cols: usize,
    ) {
        if let Some(b) = bias {
            for r in 0..rows {
                let row = &mut data[r * cols..(r + 1) * cols];
                let mut sum = 0.0f32;
                for (v, &bv) in row.iter_mut().zip(b) {
                    let nv = *v + bv;
                    *v = nv;
                    sum += nv * nv;
                }
                let inv = 1.0 / sum.sqrt().max(1e-12);
                for (v, &g) in row.iter_mut().zip(scale) {
                    *v = *v * inv * g;
                }
            }
        } else {
            source_norm_rows_scalar(data, scale, cols);
        }
    }

    #[derive(Clone, Copy)]
    struct Mat2D {
        ptr: SendConstPtr,
        cs: isize,
        rs: isize,
    }

    fn mat2d_view(ft: &FlexTensor) -> Option<Mat2D> {
        if ft.dtype() != DType::F32 {
            return None;
        }
        let strides = ft.layout().strides();
        if strides.len() != 2 {
            return None;
        }
        let storage: &[f32] = ft.storage();
        let ptr = unsafe { storage.as_ptr().add(ft.layout().start_offset()) };
        Some(Mat2D {
            ptr: SendConstPtr(ptr),
            rs: strides[0],
            cs: strides[1],
        })
    }

    /// Entire RoFormer Transformer block (unit_norm -> packed QKV+gates GEMM -> in-place RoPE &
    /// gate bias -> L2-tiled per-head attention + gating -> residual output GEMM -> unit_norm ->
    /// FFN GEMM + bias + GELU -> residual FFN out GEMM + bias + optional SourceNorm) executed
    /// per group on worker-local reusable scratch buffers with zero intermediate FlexTensor
    /// allocations and zero nested Rayon contention.
    #[allow(clippy::too_many_arguments)]
    pub fn transformer_block_fused<B: Backend>(
        x: Tensor<B, 3>,
        packed_w: &Tensor<B, 2>,
        gate_bias: &[f32],
        out_w: &Tensor<B, 2>,
        ff_in_w: &Tensor<B, 2>,
        ff_in_b: Option<&Tensor<B, 1>>,
        ff_out_w: &Tensor<B, 2>,
        ff_out_b: Option<&Tensor<B, 1>>,
        output_norm_scale: Option<&[f32]>,
        q_cos_dup: &[f32],
        q_sin_dup: &[f32],
        k_cos_dup: &[f32],
        k_sin_dup: &[f32],
        heads: usize,
        head_dim: usize,
        host_threads: usize,
    ) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
        let [groups, tokens, dim] = x.dims();
        let inner = heads * head_dim;
        let stride = 3 * inner + heads;
        let hidden = ff_in_w.dims()[1];
        if groups == 0
            || tokens == 0
            || dim == 0
            || heads == 0
            || head_dim == 0
            || packed_w.dims() != [dim, stride]
            || out_w.dims() != [inner, dim]
            || ff_in_w.dims() != [dim, hidden]
            || ff_out_w.dims() != [hidden, dim]
            || gate_bias.len() != heads
            || q_cos_dup.len() < tokens * head_dim
            || q_sin_dup.len() < tokens * head_dim
            || k_cos_dup.len() < tokens * head_dim
            || k_sin_dup.len() < tokens * head_dim
        {
            return Err(x);
        }
        let Some(packed_ft) = as_flex_ref(packed_w) else {
            return Err(x);
        };
        let Some(out_ft) = as_flex_ref(out_w) else {
            return Err(x);
        };
        let Some(ff_in_ft) = as_flex_ref(ff_in_w) else {
            return Err(x);
        };
        let Some(ff_out_ft) = as_flex_ref(ff_out_w) else {
            return Err(x);
        };
        let (Some(pw), Some(ow), Some(fiw), Some(fow)) = (
            mat2d_view(&packed_ft),
            mat2d_view(&out_ft),
            mat2d_view(&ff_in_ft),
            mat2d_view(&ff_out_ft),
        ) else {
            return Err(x);
        };
        let ff_in_b_ft = match ff_in_b {
            Some(t) => match as_flex_ref(t) {
                Some(ft) if ft.dtype() == DType::F32 => Some(ensure_contiguous(ft)),
                _ => return Err(x),
            },
            None => None,
        };
        let ff_out_b_ft = match ff_out_b {
            Some(t) => match as_flex_ref(t) {
                Some(ft) if ft.dtype() == DType::F32 => Some(ensure_contiguous(ft)),
                _ => return Err(x),
            },
            None => None,
        };
        let ff_in_bias = ff_in_b_ft.as_ref().and_then(|ft| ft.as_slice::<f32>());
        let ff_out_bias = ff_out_b_ft.as_ref().and_then(|ft| ft.as_slice::<f32>());
        if (ff_in_b.is_some() && ff_in_bias.is_none())
            || (ff_out_b.is_some() && ff_out_bias.is_none())
        {
            return Err(x);
        }

        let ft = into_flex(x)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let mut ft = make_unique_contiguous(ft);
        let Some(x_slice) = ft.try_storage_mut::<f32>() else {
            return Err(from_flex(ft));
        };

        let qt = if tokens <= 128 {
            tokens
        } else if tokens <= 512 {
            64
        } else {
            32
        };
        let t_dim = tokens * dim;
        let t_stride = tokens * stride;
        let t_inner = tokens * inner;
        let t_hidden = tokens * hidden;
        let q_scores = qt * tokens;
        let use_avx2 = has_avx2_fma();

        let run_one_group = |scratch: &mut BlockScratch, x_g: &mut [f32]| {
            if scratch.x_norm.len() < t_dim {
                scratch.x_norm.resize(t_dim, 0.0);
            }
            if scratch.packed.len() < t_stride {
                scratch.packed.resize(t_stride, 0.0);
            }
            if scratch.scores.len() < q_scores {
                scratch.scores.resize(q_scores, 0.0);
            }
            if scratch.att.len() < t_inner {
                scratch.att.resize(t_inner, 0.0);
            }
            if scratch.ff.len() < t_hidden {
                scratch.ff.resize(t_hidden, 0.0);
            }
            let x_norm = &mut scratch.x_norm[..t_dim];
            let packed = &mut scratch.packed[..t_stride];
            let scores = &mut scratch.scores[..q_scores];
            let att = &mut scratch.att[..t_inner];
            let ff = &mut scratch.ff[..t_hidden];

            // 1. unit_norm(x_g) -> x_norm
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2::unit_norm_rows(x_g, x_norm, dim) };
            } else {
                unit_norm_rows_scalar(x_g, x_norm, dim);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = use_avx2;
                unit_norm_rows_scalar(x_g, x_norm, dim);
            }

            // 2. packed = x_norm @ packed_w
            unsafe {
                gemm::gemm(
                    tokens,
                    stride,
                    dim,
                    packed.as_mut_ptr(),
                    1,
                    stride as isize,
                    false,
                    x_norm.as_ptr(),
                    1,
                    dim as isize,
                    pw.ptr.as_ptr(),
                    pw.cs,
                    pw.rs,
                    0.0f32,
                    1.0f32,
                    false,
                    false,
                    false,
                    gemm::Parallelism::None,
                );
            }

            // 3. In-place RoPE on Q & K + gate bias
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    avx2::rope_bias_packed_inplace(
                        packed, q_cos_dup, q_sin_dup, k_cos_dup, k_sin_dup, gate_bias, tokens,
                        heads, head_dim,
                    );
                }
            } else {
                rope_bias_packed_scalar(
                    packed, q_cos_dup, q_sin_dup, k_cos_dup, k_sin_dup, gate_bias, tokens, heads,
                    head_dim,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            rope_bias_packed_scalar(
                packed, q_cos_dup, q_sin_dup, k_cos_dup, k_sin_dup, gate_bias, tokens, heads,
                head_dim,
            );

            // 4. L2-tiled per-head attention + gating directly into att [tokens, inner]
            let packed_ptr = packed.as_ptr();
            let att_ptr = att.as_mut_ptr();
            let scores_ptr = scores.as_mut_ptr();
            for h in 0..heads {
                let q_h = unsafe { packed_ptr.add(h * head_dim) };
                let k_h = unsafe { packed_ptr.add(inner + h * head_dim) };
                let v_h = unsafe { packed_ptr.add(2 * inner + h * head_dim) };
                let att_h = unsafe { att_ptr.add(h * head_dim) };
                let gate_col = 3 * inner + h;
                let mut t0 = 0;
                while t0 < tokens {
                    let nq = qt.min(tokens - t0);
                    unsafe {
                        gemm::gemm(
                            nq,
                            tokens,
                            head_dim,
                            scores_ptr,
                            1,
                            tokens as isize,
                            false,
                            q_h.add(t0 * stride),
                            1,
                            stride as isize,
                            k_h,
                            stride as isize,
                            1,
                            0.0f32,
                            1.0f32,
                            false,
                            false,
                            false,
                            gemm::Parallelism::None,
                        );
                    }
                    let sc_slice = &mut scores[..nq * tokens];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { avx2::softmax_rows(sc_slice, tokens) };
                    } else {
                        softmax_rows_scalar(sc_slice, tokens);
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    softmax_rows_scalar(sc_slice, tokens);

                    let att_tile = unsafe { att_h.add(t0 * inner) };
                    unsafe {
                        gemm::gemm(
                            nq,
                            head_dim,
                            tokens,
                            att_tile,
                            1,
                            inner as isize,
                            false,
                            scores_ptr,
                            1,
                            tokens as isize,
                            v_h,
                            1,
                            stride as isize,
                            0.0f32,
                            1.0f32,
                            false,
                            false,
                            false,
                            gemm::Parallelism::None,
                        );
                    }
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            avx2::scale_tile_by_gate_inplace(
                                att_tile,
                                inner,
                                packed_ptr.add(t0 * stride),
                                stride,
                                gate_col,
                                nq,
                                head_dim,
                            );
                        }
                    } else {
                        unsafe {
                            scale_tile_by_gate_scalar(
                                att_tile,
                                inner,
                                packed_ptr.add(t0 * stride),
                                stride,
                                gate_col,
                                nq,
                                head_dim,
                            );
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    unsafe {
                        scale_tile_by_gate_scalar(
                            att_tile,
                            inner,
                            packed_ptr.add(t0 * stride),
                            stride,
                            gate_col,
                            nq,
                            head_dim,
                        );
                    }
                    t0 += nq;
                }
            }

            // 5. Fused residual: x_g += att @ out_w
            unsafe {
                gemm::gemm(
                    tokens,
                    dim,
                    inner,
                    x_g.as_mut_ptr(),
                    1,
                    dim as isize,
                    true,
                    att.as_ptr(),
                    1,
                    inner as isize,
                    ow.ptr.as_ptr(),
                    ow.cs,
                    ow.rs,
                    1.0f32,
                    1.0f32,
                    false,
                    false,
                    false,
                    gemm::Parallelism::None,
                );
            }

            // 6. unit_norm(x_g) -> x_norm
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2::unit_norm_rows(x_g, x_norm, dim) };
            } else {
                unit_norm_rows_scalar(x_g, x_norm, dim);
            }
            #[cfg(not(target_arch = "x86_64"))]
            unit_norm_rows_scalar(x_g, x_norm, dim);

            // 7. ff = x_norm @ ff_in_w
            unsafe {
                gemm::gemm(
                    tokens,
                    hidden,
                    dim,
                    ff.as_mut_ptr(),
                    1,
                    hidden as isize,
                    false,
                    x_norm.as_ptr(),
                    1,
                    dim as isize,
                    fiw.ptr.as_ptr(),
                    fiw.cs,
                    fiw.rs,
                    0.0f32,
                    1.0f32,
                    false,
                    false,
                    false,
                    gemm::Parallelism::None,
                );
            }

            // 8. In-place bias + GELU on ff
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2::add_bias_gelu_inplace(ff, ff_in_bias, tokens, hidden) };
            } else {
                add_bias_gelu_scalar(ff, ff_in_bias, tokens, hidden);
            }
            #[cfg(not(target_arch = "x86_64"))]
            add_bias_gelu_scalar(ff, ff_in_bias, tokens, hidden);

            // 9. Fused residual: x_g += ff @ ff_out_w
            unsafe {
                gemm::gemm(
                    tokens,
                    dim,
                    hidden,
                    x_g.as_mut_ptr(),
                    1,
                    dim as isize,
                    true,
                    ff.as_ptr(),
                    1,
                    hidden as isize,
                    fow.ptr.as_ptr(),
                    fow.cs,
                    fow.rs,
                    1.0f32,
                    1.0f32,
                    false,
                    false,
                    false,
                    gemm::Parallelism::None,
                );
            }

            // 10. In-place ff_out bias + optional output SourceNorm
            if let Some(scale) = output_norm_scale {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        avx2::add_bias_source_norm_inplace(x_g, ff_out_bias, scale, tokens, dim);
                    }
                } else {
                    add_bias_source_norm_scalar(x_g, ff_out_bias, scale, tokens, dim);
                }
                #[cfg(not(target_arch = "x86_64"))]
                add_bias_source_norm_scalar(x_g, ff_out_bias, scale, tokens, dim);
            } else if let Some(bias) = ff_out_bias {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2::add_bias_inplace(x_g, bias, tokens, dim) };
                } else {
                    add_bias_scalar(x_g, bias, tokens, dim);
                }
                #[cfg(not(target_arch = "x86_64"))]
                add_bias_scalar(x_g, bias, tokens, dim);
            }
        };

        let parts = host_threads.clamp(1, groups);
        if parts <= 1 {
            with_tl_scratch(|scratch| {
                for x_g in x_slice.chunks_exact_mut(t_dim) {
                    run_one_group(scratch, x_g);
                }
            });
        } else if parts < rayon::current_num_threads() {
            let chunk_groups = groups.div_ceil(parts);
            x_slice
                .par_chunks_mut(chunk_groups * t_dim)
                .for_each(|chunk| {
                    with_tl_scratch(|scratch| {
                        for x_g in chunk.chunks_exact_mut(t_dim) {
                            run_one_group(scratch, x_g);
                        }
                    });
                });
        } else {
            x_slice.par_chunks_exact_mut(t_dim).for_each(|x_g| {
                with_tl_scratch(|scratch| {
                    run_one_group(scratch, x_g);
                });
            });
        }

        // Keep weight & bias tensors alive across the parallel region above.
        drop((
            packed_ft,
            out_ft,
            ff_in_ft,
            ff_out_ft,
            ff_in_b_ft,
            ff_out_b_ft,
        ));
        Ok(from_flex(ft))
    }

    pub fn glu_halves_dim1<B: Backend>(
        vg: Tensor<B, 3>,
        parallel: bool,
    ) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
        let [count, two_w, t] = vg.dims();
        if count == 0 || two_w == 0 || !two_w.is_multiple_of(2) || t == 0 {
            return Err(vg);
        }
        let width = two_w / 2;
        let ft = into_flex(vg)?;
        if ft.dtype() != DType::F32 {
            return Err(from_flex(ft));
        }
        let ft = ensure_contiguous(ft);
        let src: &[f32] = ft.storage();
        let half_elems = width * t;
        let total = count * half_elems;
        let mut out = Vec::<f32>::with_capacity(total);
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        let use_avx2 = has_avx2_fma();
        let run_band = |b: usize| {
            let base = b * 2 * half_elems;
            let v_sl = &src[base..base + half_elems];
            let g_sl = &src[base + half_elems..base + 2 * half_elems];
            let dst_ptr = unsafe { out_ptr.as_ptr().add(b * half_elems) };
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2::glu_mul_sigmoid_into_ptr(v_sl, g_sl, dst_ptr) };
                return;
            }
            let _ = use_avx2;
            for i in 0..half_elems {
                unsafe { *dst_ptr.add(i) = v_sl[i] * fast_sigmoid_f32(g_sl[i]) };
            }
        };
        if parallel && total >= 32_768 && count > 1 {
            (0..count).into_par_iter().for_each(run_band);
        } else {
            for b in 0..count {
                run_band(b);
            }
        }
        // SAFETY: every element in `0..total` was written across bands `0..count` above.
        unsafe { out.set_len(total) };
        Ok(from_flex(from_f32_vec(out, Shape::from([count, width, t]))))
    }

    std::thread_local! {
        static CONV_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    #[inline]
    fn with_conv_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
        CONV_SCRATCH.with(|cell| {
            let mut v = cell.borrow_mut();
            if v.len() < len {
                v.resize(len, 0.0);
            }
            f(&mut v[..len])
        })
    }

    #[inline]
    fn add_scalar_slice(slice: &mut [f32], val: f32, use_avx2: bool) {
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { avx2::add_scalar_inplace(slice, val) };
            return;
        }
        let _ = use_avx2;
        for x in slice.iter_mut() {
            *x += val;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn im2col_strip(
        x_b: &[f32],
        col_buf: &mut [f32],
        ci: usize,
        h: usize,
        w: usize,
        kh: usize,
        kw: usize,
        sh: usize,
        sw: usize,
        ph: usize,
        pw: usize,
        oh0: usize,
        tile_h: usize,
        ow: usize,
    ) {
        let in_plane = h * w;
        let tile_cols = tile_h * ow;
        if sw == 1 {
            for c in 0..ci {
                let src_c = &x_b[c * in_plane..(c + 1) * in_plane];
                for ky in 0..kh {
                    for kx in 0..kw {
                        let k_row = (c * kh + ky) * kw + kx;
                        let dst_k = &mut col_buf[k_row * tile_cols..(k_row + 1) * tile_cols];
                        let iw_start = kx as isize - pw as isize;
                        let left_zeros = (-iw_start).max(0).min(ow as isize) as usize;
                        let right_zeros = (iw_start + ow as isize - w as isize)
                            .max(0)
                            .min((ow - left_zeros) as isize)
                            as usize;
                        let copy_len = ow - left_zeros - right_zeros;
                        let src_col0 = (iw_start + left_zeros as isize) as usize;
                        for r in 0..tile_h {
                            let ih = ((oh0 + r) * sh + ky) as isize - ph as isize;
                            let dst_row = &mut dst_k[r * ow..(r + 1) * ow];
                            if ih < 0 || ih >= h as isize {
                                dst_row.fill(0.0);
                            } else {
                                if left_zeros > 0 {
                                    dst_row[..left_zeros].fill(0.0);
                                }
                                if copy_len > 0 {
                                    let s = ih as usize * w + src_col0;
                                    dst_row[left_zeros..left_zeros + copy_len]
                                        .copy_from_slice(&src_c[s..s + copy_len]);
                                }
                                if right_zeros > 0 {
                                    dst_row[ow - right_zeros..].fill(0.0);
                                }
                            }
                        }
                    }
                }
            }
        } else if kh == 2 && kw == 2 && sh == 2 && sw == 2 && ph == 0 && pw == 0 {
            for c in 0..ci {
                let src_c = &x_b[c * in_plane..(c + 1) * in_plane];
                for ky in 0..2usize {
                    let k0 = (c * 2 + ky) * 2;
                    let (d0_part, d1_part) =
                        col_buf[k0 * tile_cols..(k0 + 2) * tile_cols].split_at_mut(tile_cols);
                    for r in 0..tile_h {
                        let s_row = &src_c[((oh0 + r) * 2 + ky) * w..];
                        let d0 = &mut d0_part[r * ow..(r + 1) * ow];
                        let d1 = &mut d1_part[r * ow..(r + 1) * ow];
                        for col in 0..ow {
                            d0[col] = s_row[col * 2];
                            d1[col] = s_row[col * 2 + 1];
                        }
                    }
                }
            }
        } else {
            for c in 0..ci {
                let src_c = &x_b[c * in_plane..(c + 1) * in_plane];
                for ky in 0..kh {
                    for kx in 0..kw {
                        let k_row = (c * kh + ky) * kw + kx;
                        let dst_k = &mut col_buf[k_row * tile_cols..(k_row + 1) * tile_cols];
                        for r in 0..tile_h {
                            let ih = ((oh0 + r) * sh + ky) as isize - ph as isize;
                            let dst_row = &mut dst_k[r * ow..(r + 1) * ow];
                            if ih < 0 || ih >= h as isize {
                                dst_row.fill(0.0);
                            } else {
                                let s_base = ih as usize * w;
                                for (col, dst_elem) in dst_row.iter_mut().enumerate() {
                                    let iw = (col * sw + kx) as isize - pw as isize;
                                    *dst_elem = if iw >= 0 && iw < w as isize {
                                        src_c[s_base + iw as usize]
                                    } else {
                                        0.0
                                    };
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// High-throughput NCHW `conv2d` for `Flex` (`groups == 1`, `dilation == [1, 1]`):
    /// row-wise `memcpy` `im2col` into thread-local reusable scratch buffers + direct `gemm::gemm`
    /// straight into the final NCHW output (zero `__memset`, zero temporary output copies) +
    /// L1/L2-hot AVX2 bias addition.
    pub fn conv2d<B: Backend>(
        x: &Tensor<B, 4>,
        weight: &Tensor<B, 4>,
        bias: Option<&Tensor<B, 1>>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> Option<Tensor<B, 4>> {
        if groups != 1 || dilation != [1, 1] {
            return None;
        }
        let [b, ci, h, w] = x.dims();
        let [co, w_ci, kh, kw] = weight.dims();
        let [sh, sw] = stride;
        let [ph, pw] = padding;
        if b == 0
            || ci == 0
            || co == 0
            || ci != w_ci
            || kh == 0
            || kw == 0
            || sh == 0
            || sw == 0
            || h + 2 * ph < kh
            || w + 2 * pw < kw
        {
            return None;
        }
        let x_ft = as_flex_ref(x)?;
        let w_ft = as_flex_ref(weight)?;
        if x_ft.dtype() != DType::F32 || w_ft.dtype() != DType::F32 {
            return None;
        }
        let b_ft = match bias {
            Some(b_t) => {
                let ft = as_flex_ref(b_t)?;
                if ft.dtype() != DType::F32 {
                    return None;
                }
                Some(ensure_contiguous(ft))
            }
            None => None,
        };
        let x_ft = ensure_contiguous(x_ft);
        let w_ft = ensure_contiguous(w_ft);
        let x_slice: &[f32] = x_ft.storage();
        let w_slice: &[f32] = w_ft.storage();
        let b_slice: Option<&[f32]> = b_ft.as_ref().map(|ft| ft.storage());

        let oh = (h + 2 * ph - kh) / sh + 1;
        let ow = (w + 2 * pw - kw) / sw + 1;
        let in_plane = h * w;
        let out_plane = oh * ow;
        let k = ci * kh * kw;
        let total_out = b * co * out_plane;
        let mut out = Vec::<f32>::with_capacity(total_out);
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        let use_avx2 = has_avx2_fma();

        // Pointwise 1×1 stride-1 pad-0: zero im2col, direct GEMM on contiguous [ci, H*W].
        if kh == 1 && kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0 {
            let w_ptr = w_slice.as_ptr();
            for bi in 0..b {
                let x_b = &x_slice[bi * ci * in_plane..];
                let out_b_ptr = unsafe { out_ptr.as_ptr().add(bi * co * out_plane) };
                unsafe {
                    gemm::gemm(
                        co,
                        out_plane,
                        ci,
                        out_b_ptr,
                        1,
                        out_plane as isize,
                        false,
                        w_ptr,
                        1,
                        ci as isize,
                        x_b.as_ptr(),
                        1,
                        out_plane as isize,
                        0.0f32,
                        1.0f32,
                        false,
                        false,
                        false,
                        gemm::Parallelism::Rayon(0),
                    );
                }
                if let Some(bias_s) = b_slice {
                    let out_b =
                        unsafe { std::slice::from_raw_parts_mut(out_b_ptr, co * out_plane) };
                    out_b
                        .par_chunks_exact_mut(out_plane)
                        .enumerate()
                        .for_each(|(c, plane)| add_scalar_slice(plane, bias_s[c], use_avx2));
                }
            }
            // SAFETY: every element in `0..total_out` was written by `gemm::gemm` above.
            unsafe { out.set_len(total_out) };
            return Some(from_flex(from_f32_vec(out, Shape::from([b, co, oh, ow]))));
        }

        let threads = rayon::current_num_threads().max(1);
        if b * oh >= threads && out_plane >= 2048 {
            // Strip-parallel across (batch, output-row tiles): each Rayon worker keeps a single
            // L2/L3-sized thread-local im2col buffer and runs single-threaded GEMM directly into
            // its disjoint NCHW row strip.
            let target_cols = 1024usize;
            let max_tile_h = (b * oh / (threads * 2)).max(1);
            let tile_h = (target_cols / ow.max(1)).clamp(1, max_tile_h).min(oh);
            let mut strips = Vec::new();
            for bi in 0..b {
                let mut oh0 = 0;
                while oh0 < oh {
                    let th = tile_h.min(oh - oh0);
                    strips.push((bi, oh0, th));
                    oh0 += th;
                }
            }
            let w_ptr = SendConstPtr(w_slice.as_ptr());
            strips.into_par_iter().for_each(|(bi, oh0, th)| {
                let tile_cols = th * ow;
                let x_b = &x_slice[bi * ci * in_plane..(bi + 1) * ci * in_plane];
                with_conv_scratch(k * tile_cols, |col_buf| {
                    im2col_strip(x_b, col_buf, ci, h, w, kh, kw, sh, sw, ph, pw, oh0, th, ow);
                    let dst_base = unsafe { out_ptr.as_ptr().add(bi * co * out_plane + oh0 * ow) };
                    unsafe {
                        gemm::gemm(
                            co,
                            tile_cols,
                            k,
                            dst_base,
                            1,
                            out_plane as isize,
                            false,
                            w_ptr.as_ptr(),
                            1,
                            k as isize,
                            col_buf.as_ptr(),
                            1,
                            tile_cols as isize,
                            0.0f32,
                            1.0f32,
                            false,
                            false,
                            false,
                            gemm::Parallelism::None,
                        );
                    }
                    if let Some(bias_s) = b_slice {
                        for (c, &bv) in bias_s.iter().enumerate() {
                            let strip = unsafe {
                                std::slice::from_raw_parts_mut(
                                    dst_base.add(c * out_plane),
                                    tile_cols,
                                )
                            };
                            add_scalar_slice(strip, bv, use_avx2);
                        }
                    }
                });
            });
        } else {
            // Small spatial planes (deep U-Net / bottleneck layers): build full im2col in parallel
            // across input channels and run parallel GEMM across all cores.
            let col_len = k * out_plane;
            let mut col_buf = vec![0.0f32; col_len];
            let kh_kw = kh * kw;
            let chan_col_stride = kh_kw * out_plane;
            let w_ptr = w_slice.as_ptr();
            for bi in 0..b {
                let x_b = &x_slice[bi * ci * in_plane..(bi + 1) * ci * in_plane];
                col_buf
                    .par_chunks_exact_mut(chan_col_stride)
                    .enumerate()
                    .for_each(|(c, dst_c)| {
                        im2col_strip(
                            &x_b[c * in_plane..(c + 1) * in_plane],
                            dst_c,
                            1,
                            h,
                            w,
                            kh,
                            kw,
                            sh,
                            sw,
                            ph,
                            pw,
                            0,
                            oh,
                            ow,
                        );
                    });
                let out_b_ptr = unsafe { out_ptr.as_ptr().add(bi * co * out_plane) };
                unsafe {
                    gemm::gemm(
                        co,
                        out_plane,
                        k,
                        out_b_ptr,
                        1,
                        out_plane as isize,
                        false,
                        w_ptr,
                        1,
                        k as isize,
                        col_buf.as_ptr(),
                        1,
                        out_plane as isize,
                        0.0f32,
                        1.0f32,
                        false,
                        false,
                        false,
                        gemm::Parallelism::Rayon(0),
                    );
                }
                if let Some(bias_s) = b_slice {
                    let out_b =
                        unsafe { std::slice::from_raw_parts_mut(out_b_ptr, co * out_plane) };
                    out_b
                        .par_chunks_exact_mut(out_plane)
                        .enumerate()
                        .for_each(|(c, plane)| add_scalar_slice(plane, bias_s[c], use_avx2));
                }
            }
        }
        // SAFETY: every element in `0..total_out` was written by `gemm::gemm` above.
        unsafe { out.set_len(total_out) };
        Some(from_flex(from_f32_vec(out, Shape::from([b, co, oh, ow]))))
    }

    /// Fast NCHW `conv_transpose2d` for `Flex` when `kernel == stride == [2, 2]`, `pad == 0`,
    /// `pad_out == 0`, `dilation == 1`, `groups == 1`.
    pub fn conv_transpose2d_k2s2<B: Backend>(
        x: &Tensor<B, 4>,
        weight: &Tensor<B, 4>,
        bias: Option<&Tensor<B, 1>>,
    ) -> Option<Tensor<B, 4>> {
        let [b, ci, h, w] = x.dims();
        let [w_ci, co, kh, kw] = weight.dims();
        if b == 0 || ci == 0 || co == 0 || ci != w_ci || kh != 2 || kw != 2 || h == 0 || w == 0 {
            return None;
        }
        let x_ft = as_flex_ref(x)?;
        let w_ft = as_flex_ref(weight)?;
        if x_ft.dtype() != DType::F32 || w_ft.dtype() != DType::F32 {
            return None;
        }
        let b_ft = match bias {
            Some(b_t) => {
                let ft = as_flex_ref(b_t)?;
                if ft.dtype() != DType::F32 {
                    return None;
                }
                Some(ensure_contiguous(ft))
            }
            None => None,
        };
        let x_ft = ensure_contiguous(x_ft);
        let w_ft = ensure_contiguous(w_ft);
        let x_slice: &[f32] = x_ft.storage();
        let w_slice: &[f32] = w_ft.storage();
        let b_slice: Option<&[f32]> = b_ft.as_ref().map(|ft| ft.storage());

        // Repack small weight [ci, co, 2, 2] -> [co * 4, ci] so each output 2×2 tap is a row.
        let m = co * 4;
        let mut wt = vec![0.0f32; m * ci];
        for i in 0..ci {
            for c in 0..co {
                let s = (i * co + c) * 4;
                for t in 0..4 {
                    wt[(c * 4 + t) * ci + i] = w_slice[s + t];
                }
            }
        }

        let in_plane = h * w;
        let oh = h * 2;
        let ow = w * 2;
        let out_plane = oh * ow;
        let total_out = b * co * out_plane;
        let mut out = Vec::<f32>::with_capacity(total_out);

        let threads = rayon::current_num_threads().max(1);
        let target_pos = 1024usize;
        let max_tile_h = (b * h / (threads * 2)).max(1);
        let tile_h = (target_pos / w.max(1)).clamp(1, max_tile_h).min(h);
        let mut strips = Vec::new();
        for bi in 0..b {
            let mut ih0 = 0;
            while ih0 < h {
                let th = tile_h.min(h - ih0);
                strips.push((bi, ih0, th));
                ih0 += th;
            }
        }

        let wt_ptr = SendConstPtr(wt.as_ptr());
        let out_ptr = SendMutPtr(out.as_mut_ptr());
        strips.into_par_iter().for_each(|(bi, ih0, th)| {
            let tile_pos = th * w;
            let x_strip = unsafe { x_slice.as_ptr().add(bi * ci * in_plane + ih0 * w) };
            with_conv_scratch(m * tile_pos, |tmp| {
                unsafe {
                    gemm::gemm(
                        m,
                        tile_pos,
                        ci,
                        tmp.as_mut_ptr(),
                        1,
                        tile_pos as isize,
                        false,
                        wt_ptr.as_ptr(),
                        1,
                        ci as isize,
                        x_strip,
                        1,
                        in_plane as isize,
                        0.0f32,
                        1.0f32,
                        false,
                        false,
                        false,
                        gemm::Parallelism::None,
                    );
                }
                for c in 0..co {
                    let bv = b_slice.map_or(0.0, |bs| bs[c]);
                    let t00 = &tmp[(c * 4) * tile_pos..(c * 4 + 1) * tile_pos];
                    let t01 = &tmp[(c * 4 + 1) * tile_pos..(c * 4 + 2) * tile_pos];
                    let t10 = &tmp[(c * 4 + 2) * tile_pos..(c * 4 + 3) * tile_pos];
                    let t11 = &tmp[(c * 4 + 3) * tile_pos..(c * 4 + 4) * tile_pos];
                    let c_base = unsafe { out_ptr.as_ptr().add((bi * co + c) * out_plane) };
                    for r in 0..th {
                        let r_off = r * w;
                        let dst_even = unsafe { c_base.add(((ih0 + r) * 2) * ow) };
                        let dst_odd = unsafe { c_base.add(((ih0 + r) * 2 + 1) * ow) };
                        for col in 0..w {
                            let idx = r_off + col;
                            unsafe {
                                *dst_even.add(col * 2) = t00[idx] + bv;
                                *dst_even.add(col * 2 + 1) = t01[idx] + bv;
                                *dst_odd.add(col * 2) = t10[idx] + bv;
                                *dst_odd.add(col * 2 + 1) = t11[idx] + bv;
                            }
                        }
                    }
                }
            });
        });
        // SAFETY: every output pixel in `0..total_out` was written by the 2×2 scatter above.
        unsafe { out.set_len(total_out) };

        Some(from_flex(from_f32_vec(out, Shape::from([b, co, oh, ow]))))
    }

    pub fn run_scoped<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
        let f = &f;
        (0..count).into_par_iter().map(f).collect()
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
    cos_dup: &[f32],
    sin_dup: &[f32],
    heads: usize,
    parallel: bool,
) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
    #[cfg(feature = "flex")]
    {
        inner::rope_inplace(x, cos_dup, sin_dup, heads, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (cos_dup, sin_dup, heads, parallel);
        Err(x)
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn unpack_rope_qkv_hm<B: Backend>(
    packed: Tensor<B, 2>,
    q_cos_dup: &[f32],
    q_sin_dup: &[f32],
    k_cos_dup: &[f32],
    k_sin_dup: &[f32],
    gate_bias: &[f32],
    groups: usize,
    tokens: usize,
    heads: usize,
    head_dim: usize,
    parallel: bool,
) -> Option<(Tensor<B, 4>, Tensor<B, 4>, Tensor<B, 4>, Tensor<B, 3>)> {
    #[cfg(feature = "flex")]
    {
        inner::unpack_rope_qkv_hm(
            packed, q_cos_dup, q_sin_dup, k_cos_dup, k_sin_dup, gate_bias, groups, tokens, heads,
            head_dim, parallel,
        )
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (
            packed, q_cos_dup, q_sin_dup, k_cos_dup, k_sin_dup, gate_bias, groups, tokens, heads,
            head_dim, parallel,
        );
        None
    }
}

pub fn gelu_inplace<B: Backend, const D: usize>(
    x: Tensor<B, D>,
    parallel: bool,
) -> Result<Tensor<B, D>, Tensor<B, D>> {
    #[cfg(feature = "flex")]
    {
        inner::gelu_inplace(x, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = parallel;
        Err(x)
    }
}

pub fn tanh_inplace<B: Backend, const D: usize>(
    x: Tensor<B, D>,
    parallel: bool,
) -> Result<Tensor<B, D>, Tensor<B, D>> {
    #[cfg(feature = "flex")]
    {
        inner::tanh_inplace(x, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = parallel;
        Err(x)
    }
}

pub fn glu_mul_sigmoid<B: Backend, const D: usize>(
    val: Tensor<B, D>,
    gate: Tensor<B, D>,
    parallel: bool,
) -> Result<Tensor<B, D>, (Tensor<B, D>, Tensor<B, D>)> {
    #[cfg(feature = "flex")]
    {
        inner::glu_mul_sigmoid(val, gate, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = parallel;
        Err((val, gate))
    }
}

pub fn glu_halves_dim1<B: Backend>(
    vg: Tensor<B, 3>,
    parallel: bool,
) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
    #[cfg(feature = "flex")]
    {
        inner::glu_halves_dim1(vg, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = parallel;
        Err(vg)
    }
}

pub fn conv2d<B: Backend>(
    x: &Tensor<B, 4>,
    weight: &Tensor<B, 4>,
    bias: Option<&Tensor<B, 1>>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> Option<Tensor<B, 4>> {
    #[cfg(feature = "flex")]
    {
        inner::conv2d(x, weight, bias, stride, padding, dilation, groups)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (x, weight, bias, stride, padding, dilation, groups);
        None
    }
}

pub fn conv_transpose2d_k2s2<B: Backend>(
    x: &Tensor<B, 4>,
    weight: &Tensor<B, 4>,
    bias: Option<&Tensor<B, 1>>,
) -> Option<Tensor<B, 4>> {
    #[cfg(feature = "flex")]
    {
        inner::conv_transpose2d_k2s2(x, weight, bias)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (x, weight, bias);
        None
    }
}

pub fn add_inplace<B: Backend, const D: usize>(
    dst: Tensor<B, D>,
    rhs: &Tensor<B, D>,
    parallel: bool,
) -> Result<Tensor<B, D>, Tensor<B, D>> {
    #[cfg(feature = "flex")]
    {
        inner::add_inplace(dst, rhs, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (rhs, parallel);
        Err(dst)
    }
}

pub fn unit_norm<B: Backend, const D: usize>(
    x: &Tensor<B, D>,
    parallel: bool,
) -> Option<Tensor<B, D>> {
    #[cfg(feature = "flex")]
    {
        inner::unit_norm(x, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (x, parallel);
        None
    }
}

pub fn source_norm_inplace<B: Backend, const D: usize>(
    x: Tensor<B, D>,
    scale: &[f32],
    parallel: bool,
) -> Result<Tensor<B, D>, Tensor<B, D>> {
    #[cfg(feature = "flex")]
    {
        inner::source_norm_inplace(x, scale, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (scale, parallel);
        Err(x)
    }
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
    parallel: bool,
) -> Result<Tensor<B, 3>, (Tensor<B, 4>, Tensor<B, 3>)> {
    #[cfg(feature = "flex")]
    {
        inner::gate_and_flatten(att_heads_major, gates, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = parallel;
        Err((att_heads_major, gates))
    }
}

pub fn softmax_last_inplace<B: Backend, const D: usize>(
    x: Tensor<B, D>,
    parallel: bool,
) -> Result<Tensor<B, D>, Tensor<B, D>> {
    #[cfg(feature = "flex")]
    {
        inner::softmax_last_inplace(x, parallel)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = parallel;
        Err(x)
    }
}

pub fn instance_norm_act_inplace<B: Backend>(
    x: Tensor<B, 4>,
    gamma: &[f32],
    beta: &[f32],
    eps: f32,
    act: NormAct,
) -> Result<Tensor<B, 4>, Tensor<B, 4>> {
    #[cfg(feature = "flex")]
    {
        inner::instance_norm_act_inplace(x, gamma, beta, eps, act)
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (gamma, beta, eps, act);
        Err(x)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn transformer_block_fused<B: Backend>(
    x: Tensor<B, 3>,
    packed_w: &Tensor<B, 2>,
    gate_bias: &[f32],
    out_w: &Tensor<B, 2>,
    ff_in_w: &Tensor<B, 2>,
    ff_in_b: Option<&Tensor<B, 1>>,
    ff_out_w: &Tensor<B, 2>,
    ff_out_b: Option<&Tensor<B, 1>>,
    output_norm_scale: Option<&[f32]>,
    q_cos_dup: &[f32],
    q_sin_dup: &[f32],
    k_cos_dup: &[f32],
    k_sin_dup: &[f32],
    heads: usize,
    head_dim: usize,
    host_threads: usize,
) -> Result<Tensor<B, 3>, Tensor<B, 3>> {
    #[cfg(feature = "flex")]
    {
        inner::transformer_block_fused(
            x,
            packed_w,
            gate_bias,
            out_w,
            ff_in_w,
            ff_in_b,
            ff_out_w,
            ff_out_b,
            output_norm_scale,
            q_cos_dup,
            q_sin_dup,
            k_cos_dup,
            k_sin_dup,
            heads,
            head_dim,
            host_threads,
        )
    }
    #[cfg(not(feature = "flex"))]
    {
        let _ = (
            packed_w,
            gate_bias,
            out_w,
            ff_in_w,
            ff_in_b,
            ff_out_w,
            ff_out_b,
            output_norm_scale,
            q_cos_dup,
            q_sin_dup,
            k_cos_dup,
            k_sin_dup,
            heads,
            head_dim,
            host_threads,
        );
        Err(x)
    }
}

pub fn run_scoped<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    #[cfg(feature = "flex")]
    {
        inner::run_scoped(count, f)
    }
    #[cfg(not(feature = "flex"))]
    {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..count)
                .map(|i| {
                    let f = &f;
                    scope.spawn(move || f(i))
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().expect("worker panicked"))
                .collect()
        })
    }
}

#[cfg(all(test, feature = "flex"))]
mod tests {
    use super::*;
    use burn::tensor::{
        TensorData,
        activation::sigmoid,
        module::{conv_transpose2d as ref_conv_transpose2d, conv2d as ref_conv2d},
        ops::{ConvOptions, ConvTransposeOptions},
    };
    use burn_flex::Flex;

    fn wave<const D: usize>(shape: [usize; D], seed: f32) -> Tensor<Flex, D> {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.37 + seed).sin() * 1.1).tanh())
            .collect();
        Tensor::from_data(TensorData::new(data, shape), &Default::default())
    }

    fn max_abs<const D: usize>(a: Tensor<Flex, D>, b: Tensor<Flex, D>) -> f32 {
        let av: Vec<f32> = a.into_data().to_vec().unwrap();
        let bv: Vec<f32> = b.into_data().to_vec().unwrap();
        assert_eq!(av.len(), bv.len());
        av.iter()
            .zip(&bv)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    #[test]
    fn cpu_fast_conv2d_matches_burn_flex_across_geometries() {
        for (b, ci, co, k, s, p, h, w, has_bias) in [
            (1, 8, 12, 1, 1, 0, 9, 13, false),
            (2, 16, 24, 1, 1, 0, 64, 40, true),
            (1, 12, 16, 3, 1, 1, 7, 11, true),
            (1, 16, 24, 3, 1, 1, 80, 40, true),
            (2, 8, 16, 3, 1, 1, 48, 48, false),
            (1, 12, 24, 2, 2, 0, 64, 48, true),
            (2, 8, 12, 2, 2, 0, 10, 14, false),
            (1, 6, 8, 3, 2, 1, 17, 19, true),
        ] {
            let x = wave([b, ci, h, w], 0.3);
            let weight = wave([co, ci, k, k], 1.7).mul_scalar(0.2);
            let bias = wave([co], 2.5);
            let expected = ref_conv2d(
                x.clone(),
                weight.clone(),
                has_bias.then(|| bias.clone()),
                ConvOptions::new([s, s], [p, p], [1, 1], 1),
            );
            let actual = conv2d(
                &x,
                &weight,
                has_bias.then_some(&bias),
                [s, s],
                [p, p],
                [1, 1],
                1,
            )
            .expect("cpu_fast::conv2d");
            assert_eq!(actual.dims(), expected.dims());
            let err = max_abs(expected, actual);
            assert!(
                err < 1e-5,
                "cpu_fast::conv2d [{b},{ci},{h},{w}]->co={co} k={k} s={s} p={p} bias={has_bias}: {err}"
            );
        }
    }

    #[test]
    fn cpu_fast_conv_transpose2d_k2s2_matches_burn_flex() {
        for (b, ci, co, h, w, has_bias) in [
            (1, 8, 6, 5, 7, false),
            (1, 16, 12, 48, 32, true),
            (2, 12, 8, 16, 24, true),
        ] {
            let x = wave([b, ci, h, w], 0.4);
            let weight = wave([ci, co, 2, 2], 1.9).mul_scalar(0.2);
            let bias = wave([co], 3.1);
            let expected = ref_conv_transpose2d(
                x.clone(),
                weight.clone(),
                has_bias.then(|| bias.clone()),
                ConvTransposeOptions::new([2, 2], [0, 0], [0, 0], [1, 1], 1),
            );
            let actual = conv_transpose2d_k2s2(&x, &weight, has_bias.then_some(&bias))
                .expect("cpu_fast::conv_transpose2d_k2s2");
            assert_eq!(actual.dims(), expected.dims());
            let err = max_abs(expected, actual);
            assert!(
                err < 1e-5,
                "cpu_fast::conv_transpose2d_k2s2 [{b},{ci},{h},{w}]->co={co} bias={has_bias}: {err}"
            );
        }
    }

    #[test]
    fn cpu_fast_glu_halves_dim1_matches_burn_flex() {
        for (count, width, t) in [(1, 12, 37), (14, 24, 101), (6, 48, 64)] {
            let vg = wave([count, 2 * width, t], 0.9).mul_scalar(2.5);
            let expected =
                vg.clone().narrow(1, 0, width) * sigmoid(vg.clone().narrow(1, width, width));
            let actual = glu_halves_dim1(vg, true).expect("cpu_fast::glu_halves_dim1");
            assert_eq!(actual.dims(), expected.dims());
            let err = max_abs(expected, actual);
            assert!(
                err < 1e-5,
                "cpu_fast::glu_halves_dim1 [{count},{width},{t}]: {err}"
            );
        }
    }
}
