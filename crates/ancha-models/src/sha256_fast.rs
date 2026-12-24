//! Fast SHA-256 for weight verification on x86-64 CPUs with AVX2 + BMI1 + BMI2 but without
//! hardware SHA-NI extensions (e.g., Haswell / Broadwell / Skylake).
//!
//! Computes the message schedule `W[0..64] + K[0..64]` for 8 consecutive 64-byte blocks in
//! parallel using 256-bit AVX2 lanes, then runs 8 unrolled scalar compressions with BMI2 `rorx`
//! and BMI1 `andn`. On CPUs with SHA-NI (`sha`), ARMv8 SHA2, or without AVX2+BMI2, delegates
//! directly to `sha2::Sha256`.
use sha2::{Digest, Sha256};
use std::fmt::Write as _;

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    pub const INIT: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    macro_rules! sha256_round {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $wk:expr) => {{
            let s1 = $e.rotate_right(6) ^ $e.rotate_right(11) ^ $e.rotate_right(25);
            let ch = ($e & $f) ^ (!$e & $g);
            let t1 = $h.wrapping_add($wk).wrapping_add(ch).wrapping_add(s1);
            let s0 = $a.rotate_right(2) ^ $a.rotate_right(13) ^ $a.rotate_right(22);
            let maj = ($a & ($b | $c)) | ($b & $c);
            let t2 = s0.wrapping_add(maj);
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(t2);
        }};
    }

    #[target_feature(enable = "avx2,bmi1,bmi2")]
    #[inline]
    unsafe fn rotr32<const R: i32, const L: i32>(v: __m256i) -> __m256i {
        _mm256_or_si256(_mm256_srli_epi32::<R>(v), _mm256_slli_epi32::<L>(v))
    }

    #[target_feature(enable = "avx2,bmi1,bmi2")]
    #[inline]
    unsafe fn compress_wk_lane(state: &mut [u32; 8], wk: &[[u32; 8]; 64], lane: usize) {
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        let mut r = 0;
        while r < 64 {
            sha256_round!(a, b, c, d, e, f, g, h, wk[r][lane]);
            sha256_round!(h, a, b, c, d, e, f, g, wk[r + 1][lane]);
            sha256_round!(g, h, a, b, c, d, e, f, wk[r + 2][lane]);
            sha256_round!(f, g, h, a, b, c, d, e, wk[r + 3][lane]);
            sha256_round!(e, f, g, h, a, b, c, d, wk[r + 4][lane]);
            sha256_round!(d, e, f, g, h, a, b, c, wk[r + 5][lane]);
            sha256_round!(c, d, e, f, g, h, a, b, wk[r + 6][lane]);
            sha256_round!(b, c, d, e, f, g, h, a, wk[r + 7][lane]);
            r += 8;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    /// Compress `blocks` (length must be a multiple of 512 bytes = 8 SHA-256 blocks).
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    pub unsafe fn compress_8blocks(state: &mut [u32; 8], blocks: &[u8]) {
        debug_assert!(blocks.len().is_multiple_of(512));
        let bswap = _mm256_setr_epi8(
            3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12, 3, 2, 1, 0, 7, 6, 5, 4, 11, 10,
            9, 8, 15, 14, 13, 12,
        );
        let mut wk = [[0u32; 8]; 64];
        let mut w = [_mm256_setzero_si256(); 16];

        for chunk in blocks.as_chunks::<512>().0 {
            let base = chunk.as_ptr();
            // Load and transpose 8 blocks × 16 big-endian u32 words so lane j holds block j.
            for g in 0..4usize {
                let off = g * 16;
                let load_pair = |lo_blk: usize, hi_blk: usize| unsafe {
                    let lo = _mm_loadu_si128(base.add(lo_blk * 64 + off) as *const __m128i);
                    let hi = _mm_loadu_si128(base.add(hi_blk * 64 + off) as *const __m128i);
                    let v = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                    _mm256_shuffle_epi8(v, bswap)
                };
                let r0 = load_pair(0, 4);
                let r1 = load_pair(1, 5);
                let r2 = load_pair(2, 6);
                let r3 = load_pair(3, 7);

                let t0 = _mm256_unpacklo_epi32(r0, r1);
                let t1 = _mm256_unpackhi_epi32(r0, r1);
                let t2 = _mm256_unpacklo_epi32(r2, r3);
                let t3 = _mm256_unpackhi_epi32(r2, r3);

                let w0 = _mm256_unpacklo_epi64(t0, t2);
                let w1 = _mm256_unpackhi_epi64(t0, t2);
                let w2 = _mm256_unpacklo_epi64(t1, t3);
                let w3 = _mm256_unpackhi_epi64(t1, t3);

                let idx = g * 4;
                w[idx] = w0;
                w[idx + 1] = w1;
                w[idx + 2] = w2;
                w[idx + 3] = w3;

                unsafe {
                    _mm256_storeu_si256(
                        wk[idx].as_mut_ptr() as *mut __m256i,
                        _mm256_add_epi32(w0, _mm256_set1_epi32(K[idx] as i32)),
                    );
                    _mm256_storeu_si256(
                        wk[idx + 1].as_mut_ptr() as *mut __m256i,
                        _mm256_add_epi32(w1, _mm256_set1_epi32(K[idx + 1] as i32)),
                    );
                    _mm256_storeu_si256(
                        wk[idx + 2].as_mut_ptr() as *mut __m256i,
                        _mm256_add_epi32(w2, _mm256_set1_epi32(K[idx + 2] as i32)),
                    );
                    _mm256_storeu_si256(
                        wk[idx + 3].as_mut_ptr() as *mut __m256i,
                        _mm256_add_epi32(w3, _mm256_set1_epi32(K[idx + 3] as i32)),
                    );
                }
            }

            // Vectorized message schedule for t = 16..64 across all 8 blocks simultaneously.
            for t in 16..64usize {
                let wm15 = w[(t - 15) & 15];
                let wm2 = w[(t - 2) & 15];
                let s0 = _mm256_xor_si256(
                    _mm256_xor_si256(unsafe { rotr32::<7, 25>(wm15) }, unsafe {
                        rotr32::<18, 14>(wm15)
                    }),
                    _mm256_srli_epi32::<3>(wm15),
                );
                let s1 = _mm256_xor_si256(
                    _mm256_xor_si256(unsafe { rotr32::<17, 15>(wm2) }, unsafe {
                        rotr32::<19, 13>(wm2)
                    }),
                    _mm256_srli_epi32::<10>(wm2),
                );
                let wt = _mm256_add_epi32(
                    _mm256_add_epi32(w[t & 15], s0),
                    _mm256_add_epi32(w[(t - 7) & 15], s1),
                );
                w[t & 15] = wt;
                unsafe {
                    _mm256_storeu_si256(
                        wk[t].as_mut_ptr() as *mut __m256i,
                        _mm256_add_epi32(wt, _mm256_set1_epi32(K[t] as i32)),
                    );
                }
            }

            for lane in 0..8usize {
                unsafe { compress_wk_lane(state, &wk, lane) };
            }
        }
    }

    #[target_feature(enable = "avx2,bmi1,bmi2")]
    pub unsafe fn compress_1block(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let b = &block[i * 4..i * 4 + 4];
            w[i] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for t in 16..64 {
            let wm15 = w[t - 15];
            let wm2 = w[t - 2];
            let s0 = wm15.rotate_right(7) ^ wm15.rotate_right(18) ^ (wm15 >> 3);
            let s1 = wm2.rotate_right(17) ^ wm2.rotate_right(19) ^ (wm2 >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        let mut r = 0;
        while r < 64 {
            sha256_round!(a, b, c, d, e, f, g, h, w[r].wrapping_add(K[r]));
            sha256_round!(h, a, b, c, d, e, f, g, w[r + 1].wrapping_add(K[r + 1]));
            sha256_round!(g, h, a, b, c, d, e, f, w[r + 2].wrapping_add(K[r + 2]));
            sha256_round!(f, g, h, a, b, c, d, e, w[r + 3].wrapping_add(K[r + 3]));
            sha256_round!(e, f, g, h, a, b, c, d, w[r + 4].wrapping_add(K[r + 4]));
            sha256_round!(d, e, f, g, h, a, b, c, w[r + 5].wrapping_add(K[r + 5]));
            sha256_round!(c, d, e, f, g, h, a, b, w[r + 6].wrapping_add(K[r + 6]));
            sha256_round!(b, c, d, e, f, g, h, a, w[r + 7].wrapping_add(K[r + 7]));
            r += 8;
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    pub fn use_avx2_bmi2() -> bool {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && !is_x86_feature_detected!("sha")
    }
}

enum Impl {
    #[cfg(target_arch = "x86_64")]
    Avx2 {
        state: [u32; 8],
        buf: Box<[u8; 512]>,
        buf_len: usize,
        total_bytes: u64,
    },
    Generic(Sha256),
}

pub struct Sha256Fast(Impl);

impl Default for Sha256Fast {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256Fast {
    pub fn new() -> Self {
        #[cfg(target_arch = "x86_64")]
        if avx2::use_avx2_bmi2() {
            return Self(Impl::Avx2 {
                state: avx2::INIT,
                buf: Box::new([0u8; 512]),
                buf_len: 0,
                total_bytes: 0,
            });
        }
        Self(Impl::Generic(Sha256::new()))
    }

    pub fn update(&mut self, mut data: &[u8]) {
        match &mut self.0 {
            #[cfg(target_arch = "x86_64")]
            Impl::Avx2 {
                state,
                buf,
                buf_len,
                total_bytes,
            } => {
                *total_bytes += data.len() as u64;
                if *buf_len > 0 {
                    let take = (512 - *buf_len).min(data.len());
                    buf[*buf_len..*buf_len + take].copy_from_slice(&data[..take]);
                    *buf_len += take;
                    data = &data[take..];
                    if *buf_len == 512 {
                        unsafe { avx2::compress_8blocks(state, buf.as_slice()) };
                        *buf_len = 0;
                    }
                }
                let full = data.len() & !511;
                if full > 0 {
                    unsafe { avx2::compress_8blocks(state, &data[..full]) };
                    data = &data[full..];
                }
                if !data.is_empty() {
                    buf[..data.len()].copy_from_slice(data);
                    *buf_len = data.len();
                }
            }
            Impl::Generic(h) => h.update(data),
        }
    }

    pub fn finalize(self) -> [u8; 32] {
        match self.0 {
            #[cfg(target_arch = "x86_64")]
            Impl::Avx2 {
                mut state,
                buf,
                buf_len,
                total_bytes,
            } => {
                let mut offset = 0;
                while offset + 64 <= buf_len {
                    let block: &[u8; 64] = buf[offset..offset + 64]
                        .try_into()
                        .expect("64-byte SHA-256 block");
                    unsafe { avx2::compress_1block(&mut state, block) };
                    offset += 64;
                }
                let rem = buf_len - offset;
                let mut tail = [0u8; 64];
                tail[..rem].copy_from_slice(&buf[offset..buf_len]);
                tail[rem] = 0x80;
                if rem >= 56 {
                    unsafe { avx2::compress_1block(&mut state, &tail) };
                    tail = [0u8; 64];
                }
                let bits = total_bytes.wrapping_mul(8).to_be_bytes();
                tail[56..64].copy_from_slice(&bits);
                unsafe { avx2::compress_1block(&mut state, &tail) };

                let mut out = [0u8; 32];
                for (i, word) in state.iter().enumerate() {
                    out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
                }
                out
            }
            Impl::Generic(h) => h.finalize().into(),
        }
    }

    pub fn finalize_hex(self) -> String {
        let digest = self.finalize();
        let mut s = String::with_capacity(64);
        for b in digest {
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256Fast::new();
    h.update(bytes);
    h.finalize_hex()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_sha2_reference_across_boundaries() {
        let sizes = [
            0, 1, 2, 3, 55, 56, 57, 63, 64, 65, 127, 128, 129, 511, 512, 513, 567, 568, 575, 576,
            1023, 1024, 1025, 4096, 131_077,
        ];
        for &len in &sizes {
            let data: Vec<u8> = (0..len).map(|i| ((i * 131 + 17) & 0xff) as u8).collect();
            let expected = format!("{:x}", Sha256::digest(&data));
            let actual = sha256_hex(&data);
            assert_eq!(actual, expected, "oneshot mismatch at len={len}");

            // Streaming with odd chunk sizes
            let mut h = Sha256Fast::new();
            let mut pos = 0;
            let mut step = 7;
            while pos < data.len() {
                let end = (pos + step).min(data.len());
                h.update(&data[pos..end]);
                pos = end;
                step = (step * 3 + 11) % 700 + 1;
            }
            assert_eq!(
                h.finalize_hex(),
                expected,
                "streaming mismatch at len={len}"
            );

            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("bmi1")
                && is_x86_feature_detected!("bmi2")
            {
                // Directly exercise AVX2 path even on CPUs that also have SHA-NI.
                let mut h = Sha256Fast(Impl::Avx2 {
                    state: avx2::INIT,
                    buf: Box::new([0u8; 512]),
                    buf_len: 0,
                    total_bytes: 0,
                });
                h.update(&data);
                assert_eq!(
                    h.finalize_hex(),
                    expected,
                    "avx2 direct mismatch at len={len}"
                );
            }
        }
    }
}
