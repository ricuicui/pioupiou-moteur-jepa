// © 2026 Tony dev web. SPDX-License-Identifier: MIT
//! Dense kernels. They are written for the compiler's vectorizer: 16 independent sums (four
//! NEON or two AVX registers, enough to hide the latency of the additions) and fused
//! multiply-adds where the processor has them: always on aarch64, detected at run time on
//! x86_64 (AVX2 + FMA), plain multiply and add elsewhere.
//!
//! A batched product (one weight row against several inputs) was measured and gave nothing at
//! these sizes: the weights of a model stay in the processor's cache.

const LANES: usize = 16;

#[inline(always)]
fn fma_hw(a: f32, b: f32, c: f32) -> f32 {
    a.mul_add(b, c)
}

#[allow(dead_code)]
#[inline(always)]
fn fma_soft(a: f32, b: f32, c: f32) -> f32 {
    a * b + c
}

#[inline(always)]
fn reduce(s: &[f32; LANES]) -> f32 {
    let mut t = [0.0f32; 8];
    for l in 0..8 {
        t[l] = s[l] + s[l + 8];
    }
    ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]))
}

macro_rules! kernels {
    ($fma:ident, $attr:meta, $dot:ident, $linear:ident) => {
        #[$attr]
        unsafe fn $dot(a: &[f32], b: &[f32]) -> f32 {
            let n = a.len() / LANES * LANES;
            let mut s = [0.0f32; LANES];
            for (x, y) in a[..n].chunks_exact(LANES).zip(b[..n].chunks_exact(LANES)) {
                for l in 0..LANES {
                    s[l] = $fma(x[l], y[l], s[l]);
                }
            }
            let mut tail = 0.0f32;
            for (x, y) in a[n..].iter().zip(&b[n..]) {
                tail = $fma(*x, *y, tail);
            }
            reduce(&s) + tail
        }

        #[$attr]
        unsafe fn $linear(w: &[f32], b: &[f32], x: &[f32], y: &mut [f32]) {
            let n_in = x.len();
            for (k, yk) in y.iter_mut().enumerate() {
                // SAFETY: same target features as the caller.
                *yk = b[k] + unsafe { $dot(&w[k * n_in..(k + 1) * n_in], x) };
            }
        }

    };
}

#[cfg(target_arch = "aarch64")]
kernels!(fma_hw, inline, dot_k, linear_k);

#[cfg(target_arch = "x86_64")]
kernels!(fma_hw, target_feature(enable = "avx2,fma"), dot_fma, linear_fma);
#[cfg(not(target_arch = "aarch64"))]
kernels!(fma_soft, inline, dot_k, linear_k);

#[cfg(target_arch = "x86_64")]
fn has_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHE: AtomicU8 = AtomicU8::new(0);
    match CACHE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let yes = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
            CACHE.store(if yes { 2 } else { 1 }, Ordering::Relaxed);
            yes
        }
    }
}

/// Dot product.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if has_fma() {
        // SAFETY: AVX2 and FMA are present.
        return unsafe { dot_fma(a, b) };
    }
    // SAFETY: no target feature beyond the build's.
    unsafe { dot_k(a, b) }
}

/// `y = W x + b`, with W stored the GGUF/ggml way: `n_out` rows of `n_in` numbers.
pub fn linear(w: &[f32], b: &[f32], x: &[f32], y: &mut [f32]) {
    assert_eq!(w.len(), x.len() * y.len());
    assert_eq!(b.len(), y.len());
    #[cfg(target_arch = "x86_64")]
    if has_fma() {
        // SAFETY: AVX2 and FMA are present.
        return unsafe { linear_fma(w, b, x, y) };
    }
    // SAFETY: no target feature beyond the build's.
    unsafe { linear_k(w, b, x, y) }
}

/// `y += a * x`.
#[inline]
pub fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// `y += a * x` where `x` is little-endian half-precision bytes (a row of an F16 tensor).
/// Branch-free conversion, so that the compiler vectorizes it; exact for every half, NaN and
/// infinities included.
#[inline]
pub fn axpy_f16(y: &mut [f32], a: f32, x: &[u8]) {
    debug_assert_eq!(x.len(), y.len() * 2);
    for (yi, c) in y.iter_mut().zip(x.chunks_exact(2)) {
        *yi += a * f16_branchless(u16::from_le_bytes([c[0], c[1]]));
    }
}

#[inline(always)]
fn f16_branchless(h: u16) -> f32 {
    let em = (h & 0x7fff) as u32;
    let sign = ((h & 0x8000) as u32) << 16;
    let finite = (f32::from_bits(em << 13) * f32::from_bits(0x7780_0000)).to_bits();
    let special = 0x7f80_0000 | ((em & 0x3ff) << 13);
    f32::from_bits(if em >= 0x7c00 { special } else { finite } | sign)
}

/// Euclidean norm.
pub fn norm(v: &[f32]) -> f32 {
    dot(v, v).sqrt()
}

/// Scales `v` to unit length (left unchanged when it is zero).
pub fn normalize(v: &mut [f32]) {
    let n = norm(v);
    if n > 0.0 {
        v.iter_mut().for_each(|x| *x /= n);
    }
}

/// Cosine similarity, 0 when either vector is zero.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let d = norm(a) * norm(b);
    if d > 0.0 { dot(a, b) / d } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels() {
        let a: Vec<f32> = (0..19).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..19).map(|i| 1.0 - i as f32 * 0.5).collect();
        let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert!((dot(&a, &b) - want).abs() < 1e-3);
        let w = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut y = [0.0; 2];
        linear(&w, &[0.5, -1.0], &[1.0, 0.0, -1.0], &mut y);
        assert_eq!(y, [-1.5, -3.0]);
        assert!((cosine(&[1.0, 0.0], &[1.0, 1.0]) - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
    }

    #[test]
    fn branchless_half_is_exact() {
        for h in 0..=u16::MAX {
            let (a, b) = (f16_branchless(h), crate::half::f16_to_f32(h));
            assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "{h:#06x}");
        }
        let mut y = vec![1.0f32; 3];
        let x: Vec<u8> = [0x3c00u16, 0xc000, 0x0000].iter().flat_map(|h| h.to_le_bytes()).collect();
        axpy_f16(&mut y, 0.5, &x);
        assert_eq!(y, [1.5, 0.0, 1.0]);
    }
}
