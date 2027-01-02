//! Complex FFT: Stockham's self-sorting form, radix 4 with a last pass of radix 2 if needed.

use crate::math;
use crate::spectrum::fma;
use alloc::vec::Vec;

#[repr(C, align(64))]
pub struct FftScratch {
    pub re: [f32; 2048],
    pub im: [f32; 2048],
    re2: [f32; 2048],
    im2: [f32; 2048],
    /// Reusable prefix-sum scratch for log2(power) across 4 channels in SoA `[bin][ch]` layout (4-wide SIMD).
    pub log_pre4: [[f32; 4]; 1026],
    /// Reusable prefix-sum scratch for mono log2(power).
    pub log_pre1: [f32; 1026],
}

impl Default for FftScratch {
    fn default() -> Self {
        FftScratch {
            re: [0.0; 2048],
            im: [0.0; 2048],
            re2: [0.0; 2048],
            im2: [0.0; 2048],
            log_pre4: [[0.0; 4]; 1026],
            log_pre1: [0.0; 1026],
        }
    }
}

/// Reusable workspace for psychoacoustic analysis (eliminates 20 KB/granule stack zeroing).
#[repr(C, align(64))]
pub struct PsyScratch {
    pub fft: FftScratch,
    pub power_long: [[f32; 1025]; 4],
    pub power_short: [[f32; 257]; 4],
}

impl Default for PsyScratch {
    fn default() -> Self {
        PsyScratch {
            fft: FftScratch::default(),
            power_long: [[0.0; 1025]; 4],
            power_short: [[0.0; 257]; 4],
        }
    }
}

pub struct Fft {
    n: usize,
    /// Pre-transposed 16-wide SoA twiddles for the first pass (`stride == 1`): `[group16][6][16]`.
    twiddles_s1: Vec<[[f32; 16]; 6]>,
    /// Remaining `stride == 1` twiddles when `n/4` is not a multiple of 16 (only `n < 64`).
    twiddles_s1_tail: Vec<[f32; 6]>,
    /// `(w, w^2, w^3)` of every butterfly for passes with `stride >= 4`, as cosines and sines.
    twiddles: Vec<[f32; 6]>,
}

impl Fft {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 4);
        let mut twiddles_s1 = Vec::new();
        let mut twiddles_s1_tail = Vec::new();
        let mut twiddles = Vec::new();
        let mut len = n;
        let mut first = true;
        while len >= 4 {
            let m = len / 4;
            let mut pass = Vec::with_capacity(m);
            for p in 0..m {
                let w = |k: usize| {
                    let a = -2.0 * core::f64::consts::PI * (k * p) as f64 / len as f64;
                    (math::sin(a), math::cos(a))
                };
                let [a, b, c] = [w(1), w(2), w(3)];
                pass.push([a.1, a.0, b.1, b.0, c.1, c.0].map(|x| x as f32));
            }
            if first {
                let chunks = pass.chunks_exact(16);
                for ch in chunks.clone() {
                    let mut soa = [[0f32; 16]; 6];
                    for t in 0..6 {
                        for l in 0..16 {
                            soa[t][l] = ch[l][t];
                        }
                    }
                    twiddles_s1.push(soa);
                }
                twiddles_s1_tail.extend_from_slice(chunks.remainder());
                first = false;
            } else {
                twiddles.extend_from_slice(&pass);
            }
            len /= 4;
        }
        Fft { n, twiddles_s1, twiddles_s1_tail, twiddles }
    }

    /// Runs the FFT in `s` and returns slices pointing to whichever scratch buffer holds the result
    /// (avoiding a final `copy_from_slice`).
    pub fn run_in_scratch<'a>(&self, s: &'a mut FftScratch) -> (&'a [f32], &'a [f32]) {
        let n = self.n;
        debug_assert!(n <= 2048);
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        if (16..=4096).contains(&n) {
            crate::apple::fft_inplace(&mut s.re[..n], &mut s.im[..n]);
            return (&s.re[..n], &s.im[..n]);
        }
        let (re, im, re2, im2) = (&mut s.re[..n], &mut s.im[..n], &mut s.re2[..n], &mut s.im2[..n]);
        // First pass: stride == 1 with pre-transposed SoA twiddles.
        pass4_s1(&self.twiddles_s1, &self.twiddles_s1_tail, re, im, re2, im2);
        let mut in_primary = false;
        let mut len = n / 4;
        let mut stride = 4;
        let mut twiddles = &self.twiddles[..];
        while len >= 4 {
            let m = len / 4;
            let (w, rest) = twiddles.split_at(m);
            twiddles = rest;
            match (in_primary, stride) {
                (true, 4) => pass4_const::<4>(w, re, im, re2, im2),
                (false, 4) => pass4_const::<4>(w, re2, im2, re, im),
                (true, 16) => pass4_const::<16>(w, re, im, re2, im2),
                (false, 16) => pass4_const::<16>(w, re2, im2, re, im),
                (true, 64) => pass4_const::<64>(w, re, im, re2, im2),
                (false, 64) => pass4_const::<64>(w, re2, im2, re, im),
                (true, 256) => pass4_const::<256>(w, re, im, re2, im2),
                (false, 256) => pass4_const::<256>(w, re2, im2, re, im),
                (true, _) => pass4(w, stride, re, im, re2, im2),
                (false, _) => pass4(w, stride, re2, im2, re, im),
            }
            in_primary = !in_primary;
            len = m;
            stride *= 4;
        }
        if len == 2 {
            let (sr, si, dr, di): (&[f32], &[f32], &mut [f32], &mut [f32]) = if in_primary {
                (re, im, re2, im2)
            } else {
                (re2, im2, re, im)
            };
            let half = n / 2;
            let (a, b) = sr.split_at(half);
            let (c, d) = dr.split_at_mut(half);
            for i in 0..half {
                c[i] = a[i] + b[i];
                d[i] = a[i] - b[i];
            }
            let (a, b) = si.split_at(half);
            let (c, d) = di.split_at_mut(half);
            for i in 0..half {
                c[i] = a[i] + b[i];
                d[i] = a[i] - b[i];
            }
            in_primary = !in_primary;
        }
        if in_primary {
            (&s.re[..n], &s.im[..n])
        } else {
            (&s.re2[..n], &s.im2[..n])
        }
    }

    #[cfg(test)]
    pub fn run(&self, re: &mut [f32], im: &mut [f32]) {
        let mut s = FftScratch::default();
        s.re[..self.n].copy_from_slice(re);
        s.im[..self.n].copy_from_slice(im);
        let (or, oi) = self.run_in_scratch(&mut s);
        re.copy_from_slice(or);
        im.copy_from_slice(oi);
    }
}

/// First radix-4 pass (`stride == 1`) using pre-transposed 16-wide SoA twiddles.
/// Separating the contiguous 16-element butterfly from the stride-4 scatter lets LLVM's loop vectorizer
/// emit pure 4-wide NEON `fadd.4s`/`fsub.4s`/`fmul.4s` + `st4.4s` with zero bounds checks or spills.
#[inline(never)]
fn pass4_s1(w16: &[[[f32; 16]; 6]], w_tail: &[[f32; 6]], re: &[f32], im: &[f32], yr: &mut [f32], yi: &mut [f32]) {
    let quarter = w16.len() * 16 + w_tail.len();
    let (r0, r) = re.split_at(quarter);
    let (r1, r) = r.split_at(quarter);
    let (r2, r3) = r.split_at(quarter);
    let (i0, i) = im.split_at(quarter);
    let (i1, i) = i.split_at(quarter);
    let (i2, i3) = i.split_at(quarter);
    let n16 = w16.len() * 16;
    for (((((((((w, a0), a1), a2), a3), b0), b1), b2), b3), (yr_out, yi_out)) in w16
        .iter()
        .zip(r0[..n16].chunks_exact(16))
        .zip(r1[..n16].chunks_exact(16))
        .zip(r2[..n16].chunks_exact(16))
        .zip(r3[..n16].chunks_exact(16))
        .zip(i0[..n16].chunks_exact(16))
        .zip(i1[..n16].chunks_exact(16))
        .zip(i2[..n16].chunks_exact(16))
        .zip(i3[..n16].chunks_exact(16))
        .zip(yr[..4 * n16].chunks_exact_mut(64).zip(yi[..4 * n16].chunks_exact_mut(64)))
    {
        let (mut o0r, mut o1r, mut o2r, mut o3r) = ([0f32; 16], [0f32; 16], [0f32; 16], [0f32; 16]);
        let (mut o0i, mut o1i, mut o2i, mut o3i) = ([0f32; 16], [0f32; 16], [0f32; 16], [0f32; 16]);
        let (w0, w1, w2, w3, w4, w5) = (&w[0], &w[1], &w[2], &w[3], &w[4], &w[5]);
        for l in 0..16 {
            let (ar, ai, br, bi) = (a0[l] + a2[l], b0[l] + b2[l], a0[l] - a2[l], b0[l] - b2[l]);
            let (cr, ci, dr, di) = (a1[l] + a3[l], b1[l] + b3[l], a1[l] - a3[l], b1[l] - b3[l]);
            let (xr, xi) = (br + di, bi - dr);
            let (yr_, yi_) = (ar - cr, ai - ci);
            let (zr, zi) = (br - di, bi + dr);
            o0r[l] = ar + cr;
            o0i[l] = ai + ci;
            o1r[l] = fma(xr, w0[l], -xi * w1[l]);
            o1i[l] = fma(xr, w1[l], xi * w0[l]);
            o2r[l] = fma(yr_, w2[l], -yi_ * w3[l]);
            o2i[l] = fma(yr_, w3[l], yi_ * w2[l]);
            o3r[l] = fma(zr, w4[l], -zi * w5[l]);
            o3i[l] = fma(zr, w5[l], zi * w4[l]);
        }
        for (l, dst) in yr_out.chunks_exact_mut(4).enumerate() {
            dst[0] = o0r[l];
            dst[1] = o1r[l];
            dst[2] = o2r[l];
            dst[3] = o3r[l];
        }
        for (l, dst) in yi_out.chunks_exact_mut(4).enumerate() {
            dst[0] = o0i[l];
            dst[1] = o1i[l];
            dst[2] = o2i[l];
            dst[3] = o3i[l];
        }
    }
    for (k, w) in (n16..).zip(w_tail.iter()) {
        let (ar, ai, br, bi) = (r0[k] + r2[k], i0[k] + i2[k], r0[k] - r2[k], i0[k] - i2[k]);
        let (cr, ci, dr, di) = (r1[k] + r3[k], i1[k] + i3[k], r1[k] - r3[k], i1[k] - i3[k]);
        let (xr, xi, yr_, yi_, zr, zi) = (br + di, bi - dr, ar - cr, ai - ci, br - di, bi + dr);
        yr[4 * k..4 * k + 4].copy_from_slice(&[ar + cr, fma(xr, w[0], -xi * w[1]), fma(yr_, w[2], -yi_ * w[3]), fma(zr, w[4], -zi * w[5])]);
        yi[4 * k..4 * k + 4].copy_from_slice(&[ai + ci, fma(xr, w[1], xi * w[0]), fma(yr_, w[3], yi_ * w[2]), fma(zr, w[5], zi * w[4])]);
    }
}

/// Const-stride radix-4 pass (`STRIDE` in {4, 16, 64, 256}): enables clean 4-wide SIMD with zero remainder/bounds overhead.
fn pass4_const<const STRIDE: usize>(w: &[[f32; 6]], re: &[f32], im: &[f32], yr: &mut [f32], yi: &mut [f32]) {
    let quarter = w.len() * STRIDE;
    let (r0, r) = re.split_at(quarter);
    let (r1, r) = r.split_at(quarter);
    let (r2, r3) = r.split_at(quarter);
    let (i0, i) = im.split_at(quarter);
    let (i1, i) = i.split_at(quarter);
    let (i2, i3) = i.split_at(quarter);
    // Peel p == 0 (unit twiddles): eliminates `if p == 0` branch inside the main loop.
    if !w.is_empty() {
        let (yr0, yr_rest) = yr.split_at_mut(4 * STRIDE);
        let (yi0, yi_rest) = yi.split_at_mut(4 * STRIDE);
        let (a0, a) = yr0.split_at_mut(STRIDE);
        let (a1, a) = a.split_at_mut(STRIDE);
        let (a2, a3) = a.split_at_mut(STRIDE);
        let (b0, b) = yi0.split_at_mut(STRIDE);
        let (b1, b) = b.split_at_mut(STRIDE);
        let (b2, b3) = b.split_at_mut(STRIDE);
        let (sr0, rr0) = r0.split_at(STRIDE);
        let (sr1, rr1) = r1.split_at(STRIDE);
        let (sr2, rr2) = r2.split_at(STRIDE);
        let (sr3, rr3) = r3.split_at(STRIDE);
        let (si0, ri0) = i0.split_at(STRIDE);
        let (si1, ri1) = i1.split_at(STRIDE);
        let (si2, ri2) = i2.split_at(STRIDE);
        let (si3, ri3) = i3.split_at(STRIDE);
        for k in 0..STRIDE {
            let (ar, ai, br, bi) = (sr0[k] + sr2[k], si0[k] + si2[k], sr0[k] - sr2[k], si0[k] - si2[k]);
            let (cr, ci, dr, di) = (sr1[k] + sr3[k], si1[k] + si3[k], sr1[k] - sr3[k], si1[k] - si3[k]);
            a0[k] = ar + cr;
            b0[k] = ai + ci;
            a1[k] = br + di;
            b1[k] = bi - dr;
            a2[k] = ar - cr;
            b2[k] = ai - ci;
            a3[k] = br - di;
            b3[k] = bi + dr;
        }
        for (((((((((w, yr), yi), r0), r1), r2), r3), i0), i1), (i2, i3)) in w[1..]
            .iter()
            .zip(yr_rest.chunks_exact_mut(4 * STRIDE))
            .zip(yi_rest.chunks_exact_mut(4 * STRIDE))
            .zip(rr0.chunks_exact(STRIDE))
            .zip(rr1.chunks_exact(STRIDE))
            .zip(rr2.chunks_exact(STRIDE))
            .zip(rr3.chunks_exact(STRIDE))
            .zip(ri0.chunks_exact(STRIDE))
            .zip(ri1.chunks_exact(STRIDE))
            .zip(ri2.chunks_exact(STRIDE).zip(ri3.chunks_exact(STRIDE)))
        {
            let (a0, a) = yr.split_at_mut(STRIDE);
            let (a1, a) = a.split_at_mut(STRIDE);
            let (a2, a3) = a.split_at_mut(STRIDE);
            let (b0, b) = yi.split_at_mut(STRIDE);
            let (b1, b) = b.split_at_mut(STRIDE);
            let (b2, b3) = b.split_at_mut(STRIDE);
            let (w0, w1, w2, w3, w4, w5) = (w[0], w[1], w[2], w[3], w[4], w[5]);
            for k in 0..STRIDE {
                let (ar, ai, br, bi) = (r0[k] + r2[k], i0[k] + i2[k], r0[k] - r2[k], i0[k] - i2[k]);
                let (cr, ci, dr, di) = (r1[k] + r3[k], i1[k] + i3[k], r1[k] - r3[k], i1[k] - i3[k]);
                let (xr, xi, yr, yi, zr, zi) = (br + di, bi - dr, ar - cr, ai - ci, br - di, bi + dr);
                a0[k] = ar + cr;
                b0[k] = ai + ci;
                a1[k] = fma(xr, w0, -xi * w1);
                b1[k] = fma(xr, w1, xi * w0);
                a2[k] = fma(yr, w2, -yi * w3);
                b2[k] = fma(yr, w3, yi * w2);
                a3[k] = fma(zr, w4, -zi * w5);
                b3[k] = fma(zr, w5, zi * w4);
            }
        }
    }
}

/// One pass of radix 4 (`stride >= 4`): `w.len()` groups of `stride` butterflies with the same twiddles.
fn pass4(w: &[[f32; 6]], stride: usize, re: &[f32], im: &[f32], yr: &mut [f32], yi: &mut [f32]) {
    let quarter = w.len() * stride;
    let (r0, r) = re.split_at(quarter);
    let (r1, r) = r.split_at(quarter);
    let (r2, r3) = r.split_at(quarter);
    let (i0, i) = im.split_at(quarter);
    let (i1, i) = i.split_at(quarter);
    let (i2, i3) = i.split_at(quarter);
    for (p, ((w, yr), yi)) in w.iter().zip(yr.chunks_exact_mut(4 * stride)).zip(yi.chunks_exact_mut(4 * stride)).enumerate() {
        let (a0, a) = yr.split_at_mut(stride);
        let (a1, a) = a.split_at_mut(stride);
        let (a2, a3) = a.split_at_mut(stride);
        let (b0, b) = yi.split_at_mut(stride);
        let (b1, b) = b.split_at_mut(stride);
        let (b2, b3) = b.split_at_mut(stride);
        let from = p * stride;
        let (a3, b3) = (&mut a3[..stride], &mut b3[..stride]);
        let (r0, r1, r2, r3) = (&r0[from..][..stride], &r1[from..][..stride], &r2[from..][..stride], &r3[from..][..stride]);
        let (i0, i1, i2, i3) = (&i0[from..][..stride], &i1[from..][..stride], &i2[from..][..stride], &i3[from..][..stride]);
        if p == 0 {
            for k in 0..stride {
                let (ar, ai, br, bi) = (r0[k] + r2[k], i0[k] + i2[k], r0[k] - r2[k], i0[k] - i2[k]);
                let (cr, ci, dr, di) = (r1[k] + r3[k], i1[k] + i3[k], r1[k] - r3[k], i1[k] - i3[k]);
                a0[k] = ar + cr;
                b0[k] = ai + ci;
                a1[k] = br + di;
                b1[k] = bi - dr;
                a2[k] = ar - cr;
                b2[k] = ai - ci;
                a3[k] = br - di;
                b3[k] = bi + dr;
            }
        } else {
            let (w0, w1, w2, w3, w4, w5) = (w[0], w[1], w[2], w[3], w[4], w[5]);
            for k in 0..stride {
                let (ar, ai, br, bi) = (r0[k] + r2[k], i0[k] + i2[k], r0[k] - r2[k], i0[k] - i2[k]);
                let (cr, ci, dr, di) = (r1[k] + r3[k], i1[k] + i3[k], r1[k] - r3[k], i1[k] - i3[k]);
                let (xr, xi, yr, yi, zr, zi) = (br + di, bi - dr, ar - cr, ai - ci, br - di, bi + dr);
                a0[k] = ar + cr;
                b0[k] = ai + ci;
                a1[k] = fma(xr, w0, -xi * w1);
                b1[k] = fma(xr, w1, xi * w0);
                a2[k] = fma(yr, w2, -yi * w3);
                b2[k] = fma(yr, w3, yi * w2);
                a3[k] = fma(zr, w4, -zi * w5);
                b3[k] = fma(zr, w5, zi * w4);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_direct_transform() {
        for n in [16, 64, 128, 256] {
            let x: Vec<f32> = (0..n).map(|i| ((i * i * 7 + 3) % 31) as f32 - 15.0).collect();
            let y: Vec<f32> = (0..n).map(|i| ((i * 5 + 1) % 17) as f32 - 8.0).collect();
            let (mut re, mut im) = (x.clone(), y.clone());
            Fft::new(n).run(&mut re, &mut im);
            for k in 0..n {
                let (mut sr, mut si) = (0f64, 0f64);
                for i in 0..n {
                    let a = -2.0 * core::f64::consts::PI * (i * k) as f64 / n as f64;
                    sr += x[i] as f64 * a.cos() - y[i] as f64 * a.sin();
                    si += x[i] as f64 * a.sin() + y[i] as f64 * a.cos();
                }
                assert!((sr - re[k] as f64).abs() < 2e-2 && (si - im[k] as f64).abs() < 2e-2, "n={n} k={k}");
            }
        }
    }
}
