//! Power spectra, and the masking they cause, at one time-frequency resolution.

use crate::fft::{Fft, FftScratch};
pub use crate::math::db;
use crate::math::{self, Portable};
use crate::params::Params;
use alloc::vec;
use alloc::vec::Vec;

pub const CHANNELS: usize = 4; // L, R, M, S

pub fn bark(f: f32) -> f32 {
    // Traunmueller (1990)
    let z = 26.81 * f / (1960.0 + f) - 0.53;
    let z = if z < 2.0 { z + 0.15 * (2.0 - z) } else { z };
    if z > 20.1 { z + 0.22 * (z - 20.1) } else { z }
}

struct Partition {
    lo: usize,
    hi: usize, // exclusive
    z: f32,
    /// Range of bins over which flatness is measured.
    flat: (usize, usize),
    /// Range of whole partitions `[p0..p1)` contained inside `flat`, with their bin span `(bin_p0, bin_p1)`.
    flat_parts: (usize, usize),
    flat_bins: (usize, usize),
    trim: f32,
}

/// A scalefactor band: its first and last FFT bins with their shares, the full bins between them, and
/// the partitions with the number of bins that belong to the band.
struct Band {
    ends: [(usize, f32); 2],
    full: (usize, usize),
    partitions: Vec<(usize, f32)>,
    width: f32,
}

pub struct Analyzer {
    n: usize,
    fft: Fft,
    /// Half-size complex FFT + twiddles for real-to-complex mono spectrum (2x less FFT work in mono).
    fft_half: Fft,
    r2c_c: Vec<f32>,
    r2c_s: Vec<f32>,
    /// Non-zero window range `[win_start..win_end]` inside `0..n`, pre-scaled by 32768.0.
    win_start: usize,
    win_end: usize,
    window: Vec<f32>,
    win_even: Vec<f32>,
    win_odd: Vec<f32>,
    partitions: Vec<Partition>,
    /// `spread[j * partitions + k]`: masking at j caused by k, to the power `add_exp`.
    spread: Vec<f32>,
    /// Partitions whose masking at j matters.
    #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
    reach: Vec<(usize, usize)>,
    /// Trims included.
    norm: Vec<f32>,
    tone_offset: Vec<f32>,
    bands: Vec<Band>,
}

impl Analyzer {
    /// `lines`: number of MDCT lines that span the band from 0 to half the sample rate.
    pub fn new(n: usize, window_len: usize, width: f32, rate: f32, sfb: &[usize], lines: usize, p: &Params) -> Self {
        // the FFT of one channel takes samples in pairs, so the window must start at an even one
        let window_len = window_len.min(n) & !3;
        // Hann, scaled so that a full-scale sine has the same energy whatever the length,
        // pre-scaled by 32768.0 (exact power of 2) so unit-scale PCM needs no copy/multiply.
        let start = (n - window_len) / 2;
        let mut window = Vec::with_capacity(window_len);
        for i in 0..window_len {
            let a = core::f64::consts::PI * (i as f64 + 0.5) / window_len as f64;
            window.push(((math::sin(a) * math::sin(a) * 2.0 / window_len as f64) as f32) * 32768.0);
        }
        let hz = rate / n as f32;
        let half = n / 2;
        let z_of = |k: usize| bark(k as f32 * hz);
        let trims = [
            (1.0, p.trim0),
            (5.0, p.trim1),
            (9.0, p.trim2),
            (11.0, p.trim3),
            (13.0, p.trim4),
            (15.0, p.trim5),
            (17.0, p.trim6),
            (19.0, p.trim7),
            (21.0, p.trim8),
            (23.0, p.trim9),
        ];
        let trim_at = |z: f32| {
            let i = trims.partition_point(|t| t.0 < z).clamp(1, trims.len() - 1);
            let ((z0, t0), (z1, t1)) = (trims[i - 1], trims[i]);
            t0 + (t1 - t0) * ((z - z0) / (z1 - z0)).clamp(0.0, 1.0)
        };
        let mut partitions = Vec::new();
        let mut bin_partition = vec![0; half + 1];
        let mut lo = 0;
        while lo <= half {
            let mut hi = lo + 1;
            while hi <= half && z_of(hi) - z_of(lo) < width {
                hi += 1;
            }
            let z = 0.5 * (z_of(lo) + z_of(hi - 1));
            // at least eight bins, so that flatness means something
            let (mut a, mut b) = (lo, hi);
            while a > 0 && (z - z_of(a - 1) < p.flat_width || b - a < 5) {
                a -= 1;
            }
            while b <= half && (z_of(b) - z < p.flat_width || b - a < 9) {
                b += 1;
            }
            bin_partition[lo..hi].fill(partitions.len());
            partitions.push(Partition { lo, hi, z, flat: (a, b), flat_parts: (0, 0), flat_bins: (a, a), trim: db(trim_at(z)) });
            lo = hi;
        }
        let np = partitions.len();
        // Precompute whole-partition spans inside each flatness window so power sums reuse partition energies.
        for i in 0..np {
            let (a, b) = partitions[i].flat;
            let p0 = partitions.partition_point(|q| q.lo < a);
            let p1 = partitions.partition_point(|q| q.hi <= b);
            if p0 < p1 {
                let b0 = partitions[p0].lo;
                let b1 = partitions[p1 - 1].hi;
                partitions[i].flat_parts = (p0, p1);
                partitions[i].flat_bins = (b0, b1);
            } else {
                partitions[i].flat_parts = (0, 0);
                partitions[i].flat_bins = (b, b);
            }
        }
        let mut spread = vec![0.0; np * np];
        let mut norm = vec![0.0; np];
        #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
        let mut reach = Vec::with_capacity(np);
        for j in 0..np {
            for k in 0..np {
                let dz = partitions[j].z - partitions[k].z;
                let loss = if dz >= 0.0 { p.spread_up * dz } else { -p.spread_down * dz };
                spread[j * np + k] = db(-loss * p.add_exp);
            }
            #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
            let (lo_r, hi_r) = {
                let near = |k: &usize| spread[j * np + k] > 3e-4;
                ((0..np).find(near).unwrap_or(j), (0..np).rfind(near).unwrap_or(j) + 1)
            };
            #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
            reach.push((lo_r, hi_r));
            #[cfg(all(feature = "apple", target_vendor = "apple"))]
            let (lo_r, hi_r) = (0, np);
            let mut sum = 0.0;
            for k in lo_r..hi_r {
                sum += spread[j * np + k];
            }
            norm[j] = sum.p_pow(-p.spread_norm / p.add_exp) * partitions[j].trim;
        }
        let tone_offset = partitions.iter().map(|q| p.tone_offset + p.tone_slope * q.z).collect();
        let line_hz = 0.5 * rate / lines as f32;
        let bands = sfb
            .windows(2)
            .map(|w| {
                let (a, b) = (w[0] as f32 * line_hz / hz, w[1] as f32 * line_hz / hz);
                let share = |bin: usize| (b.min(bin as f32 + 0.5) - a.max(bin as f32 - 0.5)).max(0.0);
                let bins: Vec<usize> = (0..=half).filter(|&bin| share(bin) > 0.0).collect();
                let (first, last) = (bins[0], bins[bins.len() - 1]);
                let mut parts: Vec<(usize, f32)> = Vec::new();
                for &bin in &bins {
                    let q = bin_partition[bin];
                    if parts.last().is_none_or(|x| x.0 != q) {
                        parts.push((q, 0.0));
                    }
                    parts.last_mut().unwrap().1 += share(bin);
                }
                Band {
                    ends: [(first, share(first)), (last, if last > first { share(last) } else { 0.0 })],
                    full: (first + 1, last.max(first + 1)),
                    width: parts.iter().map(|p| p.1).sum(),
                    partitions: parts,
                }
            })
            .collect();
        let mut r2c_c = Vec::with_capacity(half / 2 + 1);
        let mut r2c_s = Vec::with_capacity(half / 2 + 1);
        for k in 0..=half / 2 {
            let a = -2.0 * core::f64::consts::PI * k as f64 / n as f64;
            r2c_c.push(math::cos(a) as f32);
            r2c_s.push(math::sin(a) as f32);
        }
        let win_even: Vec<f32> = window.iter().step_by(2).copied().collect();
        let win_odd: Vec<f32> = window.iter().skip(1).step_by(2).copied().collect();
        Analyzer {
            n,
            fft: Fft::new(n),
            fft_half: Fft::new(half),
            r2c_c,
            r2c_s,
            win_start: start,
            win_end: start + window_len,
            window,
            win_even,
            win_odd,
            partitions,
            spread,
            #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
            reach,
            tone_offset,
            norm,
            bands,
        }
    }

    pub fn partitions(&self) -> usize {
        self.partitions.len()
    }

    pub fn z(&self, partition: usize) -> f32 {
        self.partitions[partition].z
    }

    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    pub(crate) fn gpu_long_tables(
        &self,
        unmask: &[f32],
        side_trim: &[f32],
        long_to_short: &[usize],
    ) -> (Vec<crate::apple::PsyPartDesc>, &[f32], [crate::apple::PsyBandDesc; 22], Vec<crate::apple::PsyBandPart>) {
        let parts = self
            .partitions
            .iter()
            .enumerate()
            .map(|(i, q)| crate::apple::PsyPartDesc {
                lo: q.lo as u32,
                hi: q.hi as u32,
                flat_a: q.flat.0 as u32,
                flat_b: q.flat.1 as u32,
                tone_offset: self.tone_offset[i],
                norm: self.norm[i],
                unmask: unmask[i],
                side_trim: side_trim[i],
                long_to_short: long_to_short[i] as u32,
                _p0: 0,
                _p1: 0,
                _p2: 0,
            })
            .collect();
        let mut bparts = Vec::new();
        let bands = core::array::from_fn(|b| {
            let bd = &self.bands[b];
            let part_off = bparts.len() as u32;
            for &(pi, w) in &bd.partitions {
                bparts.push(crate::apple::PsyBandPart { part_idx: pi as u32, weight: w });
            }
            crate::apple::PsyBandDesc {
                full_lo: bd.full.0 as u32,
                full_hi: bd.full.1 as u32,
                e0_idx: bd.ends[0].0 as u32,
                e1_idx: bd.ends[1].0 as u32,
                e0_w: bd.ends[0].1,
                e1_w: bd.ends[1].1,
                width: bd.width,
                part_off,
                part_len: bd.partitions.len() as u32,
                _p0: 0,
            }
        });
        (parts, &self.spread, bands, bparts)
    }

    /// Power spectra of L, R, M and S around `centre`, written into `out`.
    /// Stereo shares one `N`-point complex FFT; mono packs even/odd samples into an `N/2`-point complex FFT.
    /// Input `l` and `r` are unit-scale `[-1, 1]` PCM.
    pub fn power_into<const HALF_P1: usize>(
        &self,
        l: &[f32],
        r: Option<&[f32]>,
        centre: usize,
        scratch: &mut FftScratch,
        out: &mut [[f32; HALF_P1]; CHANNELS],
    ) {
        let n = self.n;
        let half = n / 2;
        debug_assert!(HALF_P1 > half);
        let from = centre - half;
        let (ws, we) = (self.win_start, self.win_end);
        const EPS: f32 = 1e-9;

        if r.is_none() {
            // Real-to-complex FFT of size N via complex FFT of size M = N / 2.
            let m = half;
            let (ws2, we2) = (ws / 2, we / 2);
            debug_assert!(ws % 2 == 0 && we % 2 == 0);
            {
                let re = &mut scratch.re[..m];
                let im = &mut scratch.im[..m];
                re[..ws2].fill(0.0);
                im[..ws2].fill(0.0);
                re[we2..].fill(0.0);
                im[we2..].fill(0.0);
                let src = &l[from + ws..from + we];
                let mut re_dst = re[ws2..we2].chunks_exact_mut(4);
                let mut im_dst = im[ws2..we2].chunks_exact_mut(4);
                let mut we_it = self.win_even.chunks_exact(4);
                let mut wo_it = self.win_odd.chunks_exact(4);
                let mut s_it = src.chunks_exact(8);
                for ((((rd, id), wev), wod), s) in (&mut re_dst).zip(&mut im_dst).zip(&mut we_it).zip(&mut wo_it).zip(&mut s_it) {
                    rd[0] = wev[0] * s[0];
                    rd[1] = wev[1] * s[2];
                    rd[2] = wev[2] * s[4];
                    rd[3] = wev[3] * s[6];
                    id[0] = wod[0] * s[1];
                    id[1] = wod[1] * s[3];
                    id[2] = wod[2] * s[5];
                    id[3] = wod[3] * s[7];
                }
                let s_rem = s_it.remainder();
                for (((rd, id), (&wev, &wod)), pair) in re_dst
                    .into_remainder()
                    .iter_mut()
                    .zip(im_dst.into_remainder().iter_mut())
                    .zip(we_it.remainder().iter().zip(wo_it.remainder().iter()))
                    .zip(s_rem.chunks_exact(2))
                {
                    *rd = wev * pair[0];
                    *id = wod * pair[1];
                }
            }
            let (zr, zi) = self.fft_half.run_in_scratch(scratch);
            let o0 = &mut out[0][..half + 1];
            let dc = zr[0] + zi[0];
            let nyq = zr[0] - zi[0];
            o0[0] = dc * dc + EPS;
            o0[m] = nyq * nyq + EPS;
            let q = m / 2;
            o0[q] = zr[q] * zr[q] + zi[q] * zi[q] + EPS;
            let (rc, rs) = (&self.r2c_c, &self.r2c_s);
            let mut k = 1usize;
            while k + 4 <= q {
                let mk0 = m - k;
                let ar = [zr[k], zr[k + 1], zr[k + 2], zr[k + 3]];
                let ai = [zi[k], zi[k + 1], zi[k + 2], zi[k + 3]];
                let br = [zr[mk0], zr[mk0 - 1], zr[mk0 - 2], zr[mk0 - 3]];
                let bi = [zi[mk0], zi[mk0 - 1], zi[mk0 - 2], zi[mk0 - 3]];
                let cv = [rc[k], rc[k + 1], rc[k + 2], rc[k + 3]];
                let sv = [rs[k], rs[k + 1], rs[k + 2], rs[k + 3]];
                let mut plo = [0f32; 4];
                let mut phi = [0f32; 4];
                for l in 0..4 {
                    let er = 0.5 * (ar[l] + br[l]);
                    let ei = 0.5 * (ai[l] - bi[l]);
                    let or = 0.5 * (ai[l] + bi[l]);
                    let oi = 0.5 * (br[l] - ar[l]);
                    let tr = fma(cv[l], or, -(sv[l] * oi));
                    let ti = fma(cv[l], oi, sv[l] * or);
                    let xr = er + tr;
                    let xi = ei + ti;
                    let yr = er - tr;
                    let yi = ei - ti;
                    plo[l] = xr * xr + xi * xi + EPS;
                    phi[l] = yr * yr + yi * yi + EPS;
                }
                o0[k] = plo[0];
                o0[k + 1] = plo[1];
                o0[k + 2] = plo[2];
                o0[k + 3] = plo[3];
                o0[mk0] = phi[0];
                o0[mk0 - 1] = phi[1];
                o0[mk0 - 2] = phi[2];
                o0[mk0 - 3] = phi[3];
                k += 4;
            }
            while k < q {
                let mk = m - k;
                let (ar, ai) = (zr[k], zi[k]);
                let (br, bi) = (zr[mk], zi[mk]);
                let er = 0.5 * (ar + br);
                let ei = 0.5 * (ai - bi);
                let or = 0.5 * (ai + bi);
                let oi = 0.5 * (br - ar);
                let (c, s) = (rc[k], rs[k]);
                let tr = fma(c, or, -(s * oi));
                let ti = fma(c, oi, s * or);
                let xr = er + tr;
                let xi = ei + ti;
                let yr = er - tr;
                let yi = ei - ti;
                o0[k] = xr * xr + xi * xi + EPS;
                o0[mk] = yr * yr + yi * yi + EPS;
                k += 1;
            }
            return;
        }

        let r = r.unwrap();
        {
            let re = &mut scratch.re[..n];
            re[..ws].fill(0.0);
            re[we..].fill(0.0);
            for ((dst, &w), &x) in re[ws..we].iter_mut().zip(&self.window).zip(&l[from + ws..from + we]) {
                *dst = w * x;
            }
        }
        {
            let im = &mut scratch.im[..n];
            im[..ws].fill(0.0);
            im[we..].fill(0.0);
            for ((dst, &w), &x) in im[ws..we].iter_mut().zip(&self.window).zip(&r[from + ws..from + we]) {
                *dst = w * x;
            }
        }
        let (re, im) = self.fft.run_in_scratch(scratch);
        let [o0, o1, o2, o3] = out;
        let put_one = |k: usize, a: f32, b: f32, c: f32, d: f32, o0: &mut [f32], o1: &mut [f32], o2: &mut [f32], o3: &mut [f32]| {
            let (lr, li, rr, ri) = (0.5 * (a + c), 0.5 * (b - d), 0.5 * (b + d), 0.5 * (c - a));
            let (pl, pr) = (lr * lr + li * li, rr * rr + ri * ri);
            let cross = lr * rr + li * ri;
            o0[k] = pl + EPS;
            o1[k] = pr + EPS;
            o2[k] = (0.5 * (pl + pr) + cross).max(0.0) + EPS;
            o3[k] = (0.5 * (pl + pr) - cross).max(0.0) + EPS;
        };
        put_one(0, re[0], im[0], re[0], im[0], o0, o1, o2, o3);
        put_one(half, re[half], im[half], re[half], im[half], o0, o1, o2, o3);
        let m = half - 1;
        let m4 = m & !3;
        let fwd_re = &re[1..1 + m4];
        let fwd_im = &im[1..1 + m4];
        let rev_re = &re[n - m4..n];
        let rev_im = &im[n - m4..n];
        for (((((((a, b), cr), dr), d0), d1), d2), d3) in fwd_re
            .chunks_exact(4)
            .zip(fwd_im.chunks_exact(4))
            .zip(rev_re.rchunks_exact(4))
            .zip(rev_im.rchunks_exact(4))
            .zip(o0[1..1 + m4].chunks_exact_mut(4))
            .zip(o1[1..1 + m4].chunks_exact_mut(4))
            .zip(o2[1..1 + m4].chunks_exact_mut(4))
            .zip(o3[1..1 + m4].chunks_exact_mut(4))
        {
            let c = [cr[3], cr[2], cr[1], cr[0]];
            let d = [dr[3], dr[2], dr[1], dr[0]];
            for l in 0..4 {
                let lr = 0.5 * (a[l] + c[l]);
                let li = 0.5 * (b[l] - d[l]);
                let rr = 0.5 * (b[l] + d[l]);
                let ri = 0.5 * (c[l] - a[l]);
                let pl = lr * lr + li * li;
                let pr = rr * rr + ri * ri;
                let cross = lr * rr + li * ri;
                let half_sum = 0.5 * (pl + pr);
                d0[l] = pl + EPS;
                d1[l] = pr + EPS;
                d2[l] = (half_sum + cross).max(0.0) + EPS;
                d3[l] = (half_sum - cross).max(0.0) + EPS;
            }
        }
        for k in m4..m {
            let j = 1 + k;
            let r = n - 1 - k;
            put_one(j, re[j], im[j], re[r], im[r], o0, o1, o2, o3);
        }
    }

    /// Fast per-partition energy only (no flatness or spreading), used by `limit_pre_echo` on non-short granules.
    pub fn energy_into(&self, power: &[f32], out: &mut [f32]) {
        for (i, q) in self.partitions.iter().enumerate() {
            out[i] = sum(&power[q.lo..q.hi]);
        }
    }

    /// 4-channel fast per-partition energy only, used by `limit_pre_echo` on non-short stereo granules.
    pub fn energy_into_4ch<const HALF_P1: usize, const NP_MAX: usize>(
        &self,
        power: &[[f32; HALF_P1]; CHANNELS],
        out: &mut [[f32; NP_MAX]; CHANNELS],
    ) {
        for (i, q) in self.partitions.iter().enumerate() {
            for ch in 0..CHANNELS {
                out[ch][i] = sum(&power[ch][q.lo..q.hi]);
            }
        }
    }

    /// Masking threshold of a spectrum, per partition, written into `out[..self.partitions()]`.
    pub fn mask_into(&self, power: &[f32], p: &Params, scratch: &mut FftScratch, out: &mut [f32]) {
        let np = self.partitions.len();
        let nbins = power.len();
        let lpre = &mut scratch.log_pre1[..nbins + 1];
        // Pure SIMD map first (zero loop-carried dependency), then tight scalar prefix sum.
        {
            let dst = &mut lpre[1..];
            #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
            if nbins > 512 {
                for (d, s) in dst[..128].chunks_exact_mut(8).zip(power[..128].chunks_exact(8)) {
                    for k in 0..8 {
                        d[k] = fast_log2_pos(s[k]);
                    }
                }
                let mut k = 128;
                while k + 2 <= nbins {
                    let v = fast_log2_pos(power[k]);
                    dst[k] = v;
                    dst[k + 1] = v;
                    k += 2;
                }
                if k < nbins {
                    dst[k] = fast_log2_pos(power[k]);
                }
            } else {
                for (d, s) in dst.chunks_exact_mut(8).zip(power.chunks_exact(8)) {
                    for k in 0..8 {
                        d[k] = fast_log2_pos(s[k]);
                    }
                }
                let rem_start = nbins & !7;
                for k in rem_start..nbins {
                    dst[k] = fast_log2_pos(power[k]);
                }
            }
            #[cfg(all(feature = "apple", target_vendor = "apple"))]
            {
                for (d, s) in dst.chunks_exact_mut(8).zip(power.chunks_exact(8)) {
                    for k in 0..8 {
                        d[k] = fast_log2_pos(s[k]);
                    }
                }
                let rem_start = nbins & !7;
                for k in rem_start..nbins {
                    dst[k] = fast_log2_pos(power[k]);
                }
            }
        }
        lpre[0] = 0.0;
        let mut acc = 0.0f32;
        for v in &mut lpre[1..] {
            acc += *v;
            *v = acc;
        }
        let mut energy = [0f32; 128];
        for (i, q) in self.partitions.iter().enumerate() {
            energy[i] = sum(&power[q.lo..q.hi]);
        }
        let mut masker = [0f32; 128];
        let slope = 1.0 / (p.flat_hi - p.flat_lo).max(0.1);
        for (i, q) in self.partitions.iter().enumerate() {
            let (a, b) = q.flat;
            let count = 1.0 / (b - a) as f32;
            let (p0, p1) = q.flat_parts;
            let (b0, b1) = q.flat_bins;
            let mut psum = sum(&power[a..b0]) + sum(&power[b1..b]);
            for &pe in &energy[p0..p1] {
                psum += pe;
            }
            let ar = psum * count;
            let fl = (lpre[b] - lpre[a]) * count;
            let flat_db = 3.0103 * (fast_log2_pos(ar) - fl);
            let tone = ((flat_db - p.flat_lo) * slope).clamp(0.0, 1.0);
            let offset = tone * self.tone_offset[i] + (1.0 - tone) * p.noise_offset;
            masker[i] = fast_exp2(p.add_exp * (fast_log2_pos(energy[i]) - offset * 0.332_192_8));
        }
        let root = 1.0 / p.add_exp;
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        {
            let mut sum_out = [0f32; 128];
            crate::apple::spread_sgemm(&masker[..np], &self.spread, &mut sum_out[..np], 1, np);
            for (j, (t, &n)) in out[..np].iter_mut().zip(&self.norm).enumerate() {
                *t = fast_exp2(fast_log2(sum_out[j]) * root) * n;
            }
        }
        #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
        for (j, (t, &n)) in out[..np].iter_mut().zip(&self.norm).enumerate() {
            let (a, b) = self.reach[j];
            let v = dot(&self.spread[j * np + a..j * np + b], &masker[a..b]);
            *t = fast_exp2(fast_log2(v) * root) * n;
        }
    }

    /// 4-channel-parallel (L, R, M, S) masking threshold: computes all 4 channels in 4-wide SIMD
    /// while loading the spreading matrix only once and reusing `scratch.log_pre` with O(1) prefix sums.
    pub fn mask_into_4ch<const HALF_P1: usize, const NP_MAX: usize>(
        &self,
        power: &[[f32; HALF_P1]; CHANNELS],
        p: &Params,
        scratch: &mut FftScratch,
        out: &mut [[f32; NP_MAX]; CHANNELS],
    ) {
        let np = self.partitions.len();
        let nbins = self.n / 2 + 1;
        let lpre = &mut scratch.log_pre4[..nbins + 1];
        lpre[0] = [0.0; 4];
        let mut acc = [0.0f32; 4];
        let p0 = &power[0][..nbins];
        let p1 = &power[1][..nbins];
        let p2 = &power[2][..nbins];
        let p3 = &power[3][..nbins];
        let n4 = nbins & !3;
        #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
        let use_stride2 = nbins > 512;
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        let use_stride2 = false;
        if use_stride2 {
            let mut lbuf = [[0f32; 64]; 4];
            for base in (0..128).step_by(64) {
                let p_ch = [
                    &p0[base..base + 64],
                    &p1[base..base + 64],
                    &p2[base..base + 64],
                    &p3[base..base + 64],
                ];
                for ch in 0..4 {
                    for (d, s) in lbuf[ch].chunks_exact_mut(4).zip(p_ch[ch].chunks_exact(4)) {
                        for l in 0..4 {
                            d[l] = fast_log2_pos(s[l]);
                        }
                    }
                }
                for (k, dst) in lpre[base + 1..base + 65].iter_mut().enumerate() {
                    let row = [lbuf[0][k], lbuf[1][k], lbuf[2][k], lbuf[3][k]];
                    for ch in 0..4 {
                        acc[ch] += row[ch];
                    }
                    *dst = acc;
                }
            }
            let mut k = 128usize;
            while k + 2 <= nbins {
                let row = [
                    fast_log2_pos(p0[k]),
                    fast_log2_pos(p1[k]),
                    fast_log2_pos(p2[k]),
                    fast_log2_pos(p3[k]),
                ];
                for ch in 0..4 {
                    acc[ch] += row[ch];
                }
                lpre[k + 1] = acc;
                for ch in 0..4 {
                    acc[ch] += row[ch];
                }
                lpre[k + 2] = acc;
                k += 2;
            }
            if k < nbins {
                let row = [
                    fast_log2_pos(p0[k]),
                    fast_log2_pos(p1[k]),
                    fast_log2_pos(p2[k]),
                    fast_log2_pos(p3[k]),
                ];
                for ch in 0..4 {
                    acc[ch] += row[ch];
                }
                lpre[k + 1] = acc;
            }
        } else {
            let mut base = 0usize;
            let mut lbuf = [[0f32; 64]; 4];
            while base < n4 {
                let chunk = (n4 - base).min(64);
                let p_ch = [
                    &p0[base..base + chunk],
                    &p1[base..base + chunk],
                    &p2[base..base + chunk],
                    &p3[base..base + chunk],
                ];
                for ch in 0..4 {
                    for (d, s) in lbuf[ch][..chunk].chunks_exact_mut(4).zip(p_ch[ch].chunks_exact(4)) {
                        for l in 0..4 {
                            d[l] = fast_log2_pos(s[l]);
                        }
                    }
                }
                for (k, dst) in lpre[base + 1..base + 1 + chunk].iter_mut().enumerate() {
                    let row = [lbuf[0][k], lbuf[1][k], lbuf[2][k], lbuf[3][k]];
                    for ch in 0..4 {
                        acc[ch] += row[ch];
                    }
                    *dst = acc;
                }
                base += chunk;
            }
            for k in n4..nbins {
                let row = [
                    fast_log2_pos(p0[k]),
                    fast_log2_pos(p1[k]),
                    fast_log2_pos(p2[k]),
                    fast_log2_pos(p3[k]),
                ];
                for ch in 0..4 {
                    acc[ch] += row[ch];
                }
                lpre[k + 1] = acc;
            }
        }
        // Partition energies `[partition][4]` computed once (disjoint bins).
        let mut energy4 = [[0f32; 4]; 128];
        for (i, q) in self.partitions.iter().enumerate() {
            let mut en = [0f32; 4];
            for ch in 0..4 {
                en[ch] = sum(&power[ch][q.lo..q.hi]);
            }
            energy4[i] = en;
        }
        // Transposed `[partition][4]` so all 4 channels stay in one 128-bit SIMD vector.
        let mut masker4 = [[0f32; 4]; 128];
        let slope = 1.0 / (p.flat_hi - p.flat_lo).max(0.1);
        for (i, q) in self.partitions.iter().enumerate() {
            let (a, b) = q.flat;
            let count = 1.0 / (b - a) as f32;
            let (p0, p1) = q.flat_parts;
            let (b0, b1) = q.flat_bins;
            let mut psum = [0f32; 4];
            if a < b0 {
                for ch in 0..4 {
                    psum[ch] = sum(&power[ch][a..b0]);
                }
            }
            if b1 < b {
                for ch in 0..4 {
                    psum[ch] += sum(&power[ch][b1..b]);
                }
            }
            for pe in &energy4[p0..p1] {
                for ch in 0..4 {
                    psum[ch] += pe[ch];
                }
            }
            let en = energy4[i];
            let toff = self.tone_offset[i];
            let noff = p.noise_offset;
            let la = scratch.log_pre4[a];
            let lb = scratch.log_pre4[b];
            let mut m = [0f32; 4];
            for ch in 0..4 {
                let ar = psum[ch] * count;
                let fl = (lb[ch] - la[ch]) * count;
                let flat_db = 3.0103 * (fast_log2_pos(ar) - fl);
                let tone = ((flat_db - p.flat_lo) * slope).clamp(0.0, 1.0);
                let offset = tone * toff + (1.0 - tone) * noff;
                m[ch] = fast_exp2(p.add_exp * (fast_log2_pos(en[ch]) - offset * 0.332_192_8));
            }
            masker4[i] = m;
        }
        let root = 1.0 / p.add_exp;
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        {
            let mut m_flat = [0f32; 4 * 128];
            let mut o_flat = [0f32; 4 * 128];
            for i in 0..np {
                let m = masker4[i];
                m_flat[i] = m[0];
                m_flat[np + i] = m[1];
                m_flat[2 * np + i] = m[2];
                m_flat[3 * np + i] = m[3];
            }
            crate::apple::spread_sgemm(&m_flat[..4 * np], &self.spread, &mut o_flat[..4 * np], 4, np);
            for j in 0..np {
                let n = self.norm[j];
                for ch in 0..4 {
                    out[ch][j] = fast_exp2(fast_log2(o_flat[ch * np + j]) * root) * n;
                }
            }
        }
        #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
        {
            let mut spread4 = [[0f32; 4]; 128];
            for j in 0..np {
                let (a, b) = self.reach[j];
                let sp = &self.spread[j * np + a..j * np + b];
                let ms = &masker4[a..b];
                let mut s0 = [0f32; 4];
                let mut s1 = [0f32; 4];
                let mut s2 = [0f32; 4];
                let mut s3 = [0f32; 4];
                let sp4 = sp.chunks_exact(4);
                let ms4 = ms.chunks_exact(4);
                for (w, m) in sp4.remainder().iter().zip(ms4.remainder()) {
                    for ch in 0..4 {
                        s0[ch] = fma(*w, m[ch], s0[ch]);
                    }
                }
                for (w, m) in sp4.zip(ms4) {
                    let (w0, w1, w2, w3) = (w[0], w[1], w[2], w[3]);
                    let (m0, m1, m2, m3) = (m[0], m[1], m[2], m[3]);
                    for ch in 0..4 {
                        s0[ch] = fma(w0, m0[ch], s0[ch]);
                        s1[ch] = fma(w1, m1[ch], s1[ch]);
                        s2[ch] = fma(w2, m2[ch], s2[ch]);
                        s3[ch] = fma(w3, m3[ch], s3[ch]);
                    }
                }
                let mut v4 = [0f32; 4];
                for ch in 0..4 {
                    v4[ch] = (s0[ch] + s1[ch]) + (s2[ch] + s3[ch]);
                }
                spread4[j] = v4;
            }
            for (v, &n) in spread4[..np].iter_mut().zip(&self.norm) {
                let src = *v;
                let mut t4 = [0f32; 4];
                for ch in 0..4 {
                    t4[ch] = fast_exp2(fast_log2(src[ch]) * root) * n;
                }
                *v = t4;
            }
            for (j, t4) in spread4[..np].iter().enumerate() {
                out[0][j] = t4[0];
                out[1][j] = t4[1];
                out[2][j] = t4[2];
                out[3][j] = t4[3];
            }
        }
    }

    /// 4-channel-parallel `to_bands` for stereo (L, R, M, S): loads band metadata once and vectorizes math across 4 channels.
    pub fn to_bands_4ch<const HALF_P1: usize, const NP_MAX: usize>(
        &self,
        power: &[[f32; HALF_P1]; CHANNELS],
        threshold: &[[f32; NP_MAX]; CHANNELS],
        p: &Params,
        mut put: impl FnMut(usize, [f32; 4], [f32; 4]),
    ) {
        let exp = if p.band_exp.abs() < 1e-3 { 1e-3 } else { p.band_exp };
        let inv_exp = 1.0 / exp;
        let pivot = -p.smr_pivot * 0.332_192_8;
        let mut density = [[0f32; 4]; 128];
        for (i, q) in self.partitions.iter().enumerate() {
            let inv_w = 1.0 / (q.hi - q.lo) as f32;
            let th = [threshold[0][i], threshold[1][i], threshold[2][i], threshold[3][i]];
            let mut d = [0f32; 4];
            for ch in 0..4 {
                d[ch] = fast_exp2(exp * fast_log2_pos(th[ch] * inv_w + 1e-30));
            }
            density[i] = d;
        }
        let nb = self.bands.len();
        let mut e4 = [[0f32; 4]; 22];
        let mut t4 = [[0f32; 4]; 22];
        let mut a4 = [[0f32; 4]; 22];
        for (b, band) in self.bands.iter().enumerate() {
            let mut e = [0f32; 4];
            let (e0i, e0s) = band.ends[0];
            let (e1i, e1s) = band.ends[1];
            for ch in 0..4 {
                e[ch] = sum(&power[ch][band.full.0..band.full.1]) + power[ch][e0i] * e0s + power[ch][e1i] * e1s;
            }
            let mut t = [0f32; 4];
            for &(pi, s) in &band.partitions {
                let d = density[pi];
                for ch in 0..4 {
                    t[ch] = fma(d[ch], s, t[ch]);
                }
            }
            e4[b] = e;
            t4[b] = t;
        }
        for b in 0..nb {
            let w = self.bands[b].width;
            let inv_w = 1.0 / w;
            let e = e4[b];
            let t = t4[b];
            let mut allowed = [0f32; 4];
            for ch in 0..4 {
                let tv = w * fast_exp2(fast_log2(t[ch] * inv_w) * inv_exp);
                let ratio = fast_log2(tv / e[ch]);
                allowed[ch] = e[ch] * fast_exp2(pivot + (ratio - pivot) * p.smr_exp);
            }
            a4[b] = allowed;
        }
        for b in 0..nb {
            put(b, e4[b], a4[b]);
        }
    }

    /// Energy and threshold of the scalefactor bands.
    pub fn to_bands(&self, power: &[f32], threshold: &[f32], p: &Params, mut put: impl FnMut(usize, f32, f32)) {
        let exp = if p.band_exp.abs() < 1e-3 { 1e-3 } else { p.band_exp };
        let pivot = -p.smr_pivot * 0.332_192_8;
        let mut density = [0f32; 128];
        for ((d, q), &t) in density.iter_mut().zip(&self.partitions).zip(threshold) {
            *d = fast_exp2(exp * fast_log2(t / (q.hi - q.lo) as f32 + 1e-30));
        }
        for (b, band) in self.bands.iter().enumerate() {
            let e = sum(&power[band.full.0..band.full.1]) + band.ends.iter().map(|&(i, s)| power[i] * s).sum::<f32>();
            let t: f32 = band.partitions.iter().map(|&(i, s)| density[i] * s).sum();
            let w = band.width;
            let t = w * fast_exp2(fast_log2(t / w) / exp);
            let ratio = fast_log2(t / e);
            put(b, e, e * fast_exp2(pivot + (ratio - pivot) * p.smr_exp));
        }
    }
}

/// a * b + c, in two steps on purpose: not every processor can fuse them, and the output must not depend on that.
#[inline(always)]
pub fn fma(a: f32, b: f32, c: f32) -> f32 {
    a * b + c
}

/// Sum in eight lanes.
#[inline]
pub fn sum(x: &[f32]) -> f32 {
    if x.len() < 8 {
        return x.iter().sum();
    }
    let mut s = [0f32; 8];
    let c = x.chunks_exact(8);
    let rest: f32 = c.remainder().iter().sum();
    for c in c {
        for i in 0..8 {
            s[i] += c[i];
        }
    }
    s.iter().sum::<f32>() + rest
}

/// Scalar product in eight lanes.
#[inline]
pub fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let (c, d) = (x.chunks_exact(8), y.chunks_exact(8));
    let rest: f32 = c.remainder().iter().zip(d.remainder()).map(|(x, y)| x * y).sum();
    for (c, d) in c.zip(d) {
        for i in 0..8 {
            s[i] = fma(c[i], d[i], s[i]);
        }
    }
    s.iter().sum::<f32>() + rest
}

/// log2 with max error ~1.65e-5, for strictly positive normal numbers (`x >= 1e-37`), zero branches/divisions (pure SIMD).
#[inline(always)]
pub fn fast_log2_pos(x: f32) -> f32 {
    let bits = x.to_bits();
    let e = ((bits >> 23) as i32 - 127) as f32;
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000);
    // Degree-5 Chebyshev minimax fit of log2(1 + t) on [0, 1], Estrin form.
    let t = m - 1.0;
    let t2 = t * t;
    let t4 = t2 * t2;
    let p01 = 1.65e-5 + t * 1.441_492_4;
    let p23 = -0.706_486_4 + t * 0.409_470_3;
    let p45 = -0.187_488_6 + t * 0.043_005;
    e + (p01 + t2 * p23 + t4 * p45)
}

/// log2 with max error ~1.65e-5, safe for zero/tiny inputs.
#[inline(always)]
pub fn fast_log2(x: f32) -> f32 {
    fast_log2_pos(x.max(1e-37))
}

/// 2^x with a relative error below 1e-4, branchless & SIMD-friendly (no `floor32` call).
#[inline(always)]
pub fn fast_exp2(x: f32) -> f32 {
    let x = x.max(-126.0).min(126.0);
    // Shift into [0.0, 252.0] so truncation == floor and `floor(x) + 127 == k + 1`.
    let y = x + 126.0;
    let k = y as u32;
    let f = y - k as f32;
    let p = 1.0 + f * (core::f32::consts::LN_2 + f * (0.240_226_5 + f * (0.055_504_1 + f * (0.009_618_1 + f * 0.001_333_4))));
    f32::from_bits((k + 1) << 23) * p
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::SFB_LONG;

    #[test]
    fn fast_functions_are_accurate() {
        for i in 1..2000 {
            let x = 1.0137f32.powi(i - 1000);
            assert!((fast_log2(x) - x.log2()).abs() < 1e-3, "{x}");
            let y = (i as f32 - 1000.0) * 0.1;
            assert!((fast_exp2(y) / y.exp2() - 1.0).abs() < 1e-4, "{y}");
        }
    }

    #[test]
    fn mono_r2c_matches_stereo_power() {
        let p = Params::default();
        let a = Analyzer::new(2048, p.long_window as usize, 0.33, 44100.0, &SFB_LONG[0], 576, &p);
        let mut seed = 12345u32;
        let x: Vec<f32> = (0..2048)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 16) as f32 / 32768.0) - 1.0
            })
            .collect();
        let mut scratch = FftScratch::default();
        let mut mono = [[0f32; 1025]; CHANNELS];
        let mut stereo = [[0f32; 1025]; CHANNELS];
        a.power_into(&x, None, 1024, &mut scratch, &mut mono);
        a.power_into(&x, Some(&x), 1024, &mut scratch, &mut stereo);
        for k in 0..=1024 {
            let diff = (mono[0][k] - stereo[0][k]).abs();
            let scale = stereo[0][k].max(1.0);
            assert!(diff / scale < 1e-4, "bin {k}: mono={} stereo={}", mono[0][k], stereo[0][k]);
        }
    }
}
