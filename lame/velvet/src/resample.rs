//! Conversion between sample rates, with a windowed sinc for every position that occurs.

use crate::math;
use alloc::vec;
use alloc::vec::Vec;
use core::f64::consts::PI;

/// Rates that can be converted.
pub const RATES: [u32; 14] = [8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000, 176400, 192000];

/// Length of the filter in periods of the lower rate.
const LENGTH: f64 = 168.0;
/// Middle of the transition relative to the lower rate. What folds back lies above the reach of the encoder.
const CUTOFF: f64 = 0.490;
/// Shape of the Kaiser window: images are ~96 dB down.
const BETA: f64 = 9.6;
const LANES: usize = 8;

pub struct Resampler {
    /// Output samples per `down` input samples.
    up: usize,
    down: usize,
    /// Samples that the filter reaches to either side.
    half: usize,
    /// `2 * half` coefficients for each of the `up` positions between two input samples.
    filter: Vec<f32>,
    /// Input that is still needed, per channel, and the position of its first sample.
    held: Vec<Vec<f32>>,
    start: u64,
    /// Samples taken and given. Positions in the stream are 64 bits wide everywhere: 32 bits last for minutes only.
    taken: u64,
    given: u64,
}

/// Modified Bessel function of the first kind.
fn bessel(x: f64) -> f64 {
    let xx = x * x;
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..60 {
        term *= xx / (4 * k * k) as f64;
        let next = sum + term;
        if next == sum {
            break;
        }
        sum = next;
    }
    sum
}

impl Resampler {
    pub fn new(from: u32, to: u32, channels: usize) -> Self {
        let common = (1..=from.min(to)).rev().find(|d| from % d == 0 && to % d == 0).unwrap_or(1);
        let (up, down) = ((to / common) as usize, (from / common) as usize);
        let low = from.min(to) as f64 / from as f64; // the lower rate in units of the input's
        let half = math::ceil64(LENGTH / 2.0 / low) as usize;
        let half = half.next_multiple_of(LANES / 2);
        let mut filter = Vec::with_capacity(up * 2 * half);
        for phase in 0..up {
            let taps: Vec<f64> = (0..2 * half)
                .map(|j| {
                    let d = (j as f64 + 1.0 - half as f64) - phase as f64 / up as f64;
                    let x = d / half as f64;
                    let a = 2.0 * PI * CUTOFF * low * d;
                    let sinc = if a.abs() < 1e-9 { 1.0 } else { math::sin(a) / a };
                    sinc * bessel(BETA * math::sqrt64((1.0 - x * x).max(0.0)))
                })
                .collect();
            let sum: f64 = taps.iter().sum();
            filter.extend(taps.iter().map(|t| (t / sum) as f32));
        }
        // silence in front, as far as the filter reaches
        Resampler { up, down, half, filter, held: vec![vec![0.0; half]; channels], start: 0, taken: 0, given: 0 }
    }

    /// Number of input samples needed to produce roughly `out_samples` output samples.
    pub fn input_batch(&self, out_samples: usize) -> usize {
        (out_samples * self.down).div_ceil(self.up).max(out_samples)
    }

    /// Most output samples that only the end of the input brings out.
    pub fn tail(&self) -> usize {
        (self.half * self.up).div_ceil(self.down) + 1
    }

    /// Takes samples for a channel; `run` must follow when all channels have theirs.
    pub fn take(&mut self, channel: usize, pcm: impl Iterator<Item = f32>) {
        self.held[channel].extend(pcm);
    }

    /// Appends what can be computed so far to `out`. `last`: nothing follows.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn run(&mut self, last: bool, out: &mut [Vec<f32>]) {
        self.run_threads(last, 1, out);
    }

    /// Like `run`, parallelizing across `threads` when beneficial (bit-identical to `threads = 1`).
    pub fn run_threads(&mut self, last: bool, threads: usize, out: &mut [Vec<f32>]) {
        let (up, down) = (self.up, self.down);
        self.taken = self.start + (self.held[0].len() - self.half) as u64;
        let mut end = u64::MAX;
        if last {
            end = (self.taken * up as u64).div_ceil(down as u64);
            self.held.iter_mut().for_each(|x| x.resize(x.len() + self.half + 1, 0.0));
        }
        let have = self.start + self.held[0].len() as u64;
        let n = 2 * self.half;
        let first_of = |k: u64| first(k, up, down); // of the samples used; the held ones begin `half` earlier
        let until = (self.given..end).find(|&k| first_of(k) + n as u64 > have).unwrap_or(end);
        let count = until.saturating_sub(self.given) as usize;
        if count > 0 {
            let filter = &self.filter;
            let given = self.given;
            let start = self.start;
            if self.held.len() == 2 {
                // Phase-outer stereo path: keeps each phase's filter hot in L1D and processes up to 4 stereo outputs per filter load.
                let (xl, xr) = (&self.held[0], &self.held[1]);
                let (out_l, rest) = out.split_at_mut(1);
                let (out_l, out_r) = (&mut out_l[0], &mut rest[0]);
                let base = out_l.len();
                out_l.resize(base + count, 0.0);
                out_r.resize(base + count, 0.0);
                let dst_l = &mut out_l[base..];
                let dst_r = &mut out_r[base..];
                #[cfg(all(feature = "apple", target_vendor = "apple"))]
                if count >= 4096
                    && crate::apple::resample_stereo(xl, xr, filter, dst_l, dst_r, given as usize, start as usize, up, down, n)
                {
                    self.given = until;
                    let done = ((first_of(until) - start) as usize).min(self.held[0].len());
                    self.held.iter_mut().for_each(|x| drop(x.drain(..done)));
                    self.start += done as u64;
                    return;
                }
                #[cfg(feature = "std")]
                {
                    let nt = if threads > 1 && count * n >= 65_536 { threads.min(count / 128).max(1) } else { 1 };
                    if nt > 1 {
                        let part = count.div_ceil(nt);
                        std::thread::scope(|s| {
                            for (ti, (dl, dr)) in dst_l.chunks_mut(part).zip(dst_r.chunks_mut(part)).enumerate() {
                                let g0 = given + (ti * part) as u64;
                                s.spawn(move || resample_stereo_slice(xl, xr, filter, dl, dr, g0, start, up, down, n));
                            }
                        });
                    } else {
                        resample_stereo_slice(xl, xr, filter, dst_l, dst_r, given, start, up, down, n);
                    }
                }
                #[cfg(not(feature = "std"))]
                {
                    let _ = threads;
                    resample_stereo_slice(xl, xr, filter, dst_l, dst_r, given, start, up, down, n);
                }
            } else {
                for (x, out) in self.held.iter().zip(out) {
                    let base = out.len();
                    out.resize(base + count, 0.0);
                    let dst_s = &mut out[base..];
                    #[cfg(all(feature = "apple", target_vendor = "apple"))]
                    if count >= 4096
                        && crate::apple::resample_mono(x, filter, dst_s, given as usize, start as usize, up, down, n)
                    {
                        continue;
                    }
                    #[cfg(feature = "std")]
                    {
                        let nt = if threads > 1 && count * n >= 65_536 { threads.min(count / 128).max(1) } else { 1 };
                        if nt > 1 {
                            let part = count.div_ceil(nt);
                            std::thread::scope(|s| {
                                for (ti, ds) in dst_s.chunks_mut(part).enumerate() {
                                    let g0 = given + (ti * part) as u64;
                                    s.spawn(move || resample_mono_slice(x, filter, ds, g0, start, up, down, n));
                                }
                            });
                        } else {
                            resample_mono_slice(x, filter, dst_s, given, start, up, down, n);
                        }
                    }
                    #[cfg(not(feature = "std"))]
                    {
                        let _ = threads;
                        resample_mono_slice(x, filter, dst_s, given, start, up, down, n);
                    }
                }
            }
        }
        self.given = until;
        let done = ((first_of(until) - self.start) as usize).min(self.held[0].len());
        self.held.iter_mut().for_each(|x| drop(x.drain(..done)));
        self.start += done as u64;
    }
}

#[allow(clippy::too_many_arguments)]
fn resample_stereo_slice(
    xl: &[f32],
    xr: &[f32],
    filter: &[f32],
    dst_l: &mut [f32],
    dst_r: &mut [f32],
    given: u64,
    start: u64,
    up: usize,
    down: usize,
    n: usize,
) {
    let count = dst_l.len();
    for p_idx in 0..up.min(count) {
        let k0 = given + p_idx as u64;
        let filt = &filter[phase(k0, up, down) * n..][..n];
        let mut dst = p_idx;
        let mut off = (first(k0, up, down) - start) as usize;
        while dst + 3 * up < count {
            let (l0, r0, l1, r1, l2, r2, l3, r3) = dot2_x4(
                &xl[off..][..n],
                &xr[off..][..n],
                &xl[off + down..][..n],
                &xr[off + down..][..n],
                &xl[off + 2 * down..][..n],
                &xr[off + 2 * down..][..n],
                &xl[off + 3 * down..][..n],
                &xr[off + 3 * down..][..n],
                filt,
            );
            dst_l[dst] = l0;
            dst_r[dst] = r0;
            dst_l[dst + up] = l1;
            dst_r[dst + up] = r1;
            dst_l[dst + 2 * up] = l2;
            dst_r[dst + 2 * up] = r2;
            dst_l[dst + 3 * up] = l3;
            dst_r[dst + 3 * up] = r3;
            dst += 4 * up;
            off += 4 * down;
        }
        while dst + up < count {
            let (l0, r0, l1, r1) = dot2_x2(&xl[off..][..n], &xr[off..][..n], &xl[off + down..][..n], &xr[off + down..][..n], filt);
            dst_l[dst] = l0;
            dst_r[dst] = r0;
            dst_l[dst + up] = l1;
            dst_r[dst + up] = r1;
            dst += 2 * up;
            off += 2 * down;
        }
        while dst < count {
            let (vl, vr) = dot2(&xl[off..][..n], &xr[off..][..n], filt);
            dst_l[dst] = vl;
            dst_r[dst] = vr;
            dst += up;
            off += down;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resample_mono_slice(x: &[f32], filter: &[f32], dst_s: &mut [f32], given: u64, start: u64, up: usize, down: usize, n: usize) {
    let count = dst_s.len();
    for p_idx in 0..up.min(count) {
        let k0 = given + p_idx as u64;
        let filt = &filter[phase(k0, up, down) * n..][..n];
        let mut dst = p_idx;
        let mut off = (first(k0, up, down) - start) as usize;
        while dst + 7 * up < count {
            let (v0, v1, v2, v3, v4, v5, v6, v7) = dot_x8(
                &x[off..][..n],
                &x[off + down..][..n],
                &x[off + 2 * down..][..n],
                &x[off + 3 * down..][..n],
                &x[off + 4 * down..][..n],
                &x[off + 5 * down..][..n],
                &x[off + 6 * down..][..n],
                &x[off + 7 * down..][..n],
                filt,
            );
            dst_s[dst] = v0;
            dst_s[dst + up] = v1;
            dst_s[dst + 2 * up] = v2;
            dst_s[dst + 3 * up] = v3;
            dst_s[dst + 4 * up] = v4;
            dst_s[dst + 5 * up] = v5;
            dst_s[dst + 6 * up] = v6;
            dst_s[dst + 7 * up] = v7;
            dst += 8 * up;
            off += 8 * down;
        }
        while dst + 3 * up < count {
            let (v0, v1, v2, v3) = dot_x4(
                &x[off..][..n],
                &x[off + down..][..n],
                &x[off + 2 * down..][..n],
                &x[off + 3 * down..][..n],
                filt,
            );
            dst_s[dst] = v0;
            dst_s[dst + up] = v1;
            dst_s[dst + 2 * up] = v2;
            dst_s[dst + 3 * up] = v3;
            dst += 4 * up;
            off += 4 * down;
        }
        while dst < count {
            dst_s[dst] = dot(&x[off..][..n], filt);
            dst += up;
            off += down;
        }
    }
}

/// Position in the input of the sample after the one at or before output sample `k`.
fn first(k: u64, up: usize, down: usize) -> u64 {
    k * down as u64 / up as u64 + 1
}

/// Which of the `up` filters output sample `k` needs.
fn phase(k: u64, up: usize, down: usize) -> usize {
    (k * down as u64 % up as u64) as usize
}

/// In lanes, so that the order of the additions is the same on every processor.
fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut sum = [0.0f32; LANES];
    for (x, y) in x.chunks_exact(LANES).zip(y.chunks_exact(LANES)) {
        for ((s, x), y) in sum.iter_mut().zip(x).zip(y) {
            *s += x * y;
        }
    }
    sum.iter().sum()
}

/// Stereo dot product sharing a single filter load across both channels, bit-identical to two `dot` calls.
fn dot2(xl: &[f32], xr: &[f32], y: &[f32]) -> (f32, f32) {
    let mut sl = [0.0f32; LANES];
    let mut sr = [0.0f32; LANES];
    for ((xl, xr), y) in xl.chunks_exact(LANES).zip(xr.chunks_exact(LANES)).zip(y.chunks_exact(LANES)) {
        for i in 0..LANES {
            let f = y[i];
            sl[i] += xl[i] * f;
            sr[i] += xr[i] * f;
        }
    }
    (sl.iter().sum(), sr.iter().sum())
}

/// 8-output-sample mono dot product sharing one filter load (16 NEON accumulator regs), bit-identical to 8 `dot` calls.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn dot_x8(
    x0: &[f32],
    x1: &[f32],
    x2: &[f32],
    x3: &[f32],
    x4: &[f32],
    x5: &[f32],
    x6: &[f32],
    x7: &[f32],
    y: &[f32],
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let (mut s0, mut s1, mut s2, mut s3) = ([0.0f32; LANES], [0.0f32; LANES], [0.0f32; LANES], [0.0f32; LANES]);
    let (mut s4, mut s5, mut s6, mut s7) = ([0.0f32; LANES], [0.0f32; LANES], [0.0f32; LANES], [0.0f32; LANES]);
    for ((((((((a0, a1), a2), a3), a4), a5), a6), a7), f) in x0
        .chunks_exact(LANES)
        .zip(x1.chunks_exact(LANES))
        .zip(x2.chunks_exact(LANES))
        .zip(x3.chunks_exact(LANES))
        .zip(x4.chunks_exact(LANES))
        .zip(x5.chunks_exact(LANES))
        .zip(x6.chunks_exact(LANES))
        .zip(x7.chunks_exact(LANES))
        .zip(y.chunks_exact(LANES))
    {
        for i in 0..LANES {
            let fv = f[i];
            s0[i] += a0[i] * fv;
            s1[i] += a1[i] * fv;
            s2[i] += a2[i] * fv;
            s3[i] += a3[i] * fv;
            s4[i] += a4[i] * fv;
            s5[i] += a5[i] * fv;
            s6[i] += a6[i] * fv;
            s7[i] += a7[i] * fv;
        }
    }
    (
        s0.iter().sum(),
        s1.iter().sum(),
        s2.iter().sum(),
        s3.iter().sum(),
        s4.iter().sum(),
        s5.iter().sum(),
        s6.iter().sum(),
        s7.iter().sum(),
    )
}

/// 4-output-sample mono dot product sharing one filter load, bit-identical to 4 `dot` calls.
fn dot_x4(x0: &[f32], x1: &[f32], x2: &[f32], x3: &[f32], y: &[f32]) -> (f32, f32, f32, f32) {
    let (mut s0, mut s1, mut s2, mut s3) = ([0.0f32; LANES], [0.0f32; LANES], [0.0f32; LANES], [0.0f32; LANES]);
    for ((((a0, a1), a2), a3), f) in x0
        .chunks_exact(LANES)
        .zip(x1.chunks_exact(LANES))
        .zip(x2.chunks_exact(LANES))
        .zip(x3.chunks_exact(LANES))
        .zip(y.chunks_exact(LANES))
    {
        for i in 0..LANES {
            let fv = f[i];
            s0[i] += a0[i] * fv;
            s1[i] += a1[i] * fv;
            s2[i] += a2[i] * fv;
            s3[i] += a3[i] * fv;
        }
    }
    (s0.iter().sum(), s1.iter().sum(), s2.iter().sum(), s3.iter().sum())
}

/// 2-output-sample stereo dot product (4 streams = 8 NEON accumulator regs: zero stack spills), bit-identical to 2 `dot2` calls.
fn dot2_x2(l0: &[f32], r0: &[f32], l1: &[f32], r1: &[f32], y: &[f32]) -> (f32, f32, f32, f32) {
    let (mut sl0, mut sr0) = ([0.0f32; LANES], [0.0f32; LANES]);
    let (mut sl1, mut sr1) = ([0.0f32; LANES], [0.0f32; LANES]);
    for ((((al0, ar0), al1), ar1), f) in l0
        .chunks_exact(LANES)
        .zip(r0.chunks_exact(LANES))
        .zip(l1.chunks_exact(LANES))
        .zip(r1.chunks_exact(LANES))
        .zip(y.chunks_exact(LANES))
    {
        for i in 0..LANES {
            let fv = f[i];
            sl0[i] += al0[i] * fv;
            sr0[i] += ar0[i] * fv;
            sl1[i] += al1[i] * fv;
            sr1[i] += ar1[i] * fv;
        }
    }
    (sl0.iter().sum(), sr0.iter().sum(), sl1.iter().sum(), sr1.iter().sum())
}

/// 4-output-sample stereo dot product sharing one filter load across 8 streams, bit-identical to 4 `dot2` calls.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn dot2_x4(
    l0: &[f32],
    r0: &[f32],
    l1: &[f32],
    r1: &[f32],
    l2: &[f32],
    r2: &[f32],
    l3: &[f32],
    r3: &[f32],
    y: &[f32],
) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let (mut sl0, mut sr0) = ([0.0f32; LANES], [0.0f32; LANES]);
    let (mut sl1, mut sr1) = ([0.0f32; LANES], [0.0f32; LANES]);
    let (mut sl2, mut sr2) = ([0.0f32; LANES], [0.0f32; LANES]);
    let (mut sl3, mut sr3) = ([0.0f32; LANES], [0.0f32; LANES]);
    for ((((((((al0, ar0), al1), ar1), al2), ar2), al3), ar3), f) in l0
        .chunks_exact(LANES)
        .zip(r0.chunks_exact(LANES))
        .zip(l1.chunks_exact(LANES))
        .zip(r1.chunks_exact(LANES))
        .zip(l2.chunks_exact(LANES))
        .zip(r2.chunks_exact(LANES))
        .zip(l3.chunks_exact(LANES))
        .zip(r3.chunks_exact(LANES))
        .zip(y.chunks_exact(LANES))
    {
        for i in 0..LANES {
            let fv = f[i];
            sl0[i] += al0[i] * fv;
            sr0[i] += ar0[i] * fv;
            sl1[i] += al1[i] * fv;
            sr1[i] += ar1[i] * fv;
            sl2[i] += al2[i] * fv;
            sr2[i] += ar2[i] * fv;
            sl3[i] += al3[i] * fv;
            sr3[i] += ar3[i] * fv;
        }
    }
    (
        sl0.iter().sum(),
        sr0.iter().sum(),
        sl1.iter().sum(),
        sr1.iter().sum(),
        sl2.iter().sum(),
        sr2.iter().sum(),
        sl3.iter().sum(),
        sr3.iter().sum(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f64, rate: u32, n: usize) -> Vec<f32> {
        (0..n).map(|i| (0.5 * math::sin(2.0 * PI * hz * i as f64 / rate as f64)) as f32).collect()
    }

    fn convert(x: &[f32], from: u32, to: u32, piece: usize) -> Vec<f32> {
        let mut r = Resampler::new(from, to, 1);
        let mut out = vec![Vec::new()];
        for x in x.chunks(piece) {
            r.take(0, x.iter().copied());
            r.run(false, &mut out);
        }
        r.run(true, &mut out);
        out.remove(0)
    }

    #[test]
    fn tones_keep_their_phase_or_vanish() {
        for from in RATES {
            for to in [32000, 44100, 48000] {
                let low = from.min(to) as f64;
                let n = from as usize / 2;
                for hz in [0.03 * low, 0.25 * low, 0.47 * low] {
                    let y = convert(&tone(hz, from, n), from, to, 1000);
                    assert_eq!(y.len() as u64, (n as u64 * to as u64).div_ceil(from as u64));
                    let edge = 200 * to as usize / low as usize;
                    let error = y.iter().zip(tone(hz, to, y.len())).map(|(a, b)| (a - b).abs()).collect::<Vec<_>>();
                    let worst = error[edge..y.len() - edge].iter().fold(0.0f32, |a, &b| a.max(b));
                    assert!(worst < 3e-5, "{from} to {to}, {hz} Hz: off by {worst}");
                }
                if to < from {
                    let y = convert(&tone(0.51 * low, from, n), from, to, 1000);
                    assert!(y[400..y.len() - 400].iter().all(|v| v.abs() < 3e-5));
                }
            }
        }
    }

    #[test]
    fn pieces_do_not_matter() {
        let x = tone(997.0, 44100, 20000);
        let whole = convert(&x, 44100, 32000, 20000);
        for piece in [1, 7, 576, 4099] {
            assert!(convert(&x, 44100, 32000, piece) == whole);
        }
        assert_eq!(convert(&[], 44100, 32000, 1).len(), 0);
        assert_eq!(convert(&[0.1], 44100, 32000, 1).len(), 1);
    }

    #[test]
    fn positions_beyond_32_bits() {
        // 192 to 44.1 kHz: `k * down` passed 2^32 after 152 seconds
        assert_eq!(first(6_710_887, 147, 640), 29_217_468);
        assert_eq!(phase(6_710_887, 147, 640), 31);
        assert_eq!(first(1 << 40, 147, 640), 4_786_989_399_842);
        assert_eq!(phase(1 << 40, 147, 640), 13);
        // A stream that is whole periods further on gives the same samples.
        let x = tone(997.0, 48000, 30000);
        for (from, to) in [(48000, 44100), (44100, 48000), (192000, 44100), (8000, 32000)] {
            let whole = convert(&x, from, to, 4099);
            let mut r = Resampler::new(from, to, 1);
            let periods = 1u64 << 34;
            (r.start, r.given) = (periods * r.down as u64, periods * r.up as u64);
            let mut out = vec![Vec::new()];
            for x in x.chunks(4099) {
                r.take(0, x.iter().copied());
                r.run(false, &mut out);
            }
            r.run(true, &mut out);
            assert!(out[0] == whole, "{from} to {to}");
            assert_eq!(r.taken, periods * r.down as u64 + 30000);
        }
    }
}
