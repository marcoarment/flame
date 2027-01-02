//! What a listener can hear: block types, and the noise that each band may have.

use crate::fft::PsyScratch;
use crate::filterbank::Block;
use crate::math::{self, Portable};
use crate::params::Params;
use crate::spectrum::{db, dot, fast_exp2, fast_log2, Analyzer, CHANNELS};
use crate::tables::{SFB_LONG, SFB_SHORT};
use alloc::boxed::Box;
use alloc::vec::Vec;

const LONG: usize = 2048;
const SHORT: usize = 512;
const GRANULE: usize = 576;
/// Resolution of the envelope used to find attacks.
const STEP: usize = 64;
/// Samples that `short` and `long` look at, before and from the centre of a granule on.
pub const SHORT_REACH: (usize, usize) = (960, 512);
pub const LONG_REACH: (usize, usize) = (LONG / 2, LONG / 2);

const MAX_SHORT_PARTS: usize = 44;
const MAX_LONG_PARTS: usize = 96;

type ShortGrid = [[[f32; MAX_SHORT_PARTS]; CHANNELS]; 3];

/// Per-partition energies (for `limit_pre_echo`) and optional full short masks (only near `Block::Short` granules).
pub struct Windows {
    energy: ShortGrid,
    mask: Option<Box<ShortGrid>>,
    /// Does the sound rise suddenly?
    pub attack: bool,
}

/// Energies and allowed noise of a granule: L, R, M and S, by band.
#[derive(Clone)]
pub struct Granule {
    pub energy_long: [[f32; 22]; CHANNELS],
    pub allowed_long: [[f32; 22]; CHANNELS],
    pub energy_short: [[[f32; 3]; 13]; CHANNELS],
    pub allowed_short: [[[f32; 3]; 13]; CHANNELS],
    /// Energy by the sensitivity of the ear, of the louder channel.
    pub loud: f32,
}

/// Everything here depends on nearby samples only, so granules can be analysed in any order.
pub struct Model {
    p: Params,
    stereo: bool,
    pulse_protection: f32,
    long: Analyzer,
    short: Analyzer,
    /// Partition of the short analysis nearest to each long one.
    long_to_short: Vec<usize>,
    unmask: [Vec<f32>; 2],
    side_trim: [Vec<f32>; 2],
    loud_weight: Vec<f32>,
    pre_decay: f32,
    pre_limit: f32,
    ms_cap: f32,
    side_cap: f32,
}

/// What does depend on the past.
pub struct State {
    block: Block,
    level: f32,
}

impl Default for State {
    fn default() -> Self {
        State { block: Block::Long, level: -30.0 }
    }
}

/// Threshold in quiet (dB SPL) at a frequency in kHz (Terhardt 1979).
pub fn quiet_db(k: f32) -> f32 {
    3.64 * k.p_pow(-0.8) - 6.5 * math::exp((-0.6 * (k - 3.3) * (k - 3.3)) as f64) as f32 + 1e-3 * (k * k) * (k * k)
}

/// Ear sensitivity as a power weight: the inverse of the threshold in quiet (Terhardt 1979), limited.
fn sensitivity(f: f32) -> f32 {
    let k = f.max(20.0) / 1000.0;
    let quiet = quiet_db(k);
    db(-(quiet + 5.0).clamp(0.0, 80.0))
}

impl Model {
    /// `rate`: index of the sample rate; `kbps`: bitrate of all channels.
    pub fn new(rate: usize, hz: f32, channels: usize, kbps: f32, abr: bool) -> Self {
        let p = Params::for_rate(rate);
        // bits per sample, against those of 128 kbps in stereo at 44.1 kHz
        let p = p.at((kbps * 1000.0 / (channels as f32 * hz * 1.45)).p_log2());
        let long = Analyzer::new(LONG, p.long_window as usize, 0.33, hz, &SFB_LONG[rate], 576, &p);
        let short = Analyzer::new(SHORT, 384, 0.7, hz, &SFB_SHORT[rate], 192, &p);
        debug_assert!(long.partitions() <= MAX_LONG_PARTS && short.partitions() <= MAX_SHORT_PARTS);
        let long_to_short = (0..long.partitions())
            .map(|i| {
                let d = |j: usize| (short.z(j) - long.z(i)).abs();
                (0..short.partitions()).min_by(|&a, &b| d(a).total_cmp(&d(b))).unwrap_or(0)
            })
            .collect();
        let unmask = [&long, &short].map(|a| {
            (0..a.partitions())
                .map(|i| {
                    let x = (a.z(i) / p.bmld_end).clamp(0.0, 1.0);
                    db(-p.bmld * 0.5 * (1.0 + math::cos(core::f64::consts::PI * x as f64) as f32))
                })
                .collect()
        });
        let side_trim = [&long, &short].map(|a| {
            (0..a.partitions())
                .map(|i| db(p.side_trim_lo + (p.side_trim_hi - p.side_trim_lo) * ((a.z(i) - 10.0) / 8.0).clamp(0.0, 1.0)))
                .collect()
        });
        let bin = hz / LONG as f32;
        // a sine at full scale has a power of 32768^2 in the peak bin and half of that again beside it
        let loud_weight = (0..=LONG / 2).map(|k| sensitivity(k as f32 * bin) / (1.5 * 32768.0 * 32768.0)).collect();
        // A tighter threshold can starve quieter bands at low rates and perturb ABR allocation.
        // Fade in only as the nominal budget approaches 128 kbps stereo at 44.1 kHz.
        let bits = kbps * 1000.0 / (channels as f32 * hz);
        let pulse_protection = if abr { 0.0 } else { ((bits - 1.25) / 0.20).clamp(0.0, 1.0) };
        let pre_decay = db(-p.post_decay);
        let pre_limit = db(-p.pre_limit);
        let ms_cap = db(p.ms_cap);
        let side_cap = db(p.side_cap);
        Model { stereo: channels == 2, pulse_protection, long, short, long_to_short, unmask, side_trim, loud_weight, pre_decay, pre_limit, ms_cap, side_cap, p }
    }

    /// Channels to analyse: L, or L, R, M and S.
    fn active(&self) -> usize {
        if self.stereo { CHANNELS } else { 1 }
    }

    /// Detect whether a granule contains an attack/pulse. Input starts `SHORT_REACH.0` before centre.
    pub fn detect_attack(&self, l: &[f32], r: Option<&[f32]>) -> bool {
        [Some(l), r].into_iter().flatten().any(|x| attack(x, SHORT_REACH.0 + self.p.attack_shift as usize, &self.p))
    }

    /// The short windows of a granule. The samples start `SHORT_REACH.0` before its centre, unit scale `[-1, 1]`.
    /// Always computes fast partition energies for `limit_pre_echo`; full short masks are computed only when `exact_mask` is true.
    pub fn short(&self, l: &[f32], r: Option<&[f32]>, exact_mask: bool, attack: bool, scratch: &mut PsyScratch) -> Windows {
        let mut energy: ShortGrid = [[[0f32; MAX_SHORT_PARTS]; CHANNELS]; 3];
        let mut mask = exact_mask.then(|| Box::new([[[0f32; MAX_SHORT_PARTS]; CHANNELS]; 3]));
        for (w, en) in energy.iter_mut().enumerate() {
            self.short.power_into(l, r, SHORT_REACH.0 + 192 * w - 192, &mut scratch.fft, &mut scratch.power_short);
            if self.stereo {
                self.short.energy_into_4ch(&scratch.power_short, en);
                if let Some(ref mut mk) = mask {
                    self.short.mask_into_4ch(&scratch.power_short, &self.p, &mut scratch.fft, &mut mk[w]);
                }
            } else {
                self.short.energy_into(&scratch.power_short[0], &mut en[0]);
                if let Some(ref mut mk) = mask {
                    self.short.mask_into(&scratch.power_short[0], &self.p, &mut scratch.fft, &mut mk[w][0]);
                }
            }
        }
        Windows { energy, mask, attack }
    }

    /// Energies and thresholds of a granule. The samples start `LONG_REACH.0` before its centre; `near`: the short
    /// windows of the granule before it, of itself, and of the one after it.
    pub fn granule(&self, l: &[f32], r: Option<&[f32]>, near: [&Windows; 3], need_short: bool, scratch: &mut PsyScratch) -> Granule {
        self.long.power_into(l, r, LONG_REACH.0, &mut scratch.fft, &mut scratch.power_long);
        let power = &scratch.power_long;
        let mut g = Granule {
            energy_long: [[0.0; 22]; CHANNELS],
            allowed_long: [[0.0; 22]; CHANNELS],
            energy_short: [[[0.0; 3]; 13]; CHANNELS],
            allowed_short: [[[0.0; 3]; 13]; CHANNELS],
            loud: power[..if self.stereo { 2 } else { 1 }].iter().map(|x| dot(x, &self.loud_weight)).fold(0.0, f32::max),
        };
        let long_np = self.long.partitions();
        let mut long = [[0f32; MAX_LONG_PARTS]; CHANNELS];
        if self.stereo {
            self.long.mask_into_4ch(&scratch.power_long, &self.p, &mut scratch.fft, &mut long);
            self.limit_pre_echo_4ch(near, &mut long);
            stereo(&mut long, &self.unmask[0], &self.side_trim[0], self.ms_cap, self.side_cap);
            self.long.to_bands_4ch(&scratch.power_long, &long, &self.p, |b, e, t| {
                for ch in 0..CHANNELS {
                    g.energy_long[ch][b] = e[ch];
                    g.allowed_long[ch][b] = t[ch];
                }
            });
        } else {
            self.long.mask_into(&scratch.power_long[0], &self.p, &mut scratch.fft, &mut long[0]);
            self.limit_pre_echo(0, near, &mut long[0][..long_np]);
            self.long.to_bands(&scratch.power_long[0], &long[0][..long_np], &self.p, |b, e, t| {
                g.energy_long[0][b] = e;
                g.allowed_long[0][b] = t;
            });
        }
        if !need_short {
            return g;
        }
        self.fill_short_bands(l, r, near, &mut g, scratch);
        g
    }

    fn fill_short_bands(&self, l: &[f32], r: Option<&[f32]>, near: [&Windows; 3], g: &mut Granule, scratch: &mut PsyScratch) {
        let active = self.active();
        let short_np = self.short.partitions();
        let (post, pre) = (db(-self.p.short_post), db(-self.p.short_pre));
        let mut m = [[0f32; MAX_SHORT_PARTS]; CHANNELS];
        let mut held = [0f32; MAX_SHORT_PARTS];
        let (depth, rise) = if self.pulse_protection > 0.0 { pulse_gaps(l, r) } else { (0.0, [0.0; 3]) };
        let depth = depth * self.pulse_protection;
        let strength = self.p.short_strength + 0.06 * depth;
        for w in 0..3 {
            // Reduce the noise budget by at most 2.88 dB at a steep onset following a gap.
            let factor = if depth > 0.0 && rise[w] > 0.0 { db(-0.12 * depth * rise[w]) } else { 1.0 };
            // Recompute short power directly from `l, r` (LONG_REACH = 1024 covers centre +- 448).
            self.short.power_into(l, r, LONG_REACH.0 + 192 * w - 192, &mut scratch.fft, &mut scratch.power_short);
            for ch in 0..active {
                let n0 = near[0].mask.as_deref().unwrap_or(&near[0].energy);
                let n1 = near[1].mask.as_deref().unwrap_or(&near[1].energy);
                let n2 = near[2].mask.as_deref().unwrap_or(&near[2].energy);
                let n_all = [n0, n1, n2];
                m[ch][..short_np].copy_from_slice(&n1[w][ch][..short_np]);
                // what came before masks for a while, and what comes next for a moment
                let window = |k: usize| &n_all[k / 3][k % 3][ch][..short_np];
                held[..short_np].copy_from_slice(window(0));
                for k in 1..w + 3 {
                    for (h, &x) in held[..short_np].iter_mut().zip(window(k)) {
                        *h = x.max(*h * post);
                    }
                }
                let last = window(w + 2);
                let next = window(w + 4);
                for j in 0..short_np {
                    let own = m[ch][j];
                    let mj = own.max(held[j] * post).max(next[j] * pre);
                    // its noise reaches into the windows beside it, where less may be allowed
                    let least = last[j].max(held[j] * post * post).min(next[j].max(own * post));
                    m[ch][j] = factor * mj * fast_exp2(strength * fast_log2((least / mj.max(1e-12)).clamp(1e-4, 1.0)));
                }
            }
            if self.stereo {
                stereo(&mut m, &self.unmask[1], &self.side_trim[1], self.ms_cap, self.side_cap);
                self.short.to_bands_4ch(&scratch.power_short, &m, &self.p, |b, e, t| {
                    for ch in 0..CHANNELS {
                        g.energy_short[ch][b][w] = e[ch];
                        g.allowed_short[ch][b][w] = t[ch];
                    }
                });
            } else {
                self.short.to_bands(&scratch.power_short[0], &m[0][..short_np], &self.p, |b, e, t| {
                    g.energy_short[0][b][w] = e;
                    g.allowed_short[0][b][w] = t;
                });
            }
        }
    }

    /// Batched Metal GPU long-psychoacoustics across `n_gr` granules; short-block granules use CPU `fill_short_bands`.
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    pub fn granules_batch_gpu<'a>(
        &self,
        n_gr: usize,
        mut slice: impl FnMut(usize) -> (&'a [f32], Option<&'a [f32]>),
        windows: &[Windows],
        need_short: &[bool],
    ) -> Option<Vec<Granule>> {
        if n_gr == 0 {
            return Some(Vec::new());
        }
        let active = self.active();
        let np = self.long.partitions();
        let short_np = self.short.partitions();
        let mut scratch = PsyScratch::default();
        let n_win_total = (n_gr + 2) * 3;
        let short_en_len = n_win_total * active * MAX_SHORT_PARTS;
        let (parts, spread, bands, bparts) = self.long.gpu_long_tables(&self.unmask[0], &self.side_trim[0], &self.long_to_short);
        let p = &self.p;
        let band_exp = if p.band_exp.abs() < 1e-3 { 1e-3 } else { p.band_exp };
        let u = crate::apple::PsyUniforms {
            n_granules: n_gr as u32,
            active: active as u32,
            np: np as u32,
            short_np: short_np as u32,
            flat_lo: p.flat_lo,
            flat_slope: 1.0 / (p.flat_hi - p.flat_lo).max(0.1),
            noise_offset: p.noise_offset,
            add_exp: p.add_exp,
            inv_add_exp: 1.0 / p.add_exp,
            post_decay: db(-p.post_decay),
            pre_strength: p.pre_strength,
            pre_limit: db(-p.pre_limit),
            ms_cap: db(p.ms_cap),
            side_cap: db(p.side_cap),
            band_exp,
            inv_band_exp: 1.0 / band_exp,
            smr_pivot: -p.smr_pivot * 0.332_192_8,
            smr_exp: p.smr_exp,
            _p0: 0,
            _p1: 0,
        };
        let mut stage = crate::apple::PsyStage::acquire(n_gr, active, short_en_len)?;
        {
            let (power, short_energy) = stage.buffers_mut();
            for g in 0..n_gr {
                let (l, r) = slice(g);
                self.long.power_into(l, r, LONG_REACH.0, &mut scratch.fft, &mut scratch.power_long);
                for (ch, pw) in scratch.power_long.iter().enumerate().take(active) {
                    let off = (g * active + ch) * 1025;
                    power[off..off + 1025].copy_from_slice(pw);
                }
            }
            for (k, w) in windows[..n_gr + 2].iter().enumerate() {
                for (sub, wsub) in w.energy.iter().enumerate() {
                    let w_idx = 3 * k + sub;
                    for (ch, wen) in wsub.iter().enumerate().take(active) {
                        let off = (w_idx * active + ch) * MAX_SHORT_PARTS;
                        short_energy[off..off + short_np].copy_from_slice(&wen[..short_np]);
                    }
                }
            }
        }
        let (out_energy, out_allowed, out_loud) = stage.run(&parts, spread, &bands, &bparts, &self.loud_weight, &u)?;
        let mut out = Vec::with_capacity(n_gr);
        for g in 0..n_gr {
            let mut gr = Granule {
                energy_long: [[0.0; 22]; CHANNELS],
                allowed_long: [[0.0; 22]; CHANNELS],
                energy_short: [[[0.0; 3]; 13]; CHANNELS],
                allowed_short: [[[0.0; 3]; 13]; CHANNELS],
                loud: out_loud[g],
            };
            for ch in 0..active {
                let off = (g * active + ch) * 22;
                gr.energy_long[ch].copy_from_slice(&out_energy[off..off + 22]);
                gr.allowed_long[ch].copy_from_slice(&out_allowed[off..off + 22]);
            }
            if need_short[g] {
                let (l, r) = slice(g);
                self.fill_short_bands(l, r, [&windows[g], &windows[g + 1], &windows[g + 2]], &mut gr, &mut scratch);
            }
            out.push(gr);
        }
        Some(out)
    }

    /// Noise spreads evenly over a long window. Where a part of the window masks less than the
    /// average, also after forward masking from what came before, the threshold drops.
    /// 4-channel-parallel `limit_pre_echo` for stereo (L, R, M, S).
    fn limit_pre_echo_4ch(&self, near: [&Windows; 3], threshold: &mut [[f32; MAX_LONG_PARTS]; CHANNELS]) {
        let decay = self.pre_decay;
        let limit = self.pre_limit;
        let strength = self.p.pre_strength;
        let short_np = self.short.partitions();
        let mut drop = [[1f32; 4]; MAX_SHORT_PARTS];
        let e0 = &near[0].energy[1];
        let e1 = &near[0].energy[2];
        let e2 = &near[1].energy[0];
        let e3 = &near[1].energy[1];
        let e4 = &near[1].energy[2];
        let e5 = &near[2].energy[0];
        for (j, dst) in drop.iter_mut().enumerate().take(short_np) {
            let mut held = [e0[0][j], e0[1][j], e0[2][j], e0[3][j]];
            let mut least = [f32::MAX; 4];
            let mut sum = [0.0f32; 4];
            for e in [e1, e2, e3, e4, e5] {
                let x = [e[0][j], e[1][j], e[2][j], e[3][j]];
                for ch in 0..4 {
                    held[ch] = x[ch].max(held[ch] * decay);
                    least[ch] = least[ch].min(held[ch]);
                    sum[ch] += x[ch];
                }
            }
            let mut d = [0f32; 4];
            for ch in 0..4 {
                let x = (least[ch] / (0.2 * sum[ch]).max(1e-12)).clamp(1e-6, 1.0);
                d[ch] = fast_exp2(strength * fast_log2(x)).max(limit);
            }
            *dst = d;
        }
        for (i, &j) in self.long_to_short.iter().enumerate() {
            let d = drop[j];
            threshold[0][i] *= d[0];
            threshold[1][i] *= d[1];
            threshold[2][i] *= d[2];
            threshold[3][i] *= d[3];
        }
    }

    fn limit_pre_echo(&self, ch: usize, near: [&Windows; 3], threshold: &mut [f32]) {
        let windows = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 0)].map(|(g, w)| &near[g].energy[w][ch]);
        let decay = self.pre_decay;
        let limit = self.pre_limit;
        let mut drop = [1f32; MAX_SHORT_PARTS];
        for (j, d) in drop.iter_mut().enumerate().take(self.short.partitions()) {
            let t = windows.map(|m| m[j]);
            let (mut held, mut least, mut sum) = (t[0], f32::MAX, 0.0);
            for &x in &t[1..6] {
                held = x.max(held * decay);
                least = least.min(held);
                sum += x;
            }
            let x = (least / (0.2 * sum).max(1e-12)).clamp(1e-6, 1.0);
            *d = fast_exp2(self.p.pre_strength * fast_log2(x)).max(limit);
        }
        for (t, &j) in threshold.iter_mut().zip(&self.long_to_short) {
            *t *= drop[j];
        }
    }

    /// Block type of the next granule; `now` and `next`: attacks in it and in the one after it.
    pub fn block(&self, s: &mut State, now: bool, next: bool) -> Block {
        s.block = match (s.block, now, next) {
            (Block::Start, _, _) | (_, true, _) | (Block::Short, _, true) => Block::Short,
            (Block::Short, _, false) => Block::Stop,
            (_, _, true) => Block::Start,
            _ => Block::Long,
        };
        s.block
    }

    /// Factor on the threshold in quiet for the next frame, which drops in quiet passages.
    pub fn quiet(&self, s: &mut State, loud: f32) -> f32 {
        let level = 3.010_299_9 * loud.max(1e-10).p_log2();
        s.level = level.max(s.level - self.p.quiet_release).max(-60.0);
        db(((s.level - self.p.quiet_level) * self.p.quiet_slope).min(0.0)).max(1e-4)
    }
}

/// Noise in M or S reaches both ears. At low frequencies the ear hears noise whose interaural phase
/// differs from that of the masker, so M masks noise in S less there, and the other way round.
fn stereo<const N: usize>(m: &mut [[f32; N]; CHANNELS], unmask: &[f32], side_trim: &[f32], cap: f32, side_cap: f32) {
    for (j, (&u, &trim)) in unmask.iter().zip(side_trim).enumerate() {
        let least = m[0][j].min(m[1][j]) * cap;
        let (a, b) = (m[2][j], m[3][j]);
        m[2][j] = a.max(b * u).min(least);
        m[3][j] = b.max(a * u).min(least * side_cap) * trim;
    }
}

/// Depth of a dip surrounded by louder sound, and rises into the three short windows.
/// Only used for short blocks. Nine hops fit inside the existing long analysis buffer.
fn pulse_gaps(l: &[f32], r: Option<&[f32]>) -> (f32, [f32; 3]) {
    let mut energy = [1e-7f32; 9];
    for x in [Some(l), r].into_iter().flatten() {
        for (w, e) in energy.iter_mut().enumerate() {
            // First differences downweight sustained bass. Pool the two channels.
            // Each 128-sample slice is centred 12 samples after its short window centre.
            let from = LONG_REACH.0 - 4 * 192 + 192 * w + 12 - 64;
            let mut sum = [0.0; 4];
            for i in (from..from + 128).step_by(4) {
                for j in 0..4 {
                    let d = x[i + j] - x[i + j - 1];
                    sum[j] += d * d;
                }
            }
            *e += sum.iter().sum::<f32>();
        }
    }
    // A lone onset from silence is not a gap. The quieter of the two peaks limits protection.
    let mut deepest = 1.0f32;
    for i in 1..8 {
        let before = energy[..i].iter().copied().fold(0.0f32, f32::max);
        let after = energy[i + 1..].iter().copied().fold(0.0f32, f32::max);
        deepest = deepest.max(before.min(after) / energy[i]);
    }
    let depth = ((fast_log2(deepest) * 3.0103 - 14.0) / 12.0).clamp(0.0, 1.0);
    let rise = core::array::from_fn(|w| (fast_log2(energy[w + 3] / energy[w + 2]) * 3.0103 - 10.0).clamp(0.0, 24.0));
    (depth, rise)
}

/// Is there a sudden rise in the granule around `centre`? Input `x` is unit-scale `[-1, 1]`.
fn attack(x: &[f32], centre: usize, p: &Params) -> bool {
    const BLOCKS: usize = GRANULE / STEP;
    const PAST: usize = 9;
    let from = centre - GRANULE / 2 - PAST * STEP;
    let mut e = [0f32; BLOCKS + PAST];
    const SCALE: f32 = (32768.0 * 32768.0) / STEP as f32;
    for (i, e) in e.iter_mut().enumerate() {
        let s = from + i * STEP;
        let (a, b, c) = (&x[s - 2..][..STEP], &x[s - 1..][..STEP], &x[s..][..STEP]);
        let mut acc = [0f32; 4];
        for k in (0..STEP).step_by(4) {
            for l in 0..4 {
                let d = a[k + l] - 2.0 * b[k + l] + c[k + l];
                acc[l] += d * d;
            }
        }
        *e = (acc[0] + acc[1] + acc[2] + acc[3]) * SCALE;
    }
    let rise = db(p.attack_rise);
    let floor = db(p.attack_floor) * 32768.0 * 32768.0;
    // pulses so close together that none of them rises from silence
    let mean = e.iter().sum::<f32>() / e.len() as f32;
    let logs = e.iter().map(|&x| fast_log2(x + 1e-3 * mean + 1e-9)).sum::<f32>() / e.len() as f32;
    if mean > floor && mean > db(p.pulse) * fast_exp2(logs) {
        return true;
    }
    (PAST..e.len()).any(|i| {
        let past = &e[i - PAST..i];
        let mean = past.iter().sum::<f32>() / PAST as f32;
        // the last few blocks count on their own too: a rise that is already under way is no attack
        let recent = past[PAST - 2..].iter().sum::<f32>() * 0.5;
        e[i] > rise * mean.max(recent).max(floor / rise)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn pulse_protection_follows_the_budget_per_channel() {
        let amount = |channels, rate, abr| Model::new(0, 44100.0, channels, rate, abr).pulse_protection;
        assert_eq!(amount(2, 96.0, false), 0.0);
        let middle = amount(2, 112.0, false);
        assert!(middle > 0.0 && middle < 1.0);
        assert_eq!(amount(2, 128.0, false), 1.0);
        assert_eq!(amount(1, 64.0, false), 1.0);
        assert_eq!(amount(2, 192.0, true), 0.0);
    }

    #[test]
    fn pulse_protection_needs_sound_on_both_sides() {
        let mut x = [0.0; LONG];
        assert_eq!(pulse_gaps(&x, None).0, 0.0);
        let fill = |part: &mut [f32]| {
            for (i, v) in part.iter_mut().enumerate() {
                *v = if i % 2 == 0 { 0.25 } else { -0.25 };
            }
        };
        fill(&mut x[960..]);
        assert_eq!(pulse_gaps(&x, None).0, 0.0);
        fill(&mut x[..576]);
        let (depth, rise) = pulse_gaps(&x, None);
        assert_eq!(depth, 1.0);
        assert_eq!(rise, [0.0, 24.0, 0.0]);
        let mut steady = [0.0; LONG];
        fill(&mut steady);
        assert_eq!(pulse_gaps(&x, Some(&steady)).0, 0.0);
        assert_eq!(pulse_gaps(&steady, Some(&x)).0, 0.0);
    }

    /// Block types and granules of a signal.
    fn run(l: &[f32], r: Option<&[f32]>) -> Vec<(Block, Granule)> {
        let m = Model::new(0, 44100.0, 1 + r.is_some() as usize, 64.0, false);
        let mut s = State::default();
        let at = |g: usize| 2048 + g * GRANULE;
        let cut = |x: &[f32], g: usize, reach: (usize, usize)| x[at(g) - reach.0..at(g) + reach.1].to_vec();
        let n = (l.len() - 4096) / GRANULE;
        let mut scratch = PsyScratch::default();
        let mut w: Vec<Windows> = (0..n)
            .map(|g| {
                let lc = cut(l, g, SHORT_REACH);
                let rc = r.map(|r| cut(r, g, SHORT_REACH));
                let atk = m.detect_attack(&lc, rc.as_deref());
                m.short(&lc, rc.as_deref(), true, atk, &mut scratch)
            })
            .collect();
        // no short block without a start block before it
        w[1].attack = false;
        (1..n - 1)
            .map(|g| {
                let block = m.block(&mut s, w[g].attack, w[g + 1].attack);
                (block, m.granule(&cut(l, g, LONG_REACH), r.map(|r| cut(r, g, LONG_REACH)).as_deref(), [&w[g - 1], &w[g], &w[g + 1]], block == Block::Short, &mut scratch))
            })
            .collect()
    }

    fn noise(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        ((*seed >> 16) as f32 - 32768.0) / 32768.0
    }

    #[test]
    fn silence_and_loud_noise_stay_finite() {
        let mut seed = 1;
        let x: Vec<f32> = (0..1152 * 40).map(|i| if (i / 9000) % 2 == 0 { 0.0 } else { noise(&mut seed) }).collect();
        let zero = vec![0.0; x.len()];
        for (_, g) in run(&x, Some(&zero)).iter().chain(&run(&zero, None)) {
            for (e, t) in g.energy_long.iter().flatten().zip(g.allowed_long.iter().flatten()) {
                assert!(e.is_finite() && t.is_finite() && *t >= 0.0 && *t <= 1.5 * e.max(1e-3) + 1e9);
            }
            assert!(g.loud.is_finite());
        }
    }

    #[test]
    fn block_types_follow_the_state_diagram() {
        let mut seed = 7;
        let clicks: Vec<f32> =
            (0..1152 * 200).map(|i| if i % 3000 < 200 || i % 7919 < 80 { 1.0 } else { 0.002 } * noise(&mut seed)).collect();
        let mut last = Block::Long;
        let mut shorts = 0;
        for (t, _) in run(&clicks, None) {
            use Block::*;
            assert!(matches!((last, t), (Long | Stop, Long | Start) | (Start, Short) | (Short, Short | Stop)), "{last:?} -> {t:?}");
            shorts += (t == Short) as i32;
            last = t;
        }
        assert!(shorts > 20);
    }

    #[test]
    fn tone_masks_less_than_noise() {
        let tone: Vec<f32> = (0..1152 * 12).map(|i| (10000.0 / 32768.0) * (i as f32 * 0.1425).sin()).collect();
        let (block, g) = &run(&tone, None)[5];
        let b = 6; // 24..30 lines: about 1000 Hz
        assert!(g.allowed_long[0][b] / g.energy_long[0][b] < 0.1);
        assert_eq!(*block, Block::Long);
    }

    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    #[test]
    fn gpu_granules_match_cpu() {
        let mut seed = 123u32;
        let l: Vec<f32> = (0..1152 * 24).map(|_| noise(&mut seed)).collect();
        let r: Vec<f32> = (0..1152 * 24).map(|_| noise(&mut seed)).collect();
        for stereo in [false, true] {
            let m = Model::new(0, 44100.0, 1 + stereo as usize, 128.0, false);
            let at = |g: usize| 2048 + g * GRANULE;
            let n = (l.len() - 4096) / GRANULE;
            let mut scratch = PsyScratch::default();
            let w: Vec<Windows> = (0..n)
                .map(|g| {
                    let lc = &l[at(g) - SHORT_REACH.0..at(g) + SHORT_REACH.1];
                    let rc = stereo.then(|| &r[at(g) - SHORT_REACH.0..at(g) + SHORT_REACH.1]);
                    let atk = m.detect_attack(lc, rc);
                    m.short(lc, rc, true, atk, &mut scratch)
                })
                .collect();
            let ng = n - 2;
            let need_short = vec![false; ng];
            let gpu = m
                .granules_batch_gpu(
                    ng,
                    |i| {
                        let g = i + 1;
                        (&l[at(g) - LONG_REACH.0..at(g) + LONG_REACH.1], stereo.then(|| &r[at(g) - LONG_REACH.0..at(g) + LONG_REACH.1]))
                    },
                    &w,
                    &need_short,
                )
                .expect("metal psy_long_batch");
            let active = if stereo { CHANNELS } else { 1 };
            for (i, gg) in gpu.iter().enumerate() {
                let g = i + 1;
                let cg = m.granule(
                    &l[at(g) - LONG_REACH.0..at(g) + LONG_REACH.1],
                    stereo.then(|| &r[at(g) - LONG_REACH.0..at(g) + LONG_REACH.1]),
                    [&w[i], &w[i + 1], &w[i + 2]],
                    false,
                    &mut scratch,
                );
                let l_rel = (gg.loud - cg.loud).abs() / cg.loud.abs().max(1e-12);
                assert!(l_rel < 1e-4, "loud mismatch g={i}: {} vs {}", gg.loud, cg.loud);
                for ch in 0..active {
                    for b in 0..22 {
                        let e_rel = (gg.energy_long[ch][b] - cg.energy_long[ch][b]).abs() / cg.energy_long[ch][b].abs().max(1e-12);
                        let t_rel = (gg.allowed_long[ch][b] - cg.allowed_long[ch][b]).abs() / cg.allowed_long[ch][b].abs().max(1e-12);
                        assert!(e_rel < 1e-4, "en mismatch stereo={stereo} g={i} ch={ch} b={b}: {} vs {}", gg.energy_long[ch][b], cg.energy_long[ch][b]);
                        assert!(t_rel < 5e-3, "allowed mismatch stereo={stereo} g={i} ch={ch} b={b}: {} vs {}", gg.allowed_long[ch][b], cg.allowed_long[ch][b]);
                    }
                }
            }
        }
    }
}
