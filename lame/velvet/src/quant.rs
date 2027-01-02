//! Rate-distortion quantization of one granule of one channel.
//!
//! Distortion is the sum over bands of noise / allowed noise. For a given price of a bit, the search
//! finds the gains, scalefactors and values with the least distortion + price * bits.

use crate::filterbank::{Block, LINES};
use crate::huffman::{self, Coding, Packed, MAX_VALUE};
use crate::math::{self, Portable};
use crate::params::Shape;
use crate::spectrum::{fast_exp2, fast_log2, fma};
use crate::tables::{HUFF_BOOK, HUFF_LEN, LINBITS, PRETAB, QUAD_LEN, SFB_LONG, SFB_SHORT, SLEN};
use alloc::sync::Arc;
use alloc::vec::Vec;

/// Total bits (code length + sign bits) for every 4-line count1 quad value in both quad tables.
static QUAD_BITS: [[u8; 16]; 2] = {
    let mut out = [[0u8; 16]; 2];
    let mut t = 0;
    while t < 2 {
        let mut v = 0;
        while v < 16 {
            out[t][v] = QUAD_LEN[t][v] + (v as u32).count_ones() as u8;
            v += 1;
        }
        t += 1;
    }
    out
};

/// For `max_est == 1`, packs `(pair_bits_table1 as u32) | ((quad_bits_table0 as u32) << 16)`
/// for every 4-line bitmask `v = (c0 << 3) | (c1 << 2) | (c2 << 1) | c3`.
static PAIR_QUAD1: [u32; 16] = {
    let book = HUFF_BOOK[1] as usize;
    let mut out = [0u32; 16];
    let mut v = 0usize;
    while v < 16 {
        let p0 = ((v >> 3) << 4) | ((v >> 2) & 1);
        let p1 = (((v >> 1) & 1) << 4) | (v & 1);
        let pb = (HUFF_LEN[book][p0] + HUFF_LEN[book][p1] + (v as u32).count_ones() as u8) as u32;
        let qb = QUAD_BITS[0][v] as u32;
        out[v] = pb | (qb << 16);
        v += 1;
    }
    out
};

pub const STEPS: usize = 64;
/// Gains tried for short blocks (needs headroom for 8 * subblock_gain).
const GAINS: usize = 64;
/// Gains tried for long blocks, centered on the bands' optimal exponents.
const LONG_GAINS: usize = 16;
/// global_gain at which the step is 1.
const UNITY: i32 = 210;
const MAX_BITS: usize = 4095;
/// Rounds of improving single scalefactors.
const POLISH: usize = 1;
/// Size of the table of powers: masks replace the checks of bounds.
const POWERS: usize = 1 << 14;

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn eval_trim_pair(
    pow43: &[f32; POWERS],
    ax0: f32,
    ax1: f32,
    a: u16,
    c: u16,
    a0: u16,
    c0: u16,
    b00: u32,
    b01: u32,
    b10: u32,
    b11: u32,
    step: f32,
    slope: (f32, f32),
    price: f32,
) -> (u32, [f32; 4], [f32; 4]) {
    let p4 = [
        pow43[a as usize & (POWERS - 1)],
        pow43[c as usize & (POWERS - 1)],
        pow43[a0 as usize & (POWERS - 1)],
        pow43[c0 as usize & (POWERS - 1)],
    ];
    let ax4 = [ax0, ax1, ax0, ax1];
    let am = 0u32.wrapping_sub((a > 0) as u32);
    let cm = 0u32.wrapping_sub((c > 0) as u32);
    let nz4 = [am, cm, am, cm];
    let mut e2 = [0f32; 4];
    let mut y2 = [0f32; 4];
    let mut cost4 = [0f32; 4];
    for l in 0..4 {
        let y = p4[l] * step;
        let e = ax4[l] - y;
        let ee = e * e;
        let yy = y * y;
        e2[l] = ee;
        y2[l] = yy;
        cost4[l] = f32::from_bits((ee * slope.0 - yy * slope.1).to_bits() & nz4[l]);
    }
    let lhs = [cost4[2], cost4[2], cost4[0], cost4[0]];
    let rhs = [cost4[3], cost4[1], cost4[3], cost4[1]];
    let bits4 = [b00, b01, b10, b11];
    let mut j4 = [0f32; 4];
    for l in 0..4 {
        j4[l] = (lhs[l] + rhs[l]) + price * (bits4[l] as f32);
    }
    let mut bj = j4[0];
    let mut win = 0u32;
    let c01 = j4[1] < bj;
    bj = if c01 { j4[1] } else { bj };
    win = if c01 { 1 } else { win };
    let c10 = j4[2] < bj;
    bj = if c10 { j4[2] } else { bj };
    win = if c10 { 2 } else { win };
    if j4[3] < bj {
        win = 3;
    }
    (win, e2, y2)
}

/// One granule's unpolished fit result: `(choice, band_state, d_band)`.
#[cfg(all(feature = "apple", target_vendor = "apple"))]
pub type FitResult = (Choice, [(f32, f32); 39], [f32; 39]);

/// One granule item passed to batched Metal GPU polish.
#[cfg(all(feature = "apple", target_vendor = "apple"))]
pub type PolishItem<'a> = (&'a Granule, &'a mut Choice, f32, &'a mut [(f32, f32); 39], &'a mut [f32; 39]);

/// Side information of a granule and channel.
#[derive(Clone, Debug)]
pub struct Choice {
    pub gain: u8,
    pub scale: u8,
    pub preflag: bool,
    pub compress: u8,
    pub subblock: [u8; 3],
    pub sf: [u8; 39],
    pub coding: Coding,
    /// Scalefactors and Huffman codes.
    pub bits: usize,
    pub distortion: f32,
    pub ix: [u16; LINES],
}

impl Default for Choice {
    fn default() -> Self {
        Choice {
            gain: 0,
            scale: 0,
            preflag: false,
            compress: 0,
            subblock: [0; 3],
            sf: [0; 39],
            coding: Coding::default(),
            bits: 0,
            distortion: 0.0,
            ix: [0; LINES],
        }
    }
}

/// Band limits in bitstream order, with precomputed per-band shape constants.
pub struct Layout {
    pub block: Block,
    pub nbands: usize,
    pub edges: [usize; 40],
    pub regions: huffman::Regions,
    pub lsf: bool,
    pub band_scale: [f32; 39],
    pub band_power: [f32; 39],
    pub band_loss_tilt: [f32; 39],
    /// Bands of the treble, where zeros and ones are chosen for the level of the band; none in short blocks.
    pub band_lift: [bool; 39],
}

impl Layout {
    pub fn new(block: Block, rate: usize, shape: &Shape) -> Self {
        let mut edges = [0usize; 40];
        let (nbands, regions) = if block == Block::Short {
            let mut idx = 0;
            edges[0] = 0;
            for e in SFB_SHORT[rate].windows(2) {
                let w = e[1] - e[0];
                for _ in 0..3 {
                    edges[idx + 1] = edges[idx] + w;
                    idx += 1;
                }
            }
            (idx, huffman::Regions::Fixed(edges[9]))
        } else {
            edges[..23].copy_from_slice(&SFB_LONG[rate]);
            // regions are free only in normal blocks
            let bands = &SFB_LONG[rate];
            (22, if block == Block::Long { huffman::Regions::Long(bands) } else { huffman::Regions::Fixed(bands[8]) })
        };
        let mut band_scale = [0f32; 39];
        let mut band_power = [0f32; 39];
        let mut band_loss_tilt = [0f32; 39];
        let mut band_lift = [false; 39];
        let hz = crate::encoder::RATES[rate] as f32 / (2 * LINES) as f32;
        for b in 0..nbands {
            let n = edges[b + 1] - edges[b];
            let place = 2.0 * b as f32 / (nbands - 1) as f32 - 1.0;
            band_scale[b] = (n as f32 / 16.0).p_pow(shape.width);
            band_power[b] = (shape.power + shape.power_tilt * place).clamp(0.2, 1.5);
            band_loss_tilt[b] = shape.loss_tilt * place;
            band_lift[b] = block != Block::Short && shape.lift > 0.0 && (edges[b] + edges[b + 1]) as f32 * 0.5 * hz >= shape.lift_from;
        }
        Layout { block, nbands, edges, regions, lsf: rate >= 3, band_scale, band_power, band_loss_tilt, band_lift }
    }

    #[inline(always)]
    pub fn bands(&self) -> usize {
        self.nbands
    }
}

#[derive(Clone, Copy, Default)]
struct Weight {
    noise: f32,
    /// 1 / energy, or 0 in silence.
    energy: f32,
    loss: f32,
    scale: f32,
    /// Weight of the noise alone.
    matter: f32,
    power: f32,
}

/// Highest frequency to code. CBR and ABR keep treble at low bitrates too, up to where FLAME does.
fn lowpass(kbps: f32, channels: usize, vbr: bool, factor: f32) -> f32 {
    /// By bitrate per channel.
    const VBR: [(f32, f32); 7] =
        [(16.0, 7200.0), (20.0, 11000.0), (24.0, 13800.0), (28.0, 14500.0), (32.0, 15000.0), (40.0, 17500.0), (48.0, 19500.0)];
    /// By bitrate.
    const STEREO: [(f32, f32); 7] =
        [(32.0, 13800.0), (40.0, 14900.0), (48.0, 15100.0), (56.0, 15400.0), (64.0, 18500.0), (80.0, 19000.0), (96.0, 20000.0)];
    const MONO: [(f32, f32); 7] =
        [(32.0, 15000.0), (40.0, 15500.0), (48.0, 15800.0), (56.0, 16000.0), (64.0, 20000.0), (80.0, 20300.0), (96.0, 20500.0)];
    let at = |curve: &[(f32, f32); 7], kbps: f32| {
        let i = curve.partition_point(|p| p.0 < kbps).clamp(1, curve.len() - 1);
        let (a, b) = (curve[i - 1], curve[i]);
        a.1 + (b.1 - a.1) * ((kbps - a.0) / (b.0 - a.0)).clamp(0.0, 1.0)
    };
    if !vbr && kbps <= 96.0 {
        return at(if channels == 2 { &STEREO } else { &MONO }, kbps);
    }
    let kbps = kbps / channels as f32;
    // above the curve, 4 kHz more per doubling, up to where nothing is audible
    (at(&VBR, kbps) * factor + 4000.0 * (kbps / 48.0).p_log2().max(0.0)).min(20500.0)
}

pub struct Tables {
    pub shape: Shape,
    /// Price of a bit at the finest level.
    pub base: f32,
    packed: Packed,
    pow43: [f32; POWERS],
    /// 2^(e / 4) and 2^(-3 e / 16) for e = -256..=255
    step: [f32; 512],
    inverse: [f32; 512],
}

impl Tables {
    /// `kbps`: bitrate of all channels; `index` and `rate`: sample rate.
    pub fn new(kbps: f32, channels: usize, index: usize, rate: f32, vbr: bool) -> Self {
        let mut t = Tables { shape: Shape::for_rate(index), ..Tables::default() };
        let all = kbps;
        let kbps = kbps / channels as f32;
        if index >= 3 && t.shape.lowpass == 0.0 {
            let bits = kbps * 1000.0 / rate * if channels == 2 { t.shape.cut_stereo } else { 1.0 };
            t.shape.lowpass = (t.shape.cut + t.shape.cut_slope * bits.p_log2()).clamp(0.2, 0.98) * 0.5 * rate;
        } else if t.shape.lowpass == 0.0 {
            t.shape.lowpass = lowpass(all, channels, vbr, t.shape.pass + t.shape.pass_low * (-(kbps * 1000.0 / rate / 1.45).p_log2()).max(0.0));
        }
        if rate < 32000.0 {
            t.shape.lowpass = t.shape.lowpass.min(rate * 0.49);
        }
        let bits = kbps * 1000.0 / rate; // per line, on average
        // 128 kbps in stereo is the reference
        let s = &mut t.shape;
        let doublings = (bits / 1.45).p_log2();
        let (low, high) = (-doublings.min(0.0), doublings.max(0.0));
        s.loss *= (low * s.scarce - high * s.plenty).p_exp2();
        s.power = (s.power + low * s.power_low + high * s.power_high).clamp(0.2, 1.5);
        s.width = (s.width + low * s.width_low + high * s.width_high).clamp(0.0, 1.5);
        s.up = (s.up + high * s.up_high).min(0.5);
        s.hush += low * s.hush_low + high * s.hush_high;
        s.fade += high * s.fade_high;
        s.surge = (s.surge + low * s.surge_low + high * s.surge_high).max(0.0);
        t.base *= (bits / 1.45).p_pow(-t.shape.ladder);
        t
    }
}

impl Default for Tables {
    fn default() -> Self {
        let mut pow43 = [0f32; POWERS];
        for (i, p) in pow43.iter_mut().enumerate() {
            *p = math::pow(i as f64, 4.0 / 3.0) as f32;
        }
        let mut step = [0f32; 512];
        let mut inverse = [0f32; 512];
        for idx in 0..512 {
            let e = idx as i32 - 256;
            step[idx] = math::exp2(e as f64 / 4.0) as f32;
            inverse[idx] = math::exp2(-3.0 * e as f64 / 16.0) as f32;
        }
        Tables {
            shape: Shape::default(),
            base: 0.0004,
            packed: Packed::default(),
            pow43,
            step,
            inverse,
        }
    }
}

/// Distortion and bits of one band for a range of steps that ends where all values become 0.
#[derive(Clone)]
struct Curve {
    /// Step (quarter powers of 2) of index STEPS - 1; the band is empty there and above.
    zero: i32,
    /// Best step and price found during VBR `curve()` (or `best_price = 0.0` when not precomputed).
    best_e: i32,
    best_price: f32,
    first: usize,
    /// Highest index evaluated at stride 1 in CBR/ABR (indices above this up to `STEPS - 1` were stride-4 interpolated).
    stride1_hi: usize,
    d: [f32; STEPS],
    r: [f32; STEPS],
    width: f32,
}

impl Default for Curve {
    fn default() -> Self {
        Curve { zero: -200, best_e: i32::MIN, best_price: 0.0, first: STEPS - 1, stride1_hi: STEPS - 1, d: [0.0; STEPS], r: [0.0; STEPS], width: 0.0 }
    }
}

#[cfg(all(feature = "apple", target_vendor = "apple"))]
#[derive(Clone)]
struct PrebakedVbr {
    price: f32,
    out: crate::apple::VbrGrOut,
}

#[cfg(all(feature = "apple", target_vendor = "apple"))]
#[derive(Clone)]
struct PrebakedCbrEst {
    lowest: usize,
    first_price: f32,
    est: [(f32, f32); 42],
}

#[derive(Clone)]
pub struct Granule {
    pub layout: Arc<Layout>,
    tables: Arc<Tables>,
    /// Sign bits `(x[i].to_bits() >> 31) as u8` (576 B vs 2,304 B for `x: [f32; 576]`, 16-wide SIMD pack).
    pub neg: [u8; LINES],
    /// |x|
    abs_x: [f32; LINES],
    /// |x|^(3/4)
    root: [f32; LINES],
    energy: [f32; 39],
    /// Peak |x| and |x|^(3/4) per band (populated in `new`/`measure`).
    peak_x: [f32; 39],
    peak_root: [f32; 39],
    /// Diffuse bands in the treble, where the level matters more than the lines: see `lift_band`.
    airy: [bool; 39],
    weight: [Weight; 39],
    curves: Vec<Curve>,
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    prebaked: Option<alloc::boxed::Box<PrebakedVbr>>,
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    prebaked_est: Option<alloc::boxed::Box<PrebakedCbrEst>>,
}

/// Intermediate state from a draft pass that can be resumed directly into full polish/trim without re-searching.
pub struct DraftState {
    band_state: [(f32, f32); 39],
    band_step: [f32; 39],
    band_max: [u16; 39],
    d_band: [f32; 39],
    d: f32,
    plan_first: Coding,
    tail_len: usize,
    sf_bits: usize,
}

impl Granule {
    /// Prepare a draft fit for `price`, writing quantized values into `c`.
    /// Returns `Some(state)` when the first try succeeded (`most <= MAX_VALUE`, `bits <= MAX_BITS`, finite distortion)
    /// and `actual_bits` did not already exceed `max_draft_bits`; returns `Err(true)` if the frame definitely exceeds
    /// `max_draft_bits` (so the caller can reject immediately without fallback), or `Err(false)` to fall back to `fit_into`.
    pub fn prepare_draft_into(
        &self,
        price: f32,
        c: &mut Choice,
        max_draft_bits: usize,
        actual_sf_bits: impl FnOnce(&Choice) -> usize,
    ) -> Result<(DraftState, usize), bool> {
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        if self.prebaked.is_some() {
            return Err(false);
        }
        let mut band_state = [(0f32, 0f32); 39];
        let mut band_step = [0f32; 39];
        let mut band_max = [0u16; 39];
        if !self.search_and_quantize_into(price, c, &mut band_state, &mut band_step, &mut band_max) {
            return Err(false);
        }
        if self.tables.shape.lift > 0.0 {
            self.lift(c, price, &mut band_state, &mut band_step, &mut band_max);
        }
        let (plan_first, tail_len) = huffman::plan_first_tail(&self.tables.packed, &c.ix, self.layout.regions);
        let sf_bits = self.scalefactor_bits(c);
        let draft_huff_bits = if tail_len <= 24 {
            if plan_first.bits + sf_bits > MAX_BITS {
                return Err(false);
            }
            plan_first.bits
        } else {
            let p_fast = huffman::plan_fast(&self.tables.packed, &c.ix, self.layout.regions);
            if p_fast.bits + sf_bits > MAX_BITS {
                return Err(false);
            }
            p_fast.bits
        };
        let actual_bits = draft_huff_bits + actual_sf_bits(c);
        if actual_bits > max_draft_bits {
            return Err(true);
        }
        let mut d_band = [0f32; 39];
        let nbands = self.layout.nbands;
        let mut d = 0.0f32;
        let has_curves = self.curves.len() == nbands;
        for (b, &(n, left)) in band_state[..nbands].iter().enumerate() {
            let db = if left == 0.0 && has_curves && n == self.energy[b] {
                self.curves[b].d[STEPS - 1]
            } else {
                self.distortion(b, n, left)
            };
            d_band[b] = db;
            d += db;
        }
        if !d.is_finite() {
            return Err(false);
        }
        let st = DraftState { band_state, band_step, band_max, d_band, d, plan_first, tail_len, sf_bits };
        Ok((st, actual_bits))
    }

    /// Complete a `full = true` fit from `DraftState`, bit-identical to `fit_into(price, true, c)`.
    pub fn finish_full_from_draft(&self, price: f32, c: &mut Choice, mut st: DraftState) {
        let has_curves = self.curves.len() == self.layout.nbands;
        let mut plan = st.plan_first;
        let mut short_tail = st.tail_len <= 24;
        let mut d = st.d;
        if POLISH > 0 && price < 1e8 && has_curves && d.is_finite() {
            let bits = plan.bits + st.sf_bits;
            if bits <= MAX_BITS {
                c.coding = plan;
                c.bits = bits;
                c.distortion = d;
                if self.polish_notrim(c, price, &mut st.band_state, &mut st.band_step, &mut st.band_max, &mut st.d_band, &mut short_tail) {
                    plan = c.coding;
                    d = c.distortion;
                }
            }
        }
        let mut need_optimal_plan = !short_tail;
        if plan.big_values > 0 || plan.quads > 0 {
            let mut state2 = st.band_state;
            let mut undo: [(u16, u16); 64] = [(0, 0); 64];
            let mut undo_overflow: Vec<(u16, u16)> = Vec::new();
            let mut n_undo = 0usize;
            let (saved, replan, changed_mask) = self.trim_fused(
                price,
                &plan,
                &st.band_step,
                &st.band_max,
                &mut state2,
                &mut c.ix,
                &mut undo,
                &mut n_undo,
                &mut undo_overflow,
            );
            if saved != 0 {
                let plan2 = if replan {
                    need_optimal_plan = false;
                    huffman::plan_fast(&self.tables.packed, &c.ix, self.layout.regions)
                } else {
                    Coding { bits: (plan.bits as isize - saved) as usize, ..plan }
                };
                let mut d_delta = 0.0f32;
                let mut new_d = st.d_band;
                let mut m = changed_mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let db = self.distortion(b, state2[b].0, state2[b].1);
                    new_d[b] = db;
                    d_delta += db - st.d_band[b];
                }
                if d_delta + price * (plan2.bits as f32 - plan.bits as f32) < 0.0 {
                    plan = plan2;
                    d += d_delta;
                    st.band_state = state2;
                    st.d_band = new_d;
                } else {
                    need_optimal_plan = !short_tail;
                    for &(idx, old) in undo_overflow.iter().rev() {
                        c.ix[idx as usize] = old;
                    }
                    for &(idx, old) in undo[..n_undo].iter().rev() {
                        c.ix[idx as usize] = old;
                    }
                }
            }
        }
        if need_optimal_plan {
            plan = huffman::plan_fast(&self.tables.packed, &c.ix, self.layout.regions);
        }
        if plan.quads > 0 && self.tables.shape.lift > 0.0 {
            d += self.lift_end(c, price, &mut plan, &mut st.band_state, &mut st.d_band);
        }
        c.coding = plan;
        c.bits = c.coding.bits + self.scalefactor_bits(c);
        c.distortion = if c.bits <= MAX_BITS { d } else { f32::INFINITY };
    }

    fn search_and_quantize_into(
        &self,
        price: f32,
        out: &mut Choice,
        band_state: &mut [(f32, f32); 39],
        band_step: &mut [f32; 39],
        band_max: &mut [u16; 39],
    ) -> bool {
        let top = self.curves.iter().map(|c| c.zero).max().unwrap().min(255 - UNITY);
        let new = || Pick { cost: f32::MAX, ..Default::default() };
        let mut best = [new(), new(), new(), new()];
        if self.layout.block == Block::Short {
            let gains = GAINS.min((top + UNITY + 1) as usize);
            let mut cost = [[0f32; GAINS + 64]; 39];
            self.fill_short_cost(price, top, &mut cost);
            self.short_config_shift::<2>(&cost, price, 0, gains, &mut best[0]);
            self.short_config_shift::<4>(&cost, price, 1, gains, &mut best[2]);
            let mut best_idx = 0usize;
            for i in 1..4 {
                if best[i].cost < best[best_idx].cost {
                    best_idx = i;
                }
            }
            let p = &best[best_idx];
            if p.cost < f32::MAX {
                self.choose_into(&cost, top, p, out);
                return self.quantize_only(out, band_state, band_step, band_max);
            }
            *out = Choice::default();
            return true;
        }
        let mut top_e = -UNITY;
        let mut min_coded_e = 255 - UNITY;
        for c in &self.curves {
            let be = self.best_band_e(c, price);
            if be > top_e {
                top_e = be;
            }
            if be < c.zero && be < min_coded_e {
                min_coded_e = be;
            }
        }
        let top_win = (top_e + 4).min(top);
        let gains = LONG_GAINS.min((top_win + UNITY + 1).max(1) as usize);
        let need_scale1 = top_win - min_coded_e > 24;
        if self.layout.lsf {
            if need_scale1 {
                let mut cost = [[0f32; LONG_GAINS + 64]; 22];
                self.fill_long_cost::<{ LONG_GAINS + 64 }, 76, 44>(price, top_win, &mut cost);
                self.long_config_lsf_shift::<{ LONG_GAINS + 64 }, 2, 44, 28>(&cost, price, 0, gains, &mut best[0]);
                self.long_config_lsf_shift::<{ LONG_GAINS + 64 }, 4, 72, 40>(&cost, price, 1, gains, &mut best[2]);
                let p = if best[2].cost < best[0].cost { &best[2] } else { &best[0] };
                if p.cost < f32::MAX {
                    self.choose_into(&cost, top_win, p, out);
                    return self.quantize_only(out, band_state, band_step, band_max);
                }
            } else {
                let mut cost = [[0f32; LONG_GAINS + 32]; 22];
                self.fill_long_cost::<{ LONG_GAINS + 32 }, 46, 30>(price, top_win, &mut cost);
                self.long_config_lsf_shift::<{ LONG_GAINS + 32 }, 2, 44, 28>(&cost, price, 0, gains, &mut best[0]);
                let p = &best[0];
                if p.cost < f32::MAX {
                    self.choose_into(&cost, top_win, p, out);
                    return self.quantize_only(out, band_state, band_step, band_max);
                }
            }
        } else if need_scale1 {
            let mut cost = [[0f32; LONG_GAINS + 64]; 22];
            self.fill_long_cost::<{ LONG_GAINS + 64 }, 76, 56>(price, top_win, &mut cost);
            {
                let [plain, pre] = &mut best[0..2] else { unreachable!() };
                self.long_config_shift::<{ LONG_GAINS + 64 }, 2, 44, 34>(&cost, price, 0, gains, [plain, pre]);
            }
            {
                let [plain, pre] = &mut best[2..4] else { unreachable!() };
                self.long_config_shift::<{ LONG_GAINS + 64 }, 4, 72, 52>(&cost, price, 1, gains, [plain, pre]);
            }
            let mut best_idx = 0usize;
            for i in 1..4 {
                if best[i].cost < best[best_idx].cost {
                    best_idx = i;
                }
            }
            let p = &best[best_idx];
            if p.cost < f32::MAX {
                self.choose_into(&cost, top_win, p, out);
                return self.quantize_only(out, band_state, band_step, band_max);
            }
        } else {
            let mut cost = [[0f32; LONG_GAINS + 32]; 22];
            self.fill_long_cost::<{ LONG_GAINS + 32 }, 46, 36>(price, top_win, &mut cost);
            {
                let [plain, pre] = &mut best[0..2] else { unreachable!() };
                self.long_config_shift::<{ LONG_GAINS + 32 }, 2, 44, 34>(&cost, price, 0, gains, [plain, pre]);
            }
            let p = if best[1].cost < best[0].cost { &best[1] } else { &best[0] };
            if p.cost < f32::MAX {
                self.choose_into(&cost, top_win, p, out);
                return self.quantize_only(out, band_state, band_step, band_max);
            }
        }
        *out = Choice::default();
        true
    }

    #[inline(always)]
    fn best_band_e(&self, c: &Curve, price: f32) -> i32 {
        if c.best_price == price {
            c.best_e
        } else if c.first == STEPS - 1 {
            c.zero
        } else {
            let mut bk = STEPS - 1;
            let mut bj = c.d[STEPS - 1] + price * c.r[STEPS - 1];
            let ds = &c.d[c.first..STEPS - 1];
            let rs = &c.r[c.first..STEPS - 1];
            let d_ch = ds.rchunks_exact(4);
            let r_ch = rs.rchunks_exact(4);
            let d_rem = d_ch.remainder();
            let r_rem = r_ch.remainder();
            let mut best_j = [bj; 4];
            let mut best_k = [STEPS - 1; 4];
            let mut k_hi = STEPS - 2;
            for (dc, rc) in d_ch.zip(r_ch) {
                let d4 = [dc[3], dc[2], dc[1], dc[0]];
                let r4 = [rc[3], rc[2], rc[1], rc[0]];
                let k4 = [k_hi, k_hi - 1, k_hi - 2, k_hi - 3];
                for l in 0..4 {
                    let j = d4[l] + price * r4[l];
                    let better = j < best_j[l];
                    best_j[l] = if better { j } else { best_j[l] };
                    best_k[l] = if better { k4[l] } else { best_k[l] };
                }
                k_hi = k_hi.wrapping_sub(4);
            }
            for l in 0..4 {
                if best_j[l] < bj || (best_j[l] == bj && best_k[l] > bk) {
                    bj = best_j[l];
                    bk = best_k[l];
                }
            }
            for l in (0..d_rem.len()).rev() {
                let j = d_rem[l] + price * r_rem[l];
                if j < bj {
                    bj = j;
                    bk = c.first + l;
                }
            }
            c.zero - (STEPS - 1 - bk) as i32
        }
    }

    #[inline(never)]
    fn fill_short_cost(&self, price: f32, top: i32, cost: &mut [[f32; GAINS + 64]; 39]) {
        for (b, (a, c)) in cost.iter_mut().zip(&self.curves).enumerate() {
            let lim = if b < 18 {
                GAINS + 60
            } else if b < 36 {
                GAINS + 28
            } else {
                GAINS
            };
            let row = &mut a[..lim];
            let slope = price * c.width * 0.1875;
            let ahead = ((top - c.zero) as usize).min(lim);
            let known = (ahead + STEPS - c.first).min(lim);
            row[..ahead].fill(c.d[STEPS - 1] + price * c.r[STEPS - 1]);
            let take = known - ahead;
            if take > 0 {
                let ds = &c.d[STEPS - take..STEPS];
                let rs = &c.r[STEPS - take..STEPS];
                let mut dst_ch = row[ahead..known].chunks_exact_mut(4);
                let d_ch = ds.rchunks_exact(4);
                let r_ch = rs.rchunks_exact(4);
                for ((dst, d), r) in (&mut dst_ch).zip(d_ch).zip(r_ch) {
                    let d4 = [d[3], d[2], d[1], d[0]];
                    let r4 = [r[3], r[2], r[1], r[0]];
                    for l in 0..4 {
                        dst[l] = d4[l] + price * r4[l];
                    }
                }
                let rem = dst_ch.into_remainder();
                let rlen = rem.len();
                for (l, dst) in rem.iter_mut().enumerate() {
                    let idx = rlen - 1 - l;
                    *dst = ds[idx] + price * rs[idx];
                }
            }
            if known < lim {
                let mut last = row[known - 1];
                for dst in &mut row[known..] {
                    last += slope;
                    *dst = last;
                }
            }
        }
    }
}

impl Granule {
    /// `allowed`: noise energy that each band may have; `matter`: weight of each band.
    pub fn new(x: &[f32; LINES], allowed: &[f32], matter: &[f32], side: bool, layout: &Arc<Layout>, tables: &Arc<Tables>) -> Self {
        let mut neg = [0u8; LINES];
        for (dst, &v) in neg.iter_mut().zip(x.iter()) {
            *dst = (v.to_bits() >> 31) as u8;
        }
        let mut abs_x = [0f32; LINES];
        let root = [0f32; LINES];
        let shape = &tables.shape;
        let nbands = layout.nbands;
        let gate = |r: f32| shape.loss * if shape.gate > 0.0 { r / (r + shape.gate) } else { (r > 1.0) as u32 as f32 };
        let short = layout.block == Block::Short;
        let mut energy = [0f32; 39];
        let mut peak_x = [0f32; 39];
        let peak_root = [0f32; 39];
        let mut airy = [false; 39];
        let mut peak = 1e-20f32;
        for b in 0..nbands {
            let start = layout.edges[b];
            let end = layout.edges[b + 1];
            let mut e = 0f32;
            let mut px = 0f32;
            let mut sum = 0f32;
            for i in start..end {
                let v = x[i];
                let av = v.abs();
                abs_x[i] = av;
                px = px.max(av);
                e += v * v;
                sum += av;
            }
            energy[b] = e;
            peak_x[b] = px;
            peak = peak.max(e);
            if layout.band_lift[b] && e > 1e-20 {
                airy[b] = sum * sum >= shape.lift_even * (end - start) as f32 * e;
            }
        }
        // smr of the bands, for `mix`
        let mut ratios = [0f32; 39];
        let mut a_clamped = [0f32; 39];
        let mut ratio_sum = 0f32;
        for b in 0..nbands {
            let ac = allowed[b].max(1e-20);
            let r = energy[b] / ac;
            a_clamped[b] = ac;
            ratios[b] = r;
            ratio_sum += r;
        }
        let mean = ratio_sum / nbands as f32;
        let mean_p1 = mean + 1.0;
        let side_loss = side as u32 as f32 * shape.loss_side;
        let base_noise = if short { shape.brief } else { 0.0 };
        let has_fade = shape.fade != 0.0 || shape.loss_fade != 0.0;
        let has_mix = shape.mix != 0.0;
        let has_gate = shape.gate > 0.0;
        let mut weight = [Weight::default(); 39];
        let mut b = 0;
        while b + 4 <= nbands {
            let mut noise4 = [base_noise; 4];
            let mut loss4 = [0f32; 4];
            let mut m4 = [0f32; 4];
            let mut r4 = [0f32; 4];
            let mut e4 = [0f32; 4];
            let mut ac4 = [0f32; 4];
            for l in 0..4 {
                let bi = b + l;
                e4[l] = energy[bi];
                ac4[l] = a_clamped[bi];
                r4[l] = ratios[bi];
                m4[l] = matter[bi];
                loss4[l] = layout.band_loss_tilt[bi] + side_loss;
            }
            if has_fade {
                for l in 0..4 {
                    let level = fast_log2((e4[l] / peak).max(1e-8));
                    noise4[l] += shape.fade * level;
                    loss4[l] += shape.loss_fade * level;
                }
            }
            if has_mix {
                for l in 0..4 {
                    m4[l] *= fast_exp2(shape.mix * fast_log2((r4[l] + 1.0) / mean_p1));
                }
            }
            let mut w_noise = [0f32; 4];
            let mut w_energy = [0f32; 4];
            let mut w_loss = [0f32; 4];
            let mut w_matter = [0f32; 4];
            for l in 0..4 {
                let g_val = shape.loss * if has_gate { r4[l] / (r4[l] + shape.gate) } else { (r4[l] > 1.0) as u32 as f32 };
                w_loss[l] = g_val * fast_exp2(loss4[l]);
                w_noise[l] = 1.0 / ac4[l];
                w_energy[l] = if e4[l] > 1e-20 { 1.0 / e4[l] } else { 0.0 };
                w_matter[l] = m4[l] * fast_exp2(noise4[l]);
            }
            for l in 0..4 {
                let bi = b + l;
                weight[bi] = Weight {
                    noise: w_noise[l],
                    energy: w_energy[l],
                    scale: layout.band_scale[bi],
                    loss: w_loss[l],
                    matter: w_matter[l],
                    power: layout.band_power[bi],
                };
            }
            b += 4;
        }
        while b < nbands {
            let ac = a_clamped[b];
            let e = energy[b];
            let r = ratios[b];
            let scale = layout.band_scale[b];
            let mut m = matter[b];
            let mut noise = base_noise;
            let mut loss = layout.band_loss_tilt[b] + side_loss;
            if has_fade {
                let level = fast_log2((e / peak).max(1e-8));
                noise += shape.fade * level;
                loss += shape.loss_fade * level;
            }
            if has_mix {
                m *= fast_exp2(shape.mix * fast_log2((r + 1.0) / mean_p1));
            }
            let loss = gate(r) * fast_exp2(loss);
            let power = layout.band_power[b];
            weight[b] = Weight {
                noise: 1.0 / ac,
                energy: if e > 1e-20 { 1.0 / e } else { 0.0 },
                scale,
                loss,
                matter: m * fast_exp2(noise),
                power,
            };
            b += 1;
        }
        Granule {
            layout: layout.clone(),
            tables: tables.clone(),
            neg,
            abs_x,
            root,
            energy,
            peak_x,
            peak_root,
            airy,
            weight,
            curves: Vec::new(),
            #[cfg(all(feature = "apple", target_vendor = "apple"))]
            prebaked: None,
            #[cfg(all(feature = "apple", target_vendor = "apple"))]
            prebaked_est: None,
        }
    }

    /// Measure the bands. `floor`: distortion per line that needs no improvement.
    /// `target_price`: when known upfront (VBR), brackets the minimum of `d + price * r`.
    /// `hi_price`: coarsest active CBR price for skipping useless ultra-coarse steps.
    pub fn measure(&mut self, floor: f32, target_price: Option<f32>, hi_price: Option<f32>) {
        let nbands = self.layout.nbands;
        let max_line = self.layout.edges[nbands];
        for (dst, &ax) in self.root[..max_line].iter_mut().zip(&self.abs_x[..max_line]) {
            let a = math::sqrt32(ax);
            *dst = a * math::sqrt32(a);
        }
        for b in 0..nbands {
            let a = math::sqrt32(self.peak_x[b]);
            self.peak_root[b] = a * math::sqrt32(a);
        }
        let mut curves = alloc::vec![Curve::default(); nbands];
        let mut sorted_all = [0u64; 193];
        let mut quad_v = [0u8; 48];
        for (b, c) in curves.iter_mut().enumerate() {
            self.curve_into(b, floor, target_price, hi_price, c);
            self.lift_curve(b, c, target_price, hi_price, &mut sorted_all, &mut quad_v);
        }
        self.curves = curves;
    }

    /// Extend an existing CBR measurement down to a finer `floor` / lower `hi_price` (when `lowest` drops to 0).
    /// Avoids recomputing `subbands`, MDCT, `Granule::new`, `root`, and already-measured exact steps.
    pub fn extend_measure(&mut self, floor: f32, hi_price: Option<f32>) {
        if self.curves.is_empty() {
            self.measure(floor, None, hi_price);
            return;
        }
        let nbands = self.layout.nbands;
        let mut curves = core::mem::take(&mut self.curves);
        let mut sorted_all = [0u64; 193];
        let mut quad_v = [0u8; 48];
        for (b, c) in curves.iter_mut().enumerate().take(nbands) {
            if self.peak_x[b] <= 1e-12 {
                continue;
            }
            let coarse_thresh = hi_price.map_or(f32::MAX, |p_hi| 24.0 * p_hi * c.width);
            if !self.airy[b] && c.d[STEPS - 1] <= coarse_thresh {
                // Existing `c.d[c.first..STEPS]` is exact stride-1 and untouched by `lift_curve`; extend downward.
                let floor_n = floor * c.width;
                let peak_root = self.peak_root[b];
                let zero = c.zero;
                let mut i = c.first;
                let mut d_zero_4: Option<f32> = None;
                while i >= 1 {
                    i -= 1;
                    let e = zero - (STEPS - 1 - i) as i32;
                    if e < -UNITY || c.d[i + 1] < floor_n {
                        break;
                    }
                    let (d, r) = self.eval_step(b, e, peak_root, &mut d_zero_4);
                    if r < 0.0 {
                        break;
                    }
                    c.d[i] = d;
                    c.r[i] = r;
                    c.first = i;
                }
            } else {
                self.curve_into(b, floor, None, hi_price, c);
                self.lift_curve(b, c, None, hi_price, &mut sorted_all, &mut quad_v);
            }
        }
        self.curves = curves;
    }

    /// Batched Metal GPU curve measurement across all active granules of a chunk (full exact multi-book Huffman + stride-1),
    /// plus fused GPU VBR long-block search & quantization (zero-copy staging, single command buffer).
    /// Returns `true` if GPU executed; falls back to CPU `measure()` if unavailable.
    /// Batched Metal GPU curve measurement across all active granules of a chunk (full exact multi-book Huffman + stride-1),
    /// plus fused GPU VBR long-block search & quantization and CBR/ABR convex-hull estimate (zero-copy staging, single command buffer).
    /// Returns `true` if GPU executed; falls back to CPU `measure()` if unavailable.
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    pub fn measure_batch_gpu(
        granules: &mut [&mut Granule],
        floor: f32,
        target_prices: &[Option<f32>],
        hi_price: Option<f32>,
        cbr_prices: Option<(&[f32; 42], usize)>,
    ) -> bool {
        let Some(pending) = Granule::measure_batch_gpu_begin(0, granules, floor, target_prices, hi_price, cbr_prices) else {
            return false;
        };
        pending.finish(granules);
        true
    }

    /// Launch batched Metal GPU curve measurement asynchronously on `slot` (0 or 1); call `PendingMeasureBatch::finish` later.
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    pub fn measure_batch_gpu_begin(
        slot: usize,
        granules: &mut [&mut Granule],
        floor: f32,
        target_prices: &[Option<f32>],
        hi_price: Option<f32>,
        cbr_prices: Option<(&[f32; 42], usize)>,
    ) -> Option<PendingMeasureBatch> {
        use crate::apple::{BandTask, CbrGrTask, VbrGrTask};
        if granules.first().is_some_and(|g| g.layout.lsf) {
            return None;
        }
        let ng = granules.len();
        if ng == 0 {
            return Some(PendingMeasureBatch {
                pending: None,
                meta: Vec::new(),
                vbr_gr_indices: Vec::new(),
                cbr_gr_indices: Vec::new(),
                need_root_copy: Vec::new(),
                target_prices: Vec::new(),
                floor,
                hi_price,
                cbr_prices: cbr_prices.map(|(p, l)| (*p, l)),
            });
        }
        let n_tasks_cap: usize = granules.iter().map(|g| g.layout.nbands).sum();
        let n_vbr_cap: usize = granules
            .iter()
            .enumerate()
            .filter(|&(gi, g)| target_prices[gi].is_some() && g.layout.block != Block::Short)
            .count();
        let n_cbr_cap: usize = if cbr_prices.is_some() {
            granules
                .iter()
                .enumerate()
                .filter(|&(gi, g)| target_prices[gi].is_none() && g.layout.block != Block::Short)
                .count()
        } else {
            0
        };
        // Metadata to unpack non-VBR-long tasks: (gr_idx, band, hi_idx, out_off, n_steps)
        let mut meta: Vec<(usize, usize, usize, usize, usize)> = Vec::with_capacity(n_tasks_cap.saturating_sub(n_vbr_cap * 22));
        let mut vbr_gr_indices: Vec<(usize, f32)> = Vec::with_capacity(n_vbr_cap);
        let mut cbr_gr_indices: Vec<usize> = Vec::with_capacity(n_cbr_cap);
        let mut need_root_copy = alloc::vec![false; ng];
        let tables = granules[0].tables.clone();
        let mut stage = crate::apple::EvalStage::acquire(slot, ng, n_tasks_cap.max(1), n_vbr_cap.max(1), n_cbr_cap.max(1))?;
        let mut n_tasks = 0usize;
        let mut max_steps = 0usize;
        let mut total_out = 0u32;
        let mut n_vbr = 0usize;
        let mut n_cbr = 0usize;
        let cbr_lowest = cbr_prices.map_or(0, |(_, l)| l);
        {
            let (abs_x_buf, tasks_buf, vtasks_buf, ctasks_buf) = stage.buffers_mut();
            for (gi, g) in granules.iter_mut().enumerate() {
                let nbands = g.layout.nbands;
                abs_x_buf[gi * LINES..(gi + 1) * LINES].copy_from_slice(&g.abs_x);
                let tp = target_prices[gi];
                let is_vbr_long = tp.is_some() && g.layout.block != Block::Short;
                let is_cbr_long = tp.is_none() && g.layout.block != Block::Short && cbr_prices.is_some();
                let round = g.tables.shape.round;

                if is_vbr_long {
                    let p = tp.unwrap();
                    let mut edges = [0u32; 23];
                    for (dst, &e) in edges.iter_mut().zip(&g.layout.edges[..23]) {
                        *dst = e as u32;
                    }
                    let mut vt = VbrGrTask {
                        gr_idx: gi as u32,
                        price: p,
                        up: g.tables.shape.up,
                        top: -200,
                        edges,
                        spare_band: g.tables.shape.spare_band,
                        zero: [-200; 22],
                        d_empty: [0.0; 22],
                        r_empty: [0.0; 22],
                        energy: [0.0; 22],
                        hi: [63; 22],
                        out_off: [0; 22],
                        n_steps: [0; 22],
                    };
                    let mut top = -200i32;
                    for b in 0..22 {
                        let start = g.layout.edges[b];
                        let end = g.layout.edges[b + 1];
                        let n = end - start;
                        let mut peak = 0f32;
                        for &v in &g.abs_x[start..end] {
                            peak = peak.max(v);
                        }
                        let s = math::sqrt32(peak);
                        let peak_root = s * math::sqrt32(s);
                        let zero = if peak > 1e-12 { (math::ceil32(4.0 * fast_log2(2.0 * peak)) as i32).clamp(-200, 44) } else { -200 };
                        top = top.max(zero);
                        let energy = g.energy[b];
                        let d_empty = g.distortion(b, energy, 0.0);
                        vt.zero[b] = zero;
                        vt.d_empty[b] = d_empty;
                        vt.r_empty[b] = n as f32 * 0.25;
                        vt.energy[b] = energy;
                        if peak > 1e-12 {
                            let w = &g.weight[b];
                            let e_min_valid = math::ceil32((16.0 / 3.0) * fast_log2((peak_root / 8200.0).max(1e-30))) as i32;
                            let i_min_valid = (STEPS as i32 - 1 - (zero - e_min_valid).max(0)).clamp(0, STEPS as i32 - 2) as usize;
                            let i_est = g.estimate_step(b, zero, n, energy, 0.72 * (n as f32) * p / w.power);
                            let hi = (i_est + 8).max(i_min_valid + 4).min(STEPS - 2);
                            let lo = hi.saturating_sub(17);
                            let n_steps = hi - lo + 1;
                            max_steps = max_steps.max(n_steps);
                            let e_start = zero - (STEPS - 1 - hi) as i32;
                            vt.hi[b] = hi as u32;
                            vt.out_off[b] = total_out;
                            vt.n_steps[b] = n_steps as u32;
                            tasks_buf[n_tasks] = BandTask {
                                gr_idx: gi as u32,
                                start: start as u32,
                                len: n as u32,
                                e_start,
                                n_steps: n_steps as u32,
                                out_off: total_out,
                                peak_root,
                                d_empty,
                                w_noise: w.noise,
                                w_energy: w.energy,
                                w_loss: w.loss,
                                w_scale: w.scale,
                                w_matter: w.matter,
                                w_power: w.power,
                                round,
                                _pad: 0,
                            };
                            n_tasks += 1;
                            total_out += n_steps as u32;
                        }
                    }
                    vt.top = top.min(255 - UNITY);
                    vtasks_buf[n_vbr] = vt;
                    vbr_gr_indices.push((gi, p));
                    n_vbr += 1;
                    continue;
                }

                need_root_copy[gi] = true;
                let mut ct = CbrGrTask {
                    lowest: cbr_lowest as u32,
                    floor,
                    _p0: 0,
                    _p1: 0,
                    d_empty: [0.0; 22],
                    r_empty: [0.0; 22],
                    width: [0.0; 22],
                    hi: [63; 22],
                    out_off: [0; 22],
                    n_steps: [0; 22],
                };
                let mut curves = Vec::with_capacity(nbands);
                for b in 0..nbands {
                    let start = g.layout.edges[b];
                    let end = g.layout.edges[b + 1];
                    let n = end - start;
                    let mut peak = 0f32;
                    for &v in &g.abs_x[start..end] {
                        peak = peak.max(v);
                    }
                    let s = math::sqrt32(peak);
                    let peak_root = s * math::sqrt32(s);
                    let zero = if peak > 1e-12 { (math::ceil32(4.0 * fast_log2(2.0 * peak)) as i32).clamp(-200, 44) } else { -200 };
                    let energy = g.energy[b];
                    let d_empty = g.distortion(b, energy, 0.0);
                    let r_empty = n as f32 * 0.25;
                    let mut c = Curve { zero, best_e: i32::MIN, best_price: 0.0, first: STEPS - 1, stride1_hi: STEPS - 1, d: [0.0; STEPS], r: [0.0; STEPS], width: n as f32 };
                    c.d[STEPS - 1] = d_empty;
                    c.r[STEPS - 1] = r_empty;
                    if is_cbr_long {
                        ct.d_empty[b] = d_empty;
                        ct.r_empty[b] = r_empty;
                        ct.width[b] = n as f32;
                    }
                    if peak > 1e-12 {
                        let w = &g.weight[b];
                        let e_min_valid = math::ceil32((16.0 / 3.0) * fast_log2((peak_root / 8200.0).max(1e-30))) as i32;
                        let i_min_valid = (STEPS as i32 - 1 - (zero - e_min_valid).max(0)).clamp(0, STEPS as i32 - 2) as usize;
                        let (hi, n_steps) = if let Some(p) = tp {
                            let i_est = g.estimate_step(b, zero, n, energy, 0.72 * (n as f32) * p / w.power);
                            let hi = (i_est + 7).max(i_min_valid + 4).min(STEPS - 2);
                            let lo = hi.saturating_sub(15);
                            (hi, hi - lo + 1)
                        } else {
                            let hi = if let Some(p_hi) = hi_price {
                                let thresh = 24.0 * p_hi * n as f32;
                                if d_empty > thresh {
                                    (g.estimate_step(b, zero, n, energy, thresh) + 4).max(i_min_valid + 4).min(STEPS - 2)
                                } else {
                                    STEPS - 2
                                }
                            } else {
                                STEPS - 2
                            };
                            let n_steps = 36.min(hi + 1);
                            (hi, n_steps)
                        };
                        max_steps = max_steps.max(n_steps);
                        let e_start = zero - (STEPS - 1 - hi) as i32;
                        if is_cbr_long {
                            ct.hi[b] = hi as u32;
                            ct.out_off[b] = total_out;
                            ct.n_steps[b] = n_steps as u32;
                        }
                        tasks_buf[n_tasks] = BandTask {
                            gr_idx: gi as u32,
                            start: start as u32,
                            len: n as u32,
                            e_start,
                            n_steps: n_steps as u32,
                            out_off: total_out,
                            peak_root,
                            d_empty,
                            w_noise: w.noise,
                            w_energy: w.energy,
                            w_loss: w.loss,
                            w_scale: w.scale,
                            w_matter: w.matter,
                            w_power: w.power,
                            round,
                            _pad: 0,
                        };
                        n_tasks += 1;
                        meta.push((gi, b, hi, total_out as usize, n_steps));
                        total_out += n_steps as u32;
                    } else {
                        c.best_e = zero;
                        c.best_price = tp.unwrap_or(0.0);
                    }
                    curves.push(c);
                }
                g.curves = curves;
                if is_cbr_long {
                    ctasks_buf[n_cbr] = ct;
                    cbr_gr_indices.push(gi);
                    n_cbr += 1;
                }
            }
        }
        if n_tasks == 0 && n_vbr == 0 {
            return Some(PendingMeasureBatch {
                pending: None,
                meta,
                vbr_gr_indices,
                cbr_gr_indices: Vec::new(),
                need_root_copy,
                target_prices: target_prices.to_vec(),
                floor,
                hi_price,
                cbr_prices: cbr_prices.map(|(p, l)| (*p, l)),
            });
        }
        let pending = stage.begin(
            n_tasks,
            max_steps,
            total_out as usize,
            n_vbr,
            n_cbr,
            cbr_prices.map(|(p, _)| p),
            &tables.pow43,
            &tables.step,
            &tables.inverse,
            &tables.packed.w,
        )?;
        Some(PendingMeasureBatch {
            pending: Some(pending),
            meta,
            vbr_gr_indices,
            cbr_gr_indices,
            need_root_copy,
            target_prices: target_prices.to_vec(),
            floor,
            hi_price,
            cbr_prices: cbr_prices.map(|(p, l)| (*p, l)),
        })
    }

    pub fn is_measured(&self) -> bool {
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        if self.prebaked.is_some() {
            return true;
        }
        !self.curves.is_empty()
    }

    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    pub fn has_curves(&self) -> bool {
        !self.curves.is_empty()
    }

    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    pub fn clear_prebaked(&mut self) {
        self.prebaked = None;
        self.prebaked_est = None;
    }

    /// Rough need of bits: that of noise at the allowed level.
    pub fn need(&self) -> f32 {
        let mut total = 0.0f32;
        for b in 0..self.layout.nbands {
            let w = &self.weight[b];
            if w.energy > 0.0 {
                let n = (self.layout.edges[b + 1] - self.layout.edges[b]) as f32;
                total += n * fast_log2(1.0 + w.noise / w.energy);
            }
        }
        total
    }

    /// Distortion of a band from its noise energy and the energy that is left.
    #[inline(always)]
    fn distortion(&self, b: usize, noise: f32, energy: f32) -> f32 {
        let w = &self.weight[b];
        let lost = if w.energy == 0.0 {
            0.0
        } else {
            1.0 - energy * w.energy
        };
        let lost = lost.max(0.0);
        let n = noise * w.noise;
        w.scale * (w.matter * if w.power == 1.0 { n } else { fast_exp2(w.power * fast_log2(n)) } + w.loss * (lost * lost))
    }

    /// Fused single-pass quantization + distortion + Huffman bit estimate (no temporary `ix` buffer).
    /// Returns `(distortion, bits)`, or `(0.0, -1.0)` if `max_est > MAX_VALUE` (avoids stack sret).
    #[inline]
    fn eval_step(&self, b: usize, e: i32, peak_root: f32, d_zero_4: &mut Option<f32>) -> (f32, f32) {
        let start = self.layout.edges[b];
        let end = self.layout.edges[b + 1];
        let abs_x = &self.abs_x[start..end];
        let root = &self.root[start..end];
        let n = abs_x.len();
        let round = self.tables.shape.round;
        let idx = (e + 256) as usize;
        let (step, inv) = (self.tables.step[idx], self.tables.inverse[idx]);
        let max_est = fma(peak_root, inv, round) as i32;
        if max_est > MAX_VALUE as i32 {
            return (0.0, -1.0);
        }
        if max_est == 0 {
            let d0 = *d_zero_4.get_or_insert_with(|| {
                let mut noise = [0f32; 4];
                let xs = abs_x.chunks_exact(4);
                for (k, &ax) in xs.remainder().iter().enumerate() {
                    noise[k] = fma(ax, ax, noise[k]);
                }
                for chunk in xs {
                    for k in 0..4 {
                        noise[k] = fma(chunk[k], chunk[k], noise[k]);
                    }
                }
                self.distortion(b, noise[0] + noise[1] + noise[2] + noise[3], 0.0)
            });
            return (d0, (n / 4) as f32);
        }
        let pow43 = &self.tables.pow43;
        let len_sign = &self.tables.packed.len_sign;
        let xs = abs_x.chunks_exact(4);
        let rs = root.chunks_exact(4);
        let rem_x = xs.remainder();
        let rem_r = rs.remainder();

        // Single-book `[u8; 256]` Huffman bit estimate per max class (256 B L1 table vs 4 KB `w` tables;
        // `finish()` still runs 100% exact multi-book `huffman::plan`).
        let (n_sum, l_sum, r_bits): (f32, f32, u32) = match max_est {
            1 => {
                let s2 = step * step;
                let step_bits = step.to_bits();
                let s2_bits = s2.to_bits();
                let mut noise = [0f32; 4];
                let mut left = [0f32; 4];
                let mut pq = 0u32;
                for (ax, r) in xs.zip(rs) {
                    let mut mask = [0u32; 4];
                    for k in 0..4 {
                        mask[k] = 0u32.wrapping_sub((fma(r[k], inv, round) >= 1.0) as u32);
                    }
                    let mut yv = [0f32; 4];
                    for k in 0..4 {
                        yv[k] = f32::from_bits(step_bits & mask[k]);
                    }
                    let mut l2 = [0f32; 4];
                    for k in 0..4 {
                        l2[k] = f32::from_bits(s2_bits & mask[k]);
                    }
                    let mut dv = [0f32; 4];
                    for k in 0..4 {
                        dv[k] = ax[k] - yv[k];
                    }
                    for k in 0..4 {
                        noise[k] = fma(dv[k], dv[k], noise[k]);
                    }
                    for k in 0..4 {
                        left[k] += l2[k];
                    }
                    let qi = (((mask[0] & 8) | (mask[1] & 4)) | ((mask[2] & 2) | (mask[3] & 1))) as usize;
                    pq += PAIR_QUAD1[qi];
                }
                if rem_x.is_empty() {
                    (
                        noise[0] + noise[1] + noise[2] + noise[3],
                        left[0] + left[1] + left[2] + left[3],
                        (pq & 0xffff).min(pq >> 16),
                    )
                } else {
                    let mut pb = pq & 0xffff;
                    let (n_sum, l_sum) = if rem_x.len() >= 2 {
                        let c0 = (fma(rem_r[0], inv, round) >= 1.0) as u32;
                        let c1 = (fma(rem_r[1], inv, round) >= 1.0) as u32;
                        let y0 = if c0 != 0 { step } else { 0.0 };
                        let y1 = if c1 != 0 { step } else { 0.0 };
                        let (d0, d1) = (rem_x[0] - y0, rem_x[1] - y1);
                        pb += len_sign[HUFF_BOOK[1] as usize][((c0 << 4) | c1) as usize & 255] as u32;
                        (
                            (noise[0] + d0 * d0) + (noise[1] + d1 * d1) + noise[2] + noise[3],
                            (left[0] + y0 * y0) + (left[1] + y1 * y1) + left[2] + left[3],
                        )
                    } else {
                        (noise[0] + noise[1] + noise[2] + noise[3], left[0] + left[1] + left[2] + left[3])
                    };
                    (n_sum, l_sum, pb)
                }
            }
            2..=15 => {
                let table = match max_est {
                    2 => 2,
                    3 => 6,
                    4..=5 => 8,
                    6..=7 => 11,
                    _ => 13,
                };
                let ls = &len_sign[HUFF_BOOK[table] as usize];
                let mut noise = [0f32; 4];
                let mut left = [0f32; 4];
                let (mut b0, mut b1) = (0u32, 0u32);
                for (ax, r) in xs.zip(rs) {
                    let mut cv = [0u32; 4];
                    for k in 0..4 {
                        cv[k] = (fma(r[k], inv, round) as u32) & 15;
                    }
                    let (c0, c1, c2, c3) = (cv[0] as usize, cv[1] as usize, cv[2] as usize, cv[3] as usize);
                    let pv = [pow43[c0], pow43[c1], pow43[c2], pow43[c3]];
                    let mut yv = [0f32; 4];
                    for k in 0..4 {
                        yv[k] = pv[k] * step;
                    }
                    let mut dv = [0f32; 4];
                    for k in 0..4 {
                        dv[k] = ax[k] - yv[k];
                    }
                    for k in 0..4 {
                        noise[k] = fma(dv[k], dv[k], noise[k]);
                    }
                    for k in 0..4 {
                        left[k] = fma(yv[k], yv[k], left[k]);
                    }
                    b0 += ls[(c0 << 4) | c1] as u32;
                    b1 += ls[(c2 << 4) | c3] as u32;
                }
                if rem_x.len() >= 2 {
                    let c0 = (fma(rem_r[0], inv, round) as usize) & 15;
                    let c1 = (fma(rem_r[1], inv, round) as usize) & 15;
                    let y0 = pow43[c0] * step;
                    let y1 = pow43[c1] * step;
                    let (d0, d1) = (rem_x[0] - y0, rem_x[1] - y1);
                    let rn = [d0 * d0, d1 * d1, 0.0, 0.0];
                    let rl = [y0 * y0, y1 * y1, 0.0, 0.0];
                    for k in 0..4 {
                        noise[k] += rn[k];
                        left[k] += rl[k];
                    }
                    b0 += ls[(c0 << 4) | c1] as u32;
                }
                (noise[0] + noise[1] + noise[2] + noise[3], left[0] + left[1] + left[2] + left[3], b0 + b1)
            }
            _ => {
                const A: [u8; 14] = [16, 16, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23, 23, 23];
                let bits = (16 - ((max_est as u16) - 15).leading_zeros() as usize).min(13);
                let lin = LINBITS[A[bits] as usize] as u32;
                let ls = &len_sign[HUFF_BOOK[16] as usize];
                let mut noise = [0f32; 4];
                let mut left = [0f32; 4];
                let mut b0 = 0u32;
                let mut esc_v = [0u32; 4];
                for (ax, r) in xs.zip(rs) {
                    let mut cv = [0u32; 4];
                    let mut mv = [0u32; 4];
                    for k in 0..4 {
                        let c = (fma(r[k], inv, round) as u32) & (POWERS as u32 - 1);
                        cv[k] = c;
                        mv[k] = c.min(15);
                        esc_v[k] += (c >= 15) as u32;
                    }
                    let pv = [
                        pow43[cv[0] as usize],
                        pow43[cv[1] as usize],
                        pow43[cv[2] as usize],
                        pow43[cv[3] as usize],
                    ];
                    let mut yv = [0f32; 4];
                    for k in 0..4 {
                        yv[k] = pv[k] * step;
                    }
                    let mut dv = [0f32; 4];
                    for k in 0..4 {
                        dv[k] = ax[k] - yv[k];
                    }
                    for k in 0..4 {
                        noise[k] = fma(dv[k], dv[k], noise[k]);
                    }
                    for k in 0..4 {
                        left[k] = fma(yv[k], yv[k], left[k]);
                    }
                    b0 += ls[((mv[0] << 4) | mv[1]) as usize & 255] as u32
                        + ls[((mv[2] << 4) | mv[3]) as usize & 255] as u32;
                }
                let mut esc = esc_v[0] + esc_v[1] + esc_v[2] + esc_v[3];
                if rem_x.len() >= 2 {
                    let c0 = (fma(rem_r[0], inv, round) as usize) & (POWERS - 1);
                    let c1 = (fma(rem_r[1], inv, round) as usize) & (POWERS - 1);
                    let y0 = pow43[c0] * step;
                    let y1 = pow43[c1] * step;
                    let (d0, d1) = (rem_x[0] - y0, rem_x[1] - y1);
                    let rn = [d0 * d0, d1 * d1, 0.0, 0.0];
                    let rl = [y0 * y0, y1 * y1, 0.0, 0.0];
                    for k in 0..4 {
                        noise[k] += rn[k];
                        left[k] += rl[k];
                    }
                    b0 += ls[(c0.min(15) << 4) | c1.min(15)] as u32;
                    esc += (c0 >= 15) as u32 + (c1 >= 15) as u32;
                }
                (noise[0] + noise[1] + noise[2] + noise[3], left[0] + left[1] + left[2] + left[3], b0 + lin * esc)
            }
        };
        let d = self.distortion(b, n_sum, l_sum);
        (d, r_bits as f32)
    }

    #[inline(always)]
    fn estimate_step(&self, b: usize, zero: i32, n: usize, energy: f32, d_target: f32) -> usize {
        let w = &self.weight[b];
        if w.scale > 0.0 && w.matter > 0.0 && w.noise > 0.0 && energy > 1e-20 {
            let log_n_target = fast_log2((d_target / (w.scale * w.matter)).max(1e-30)) / w.power - fast_log2(w.noise);
            // noise(e) ~= 0.148 * n^0.75 * energy^0.25 * 2^(3e/8)
            let log_base = -2.7563 + 0.75 * fast_log2(n as f32) + 0.25 * fast_log2(energy);
            let e_est = math::round32((8.0 / 3.0) * (log_n_target - log_base)) as i32;
            let delta = (zero - e_est).clamp(1, STEPS as i32 - 1) as usize;
            STEPS - 1 - delta
        } else {
            STEPS - 1
        }
    }

    fn curve_into(&self, b: usize, floor: f32, target_price: Option<f32>, hi_price: Option<f32>, c: &mut Curve) {
        let start = self.layout.edges[b];
        let end = self.layout.edges[b + 1];
        let n = end - start;
        let peak = self.peak_x[b];
        let peak_root = self.peak_root[b];
        let zero = if peak > 1e-12 { (math::ceil32(4.0 * fast_log2(2.0 * peak)) as i32).clamp(-200, 44) } else { -200 };
        let energy = self.energy[b];
        c.zero = zero;
        c.best_e = i32::MIN;
        c.best_price = 0.0;
        c.first = STEPS - 1;
        c.stride1_hi = STEPS - 1;
        c.width = n as f32;
        c.d[STEPS - 1] = self.distortion(b, energy, 0.0);
        c.r[STEPS - 1] = n as f32 * 0.25; // empty quads, if anything follows
        if peak <= 1e-12 {
            c.best_e = zero;
            c.best_price = target_price.unwrap_or(0.0);
            return;
        }
        let floor_n = floor * n as f32;
        let mut d_zero_4: Option<f32> = None;

        if let Some(p) = target_price {
            // VBR fast path: analytically estimate optimal step `i_est`, locally bracket minimum of `d + p*r`,
            // then evaluate exact stride-1 in `[best_i - 2 ..= best_i + 2]` (~5-6 evals per band!).
            let w = &self.weight[b];
            let i_est = self.estimate_step(b, zero, n, energy, 0.72 * (n as f32) * p / w.power);

            let mut evaluated = 1u64 << (STEPS - 1);
            let mut eval_at = |idx: usize, c: &mut Curve, d_zero_4: &mut Option<f32>| -> (f32, f32) {
                let idx = idx & (STEPS - 1);
                let bit = 1u64 << idx;
                if (evaluated & bit) != 0 {
                    return (c.d[idx], c.r[idx]);
                }
                let e = zero - (STEPS - 1 - idx) as i32;
                if e < -UNITY {
                    return (0.0, -1.0);
                }
                let res = self.eval_step(b, e, peak_root, d_zero_4);
                if res.1 >= 0.0 {
                    c.d[idx] = res.0;
                    c.r[idx] = res.1;
                    evaluated |= bit;
                }
                res
            };

            let mut best_i = STEPS - 1;
            let mut best_j = c.d[STEPS - 1] + p * c.r[STEPS - 1];
            // Early exit for very quiet bands where empty band is already optimal.
            if c.d[STEPS - 1] < 0.75 * p * n as f32 {
                let probe = i_est.max(STEPS - 5).min(STEPS - 2);
                let (d, r) = eval_at(probe, c, &mut d_zero_4);
                if r >= 0.0 && d + p * r >= best_j {
                    c.first = probe;
                    c.best_e = zero;
                    c.best_price = p;
                    if STEPS - 1 > probe + 1 {
                        let span = (STEPS - 1 - probe) as f32;
                        let (mut dv, r0) = (c.d[probe], c.r[probe]);
                        let dr = (c.r[STEPS - 1] - r0) / span;
                        let mult = fast_exp2(fast_log2((c.d[STEPS - 1] / dv.max(1e-30)).max(1e-30)) / span);
                        let mut rv = r0;
                        for m in probe + 1..STEPS - 1 {
                            dv *= mult;
                            rv += dr;
                            c.d[m] = dv;
                            c.r[m] = rv;
                        }
                    }
                    return;
                }
            }
            // Evaluate `i_est` (stepping up if it overflows MAX_VALUE or goes below -UNITY).
            let mut cur = i_est;
            while cur < STEPS - 1 {
                let (d, r) = eval_at(cur, c, &mut d_zero_4);
                if r >= 0.0 {
                    let j = d + p * r;
                    let better = j < best_j;
                    best_j = if better { j } else { best_j };
                    best_i = if better { cur } else { best_i };
                    break;
                }
                cur = (cur + 4).min(STEPS - 1);
            }
            // Probe downward (finer) at stride 3 while improving.
            let mut down = cur;
            while down >= 3 {
                let next = down - 3;
                let (d, r) = eval_at(next, c, &mut d_zero_4);
                if r < 0.0 {
                    break;
                }
                let j = d + p * r;
                if j < best_j {
                    best_j = j;
                    best_i = next;
                } else {
                    break;
                }
                down = next;
                if d < floor_n {
                    break;
                }
            }
            // Probe upward (coarser) at stride 3 only if downward didn't move past cur.
            if best_i >= cur {
                let mut up = cur;
                while up + 3 < STEPS - 1 {
                    let next = up + 3;
                    let (d, r) = eval_at(next, c, &mut d_zero_4);
                    if r >= 0.0 {
                        let j = d + p * r;
                        if j < best_j {
                            best_j = j;
                            best_i = next;
                        } else {
                            break;
                        }
                    }
                    up = next;
                }
            }
            // Exact stride-1 refinement in `[best_i - 2 ..= best_i + 2]` around the optimum (branchless best update).
            let lo_ref = best_i.saturating_sub(2);
            let hi_ref = (best_i + 2).min(STEPS - 2);
            for k in (lo_ref..=hi_ref).rev() {
                let (d, r) = eval_at(k, c, &mut d_zero_4);
                if r >= 0.0 {
                    let j = d + p * r;
                    let better = j < best_j;
                    best_j = if better { j } else { best_j };
                    best_i = if better { k } else { best_i };
                }
            }
            let first = evaluated.trailing_zeros() as usize;
            let mut prev = first;
            let mut mask = evaluated & !(1u64 << first);
            while mask != 0 {
                let k = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if k == prev + 2 {
                    c.d[prev + 1] = math::sqrt32(c.d[prev] * c.d[k]);
                    c.r[prev + 1] = 0.5 * (c.r[prev] + c.r[k]);
                } else if k > prev + 2 {
                    let span = (k - prev) as f32;
                    let (mut dv, mut rv) = (c.d[prev], c.r[prev]);
                    let dr = (c.r[k] - rv) / span;
                    let mult = fast_exp2(fast_log2((c.d[k] / dv.max(1e-30)).max(1e-30)) / span);
                    for m in prev + 1..k {
                        dv *= mult;
                        rv += dr;
                        c.d[m] = dv;
                        c.r[m] = rv;
                    }
                }
                prev = k;
            }
            c.first = first;
            c.best_e = zero - (STEPS - 1 - best_i) as i32;
            c.best_price = p;
            return;
        }

        // CBR/ABR path: stride-4 coarse anchor above `24 * hi_price * n`, then exact stride-1 through active range.
        let mut i = STEPS - 1;
        if let Some(p_hi) = hi_price {
            let coarse_thresh = 24.0 * p_hi * n as f32;
            if c.d[STEPS - 1] > coarse_thresh {
                let i_hi = self.estimate_step(b, zero, n, energy, coarse_thresh);
                while i >= i_hi + 4 && c.d[i] > coarse_thresh {
                    let next_i = i - 4;
                    let e = zero - (STEPS - 1 - next_i) as i32;
                    if e < -UNITY || c.d[i] < floor_n {
                        break;
                    }
                    let (d, r) = self.eval_step(b, e, peak_root, &mut d_zero_4);
                    if r < 0.0 {
                        break;
                    }
                    c.d[next_i] = d;
                    c.r[next_i] = r;
                    let (d_hi, r_hi) = (c.d[i], c.r[i]);
                    let d_mid = math::sqrt32(d_hi * d);
                    c.d[i - 2] = d_mid;
                    c.d[i - 1] = math::sqrt32(d_hi * d_mid);
                    c.d[i - 3] = math::sqrt32(d_mid * d);
                    for k in 1..4 {
                        let t = k as f32 * 0.25;
                        c.r[i - k] = r_hi + t * (r - r_hi);
                    }
                    c.first = next_i;
                    i = next_i;
                }
            }
        }
        c.stride1_hi = i;
        while i >= 1 {
            i -= 1;
            let e = zero - (STEPS - 1 - i) as i32;
            if e < -UNITY || c.d[i + 1] < floor_n {
                break;
            }
            let (d, r) = self.eval_step(b, e, peak_root, &mut d_zero_4);
            if r < 0.0 {
                break;
            }
            c.d[i] = d;
            c.r[i] = r;
            c.first = i;
        }
    }

    /// Distortion and bits at each price if every band could choose its step freely.
    #[inline(never)]
    pub fn estimate(&self, prices: &[f32], out: &mut [(f32, f32)]) {
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        if let Some(ref pe) = self.prebaked_est {
            if !prices.is_empty() && prices.len() == 42 - pe.lowest && prices[0] == pe.first_price {
                for (dst, &(d, r)) in out.iter_mut().zip(&pe.est[pe.lowest..]) {
                    dst.0 += d;
                    dst.1 += r;
                }
                return;
            }
        }
        let (mut silent_d, mut silent_r) = (0f32, 0f32);
        // Each hull entry stores `(d, r, dd_from_prev, dr_from_prev)` so popping never reloads `hull[n - 2]`.
        let mut hull = [(0f32, 0f32, 0f32, 0f32); STEPS];
        for c in &self.curves {
            let first = c.first.min(STEPS - 1);
            if first == STEPS - 1 {
                silent_d += c.d[STEPS - 1];
                silent_r += c.r[STEPS - 1];
                continue;
            }
            // the lower convex hull, from the empty band on; measured steps only (at most STEPS vertices)
            let mut top_d = c.d[STEPS - 1];
            let mut top_r = c.r[STEPS - 1];
            hull[0] = (top_d, top_r, 0.0, 0.0);
            let mut n = 1usize;
            let mut prev_dd = 0.0f32;
            let mut prev_dr = 0.0f32;
            // Skip interpolated stride-4 midpoints above `c.stride1_hi` when building the convex hull.
            let s1 = c.stride1_hi.clamp(first, STEPS - 1);
            let mut k = STEPS - 1;
            while k >= s1 + 4 {
                k -= 4;
                let (pd, pr) = (c.d[k], c.r[k]);
                if pd >= top_d {
                    continue;
                }
                if pr <= top_r {
                    loop {
                        n -= 1;
                        if n == 0 {
                            break;
                        }
                        (top_d, top_r, prev_dd, prev_dr) = hull[(n - 1) & 63];
                        if pr > top_r {
                            break;
                        }
                    }
                }
                let mut cur_dd = top_d - pd;
                let mut cur_dr = pr - top_r;
                while n > 1 && prev_dd * cur_dr <= cur_dd * prev_dr {
                    n -= 1;
                    (top_d, top_r, prev_dd, prev_dr) = hull[(n - 1) & 63];
                    cur_dd = top_d - pd;
                    cur_dr = pr - top_r;
                }
                hull[n & 63] = (pd, pr, cur_dd, cur_dr);
                (top_d, top_r, prev_dd, prev_dr) = (pd, pr, cur_dd, cur_dr);
                n += 1;
            }
            let hi_s1 = k.max(first);
            for (&pd, &pr) in c.d[first..hi_s1].iter().zip(&c.r[first..hi_s1]).rev() {
                if pd >= top_d {
                    continue;
                }
                if pr <= top_r {
                    loop {
                        n -= 1;
                        if n == 0 {
                            break;
                        }
                        (top_d, top_r, prev_dd, prev_dr) = hull[(n - 1) & 63];
                        if pr > top_r {
                            break;
                        }
                    }
                }
                let mut cur_dd = top_d - pd;
                let mut cur_dr = pr - top_r;
                while n > 1 && prev_dd * cur_dr <= cur_dd * prev_dr {
                    n -= 1;
                    (top_d, top_r, prev_dd, prev_dr) = hull[(n - 1) & 63];
                    cur_dd = top_d - pd;
                    cur_dr = pr - top_r;
                }
                hull[n & 63] = (pd, pr, cur_dd, cur_dr);
                (top_d, top_r, prev_dd, prev_dr) = (pd, pr, cur_dd, cur_dr);
                n += 1;
            }
            if n == 1 {
                silent_d += hull[0].0;
                silent_r += hull[0].1;
                continue;
            }
            let last = (n - 1).min(STEPS - 1);
            let mut i = 0usize;
            let mut cur_h = (hull[0].0, hull[0].1);
            let mut next_e = hull[1];
            let mut cur_dd = next_e.2;
            let mut cur_dr = next_e.3;
            for (&price, out) in prices.iter().zip(out.iter_mut()).rev() {
                if cur_dd > price * cur_dr {
                    loop {
                        i += 1;
                        cur_h = (next_e.0, next_e.1);
                        if i >= last {
                            cur_dd = -1.0;
                            cur_dr = 0.0;
                            break;
                        }
                        next_e = hull[(i + 1) & 63];
                        cur_dd = next_e.2;
                        cur_dr = next_e.3;
                        if cur_dd <= price * cur_dr {
                            break;
                        }
                    }
                }
                out.0 += cur_h.0;
                out.1 += cur_h.1;
            }
        }
        if silent_d != 0.0 || silent_r != 0.0 {
            for out in out.iter_mut() {
                out.0 += silent_d;
                out.1 += silent_r;
            }
        }
    }

    /// Fast exact single-price estimate (used when only one price is needed, e.g. VBR level 0).
    pub fn estimate_one(&self, price: f32) -> (f32, f32) {
        let (mut sum_d, mut sum_r) = (0f32, 0f32);
        for c in &self.curves {
            let mut best = (c.d[STEPS - 1], c.r[STEPS - 1]);
            for k in (c.first..STEPS - 1).rev() {
                let (d, r) = (c.d[k], c.r[k]);
                if best.0 - d > price * (r - best.1) {
                    best = (d, r);
                }
            }
            sum_d += best.0;
            sum_r += best.1;
        }
        (sum_d, sum_r)
    }

    /// No values at all, which always fits.
    pub fn nothing(&self) -> Choice {
        let mut c = Choice::default();
        self.nothing_into(&mut c);
        c
    }

    /// Writes the empty choice directly into `c` (avoids 1.25 KB by-value copy).
    pub fn nothing_into(&self, c: &mut Choice) {
        c.gain = UNITY as u8;
        c.scale = 0;
        c.preflag = false;
        c.compress = 0;
        c.subblock = [0; 3];
        c.sf = [0; 39];
        c.coding = Coding::default();
        c.bits = 0;
        c.distortion = self.curves.iter().map(|cv| cv.d[STEPS - 1]).sum::<f32>().min(1e30);
        c.ix.fill(0);
    }

    /// Best choice at a price per bit, or at the least higher one at which it fits into a granule.
    #[cfg_attr(not(any(test, all(feature = "apple", target_vendor = "apple"))), allow(dead_code))]
    pub fn fit(&self, price: f32, full: bool) -> Choice {
        let mut c = Choice::default();
        self.fit_into(price, full, &mut c);
        c
    }

    /// Like `fit`, writing directly into `c` to avoid copying 1.25 KB `Choice` up the call stack.
    pub fn fit_into(&self, price: f32, full: bool, c: &mut Choice) {
        let (_band_state, _d_band) = self.fit_unpolished_into(price, full, c);
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        if full && price < 1e8 && c.distortion.is_finite() && self.curves.is_empty() && self.prebaked.is_some() {
            let (mut band_state, mut d_band) = (_band_state, _d_band);
            let mut item = [(self, c, price, &mut band_state, &mut d_band)];
            Granule::polish_batch_gpu(&mut item);
        }
    }

    /// Like `fit`, but stops right before `polish` so callers can batch GPU polish across an entire chunk.
    #[cfg_attr(not(all(feature = "apple", target_vendor = "apple")), allow(dead_code))]
    pub fn fit_unpolished(&self, price: f32, full: bool) -> (Choice, [(f32, f32); 39], [f32; 39]) {
        let mut c = Choice::default();
        let (st, db) = self.fit_unpolished_into(price, full, &mut c);
        (c, st, db)
    }

    fn fit_unpolished_into(&self, price: f32, full: bool, c: &mut Choice) -> ([(f32, f32); 39], [f32; 39]) {
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        if let Some(ref pb) = self.prebaked {
            if pb.price == price {
                let o = &pb.out;
                c.gain = o.gain;
                c.scale = o.scale;
                c.preflag = o.preflag != 0;
                c.compress = o.compress;
                c.subblock = [0; 3];
                c.sf[..21].copy_from_slice(&o.sf);
                c.sf[21..].fill(0);
                c.ix = o.ix;
                c.coding = Coding::default();
                c.bits = 0;
                c.distortion = 0.0;
                let mut band_state = [(0f32, 0f32); 39];
                let mut band_step = [0f32; 39];
                let mut band_max = [0u16; 39];
                for b in 0..22 {
                    band_state[b] = (o.band_noise[b], o.band_left[b]);
                    band_step[b] = o.band_step[b];
                    band_max[b] = o.band_max[b];
                }
                let mut d_band = [0f32; 39];
                self.finish_from_quantized(c, price, full, &mut band_state, &band_step, &band_max, &mut d_band);
                if c.distortion.is_finite() {
                    return (band_state, d_band);
                }
            }
            if self.curves.is_empty() {
                let mut tmp = self.clone();
                tmp.prebaked = None;
                tmp.measure(price * self.tables.shape.refine, Some(price), None);
                return tmp.fit_unpolished_into(price, full, c);
            }
        }
        // small steps first; ever larger ones reach any scale of distortion
        let (mut p, mut step) = (price, 1.05);
        while p < 1e30 {
            let (st, db) = self.search_unpolished_into(p, full, c);
            if c.distortion.is_finite() {
                return (st, db);
            }
            p *= step;
            step *= 1.05;
        }
        self.nothing_into(c);
        ([(0f32, 0f32); 39], [0f32; 39])
    }

    /// Best choice at a price per bit. Without `full` a draft that is a few percent worse.
    #[cfg(test)]
    pub fn search(&self, price: f32, full: bool) -> Choice {
        let mut c = Choice::default();
        let _ = self.search_unpolished_into(price, full, &mut c);
        c
    }

    #[inline(never)]
    fn fill_long_cost<const COLS: usize, const LIM_LOW: usize, const LIM_HIGH: usize>(
        &self,
        price: f32,
        top_win: i32,
        cost: &mut [[f32; COLS]; 22],
    ) {
        for (b, (a, c)) in cost.iter_mut().zip(&self.curves).enumerate() {
            let lim = if b < 11 {
                LIM_LOW
            } else if b < 21 {
                LIM_HIGH
            } else {
                LONG_GAINS
            };
            let row = &mut a[..lim];
            let slope = price * c.width * 0.1875;
            let diff = top_win - c.zero;
            let n_known = STEPS - c.first;
            if diff >= 0 {
                let ahead = (diff as usize).min(lim);
                let known = (ahead + n_known).min(lim);
                let empty_j = c.d[STEPS - 1] + price * c.r[STEPS - 1];
                row[..ahead].fill(empty_j);
                let take = known - ahead;
                if take > 0 {
                    let ds = &c.d[STEPS - take..STEPS];
                    let rs = &c.r[STEPS - take..STEPS];
                    let mut dst_ch = row[ahead..known].chunks_exact_mut(4);
                    let d_ch = ds.rchunks_exact(4);
                    let r_ch = rs.rchunks_exact(4);
                    for ((dst, d), r) in (&mut dst_ch).zip(d_ch).zip(r_ch) {
                        let d4 = [d[3], d[2], d[1], d[0]];
                        let r4 = [r[3], r[2], r[1], r[0]];
                        for l in 0..4 {
                            dst[l] = d4[l] + price * r4[l];
                        }
                    }
                    let rem = dst_ch.into_remainder();
                    let rlen = rem.len();
                    for (l, dst) in rem.iter_mut().enumerate() {
                        let idx = rlen - 1 - l;
                        *dst = ds[idx] + price * rs[idx];
                    }
                }
                if known < lim {
                    let mut last = row[known - 1];
                    for dst in &mut row[known..] {
                        last += slope;
                        *dst = last;
                    }
                }
            } else {
                let skip = (-diff) as usize;
                let avail = n_known.saturating_sub(skip);
                let known = avail.min(lim);
                if known > 0 {
                    let hi = STEPS - skip;
                    let ds = &c.d[hi - known..hi];
                    let rs = &c.r[hi - known..hi];
                    let mut dst_ch = row[..known].chunks_exact_mut(4);
                    let d_ch = ds.rchunks_exact(4);
                    let r_ch = rs.rchunks_exact(4);
                    for ((dst, d), r) in (&mut dst_ch).zip(d_ch).zip(r_ch) {
                        let d4 = [d[3], d[2], d[1], d[0]];
                        let r4 = [r[3], r[2], r[1], r[0]];
                        for l in 0..4 {
                            dst[l] = d4[l] + price * r4[l];
                        }
                    }
                    let rem = dst_ch.into_remainder();
                    let rlen = rem.len();
                    for (l, dst) in rem.iter_mut().enumerate() {
                        let idx = rlen - 1 - l;
                        *dst = ds[idx] + price * rs[idx];
                    }
                    if known < lim {
                        let mut last = row[known - 1];
                        for dst in &mut row[known..] {
                            last += slope;
                            *dst = last;
                        }
                    }
                } else {
                    let extra = skip - (n_known - 1);
                    let mut last = (c.d[c.first] + price * c.r[c.first]) + (extra as f32) * slope;
                    for dst in row.iter_mut() {
                        *dst = last;
                        last += slope;
                    }
                }
            }
        }
    }

    /// Like `search`, but stops right before `polish` and writes directly into `out`.
    #[inline(never)]
    fn search_unpolished_into(&self, price: f32, full: bool, out: &mut Choice) -> ([(f32, f32); 39], [f32; 39]) {
        let top = self.curves.iter().map(|c| c.zero).max().unwrap().min(255 - UNITY);
        let new = || Pick { cost: f32::MAX, ..Default::default() };
        let mut best = [new(), new(), new(), new()];
        if self.layout.block == Block::Short {
            let gains = GAINS.min((top + UNITY + 1) as usize);
            let mut cost = [[0f32; GAINS + 64]; 39];
            self.fill_short_cost(price, top, &mut cost);
            self.short_config_shift::<2>(&cost, price, 0, gains, &mut best[0]);
            self.short_config_shift::<4>(&cost, price, 1, gains, &mut best[2]);
            return self.finalize_picks_into(&cost, top, price, full, &mut best, out);
        }
        // Long blocks (~95% of granules): find highest band optimum without allocating a 5.6 KB `j_rev` buffer,
        // then center a 16-gain window on it and compute `d + price * r` directly into `cost`.
        let mut top_e = -UNITY;
        let mut min_coded_e = 255 - UNITY;
        for c in &self.curves {
            let be = if c.best_price == price {
                c.best_e
            } else if c.first == STEPS - 1 {
                c.zero
            } else {
                let mut bk = STEPS - 1;
                let mut bj = c.d[STEPS - 1] + price * c.r[STEPS - 1];
                let ds = &c.d[c.first..STEPS - 1];
                let rs = &c.r[c.first..STEPS - 1];
                let d_ch = ds.rchunks_exact(4);
                let r_ch = rs.rchunks_exact(4);
                let d_rem = d_ch.remainder();
                let r_rem = r_ch.remainder();
                let mut best_j = [bj; 4];
                let mut best_k = [STEPS - 1; 4];
                let mut k_hi = STEPS - 2;
                for (dc, rc) in d_ch.zip(r_ch) {
                    let d4 = [dc[3], dc[2], dc[1], dc[0]];
                    let r4 = [rc[3], rc[2], rc[1], rc[0]];
                    let k4 = [k_hi, k_hi - 1, k_hi - 2, k_hi - 3];
                    for l in 0..4 {
                        let j = d4[l] + price * r4[l];
                        let better = j < best_j[l];
                        best_j[l] = if better { j } else { best_j[l] };
                        best_k[l] = if better { k4[l] } else { best_k[l] };
                    }
                    k_hi = k_hi.wrapping_sub(4);
                }
                for l in 0..4 {
                    if best_j[l] < bj || (best_j[l] == bj && best_k[l] > bk) {
                        bj = best_j[l];
                        bk = best_k[l];
                    }
                }
                for l in (0..d_rem.len()).rev() {
                    let j = d_rem[l] + price * r_rem[l];
                    if j < bj {
                        bj = j;
                        bk = c.first + l;
                    }
                }
                c.zero - (STEPS - 1 - bk) as i32
            };
            if be > top_e {
                top_e = be;
            }
            if be < c.zero && be < min_coded_e {
                min_coded_e = be;
            }
        }
        let top_win = (top_e + 4).min(top);
        let gains = LONG_GAINS.min((top_win + UNITY + 1).max(1) as usize);
        let need_scale1 = top_win - min_coded_e > 24;
        if self.layout.lsf {
            // In LSF table 0 preflag is always zero, so high bands skip `PRETAB` padding and the `pre = 1` search.
            if need_scale1 {
                let mut cost = [[0f32; LONG_GAINS + 64]; 22];
                self.fill_long_cost::<{ LONG_GAINS + 64 }, 76, 44>(price, top_win, &mut cost);
                self.long_config_lsf_shift::<{ LONG_GAINS + 64 }, 2, 44, 28>(&cost, price, 0, gains, &mut best[0]);
                self.long_config_lsf_shift::<{ LONG_GAINS + 64 }, 4, 72, 40>(&cost, price, 1, gains, &mut best[2]);
                self.finalize_picks_into(&cost, top_win, price, full, &mut best, out)
            } else {
                let mut cost = [[0f32; LONG_GAINS + 32]; 22];
                self.fill_long_cost::<{ LONG_GAINS + 32 }, 46, 30>(price, top_win, &mut cost);
                self.long_config_lsf_shift::<{ LONG_GAINS + 32 }, 2, 44, 28>(&cost, price, 0, gains, &mut best[0]);
                self.finalize_picks_into(&cost, top_win, price, full, &mut best, out)
            }
        } else if need_scale1 {
            let mut cost = [[0f32; LONG_GAINS + 64]; 22];
            self.fill_long_cost::<{ LONG_GAINS + 64 }, 76, 56>(price, top_win, &mut cost);
            {
                let [plain, pre] = &mut best[0..2] else { unreachable!() };
                self.long_config_shift::<{ LONG_GAINS + 64 }, 2, 44, 34>(&cost, price, 0, gains, [plain, pre]);
            }
            {
                let [plain, pre] = &mut best[2..4] else { unreachable!() };
                self.long_config_shift::<{ LONG_GAINS + 64 }, 4, 72, 52>(&cost, price, 1, gains, [plain, pre]);
            }
            self.finalize_picks_into(&cost, top_win, price, full, &mut best, out)
        } else {
            let mut cost = [[0f32; LONG_GAINS + 32]; 22];
            self.fill_long_cost::<{ LONG_GAINS + 32 }, 46, 36>(price, top_win, &mut cost);
            {
                let [plain, pre] = &mut best[0..2] else { unreachable!() };
                self.long_config_shift::<{ LONG_GAINS + 32 }, 2, 44, 34>(&cost, price, 0, gains, [plain, pre]);
            }
            self.finalize_picks_into(&cost, top_win, price, full, &mut best, out)
        }
    }

    fn finalize_picks_into<const COLS: usize>(
        &self,
        cost: &[[f32; COLS]],
        top: i32,
        price: f32,
        full: bool,
        best: &mut [Pick; 4],
        choice: &mut Choice,
    ) -> ([(f32, f32); 39], [f32; 39]) {
        let mut best_idx = 0usize;
        for i in 1..4 {
            if best[i].cost < best[best_idx].cost {
                best_idx = i;
            }
        }
        let mut state = [(0f32, 0f32); 39];
        let mut d_band = [0f32; 39];
        let p = &best[best_idx];
        if p.cost < f32::MAX {
            self.choose_into(cost, top, p, choice);
            self.finish(choice, price, full, &mut state, &mut d_band);
        } else {
            *choice = Choice::default();
        }
        (state, d_band)
    }

    /// Batched Metal GPU parallel polish for all long-block granules in a chunk (synchronous wrapper).
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    pub fn polish_batch_gpu(items: &mut [PolishItem<'_>]) {
        if let Some(pending) = Granule::polish_batch_gpu_begin(0, items) {
            pending.finish(items);
        }
    }

    /// Launch batched Metal GPU polish asynchronously on `slot` (0 or 1); call `PendingPolishBatch::finish` later.
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    pub fn polish_batch_gpu_begin(
        slot: usize,
        items: &mut [PolishItem<'_>],
    ) -> Option<PendingPolishBatch> {
        if POLISH == 0 || items.is_empty() {
            return None;
        }
        let mut long_idx: Vec<usize> = Vec::with_capacity(items.len());
        let mut any_prebaked = false;
        for (i, &(g, ref c, price, _, _)) in items.iter().enumerate() {
            if price < 1e8 && c.distortion.is_finite() && g.layout.block != Block::Short {
                long_idx.push(i);
                if g.curves.is_empty() && g.prebaked.is_some() {
                    any_prebaked = true;
                }
            }
        }
        if long_idx.len() < 8 && !any_prebaked {
            for (g, c, price, st, db) in items.iter_mut() {
                if *price < 1e8 && c.distortion.is_finite() {
                    g.polish(c, *price, st, db);
                }
            }
            return None;
        }
        // Polish short-block granules (~5%) on CPU.
        for (g, c, price, st, db) in items.iter_mut() {
            if *price < 1e8 && c.distortion.is_finite() && g.layout.block == Block::Short {
                g.polish(c, *price, st, db);
            }
        }
        let n_long = long_idx.len();
        if n_long == 0 {
            return None;
        }
        let tables = items[long_idx[0]].0.tables.clone();
        let Some(mut stage) = crate::apple::PolishStage::acquire(slot, n_long) else {
            for &idx in &long_idx {
                let (g, ref mut c, price, ref mut st, ref mut db) = items[idx];
                if !g.curves.is_empty() {
                    g.polish(c, price, st, db);
                }
            }
            return None;
        };
        {
            let (ax_buf, tasks_buf) = stage.buffers_mut();
            let packed = &tables.packed;
            for (gi, &idx) in long_idx.iter().enumerate() {
                let (g, ref c, price, ref st, ref db) = items[idx];
                ax_buf[gi * LINES..(gi + 1) * LINES].copy_from_slice(&g.abs_x);
                let cuts = g.cuts(&c.coding);
                let big = c.coding.big_values * 2;
                let shift = 2u32 << c.scale;
                let mut edges = [0u32; 23];
                for (dst, &e) in edges.iter_mut().zip(&g.layout.edges[..23]) {
                    *dst = e as u32;
                }
                let mut cur_exp = [0i32; 22];
                let mut best_j = [0f32; 22];
                let mut d_empty = [0f32; 22];
                let mut energy = [0f32; 22];
                let mut w_noise = [0f32; 22];
                let mut w_energy = [0f32; 22];
                let mut w_loss = [0f32; 22];
                let mut w_scale = [0f32; 22];
                let mut w_matter = [0f32; 22];
                let mut w_power = [0f32; 22];
                let mut table_arr = [255u8; 22];
                let mut sf_arr = [0u8; 21];
                let mut cand_mask = [0u8; 21];
                let mut empty_mask = 0u32;
                sf_arr.copy_from_slice(&c.sf[..21]);
                let use_prebaked = g.curves.is_empty() && g.prebaked.as_ref().is_some_and(|pb| pb.price == price);
                if use_prebaked {
                    let pb = g.prebaked.as_ref().unwrap();
                    d_empty = pb.out.d_empty;
                    cand_mask = pb.out.cand_mask;
                }
                let slen = SLEN[c.compress as usize];
                for b in 0..22 {
                    let start = g.layout.edges[b];
                    let end = g.layout.edges[b + 1];
                    let tbl = if start >= big {
                        None
                    } else {
                        Some(c.coding.table[(start >= cuts[0]) as usize + (start >= cuts[1]) as usize])
                    };
                    table_arr[b] = tbl.unwrap_or(255);
                    let ce = g.exponent(c, b);
                    cur_exp[b] = ce;
                    let has_energy = st[b].1 > 0.0;
                    let b_bits = if has_energy {
                        packed.bits_near(&c.ix[start..end], tbl)
                    } else {
                        packed.zero_bits(end - start, tbl)
                    };
                    best_j[b] = db[b] + price * b_bits as f32;
                    if has_energy {
                        empty_mask |= 1u32 << b;
                    }
                    energy[b] = g.energy[b];
                    let w = &g.weight[b];
                    w_noise[b] = w.noise;
                    w_energy[b] = w.energy;
                    w_loss[b] = w.loss;
                    w_scale[b] = w.scale;
                    w_matter[b] = w.matter;
                    w_power[b] = w.power;
                    if !use_prebaked {
                        d_empty[b] = g.curves[b].d[STEPS - 1];
                        if b < 21 {
                            let most = (1i32 << slen[(b >= 11) as usize]) - 1;
                            let lim = g.expected(b, ce, price) + price * g.tables.shape.spare_band;
                            let zero_b = g.curves[b].zero;
                            let sf_b = sf_arr[b] as i32;
                            let mut cm = 0u8;
                            for (u, dir) in [-1i32, 1].into_iter().enumerate() {
                                for by in 1..=2i32 {
                                    let v = sf_b + dir * by;
                                    if v < 0 || v > most {
                                        break;
                                    }
                                    let ec = ce - (shift as i32) * (dir * by);
                                    if ec >= zero_b {
                                        if dir < 0 {
                                            break;
                                        }
                                        continue;
                                    }
                                    if g.expected(b, ec, price) <= lim {
                                        cm |= 1u8 << (u * 3 + (by - 1) as usize);
                                    } else if by > 1 {
                                        break;
                                    }
                                }
                            }
                            cand_mask[b] = cm;
                        }
                    }
                }
                tasks_buf[gi] = crate::apple::PolishTask {
                    shift,
                    empty_mask,
                    price,
                    up: g.tables.shape.up,
                    edges,
                    cur_exp,
                    best_j,
                    d_empty,
                    energy,
                    w_noise,
                    w_energy,
                    w_loss,
                    w_scale,
                    w_matter,
                    w_power,
                    sf: sf_arr,
                    cand_mask,
                    table: table_arr,
                };
            }
        }
        let Some(pending) = stage.begin(
            &tables.pow43,
            &tables.step,
            &tables.inverse,
            &tables.packed.w,
            &tables.packed.len_sign,
        ) else {
            for &idx in &long_idx {
                let (g, ref mut c, price, ref mut st, ref mut db) = items[idx];
                if !g.curves.is_empty() {
                    g.polish(c, price, st, db);
                }
            }
            return None;
        };
        Some(PendingPolishBatch { pending, long_idx })
    }

    /// Fast untrimmed band polish executed BEFORE `trim_fused`, so all trimming happens once on winning scalefactors.
    #[allow(clippy::too_many_arguments)]
    fn polish_notrim(
        &self,
        c: &mut Choice,
        price: f32,
        band_state: &mut [(f32, f32); 39],
        band_step: &mut [f32; 39],
        band_max: &mut [u16; 39],
        d_band: &mut [f32; 39],
        short_tail: &mut bool,
    ) -> bool {
        if !c.distortion.is_finite() {
            return false;
        }
        let short = self.layout.block == Block::Short;
        let (split, n) = if short { (18, 36) } else { (11, 21) };
        let slen = SLEN[c.compress as usize];
        let mut t_sf = c.sf;
        let mut saved_ix = [0u16; LINES];
        let mut changed_mask = 0u64;
        let mut new_state = [(0f32, 0f32); 39];
        let mut new_d_band = [0f32; 39];
        let mut new_step = [0f32; 39];
        let mut new_max = [0u16; 39];
        let mut buf_a = [0u16; 192];
        let mut buf_b = [0u16; 192];
        let (mut values, mut spare) = (&mut buf_a, &mut buf_b);
        let packed = &self.tables.packed;
        let cuts = self.cuts(&c.coding);
        let big = c.coding.big_values * 2;
        for b in 0..self.layout.nbands {
            let start = self.layout.edges[b];
            let end = self.layout.edges[b + 1];
            let len = end - start;
            let table = if start >= big {
                None
            } else {
                Some(c.coding.table[(start >= cuts[0]) as usize + (start >= cuts[1]) as usize])
            };
            let cur_exp = self.exponent_sf(c, &t_sf, b);
            let cur_bits = if band_state[b].1 > 0.0 {
                packed.bits_near(&c.ix[start..end], table)
            } else {
                packed.zero_bits(len, table)
            };
            let mut best = d_band[b] + price * cur_bits as f32;
            let mut best_st = band_state[b];
            let mut best_db = d_band[b];
            let mut best_step = band_step[b];
            let mut best_max = band_max[b];
            let (mut found, sf) = (None, t_sf[b.min(38)]);
            if band_state[b].1 > 0.0 {
                let d_empty = self.curves[b].d[STEPS - 1];
                let j = d_empty + price * packed.zero_bits(len, table) as f32;
                if j < best {
                    best = j;
                    best_st = (self.energy[b], 0.0);
                    best_db = d_empty;
                    best_step = 0.0;
                    best_max = 0;
                    values[..len].fill(0);
                    found = Some(sf);
                }
            }
            if b < n {
                let most = (1i32 << slen[(b >= split) as usize]) - 1;
                let limit = self.expected(b, cur_exp, price) + price * self.tables.shape.spare_band;
                let zero_b = self.curves[b].zero;
                for up in [-1i32, 1] {
                    for by in 1..=2 {
                        let v = sf as i32 + up * by;
                        if v < 0 || v > most {
                            break;
                        }
                        t_sf[b] = v as u8;
                        let e = self.exponent_sf(c, &t_sf, b);
                        if e >= zero_b {
                            if up < 0 {
                                break;
                            }
                            continue;
                        }
                        if self.expected(b, e, price) > limit {
                            if by > 1 {
                                break;
                            }
                            continue;
                        }
                        let (j, st, db, step_v, max_v) = self.code_band_notrim(b, e, table, price, best, spare);
                        if j < best {
                            best = j;
                            best_st = st;
                            best_db = db;
                            best_step = step_v;
                            best_max = max_v;
                            found = Some(v as u8);
                            core::mem::swap(&mut values, &mut spare);
                        } else if by > 1 {
                            break;
                        }
                    }
                }
                t_sf[b] = found.unwrap_or(sf);
            }
            if found.is_some() {
                saved_ix[start..end].copy_from_slice(&c.ix[start..end]);
                c.ix[start..end].copy_from_slice(&values[..len]);
                new_state[b] = best_st;
                new_d_band[b] = best_db;
                new_step[b] = best_step;
                new_max[b] = best_max;
                changed_mask |= 1u64 << b;
            }
        }
        let cost = |c: &Choice| c.distortion + price * c.bits as f32;
        if changed_mask != 0 {
            let mut d = 0.0f32;
            for b in 0..self.layout.nbands {
                d += if (changed_mask & (1u64 << b)) != 0 { new_d_band[b] } else { d_band[b] };
            }
            let (coding, tail_len) = huffman::plan_first_tail(&self.tables.packed, &c.ix, self.layout.regions);
            let bits = coding.bits + self.scalefactor_bits(c);
            let distortion = if bits <= MAX_BITS { d } else { f32::INFINITY };
            if distortion + price * (bits as f32) < cost(c) {
                c.sf = t_sf;
                c.coding = coding;
                c.bits = bits;
                c.distortion = distortion;
                *short_tail = tail_len <= 24;
                let mut m = changed_mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    band_state[b] = new_state[b];
                    d_band[b] = new_d_band[b];
                    band_step[b] = new_step[b];
                    band_max[b] = new_max[b];
                }
                return true;
            } else {
                let mut m = changed_mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let (start, end) = (self.layout.edges[b], self.layout.edges[b + 1]);
                    c.ix[start..end].copy_from_slice(&saved_ix[start..end]);
                }
            }
        }
        false
    }

    /// Quantize band `b` at `exponent` and count raw Huffman bits without pair-trimming.
    #[inline(never)]
    fn code_band_notrim(
        &self,
        b: usize,
        exponent: i32,
        table: Option<u8>,
        price: f32,
        best_j: f32,
        out: &mut [u16; 192],
    ) -> (f32, (f32, f32), f32, f32, u16) {
        let start = self.layout.edges[b];
        let end = self.layout.edges[b + 1];
        let e = (exponent + 256).max(0) as usize;
        let (step, inv) = (self.tables.step[e], self.tables.inverse[e]);
        let up = self.tables.shape.up;
        let max_v = (self.peak_root[b] * inv + up) as u32;
        if max_v > MAX_VALUE as u32 {
            return (f32::INFINITY, (0.0, 0.0), f32::INFINITY, 0.0, 0);
        }
        let out = &mut out[..end - start];
        let abs_x = &self.abs_x[start..end];
        let root = &self.root[start..end];
        let pow43 = &self.tables.pow43;
        let packed = &self.tables.packed;
        let (mut n0, mut n1) = (0f32, 0f32);
        let (mut l0, mut l1) = (0f32, 0f32);
        let max = max_v as u16;
        if max_v == 0 {
            out.fill(0);
            for x in abs_x.chunks_exact(2) {
                n0 += x[0] * x[0];
                n1 += x[1] * x[1];
            }
            let st = (n0 + n1, 0.0);
            let dist = self.distortion(b, st.0, 0.0);
            let bits = packed.zero_bits(out.len(), table) as f32;
            return (dist + price * bits, st, dist, 0.0, 0);
        } else if max_v == 1 {
            let s2 = step * step;
            let step_bits = step.to_bits();
            let s2_bits = s2.to_bits();
            let mut q4 = out.chunks_exact_mut(4);
            let r4 = root.chunks_exact(4);
            let x4 = abs_x.chunks_exact(4);
            let (r_rem, x_rem) = (r4.remainder(), x4.remainder());
            for ((q, r), x) in (&mut q4).zip(r4).zip(x4) {
                let mut qv = [0u32; 4];
                let mut e2 = [0f32; 4];
                let mut l2 = [0f32; 4];
                for k in 0..4 {
                    let is_one = r[k] * inv + up >= 1.0;
                    qv[k] = is_one as u32;
                    let mask = 0u32.wrapping_sub(is_one as u32);
                    let y = f32::from_bits(step_bits & mask);
                    let e = x[k] - y;
                    e2[k] = e * e;
                    l2[k] = f32::from_bits(s2_bits & mask);
                }
                q[0] = qv[0] as u16;
                q[1] = qv[1] as u16;
                q[2] = qv[2] as u16;
                q[3] = qv[3] as u16;
                n0 += e2[0];
                n1 += e2[1];
                n0 += e2[2];
                n1 += e2[3];
                l0 += l2[0];
                l1 += l2[1];
                l0 += l2[2];
                l1 += l2[3];
            }
            let q_rem = q4.into_remainder();
            if q_rem.len() >= 2 {
                let q0 = (r_rem[0] * inv + up) as u16;
                let q1 = (r_rem[1] * inv + up) as u16;
                q_rem[0] = q0;
                q_rem[1] = q1;
                let y0 = if q0 != 0 { step } else { 0.0 };
                let y1 = if q1 != 0 { step } else { 0.0 };
                let e0 = x_rem[0] - y0;
                let e1 = x_rem[1] - y1;
                n0 += e0 * e0;
                n1 += e1 * e1;
                l0 += if q0 != 0 { s2 } else { 0.0 };
                l1 += if q1 != 0 { s2 } else { 0.0 };
            }
        } else {
            let mut q4 = out.chunks_exact_mut(4);
            let r4 = root.chunks_exact(4);
            let x4 = abs_x.chunks_exact(4);
            let (r_rem, x_rem) = (r4.remainder(), x4.remainder());
            for ((q, r), x) in (&mut q4).zip(r4).zip(x4) {
                let mut qv = [0u32; 4];
                for k in 0..4 {
                    qv[k] = (r[k] * inv + up) as u32;
                }
                q[0] = qv[0] as u16;
                q[1] = qv[1] as u16;
                q[2] = qv[2] as u16;
                q[3] = qv[3] as u16;
                let pv = [
                    pow43[qv[0] as usize & (POWERS - 1)],
                    pow43[qv[1] as usize & (POWERS - 1)],
                    pow43[qv[2] as usize & (POWERS - 1)],
                    pow43[qv[3] as usize & (POWERS - 1)],
                ];
                let mut e2 = [0f32; 4];
                let mut y2 = [0f32; 4];
                for k in 0..4 {
                    let y = pv[k] * step;
                    let e = x[k] - y;
                    e2[k] = e * e;
                    y2[k] = y * y;
                }
                n0 += e2[0];
                n1 += e2[1];
                n0 += e2[2];
                n1 += e2[3];
                l0 += y2[0];
                l1 += y2[1];
                l0 += y2[2];
                l1 += y2[3];
            }
            let q_rem = q4.into_remainder();
            if q_rem.len() >= 2 {
                let q0 = (r_rem[0] * inv + up) as u16;
                let q1 = (r_rem[1] * inv + up) as u16;
                q_rem[0] = q0;
                q_rem[1] = q1;
                let y0 = pow43[q0 as usize & (POWERS - 1)] * step;
                let y1 = pow43[q1 as usize & (POWERS - 1)] * step;
                let e0 = x_rem[0] - y0;
                let e1 = x_rem[1] - y1;
                n0 += e0 * e0;
                n1 += e1 * e1;
                l0 += y0 * y0;
                l1 += y1 * y1;
            }
        }
        let st = (n0 + n1, l0 + l1);
        let dist = self.distortion(b, st.0, st.1);
        if dist + price * packed.zero_bits(out.len(), table) as f32 >= best_j {
            return (f32::INFINITY, (0.0, 0.0), f32::INFINITY, 0.0, 0);
        }
        let chosen_table = match table {
            Some(t) if huffman::can_code(t, max) => Some(t),
            None if max <= 1 => None,
            _ => Some(packed.best_table_with_max(out, max).0),
        };
        let raw_bits: u32 = match chosen_table {
            Some(0) => 0,
            Some(t) => {
                let book = HUFF_BOOK[t as usize] as usize;
                let ls = &packed.len_sign[book];
                let lin = if t >= 16 { LINBITS[t as usize] as u32 } else { 0 };
                let mut rb = 0u32;
                if max_v < 15 {
                    for p in out.chunks_exact(2) {
                        rb += ls[((p[0] as usize) << 4) | (p[1] as usize)] as u32;
                    }
                } else {
                    for p in out.chunks_exact(2) {
                        let (a, c) = (p[0], p[1]);
                        rb += ls[((a.min(15) as usize) << 4) | (c.min(15) as usize)] as u32
                            + lin * ((a > 14) as u32 + (c > 14) as u32);
                    }
                }
                rb
            }
            None => {
                let mut rb = 0u32;
                let mut ch = out.chunks_exact(4);
                for q in &mut ch {
                    let v = ((q[0] << 3) | (q[1] << 2) | (q[2] << 1) | q[3]) as usize & 15;
                    rb += QUAD_BITS[0][v] as u32;
                }
                let rem = ch.remainder();
                if !rem.is_empty() {
                    let mut v = 0usize;
                    for (off, &qv) in rem.iter().enumerate() {
                        v |= (qv as usize) << (3 - off);
                    }
                    rb += QUAD_BITS[0][(v >> (4 - rem.len())) & 15] as u32;
                }
                rb
            }
        };
        (dist + price * raw_bits as f32, st, dist, step, max)
    }

    /// Changes scalefactors one by one where the actual Huffman tables make that worthwhile, then the gain.
    /// False if nothing helped.
    #[cfg_attr(not(all(feature = "apple", target_vendor = "apple")), allow(dead_code))]
    fn polish(&self, c: &mut Choice, price: f32, band_state: &mut [(f32, f32); 39], d_band: &mut [f32; 39]) -> bool {
        if !c.distortion.is_finite() {
            return false;
        }
        let short = self.layout.block == Block::Short;
        let (split, n) = if short { (18, 36) } else { (11, 21) };
        let slen = SLEN[c.compress as usize];
        let old = c.distortion + price * c.bits as f32;
        let mut t_sf = c.sf;
        let mut saved_ix = [0u16; LINES];
        let mut changed_mask = 0u64;
        let mut new_state = [(0f32, 0f32); 39];
        let mut new_d_band = [0f32; 39];
        let mut buf_a = [0u16; 192];
        let mut buf_b = [0u16; 192];
        let (mut values, mut spare) = (&mut buf_a, &mut buf_b);
        let packed = &self.tables.packed;
        let cuts = self.cuts(&c.coding);
        let big = c.coding.big_values * 2;
        for b in 0..self.layout.nbands {
            let start = self.layout.edges[b];
            let end = self.layout.edges[b + 1];
            let len = end - start;
            let table = if start >= big {
                None
            } else {
                Some(c.coding.table[(start >= cuts[0]) as usize + (start >= cuts[1]) as usize])
            };
            let cur_exp = self.exponent_sf(c, &t_sf, b);
            let cur_bits = if band_state[b].1 > 0.0 {
                packed.bits_near(&c.ix[start..end], table)
            } else {
                packed.zero_bits(len, table)
            };
            let mut best = d_band[b] + price * cur_bits as f32;
            let mut best_st = band_state[b];
            let mut best_db = d_band[b];
            let (mut found, sf) = (None, t_sf[b.min(38)]);
            // nothing at all
            if band_state[b].1 > 0.0 {
                let d_empty = self.curves[b].d[STEPS - 1];
                let j = d_empty + price * packed.zero_bits(len, table) as f32;
                if j < best {
                    best = j;
                    best_st = (self.energy[b], 0.0);
                    best_db = d_empty;
                    values[..len].fill(0);
                    found = Some(sf);
                }
            }
            if b < n {
                let most = (1i32 << slen[(b >= split) as usize]) - 1;
                let limit = self.expected(b, cur_exp, price) + price * self.tables.shape.spare_band;
                let zero_b = self.curves[b].zero;
                for up in [-1i32, 1] {
                    for by in 1..=2 {
                        let v = sf as i32 + up * by;
                        if v < 0 || v > most {
                            break;
                        }
                        t_sf[b] = v as u8;
                        let e = self.exponent_sf(c, &t_sf, b);
                        if e >= zero_b {
                            if up < 0 {
                                break;
                            }
                            continue;
                        }
                        if self.expected(b, e, price) > limit {
                            if by > 1 {
                                break;
                            }
                            continue;
                        }
                        let (j, st, db) = self.code_band(b, e, table, price, spare);
                        if j < best {
                            best = j;
                            best_st = st;
                            best_db = db;
                            found = Some(v as u8);
                            core::mem::swap(&mut values, &mut spare);
                        } else if by > 1 {
                            break;
                        }
                    }
                }
                t_sf[b] = found.unwrap_or(sf);
            }
            if found.is_some() {
                saved_ix[start..end].copy_from_slice(&c.ix[start..end]);
                c.ix[start..end].copy_from_slice(&values[..len]);
                new_state[b] = best_st;
                new_d_band[b] = best_db;
                changed_mask |= 1u64 << b;
            }
        }
        let cost = |c: &Choice| c.distortion + price * c.bits as f32;
        if changed_mask != 0 {
            let mut d = 0.0f32;
            for b in 0..self.layout.nbands {
                d += if (changed_mask & (1u64 << b)) != 0 { new_d_band[b] } else { d_band[b] };
            }
            let coding = huffman::plan(&self.tables.packed, &c.ix, self.layout.regions);
            let bits = coding.bits + self.scalefactor_bits(c);
            let distortion = if bits <= MAX_BITS { d } else { f32::INFINITY };
            if distortion + price * (bits as f32) < cost(c) {
                c.sf = t_sf;
                c.coding = coding;
                c.bits = bits;
                c.distortion = distortion;
                let mut m = changed_mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    band_state[b] = new_state[b];
                    d_band[b] = new_d_band[b];
                }
            } else {
                let mut m = changed_mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let (start, end) = (self.layout.edges[b], self.layout.edges[b + 1]);
                    c.ix[start..end].copy_from_slice(&saved_ix[start..end]);
                }
            }
        }
        cost(c) < old * 0.9995
    }

    /// Cost of a band at an exponent, by its curve.
    #[inline(always)]
    fn expected(&self, b: usize, exponent: i32, price: f32) -> f32 {
        let c = &self.curves[b];
        let at = STEPS - 1 - (c.zero - exponent).clamp(0, STEPS as i32 - 1) as usize;
        let known = at.max(c.first);
        c.d[known] + price * (c.r[known] + (known - at) as f32 * c.width * 0.1875)
    }

    #[inline(always)]
    fn cuts(&self, c: &Coding) -> [usize; 2] {
        match self.layout.regions {
            huffman::Regions::Long(e) => {
                let a = c.region0 as usize + 1;
                [e[a], e[(a + c.region1 as usize + 1).min(22)]]
            }
            huffman::Regions::Fixed(cut) => [cut, 576],
        }
    }

    /// Values of band `b` at an exponent, each rounded down where that pays off.
    /// Returns `(distortion + price * bits, (noise, left), distortion)`.
    #[inline(never)]
    fn code_band(&self, b: usize, exponent: i32, table: Option<u8>, price: f32, out: &mut [u16; 192]) -> (f32, (f32, f32), f32) {
        let start = self.layout.edges[b];
        let end = self.layout.edges[b + 1];
        let e = (exponent + 256).max(0) as usize;
        let (step, inv) = (self.tables.step[e], self.tables.inverse[e]);
        let up = self.tables.shape.up;
        let max_v = (self.peak_root[b] * inv + up) as u32;
        if max_v > MAX_VALUE as u32 {
            // the step is too small for the largest line: the format has no such value
            return (f32::INFINITY, (0.0, 0.0), f32::INFINITY);
        }
        let out = &mut out[..end - start];
        let abs_x = &self.abs_x[start..end];
        let root = &self.root[start..end];
        let pow43 = &self.tables.pow43;
        let packed = &self.tables.packed;
        let (mut n0, mut n1) = (0f32, 0f32);
        let (mut l0, mut l1) = (0f32, 0f32);
        let max = max_v as u16;
        if max_v == 0 {
            out.fill(0);
            for x in abs_x.chunks_exact(2) {
                n0 += x[0] * x[0];
                n1 += x[1] * x[1];
            }
            let st = (n0 + n1, 0.0);
            let dist = self.distortion(b, st.0, 0.0);
            let bits = packed.zero_bits(out.len(), table) as f32;
            return (dist + price * bits, st, dist);
        } else if max_v == 1 {
            let s2 = step * step;
            let step_bits = step.to_bits();
            let s2_bits = s2.to_bits();
            let mut q4 = out.chunks_exact_mut(4);
            let r4 = root.chunks_exact(4);
            let x4 = abs_x.chunks_exact(4);
            let (r_rem, x_rem) = (r4.remainder(), x4.remainder());
            for ((q, r), x) in (&mut q4).zip(r4).zip(x4) {
                let mut qv = [0u32; 4];
                let mut e2 = [0f32; 4];
                let mut l2 = [0f32; 4];
                for k in 0..4 {
                    let is_one = r[k] * inv + up >= 1.0;
                    qv[k] = is_one as u32;
                    let mask = 0u32.wrapping_sub(is_one as u32);
                    let y = f32::from_bits(step_bits & mask);
                    let e = x[k] - y;
                    e2[k] = e * e;
                    l2[k] = f32::from_bits(s2_bits & mask);
                }
                q[0] = qv[0] as u16;
                q[1] = qv[1] as u16;
                q[2] = qv[2] as u16;
                q[3] = qv[3] as u16;
                n0 += e2[0];
                n1 += e2[1];
                n0 += e2[2];
                n1 += e2[3];
                l0 += l2[0];
                l1 += l2[1];
                l0 += l2[2];
                l1 += l2[3];
            }
            let q_rem = q4.into_remainder();
            if q_rem.len() >= 2 {
                let q0 = (r_rem[0] * inv + up) as u16;
                let q1 = (r_rem[1] * inv + up) as u16;
                q_rem[0] = q0;
                q_rem[1] = q1;
                let y0 = if q0 != 0 { step } else { 0.0 };
                let y1 = if q1 != 0 { step } else { 0.0 };
                let e0 = x_rem[0] - y0;
                let e1 = x_rem[1] - y1;
                n0 += e0 * e0;
                n1 += e1 * e1;
                l0 += if q0 != 0 { s2 } else { 0.0 };
                l1 += if q1 != 0 { s2 } else { 0.0 };
            }
        } else {
            let mut q4 = out.chunks_exact_mut(4);
            let r4 = root.chunks_exact(4);
            let x4 = abs_x.chunks_exact(4);
            let (r_rem, x_rem) = (r4.remainder(), x4.remainder());
            for ((q, r), x) in (&mut q4).zip(r4).zip(x4) {
                let mut qv = [0u32; 4];
                for k in 0..4 {
                    qv[k] = (r[k] * inv + up) as u32;
                }
                q[0] = qv[0] as u16;
                q[1] = qv[1] as u16;
                q[2] = qv[2] as u16;
                q[3] = qv[3] as u16;
                let pv = [
                    pow43[qv[0] as usize & (POWERS - 1)],
                    pow43[qv[1] as usize & (POWERS - 1)],
                    pow43[qv[2] as usize & (POWERS - 1)],
                    pow43[qv[3] as usize & (POWERS - 1)],
                ];
                let mut e2 = [0f32; 4];
                let mut y2 = [0f32; 4];
                for k in 0..4 {
                    let y = pv[k] * step;
                    let e = x[k] - y;
                    e2[k] = e * e;
                    y2[k] = y * y;
                }
                n0 += e2[0];
                n1 += e2[1];
                n0 += e2[2];
                n1 += e2[3];
                l0 += y2[0];
                l1 += y2[1];
                l0 += y2[2];
                l1 += y2[3];
            }
            let q_rem = q4.into_remainder();
            if q_rem.len() >= 2 {
                let q0 = (r_rem[0] * inv + up) as u16;
                let q1 = (r_rem[1] * inv + up) as u16;
                q_rem[0] = q0;
                q_rem[1] = q1;
                let y0 = pow43[q0 as usize & (POWERS - 1)] * step;
                let y1 = pow43[q1 as usize & (POWERS - 1)] * step;
                let e0 = x_rem[0] - y0;
                let e1 = x_rem[1] - y1;
                n0 += e0 * e0;
                n1 += e1 * e1;
                l0 += y0 * y0;
                l1 += y1 * y1;
            }
        }
        let mut state = (n0 + n1, l0 + l1);
        let mut slope = self.slopes(b, state);
        let mut ref_n = state.0;
        let orig_table = table;
        let chosen_table = match table {
            Some(t) if huffman::can_code(t, max) => Some(t),
            None if max <= 1 => None,
            _ => Some(packed.best_table_with_max(out, max).0),
        };
        let mut used_fallback_bits = false;
        let mut total_bits = 0u32;
        let mut lost_max = false;
        let track_max = !matches!(orig_table, Some(ot) if Some(ot) == chosen_table);
        let w = &self.weight[b];
        let s2 = step * step;
        match chosen_table {
            Some(t) if t > 0 => {
                let book = HUFF_BOOK[t as usize] as usize;
                let ls = &packed.len_sign[book];
                let ls0 = ls[0] as u32;
                if max_v == 1 {
                    let ls01 = ls[1] as u32;
                    let ls10 = ls[16] as u32;
                    let ls11 = ls[17] as u32;
                    let ls_tab = [ls0, ls01, ls10, ls11];
                    let p_tab = [price * ls0 as f32, price * ls01 as f32, price * ls10 as f32, price * ls11 as f32];
                    let p00 = p_tab[0];
                    for (pair, ax) in out.chunks_exact_mut(2).zip(abs_x.chunks_exact(2)) {
                        let (a, c) = (pair[0], pair[1]);
                        if (a | c) == 0 {
                            total_bits += ls0;
                            continue;
                        }
                        let (au, cu) = (a as usize, c as usize);
                        let idx11 = (au << 1) | cu;
                        let b11 = ls_tab[idx11];
                        let b01 = ls_tab[cu];
                        let b10 = ls_tab[au << 1];
                        if ls0 >= b11 && b01 >= b11 && b10 >= b11 {
                            total_bits += b11;
                            continue;
                        }
                        let (ax0, ax1) = (ax[0], ax[1]);
                        let (e0, e1) = (ax0 - step, ax1 - step);
                        let (pa1, pc1) = ((e0 * e0, s2), (e1 * e1, s2));
                        let (pa0, pc0) = ((ax0 * ax0, 0.0), (ax1 * ax1, 0.0));
                        let am = 0u32.wrapping_sub(a as u32);
                        let cm = 0u32.wrapping_sub(c as u32);
                        let ca1 = f32::from_bits((pa1.0 * slope.0 - pa1.1 * slope.1).to_bits() & am);
                        let ca0 = f32::from_bits((pa0.0 * slope.0).to_bits() & am);
                        let cc1 = f32::from_bits((pc1.0 * slope.0 - pc1.1 * slope.1).to_bits() & cm);
                        let cc0 = f32::from_bits((pc0.0 * slope.0).to_bits() & cm);
                        let j00 = ca0 + cc0 + p00;
                        let j01 = ca0 + cc1 + p_tab[cu];
                        let j10 = ca1 + cc0 + p_tab[au << 1];
                        let j11 = ca1 + cc1 + p_tab[idx11];
                        let mut bj = j00;
                        let mut win = 0u32;
                        let c01 = j01 < bj;
                        bj = if c01 { j01 } else { bj };
                        win = if c01 { 1 } else { win };
                        let c10 = j10 < bj;
                        bj = if c10 { j10 } else { bj };
                        win = if c10 { 2 } else { win };
                        if j11 < bj {
                            win = 3;
                        }
                        let best_p = if (win & 2) != 0 { a } else { 0 };
                        let best_q = if (win & 1) != 0 { c } else { 0 };
                        if best_p == a && best_q == c {
                            total_bits += b11;
                            continue;
                        }
                        let best_bits = match win {
                            0 => ls0,
                            1 => b01,
                            _ => b10,
                        };
                        total_bits += best_bits;
                        lost_max = true;
                        let (bpa, pa1_u) = if a != 0 { (if best_p != a { pa0 } else { pa1 }, pa1) } else { ((0.0, 0.0), (0.0, 0.0)) };
                        let (bpc, pc1_u) = if c != 0 { (if best_q != c { pc0 } else { pc1 }, pc1) } else { ((0.0, 0.0), (0.0, 0.0)) };
                        state = ((state.0 + bpa.0 - pa1_u.0).max(0.0), state.1 + bpa.1 - pa1_u.1);
                        state = ((state.0 + bpc.0 - pc1_u.0).max(0.0), state.1 + bpc.1 - pc1_u.1);
                        let lost = (1.0 - state.1 * w.energy).max(0.0);
                        slope.1 = w.scale * w.loss * 2.0 * lost * w.energy;
                        if w.power != 1.0 && (state.0 - ref_n).abs() > 0.05 * ref_n {
                            slope.0 = w.scale * w.matter * w.noise * w.power * fast_exp2((w.power - 1.0) * fast_log2(state.0 * w.noise));
                            ref_n = state.0;
                        }
                        (pair[0], pair[1]) = (best_p, best_q);
                    }
                } else {
                    let lin = if t >= 16 { LINBITS[t as usize] as u32 } else { 0 };
                    let small_band = max_v < 15;
                    for (pair, ax) in out.chunks_exact_mut(2).zip(abs_x.chunks_exact(2)) {
                        let (a, c) = (pair[0], pair[1]);
                        if (a | c) == 0 {
                            total_bits += ls0;
                            continue;
                        }
                        let a0 = a.saturating_sub(1);
                        let c0 = c.saturating_sub(1);
                        let (b11, b00, b01, b10) = if small_band {
                            let (au, cu, a0u, c0u) = (a as usize, c as usize, a0 as usize, c0 as usize);
                            let b11 = ls[((au << 4) | cu) & 255] as u32;
                            let b00 = ls[((a0u << 4) | c0u) & 255] as u32;
                            let b01 = ls[((a0u << 4) | cu) & 255] as u32;
                            let b10 = ls[((au << 4) | c0u) & 255] as u32;
                            if b00 >= b11 && b01 >= b11 && b10 >= b11 {
                                total_bits += b11;
                                continue;
                            }
                            (b11, b00, b01, b10)
                        } else {
                            if a > 15 && c > 15 {
                                total_bits += ls[255] as u32 + 2 * lin;
                                continue;
                            }
                            let (a1_15, c1_15) = (a.min(15) as usize, c.min(15) as usize);
                            let (ae1, ce1) = ((a > 14) as u32, (c > 14) as u32);
                            let b11 = ls[(a1_15 << 4) | c1_15] as u32 + lin * (ae1 + ce1);
                            let (a0_15, c0_15) = (a0.min(15) as usize, c0.min(15) as usize);
                            let (ae0, ce0) = ((a0 > 14) as u32, (c0 > 14) as u32);
                            let b00 = ls[(a0_15 << 4) | c0_15] as u32 + lin * (ae0 + ce0);
                            let b01 = ls[(a0_15 << 4) | c1_15] as u32 + lin * (ae0 + ce1);
                            let b10 = ls[(a1_15 << 4) | c0_15] as u32 + lin * (ae1 + ce0);
                            if b00 >= b11 && b01 >= b11 && b10 >= b11 {
                                total_bits += b11;
                                continue;
                            }
                            (b11, b00, b01, b10)
                        };
                        let (win, e2, y2) =
                            eval_trim_pair(pow43, ax[0], ax[1], a, c, a0, c0, b00, b01, b10, b11, step, slope, price);
                        let best_p = if (win & 2) != 0 { a } else { a0 };
                        let best_q = if (win & 1) != 0 { c } else { c0 };
                        if best_p == a && best_q == c {
                            total_bits += b11;
                            continue;
                        }
                        let (pa1, pc1, pa0, pc0) = ((e2[0], y2[0]), (e2[1], y2[1]), (e2[2], y2[2]), (e2[3], y2[3]));
                        let best_bits = match win {
                            0 => b00,
                            1 => b01,
                            _ => b10,
                        };
                        total_bits += best_bits;
                        if (a == max && best_p < a) || (c == max && best_q < c) {
                            lost_max = true;
                        }
                        let (bpa, pa1_u) = if a > 0 { (if best_p != a { pa0 } else { pa1 }, pa1) } else { ((0.0, 0.0), (0.0, 0.0)) };
                        let (bpc, pc1_u) = if c > 0 { (if best_q != c { pc0 } else { pc1 }, pc1) } else { ((0.0, 0.0), (0.0, 0.0)) };
                        state = ((state.0 + bpa.0 - pa1_u.0).max(0.0), state.1 + bpa.1 - pa1_u.1);
                        state = ((state.0 + bpc.0 - pc1_u.0).max(0.0), state.1 + bpc.1 - pc1_u.1);
                        let lost = (1.0 - state.1 * w.energy).max(0.0);
                        slope.1 = w.scale * w.loss * 2.0 * lost * w.energy;
                        if w.power != 1.0 && (state.0 - ref_n).abs() > 0.05 * ref_n {
                            slope.0 = w.scale * w.matter * w.noise * w.power * fast_exp2((w.power - 1.0) * fast_log2(state.0 * w.noise));
                            ref_n = state.0;
                        }
                        (pair[0], pair[1]) = (best_p, best_q);
                    }
                }
                // If original `table` couldn't code `max` (or `table` was None and `max > 1`), `bits_near` after trimming
                // might pick a smaller table if the band's max dropped below `max`. Only check in that rare case!
                if track_max && lost_max && out.iter().copied().max().unwrap_or(0) < max {
                    used_fallback_bits = true;
                }
            }
            None => {
                let len = &QUAD_LEN[0];
                let s2 = step * step;
                let mut q_ch = out.chunks_exact_mut(4);
                let ax_ch = abs_x.chunks_exact(4);
                let ax_rem = ax_ch.remainder();
                for (q, ax_q) in (&mut q_ch).zip(ax_ch) {
                    let mut v = ((q[0] << 3) | (q[1] << 2) | (q[2] << 1) | q[3]) as usize & 15;
                    if v == 0 {
                        total_bits += len[0] as u32;
                        continue;
                    }
                    for off in 0..4 {
                        let bit = 8usize >> off;
                        if (v & bit) == 0 {
                            continue;
                        }
                        let without = v & !bit;
                        let saved = len[v & 15] as f32 + 1.0 - len[without & 15] as f32;
                        let ax = ax_q[off];
                        let e1 = ax - step;
                        let (z0, o0) = (ax * ax, e1 * e1);
                        if (z0 - o0) * slope.0 + s2 * slope.1 < price * saved {
                            q[off] = 0;
                            v = without;
                            state = ((state.0 + z0 - o0).max(0.0), state.1 - s2);
                            let lost = (1.0 - state.1 * w.energy).max(0.0);
                            slope.1 = w.scale * w.loss * 2.0 * lost * w.energy;
                            if w.power != 1.0 && (state.0 - ref_n).abs() > 0.05 * ref_n {
                                slope.0 = w.scale * w.matter * w.noise * w.power * fast_exp2((w.power - 1.0) * fast_log2(state.0 * w.noise));
                                ref_n = state.0;
                            }
                        }
                    }
                    total_bits += QUAD_BITS[0][v & 15] as u32;
                }
                let q_rem = q_ch.into_remainder();
                if !q_rem.is_empty() {
                    let rlen = q_rem.len();
                    let mut v = 0usize;
                    for (off, &qv) in q_rem.iter().enumerate() {
                        v |= (qv as usize) << (3 - off);
                    }
                    if v == 0 {
                        total_bits += len[0] as u32;
                    } else {
                        for off in 0..rlen {
                            let bit = 8usize >> off;
                            if (v & bit) == 0 {
                                continue;
                            }
                            let without = v & !bit;
                            let saved = len[v & 15] as f32 + 1.0 - len[without & 15] as f32;
                            let ax = ax_rem[off];
                            let e1 = ax - step;
                            let (z0, o0) = (ax * ax, e1 * e1);
                            if (z0 - o0) * slope.0 + s2 * slope.1 < price * saved {
                                q_rem[off] = 0;
                                v = without;
                                state = ((state.0 + z0 - o0).max(0.0), state.1 - s2);
                                let lost = (1.0 - state.1 * w.energy).max(0.0);
                                slope.1 = w.scale * w.loss * 2.0 * lost * w.energy;
                                if w.power != 1.0 && (state.0 - ref_n).abs() > 0.05 * ref_n {
                                    slope.0 = w.scale * w.matter * w.noise * w.power * fast_exp2((w.power - 1.0) * fast_log2(state.0 * w.noise));
                                    ref_n = state.0;
                                }
                            }
                        }
                        let qv = (v >> (4 - rlen)) & 15;
                        total_bits += QUAD_BITS[0][qv] as u32;
                    }
                }
            }
            _ => {}
        }
        let bits = if used_fallback_bits { packed.bits_near(out, orig_table) as f32 } else { total_bits as f32 };
        let st = (state.0, state.1.max(0.0));
        let dist = self.distortion(b, st.0, st.1);
        (dist + price * bits, st, dist)
    }

    /// The scalefactor below 2^n with the least cost.
    fn best_sf(cost: &[f32], shift: usize, n: usize) -> u8 {
        let mut m = (f32::MAX, 0);
        for (sf, &v) in cost.iter().step_by(shift).take(1 << n).enumerate() {
            if v < m.0 {
                m = (v, sf as u8);
            }
        }
        m.1
    }

    fn long_config_shift<const COLS: usize, const SHIFT: usize, const M_LOW: usize, const M_HIGH: usize>(
        &self,
        cost: &[[f32; COLS]; 22],
        price: f32,
        scale: u8,
        gains: usize,
        best: [&mut Pick; 2],
    ) {
        // Part 0 (bands 0..11) + band 21 (no scalefactor).
        let mut low = [[0f32; LONG_GAINS]; 5];
        low.iter_mut().for_each(|s| s.copy_from_slice(&cost[21][..LONG_GAINS]));
        for row in cost.iter().take(11) {
            least_n_shift::<LONG_GAINS, M_LOW, SHIFT, 4>(row, &mut low);
        }
        for (n, sum) in low.iter_mut().enumerate() {
            let bits = price * (n * 11) as f32;
            for s in sum.iter_mut() {
                *s += bits;
            }
        }
        // Part 1 (bands 11..21): compute `pre = false` and `pre = true` in a single `least` pass per band!
        let mut high = [[[0f32; LONG_GAINS]; 4]; 2];
        let [h0, h1] = &mut high;
        for b in 11..21 {
            let pre_off = PRETAB[b] as usize * SHIFT;
            least_dual_n_shift::<LONG_GAINS, M_HIGH, SHIFT>(&cost[b], pre_off, h0, h1);
        }
        for pre in 0..2 {
            for (n, sum) in high[pre].iter_mut().enumerate() {
                let bits = price * (n * 10) as f32;
                for s in sum.iter_mut() {
                    *s += bits;
                }
            }
            if gains == LONG_GAINS {
                let mut best_c = best[pre].cost;
                let mut best_k = usize::MAX;
                for (k, s) in SLEN.iter().enumerate() {
                    let c = min_sum_16(&low[s[0] as usize], &high[pre][s[1] as usize]);
                    let better = c < best_c;
                    best_c = if better { c } else { best_c };
                    best_k = if better { k } else { best_k };
                }
                if best_k != usize::MAX {
                    let s = SLEN[best_k];
                    let a = &low[s[0] as usize];
                    let b = &high[pre][s[1] as usize];
                    let mut eq = 0u32;
                    for i in 0..16 {
                        eq |= (((a[i] + b[i]) == best_c) as u32) << i;
                    }
                    let at = eq.trailing_zeros() as usize;
                    *best[pre] = Pick { cost: best_c, at, scale, pre: pre == 1, compress: best_k, sub: [0; 3] };
                }
            } else {
                for (k, s) in SLEN.iter().enumerate() {
                    if let Some((c, at)) = below_sum(&low[s[0] as usize][..gains], &high[pre][s[1] as usize][..gains], best[pre].cost) {
                        *best[pre] = Pick { cost: c, at, scale, pre: pre == 1, compress: k, sub: [0; 3] };
                    }
                }
            }
        }
    }

    fn long_config_lsf_shift<const COLS: usize, const SHIFT: usize, const M_LOW: usize, const M_HIGH: usize>(
        &self,
        cost: &[[f32; COLS]; 22],
        price: f32,
        scale: u8,
        gains: usize,
        best: &mut Pick,
    ) {
        let mut low = [[0f32; LONG_GAINS]; 5];
        low.iter_mut().for_each(|s| s.copy_from_slice(&cost[21][..LONG_GAINS]));
        for row in cost.iter().take(11) {
            least_n_shift::<LONG_GAINS, M_LOW, SHIFT, 4>(row, &mut low);
        }
        for (n, sum) in low.iter_mut().enumerate() {
            let bits = price * (n * 11) as f32;
            for s in sum.iter_mut() {
                *s += bits;
            }
        }
        let mut h0 = [[0f32; LONG_GAINS]; 4];
        for row in &cost[11..21] {
            least_n3_shift::<LONG_GAINS, M_HIGH, SHIFT>(row, &mut h0);
        }
        for (n, sum) in h0.iter_mut().enumerate() {
            let bits = price * (n * 10) as f32;
            for s in sum.iter_mut() {
                *s += bits;
            }
        }
        if gains == LONG_GAINS {
            let mut best_c = best.cost;
            let mut best_k = usize::MAX;
            for (k, s) in SLEN.iter().enumerate() {
                let c = min_sum_16(&low[s[0] as usize], &h0[s[1] as usize]);
                let better = c < best_c;
                best_c = if better { c } else { best_c };
                best_k = if better { k } else { best_k };
            }
            if best_k != usize::MAX {
                let s = SLEN[best_k];
                let a = &low[s[0] as usize];
                let b = &h0[s[1] as usize];
                let mut eq = 0u32;
                for i in 0..16 {
                    eq |= (((a[i] + b[i]) == best_c) as u32) << i;
                }
                let at = eq.trailing_zeros() as usize;
                *best = Pick { cost: best_c, at, scale, pre: false, compress: best_k, sub: [0; 3] };
            }
        } else {
            for (k, s) in SLEN.iter().enumerate() {
                if let Some((c, at)) = below_sum(&low[s[0] as usize][..gains], &h0[s[1] as usize][..gains], best.cost) {
                    *best = Pick { cost: c, at, scale, pre: false, compress: k, sub: [0; 3] };
                }
            }
        }
    }

    fn short_config_shift<const SHIFT: usize>(&self, cost: &[[f32; GAINS + 64]; 39], price: f32, scale: u8, gains: usize, best: &mut Pick) {
        // cost of each window at each gain, before the subblock gain
        let mut sum0 = [[[0f32; GAINS]; 5]; 3];
        let mut sum1 = [[[0f32; GAINS]; 4]; 3];
        for w in 0..3 {
            for b in 0..6 {
                if SHIFT == 2 {
                    least_n_shift::<GAINS, { GAINS + 28 }, 2, 4>(&cost[b * 3 + w], &mut sum0[w]);
                } else {
                    least_n_shift::<GAINS, { GAINS + 56 }, 4, 4>(&cost[b * 3 + w], &mut sum0[w]);
                }
            }
            for b in 6..12 {
                if SHIFT == 2 {
                    least_n3_shift::<GAINS, { GAINS + 12 }, 2>(&cost[b * 3 + w], &mut sum1[w]);
                } else {
                    least_n3_shift::<GAINS, { GAINS + 24 }, 4>(&cost[b * 3 + w], &mut sum1[w]);
                }
            }
        }
        for (k, s) in SLEN.iter().enumerate() {
            let (a, b) = (s[0] as usize, s[1] as usize);
            let mut total = [price * (18 * (a + b)) as f32; GAINS];
            for w in 0..3 {
                let sa = &sum0[w][a];
                let sb = &sum1[w][b];
                let sc = &cost[36 + w];
                // Single-pass backwards stride-8 suffix min computes min_{g in 0..8, i+8g < 64} (sa + sb + sc)[i + 8g]
                // directly in 2 NEON regs without storing `m[64]` (56 fmins instead of 136, bit-identical).
                let mut cur = [0f32; 8];
                for j in 0..8 {
                    let v = sa[56 + j] + sb[56 + j] + sc[56 + j];
                    cur[j] = v;
                    total[56 + j] += v;
                }
                for base in (0..56).step_by(8).rev() {
                    for j in 0..8 {
                        let v = sa[base + j] + sb[base + j] + sc[base + j];
                        let mn = if v < cur[j] { v } else { cur[j] };
                        cur[j] = mn;
                        total[base + j] += mn;
                    }
                }
            }
            if let Some((c, at)) = below(&total[..gains], best.cost) {
                let mut sub = [0u8; 3];
                for w in 0..3 {
                    let sa = &sum0[w][a];
                    let sb = &sum1[w][b];
                    let sc = &cost[36 + w];
                    let mut bm = sa[at] + sb[at] + sc[at];
                    let mut bg = 0u8;
                    for g in 1..8usize {
                        let j = at + 8 * g;
                        if j >= GAINS {
                            break;
                        }
                        let v = sa[j] + sb[j] + sc[j];
                        if v < bm {
                            bm = v;
                            bg = g as u8;
                        }
                    }
                    sub[w] = bg;
                }
                *best = Pick { cost: c, at, scale, pre: false, compress: k, sub };
            }
        }
    }

    /// The best scalefactors for a configuration, written directly into `c`.
    fn choose_into<const COLS: usize>(&self, cost: &[[f32; COLS]], top: i32, p: &Pick, c: &mut Choice) {
        let shift = 2usize << p.scale;
        c.gain = (top + UNITY - p.at as i32) as u8;
        c.scale = p.scale;
        c.preflag = p.pre;
        c.compress = p.compress as u8;
        c.subblock = p.sub;
        let short = self.layout.block == Block::Short;
        let (split, n) = if short { (18, 36) } else { (11, 21) };
        let more = |b: usize| match (short, p.pre) {
            (true, _) => 8 * p.sub[b % 3] as usize,
            (_, true) => PRETAB[b] as usize * shift,
            _ => 0,
        };
        let width = |b: usize| SLEN[p.compress][(b >= split) as usize] as usize;
        for (b, out) in c.sf[..n].iter_mut().enumerate() {
            *out = Self::best_sf(&cost[b][p.at + more(b)..], shift, width(b));
        }
        c.sf[n..].fill(0);
    }

    #[inline(always)]
    fn exponent(&self, c: &Choice, b: usize) -> i32 {
        self.exponent_sf(c, &c.sf, b)
    }

    #[inline(always)]
    fn exponent_sf(&self, c: &Choice, sf: &[u8; 39], b: usize) -> i32 {
        let shift = 2 << c.scale;
        let base = c.gain as i32 - UNITY;
        if self.layout.block == Block::Short {
            base - 8 * c.subblock[b % 3] as i32 - shift * sf[b] as i32
        } else {
            base - shift * (sf[b] as i32 + if c.preflag { PRETAB[b] as i32 } else { 0 })
        }
    }

    /// Quantize all bands into `c.ix`, returning `true` if every line fit `<= MAX_VALUE`.
    fn quantize_only(
        &self,
        c: &mut Choice,
        band_state: &mut [(f32, f32); 39],
        band_step: &mut [f32; 39],
        band_max: &mut [u16; 39],
    ) -> bool {
        let up = self.tables.shape.up;
        let pow43 = &self.tables.pow43;
        let nbands = self.layout.nbands;
        let mut most = 0u32;
        for b in 0..nbands {
            let exp = self.exponent(c, b);
            let start = self.layout.edges[b];
            let end = self.layout.edges[b + 1];
            if exp >= self.curves[b].zero || self.energy[b] == 0.0 {
                c.ix[start..end].fill(0);
                band_step[b] = 0.0;
                band_state[b] = (self.energy[b], 0.0);
                continue;
            }
            let e = (exp + 256).max(0) as usize;
            let inv = self.tables.inverse[e];
            let step = self.tables.step[e];
            band_step[b] = step;
            let max_est = (self.peak_root[b] * inv + up) as u32;
            most = most.max(max_est);
            band_max[b] = max_est.min(MAX_VALUE as u32) as u16;
            let (mut n0, mut n1) = (0f32, 0f32);
            let (mut l0, mut l1) = (0f32, 0f32);
            let ix_slice = &mut c.ix[start..end];
            let r_slice = &self.root[start..end];
            let ax_slice = &self.abs_x[start..end];
            if max_est == 1 {
                let s2 = step * step;
                let step_bits = step.to_bits();
                let s2_bits = s2.to_bits();
                let mut q_ch = ix_slice.chunks_exact_mut(4);
                let r_ch = r_slice.chunks_exact(4);
                let ax_ch = ax_slice.chunks_exact(4);
                let (r_rem, ax_rem) = (r_ch.remainder(), ax_ch.remainder());
                for ((q, r), ax) in (&mut q_ch).zip(r_ch).zip(ax_ch) {
                    let mut qv = [0u32; 4];
                    let mut e2 = [0f32; 4];
                    let mut y2 = [0f32; 4];
                    for k in 0..4 {
                        let is_one = r[k] * inv + up >= 1.0;
                        qv[k] = is_one as u32;
                        let mask = 0u32.wrapping_sub(is_one as u32);
                        let y = f32::from_bits(step_bits & mask);
                        let e = ax[k] - y;
                        e2[k] = e * e;
                        y2[k] = f32::from_bits(s2_bits & mask);
                    }
                    q[0] = qv[0] as u16;
                    q[1] = qv[1] as u16;
                    q[2] = qv[2] as u16;
                    q[3] = qv[3] as u16;
                    n0 += e2[0];
                    n1 += e2[1];
                    n0 += e2[2];
                    n1 += e2[3];
                    l0 += y2[0];
                    l1 += y2[1];
                    l0 += y2[2];
                    l1 += y2[3];
                }
                let q_rem = q_ch.into_remainder();
                if q_rem.len() >= 2 {
                    let (q0, q1) = ((r_rem[0] * inv + up) as u16, (r_rem[1] * inv + up) as u16);
                    q_rem[0] = q0;
                    q_rem[1] = q1;
                    let (y0, y1) = (if q0 != 0 { step } else { 0.0 }, if q1 != 0 { step } else { 0.0 });
                    let (e0, e1) = (ax_rem[0] - y0, ax_rem[1] - y1);
                    n0 += e0 * e0;
                    n1 += e1 * e1;
                    l0 += if q0 != 0 { s2 } else { 0.0 };
                    l1 += if q1 != 0 { s2 } else { 0.0 };
                }
            } else if max_est <= MAX_VALUE as u32 {
                let mut q_ch = ix_slice.chunks_exact_mut(4);
                let r_ch = r_slice.chunks_exact(4);
                let ax_ch = ax_slice.chunks_exact(4);
                let (r_rem, ax_rem) = (r_ch.remainder(), ax_ch.remainder());
                for ((q, r), ax) in (&mut q_ch).zip(r_ch).zip(ax_ch) {
                    let mut vv = [0u32; 4];
                    for k in 0..4 {
                        vv[k] = (r[k] * inv + up) as u32;
                    }
                    let (q0, q1, q2, q3) = (vv[0] as u16, vv[1] as u16, vv[2] as u16, vv[3] as u16);
                    q[0] = q0;
                    q[1] = q1;
                    q[2] = q2;
                    q[3] = q3;
                    let pv = [
                        pow43[q0 as usize & (POWERS - 1)],
                        pow43[q1 as usize & (POWERS - 1)],
                        pow43[q2 as usize & (POWERS - 1)],
                        pow43[q3 as usize & (POWERS - 1)],
                    ];
                    let mut e2 = [0f32; 4];
                    let mut y2 = [0f32; 4];
                    for k in 0..4 {
                        let y = pv[k] * step;
                        let e = ax[k] - y;
                        e2[k] = e * e;
                        y2[k] = y * y;
                    }
                    n0 += e2[0];
                    n1 += e2[1];
                    n0 += e2[2];
                    n1 += e2[3];
                    l0 += y2[0];
                    l1 += y2[1];
                    l0 += y2[2];
                    l1 += y2[3];
                }
                let q_rem = q_ch.into_remainder();
                if q_rem.len() >= 2 {
                    let (q0, q1) = ((r_rem[0] * inv + up) as u16, (r_rem[1] * inv + up) as u16);
                    q_rem[0] = q0;
                    q_rem[1] = q1;
                    let y0 = pow43[q0 as usize & (POWERS - 1)] * step;
                    let y1 = pow43[q1 as usize & (POWERS - 1)] * step;
                    let (e0, e1) = (ax_rem[0] - y0, ax_rem[1] - y1);
                    n0 += e0 * e0;
                    n1 += e1 * e1;
                    l0 += y0 * y0;
                    l1 += y1 * y1;
                }
            } else {
                let mut q_ch = ix_slice.chunks_exact_mut(4);
                let r_ch = r_slice.chunks_exact(4);
                let ax_ch = ax_slice.chunks_exact(4);
                let (r_rem, ax_rem) = (r_ch.remainder(), ax_ch.remainder());
                for ((q, r), ax) in (&mut q_ch).zip(r_ch).zip(ax_ch) {
                    let mut vv = [0u32; 4];
                    for k in 0..4 {
                        vv[k] = (r[k] * inv + up) as u32;
                    }
                    let q0 = vv[0].min(MAX_VALUE as u32) as u16;
                    let q1 = vv[1].min(MAX_VALUE as u32) as u16;
                    let q2 = vv[2].min(MAX_VALUE as u32) as u16;
                    let q3 = vv[3].min(MAX_VALUE as u32) as u16;
                    q[0] = q0;
                    q[1] = q1;
                    q[2] = q2;
                    q[3] = q3;
                    let pv = [
                        pow43[q0 as usize & (POWERS - 1)],
                        pow43[q1 as usize & (POWERS - 1)],
                        pow43[q2 as usize & (POWERS - 1)],
                        pow43[q3 as usize & (POWERS - 1)],
                    ];
                    let mut e2 = [0f32; 4];
                    let mut y2 = [0f32; 4];
                    for k in 0..4 {
                        let y = pv[k] * step;
                        let e = ax[k] - y;
                        e2[k] = e * e;
                        y2[k] = y * y;
                    }
                    n0 += e2[0];
                    n1 += e2[1];
                    n0 += e2[2];
                    n1 += e2[3];
                    l0 += y2[0];
                    l1 += y2[1];
                    l0 += y2[2];
                    l1 += y2[3];
                }
                let q_rem = q_ch.into_remainder();
                if q_rem.len() >= 2 {
                    let (v0, v1) = ((r_rem[0] * inv + up) as u32, (r_rem[1] * inv + up) as u32);
                    let q0 = v0.min(MAX_VALUE as u32) as u16;
                    let q1 = v1.min(MAX_VALUE as u32) as u16;
                    q_rem[0] = q0;
                    q_rem[1] = q1;
                    let y0 = pow43[q0 as usize & (POWERS - 1)] * step;
                    let y1 = pow43[q1 as usize & (POWERS - 1)] * step;
                    let (e0, e1) = (ax_rem[0] - y0, ax_rem[1] - y1);
                    n0 += e0 * e0;
                    n1 += e1 * e1;
                    l0 += y0 * y0;
                    l1 += y1 * y1;
                }
            }
            band_state[b] = (n0 + n1, l0 + l1);
        }
        most <= MAX_VALUE as u32
    }

    /// Quantize for real, count the bits, and measure the noise (fuses quantization + noise accumulation).
    fn finish(
        &self,
        c: &mut Choice,
        price: f32,
        full: bool,
        band_state: &mut [(f32, f32); 39],
        d_band: &mut [f32; 39],
    ) {
        let mut band_step = [0f32; 39];
        let mut band_max = [0u16; 39];
        let ok = self.quantize_only(c, band_state, &mut band_step, &mut band_max);
        self.finish_from_quantized(c, price, full, band_state, &band_step, &band_max, d_band);
        if !ok {
            // a step too small for the largest line: never a choice, as the values were cut to fit
            c.distortion = f32::INFINITY;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_from_quantized(
        &self,
        c: &mut Choice,
        price: f32,
        full: bool,
        band_state: &mut [(f32, f32); 39],
        band_step: &[f32; 39],
        band_max: &[u16; 39],
        d_band: &mut [f32; 39],
    ) {
        let nbands = self.layout.nbands;
        let (mut steps, mut maxima) = (*band_step, *band_max);
        if self.tables.shape.lift > 0.0 {
            self.lift(c, price, band_state, &mut steps, &mut maxima);
        }
        let (mut plan, mut short_tail) = if full {
            let (p, tl) = huffman::plan_first_tail(&self.tables.packed, &c.ix, self.layout.regions);
            (p, tl <= 24)
        } else {
            (huffman::plan_fast(&self.tables.packed, &c.ix, self.layout.regions), true)
        };
        let mut d = 0.0f32;
        let has_curves = self.curves.len() == nbands;
        for (b, &(n, left)) in band_state[..nbands].iter().enumerate() {
            let db = if left == 0.0 && has_curves && n == self.energy[b] {
                self.curves[b].d[STEPS - 1]
            } else {
                self.distortion(b, n, left)
            };
            d_band[b] = db;
            d += db;
        }
        // Polish scalefactors BEFORE trim_fused using fast untrimmed band scoring (zero eval_trim_pair in polish!).
        if full && POLISH > 0 && price < 1e8 && has_curves && d.is_finite() {
            let sf_bits = self.scalefactor_bits(c);
            let bits = plan.bits + sf_bits;
            if bits <= MAX_BITS {
                c.coding = plan;
                c.bits = bits;
                c.distortion = d;
                if self.polish_notrim(c, price, band_state, &mut steps, &mut maxima, d_band, &mut short_tail) {
                    plan = c.coding;
                    d = c.distortion;
                }
            }
        }
        let (band_step, band_max) = (&steps, &maxima);
        let mut need_optimal_plan = full && !short_tail;
        if full && (plan.big_values > 0 || plan.quads > 0) {
            let mut state2 = *band_state;
            let mut undo: [(u16, u16); 64] = [(0, 0); 64];
            let mut undo_overflow: Vec<(u16, u16)> = Vec::new();
            let mut n_undo = 0usize;
            let (saved, replan, changed_mask) = self.trim_fused(
                price,
                &plan,
                band_step,
                band_max,
                &mut state2,
                &mut c.ix,
                &mut undo,
                &mut n_undo,
                &mut undo_overflow,
            );
            if saved != 0 {
                let plan2 = if replan {
                    need_optimal_plan = false;
                    huffman::plan_fast(&self.tables.packed, &c.ix, self.layout.regions)
                } else {
                    Coding { bits: (plan.bits as isize - saved) as usize, ..plan }
                };
                let mut d_delta = 0.0f32;
                let mut new_d = *d_band;
                let mut m = changed_mask;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let db = self.distortion(b, state2[b].0, state2[b].1);
                    new_d[b] = db;
                    d_delta += db - d_band[b];
                }
                if d_delta + price * (plan2.bits as f32 - plan.bits as f32) < 0.0 {
                    plan = plan2;
                    d += d_delta;
                    *band_state = state2;
                    *d_band = new_d;
                } else {
                    need_optimal_plan = !short_tail;
                    for &(idx, old) in undo_overflow.iter().rev() {
                        c.ix[idx as usize] = old;
                    }
                    for &(idx, old) in undo[..n_undo].iter().rev() {
                        c.ix[idx as usize] = old;
                    }
                }
            }
        }
        if need_optimal_plan {
            plan = huffman::plan_fast(&self.tables.packed, &c.ix, self.layout.regions);
        }
        if full && plan.quads > 0 && self.tables.shape.lift > 0.0 {
            d += self.lift_end(c, price, &mut plan, band_state, d_band);
        }
        c.coding = plan;
        c.bits = c.coding.bits + self.scalefactor_bits(c);
        c.distortion = if c.bits <= MAX_BITS { d } else { f32::INFINITY };
    }

    /// The same as `lift_band` once the tables are known, within the quads that are in use. Returns the change of
    /// the distortion.
    fn lift_end(&self, c: &mut Choice, price: f32, plan: &mut Coding, state: &mut [(f32, f32); 39], d_band: &mut [f32; 39]) -> f32 {
        let shape = &self.tables.shape;
        let big = plan.big_values * 2;
        let limit = big + 4 * plan.quads;
        let len = &QUAD_LEN[plan.quad_table as usize];
        let mut change = 0.0;
        for b in 0..self.layout.nbands {
            let (start, end) = (self.layout.edges[b], self.layout.edges[b + 1]);
            let (lo, hi) = (start.max(big), end.min(limit));
            let e = self.energy[b];
            if lo >= hi || !self.airy[b] || c.ix[start..lo].iter().any(|&q| q > 1) {
                continue;
            }
            let step = self.tables.step[(self.exponent(c, b) + 256).clamp(0, 511) as usize];
            let (full, one, least) = (shape.lift * e, step * step, shape.lift_least * step);
            let (mut n, mut left) = state[b];
            if left + 0.5 * one > full {
                continue;
            }
            let mut order = [0u64; 192];
            let mut count = 0;
            let mut largest = 0f32;
            for i in lo..hi {
                let x = self.abs_x[i];
                if c.ix[i] == 0 && x >= least {
                    order[count] = ((!x.to_bits()) as u64) << 16 | i as u64;
                    count += 1;
                    largest = largest.max(x);
                }
            }
            if count == 0 {
                continue;
            }
            let was = d_band[b];
            let mut d = was;
            // If even the largest line is not worth 1 bit (note: in quad table 0 adding a 1 costs at least 1 bit), skip sorting.
            let best_d = self.distortion(b, (n + (step - largest) * (step - largest) - largest * largest).max(0.0), left + one);
            if best_d - d + price >= 0.0 {
                continue;
            }
            let order = &mut order[..count];
            order.sort_unstable();
            // a smaller line adds more noise: after a refusal it must cost fewer bits to be taken
            let mut refused = i32::MAX;
            for &key in order.iter() {
                let i = (key & 0xffff) as usize;
                if left + 0.5 * one > full || refused <= 1 {
                    break;
                }
                let q = big + (i - big) / 4 * 4;
                let v = (c.ix[q] << 3 | c.ix[q + 1] << 2 | c.ix[q + 2] << 1 | c.ix[q + 3]) as usize;
                let bits = len[v | 8 >> (i - q)] as i32 + 1 - len[v] as i32;
                if bits >= refused {
                    continue;
                }
                let x = self.abs_x[i];
                let n2 = (n + (step - x) * (step - x) - x * x).max(0.0);
                let d2 = self.distortion(b, n2, left + one);
                if d2 - d + price * bits as f32 >= 0.0 {
                    refused = bits;
                    continue;
                }
                c.ix[i] = 1;
                plan.bits = (plan.bits as i32 + bits) as usize;
                (n, left, d, refused) = (n2, left + one, d2, i32::MAX);
            }
            if d != was {
                state[b] = (n, left);
                d_band[b] = d;
                change += d - was;
            }
        }
        change
    }

    /// Diffuse bands of zeros and ones that are too quiet get ones for some zeros; see `lift_band`.
    fn lift(&self, c: &mut Choice, price: f32, state: &mut [(f32, f32); 39], steps: &mut [f32; 39], maxima: &mut [u16; 39]) {
        for b in 0..self.layout.nbands {
            if !self.airy[b] || maxima[b] > 1 {
                continue;
            }
            let step = self.tables.step[(self.exponent(c, b) + 256).clamp(0, 511) as usize];
            // No line that is 0 here reaches half a step, so a one adds noise: it must pay by the energy alone.
            let w = &self.weight[b];
            let lost = (1.0 - state[b].1 * w.energy).max(0.0);
            let less = (lost - step * step * w.energy).max(0.0);
            if w.scale * w.loss * (lost * lost - less * less) <= price {
                continue;
            }
            let (start, end) = (self.layout.edges[b], self.layout.edges[b + 1]);
            if let Some(lifted) = self.lift_band(b, step, &mut c.ix[start..end], state[b], price) {
                state[b] = lifted;
                steps[b] = step;
                maxima[b] = 1;
            }
        }
    }

    /// Turns zeros of a band of zeros and ones into ones, the largest lines first, as long as distortion + price * bits
    /// falls and the energy stays below a part of the original. The bits are those of quads from the start of the band,
    /// in the better table. Returns the new noise and energy if anything changed.
    fn lift_band(&self, b: usize, step: f32, ix: &mut [u16], (mut n, mut left): (f32, f32), price: f32) -> Option<(f32, f32)> {
        let shape = &self.tables.shape;
        let full = shape.lift * self.energy[b];
        let one = step * step;
        if left + 0.5 * one > full {
            return None;
        }
        let abs_x = &self.abs_x[self.layout.edges[b]..self.layout.edges[b + 1]];
        let least = shape.lift_least * step;
        let mut order = [0u64; 192];
        let mut count = 0;
        let mut largest = 0f32;
        for (i, (&q, &x)) in ix.iter().zip(abs_x).enumerate() {
            if q == 0 && x >= least {
                order[count] = ((!x.to_bits()) as u64) << 16 | i as u64;
                count += 1;
                largest = largest.max(x);
            }
        }
        if count == 0 {
            return None;
        }
        let mut d = self.distortion(b, n, left);
        // if the largest line is not worth one bit, none is worth anything
        let best = self.distortion(b, (n + (step - largest) * (step - largest) - largest * largest).max(0.0), left + one);
        if best - d + price >= 0.0 {
            return None;
        }
        let order = &mut order[..count];
        order.sort_unstable();
        let quad = |ix: &[u16], i: usize| {
            let q = i & !3;
            (q, ix[q..(q + 4).min(ix.len())].iter().enumerate().fold(0usize, |v, (k, &x)| v | (x as usize) << (3 - k)))
        };
        // bits of the band in both quad tables
        let (mut a, mut plain) = (0i32, 0i32);
        for q in (0..ix.len()).step_by(4) {
            let v = quad(ix, q).1;
            a += QUAD_BITS[0][v] as i32;
            plain += QUAD_BITS[1][v] as i32;
        }
        let mut any = false;
        // a smaller line adds more noise: after a refusal it must cost fewer bits to be taken
        let mut refused = i32::MAX;
        for &key in order.iter() {
            let i = (key & 0xffff) as usize;
            if left + 0.5 * one > full {
                break;
            }
            let (q, v) = quad(ix, i);
            let with = v | 8 >> (i - q);
            let a2 = a + QUAD_LEN[0][with] as i32 - QUAD_LEN[0][v] as i32 + 1;
            let bits = a2.min(plain + 1) - a.min(plain);
            if bits >= refused {
                continue;
            }
            let x = abs_x[i];
            let n2 = (n + (step - x) * (step - x) - x * x).max(0.0);
            let d2 = self.distortion(b, n2, left + one);
            if d2 - d + price * bits as f32 >= 0.0 {
                refused = bits;
                continue;
            }
            ix[i] = 1;
            (n, left, d, a, plain, any, refused) = (n2, left + one, d2, a2, plain + 1, true, i32::MAX);
        }
        any.then_some((n, left))
    }

    /// Lets the curve of a diffuse band know what `lift` will do at steps that leave zeros and ones. Without a price,
    /// a step takes part at the price at which the next finer step is worth its bits. Steps that are too coarse for
    /// the highest price in use are left out, as in `curve`.
    /// Returns `true` if any point `(d[k], r[k])` on `c` changed.
    fn lift_curve(
        &self,
        b: usize,
        c: &mut Curve,
        target: Option<f32>,
        highest: Option<f32>,
        sorted_all: &mut [u64; 193],
        quad_v: &mut [u8; 48],
    ) -> bool {
        let shape = &self.tables.shape;
        if !self.airy[b] || c.first >= STEPS - 1 {
            return false;
        }
        let (start, end) = (self.layout.edges[b], self.layout.edges[b + 1]);
        let n = end - start;
        let nq = n.div_ceil(4);
        let (abs_x, root) = (&self.abs_x[start..end], &self.root[start..end]);
        let (peak_x, peak_root) = (self.peak_x[b], self.peak_root[b]);
        if target.is_some() && highest.is_none() && c.best_e > i32::MIN {
            let best_inv = self.tables.inverse[(c.best_e + 256).clamp(0, 511) as usize];
            if peak_root * best_inv + shape.round >= 2.0 {
                return false;
            }
        }
        let ls = &self.tables.packed.len_sign[HUFF_BOOK[1] as usize];
        let p2 = [ls[0x00] as u32, ls[0x01] as u32, ls[0x10] as u32, ls[0x11] as u32];
        let mut best = target.map(|p| {
            let k = STEPS - 1 - (c.zero - c.best_e).clamp(0, STEPS as i32 - 1) as usize;
            c.d[k] + p * c.r[k]
        });
        let coarse = highest.or(target).map_or(f32::MAX, |p| 24.0 * p * n as f32);
        let full = shape.lift * self.energy[b];
        // Trim trailing zero lines (e.g. above lowpass in band 21) so scans and sorting skip dead lines.
        let mut nz = n;
        while nz > 0 && abs_x[nz - 1] == 0.0 {
            nz -= 1;
        }
        // Pre-sort eligible band lines by descending |x| lazily at most once across all steps `k`.
        let mut sorted_len = 0usize;
        let mut have_sorted = false;
        let mut modified = false;
        for k in (c.first..STEPS - 1).rev() {
            let e = c.zero - (STEPS - 1 - k) as i32;
            if e < -UNITY {
                break;
            }
            let (step, inv) = (self.tables.step[(e + 256) as usize], self.tables.inverse[(e + 256) as usize]);
            let peak_q = peak_root * inv + shape.round;
            if peak_q >= 2.0 {
                break;
            }
            if c.d[k] > coarse {
                continue;
            }
            let price = match target {
                Some(p) => p,
                None if k > c.first && c.r[k - 1] > c.r[k] => ((c.d[k] - c.d[k - 1]) / (c.r[k - 1] - c.r[k])).max(0.0),
                None => continue,
            };
            // what the first one can gain at most, before any work: no line that is 0 reaches half a step
            let w = &self.weight[b];
            let one = step * step;
            let less = (1.0 - one * w.energy).max(0.0);
            if w.scale * w.loss * (1.0 - less * less) <= price {
                continue;
            }
            let least = shape.lift_least * step;
            let all_zero = peak_q < 1.0;
            let (mut noise, mut left, largest) = if all_zero {
                if 0.5 * one > full {
                    break;
                }
                if peak_x < least {
                    continue;
                }
                (self.energy[b], 0.0, peak_x)
            } else {
                // 4-wide NEON scan: count `ones` and find `largest` zero-quantized line.
                let mut ones4 = [0u32; 4];
                let mut large4 = [0f32; 4];
                let r_ch = root[..nz].chunks_exact(4);
                let x_ch = abs_x[..nz].chunks_exact(4);
                let r_rem = r_ch.remainder();
                let x_rem = x_ch.remainder();
                let round = shape.round;
                for (rc, xc) in r_ch.zip(x_ch) {
                    for l in 0..4 {
                        let is_one = rc[l] * inv + round >= 1.0;
                        ones4[l] += is_one as u32;
                        let mask = 0u32.wrapping_sub((!is_one) as u32);
                        let cand = f32::from_bits(xc[l].to_bits() & mask);
                        large4[l] = if cand > large4[l] { cand } else { large4[l] };
                    }
                }
                let mut ones = ones4[0] + ones4[1] + ones4[2] + ones4[3];
                let l01 = if large4[1] > large4[0] { large4[1] } else { large4[0] };
                let l23 = if large4[3] > large4[2] { large4[3] } else { large4[2] };
                let mut largest = if l23 > l01 { l23 } else { l01 };
                for (&r, &x) in r_rem.iter().zip(x_rem) {
                    let is_one = r * inv + round >= 1.0;
                    ones += is_one as u32;
                    let cand = if is_one { 0.0 } else { x };
                    largest = if cand > largest { cand } else { largest };
                }
                let left = ones as f32 * one;
                if left + 0.5 * one > full {
                    break;
                }
                if largest < least {
                    continue;
                }
                let mut sum_x_ones = 0f32;
                for (&r, &x) in root[..nz].iter().zip(&abs_x[..nz]) {
                    sum_x_ones += if r * inv + round >= 1.0 { x } else { 0.0 };
                }
                let noise = (self.energy[b] + left - 2.0 * step * sum_x_ones).max(0.0);
                (noise, left, largest)
            };
            let mut d = self.distortion(b, noise, left);
            let at_best = self.distortion(b, (noise + (step - largest) * (step - largest) - largest * largest).max(0.0), left + one);
            if at_best - d + price >= 0.0 {
                continue;
            }
            let qv = &mut quad_v[..nq];
            if all_zero {
                qv.fill(0);
            } else {
                noise = 0.0;
                left = 0.0;
                let round = shape.round;
                let r_ch = root[..nz].chunks_exact(4);
                let x_ch = abs_x[..nz].chunks_exact(4);
                let r_rem = r_ch.remainder();
                let x_rem = x_ch.remainder();
                let full_q = nz >> 2;
                let step_bits = step.to_bits();
                let one_bits = one.to_bits();
                for ((rc, xc), q_dst) in r_ch.zip(x_ch).zip(&mut qv[..full_q]) {
                    let mut b4 = [0u8; 4];
                    let mut e2 = [0f32; 4];
                    let mut l2 = [0f32; 4];
                    for l in 0..4 {
                        let is_one = rc[l] * inv + round >= 1.0;
                        b4[l] = is_one as u8;
                        let mask = 0u32.wrapping_sub(is_one as u32);
                        let y = f32::from_bits(step_bits & mask);
                        let e = xc[l] - y;
                        e2[l] = e * e;
                        l2[l] = f32::from_bits(one_bits & mask);
                    }
                    *q_dst = (b4[0] << 3) | (b4[1] << 2) | (b4[2] << 1) | b4[3];
                    noise += e2[0];
                    noise += e2[1];
                    noise += e2[2];
                    noise += e2[3];
                    left += l2[0];
                    left += l2[1];
                    left += l2[2];
                    left += l2[3];
                }
                if !r_rem.is_empty() {
                    let mut bits = 0u8;
                    for (l, (&r, &x)) in r_rem.iter().zip(x_rem).enumerate() {
                        let is_one = r * inv + round >= 1.0;
                        bits |= (is_one as u8) << (3 - l);
                        let y = if is_one { step } else { 0.0 };
                        noise += (x - y) * (x - y);
                        left += if is_one { one } else { 0.0 };
                    }
                    qv[full_q] = bits;
                    qv[full_q + 1..].fill(0);
                } else {
                    qv[full_q..].fill(0);
                }
                d = self.distortion(b, noise, left);
            }
            if !have_sorted {
                // Find lowest step `k2 <= k` that can still enter this loop (`peak_q < 2.0`) to filter out lines < least_min.
                let mut min_step = step;
                for k2 in (c.first..k).rev() {
                    let e2 = c.zero - (STEPS - 1 - k2) as i32;
                    if e2 < -UNITY {
                        break;
                    }
                    let inv2 = self.tables.inverse[(e2 + 256) as usize];
                    if peak_root * inv2 + shape.round >= 2.0 {
                        break;
                    }
                    min_step = self.tables.step[(e2 + 256) as usize];
                }
                let least_floor = shape.lift_least * min_step;
                sorted_len = 0;
                for (i, &x) in abs_x[..nz].iter().enumerate() {
                    sorted_all[sorted_len] = ((!x.to_bits()) as u64) << 16 | i as u64;
                    sorted_len += (x >= least_floor) as usize;
                }
                sorted_all[..sorted_len].sort_unstable();
                have_sorted = true;
            }
            let (mut a, mut plain) = if all_zero {
                (nq as i32 * QUAD_LEN[0][0] as i32, nq as i32 * QUAD_LEN[1][0] as i32)
            } else {
                let (mut a, mut plain) = (0i32, 0i32);
                for &v in qv.iter() {
                    let v = v as usize;
                    a += QUAD_BITS[0][v] as i32;
                    plain += QUAD_BITS[1][v] as i32;
                }
                (a, plain)
            };
            let mut any = false;
            let mut refused = i32::MAX;
            for &key in &sorted_all[..sorted_len] {
                let i = (key & 0xffff) as usize;
                let x = abs_x[i];
                if x < least || left + 0.5 * one > full {
                    break;
                }
                let qi = i >> 2;
                let bit = 8u8 >> (i & 3);
                let v = qv[qi] as usize;
                if (v & bit as usize) != 0 {
                    continue;
                }
                let with = v | bit as usize;
                let a2 = a + QUAD_LEN[0][with] as i32 - QUAD_LEN[0][v] as i32 + 1;
                let bits = a2.min(plain + 1) - a.min(plain);
                if bits >= refused {
                    continue;
                }
                let n2 = (noise + (step - x) * (step - x) - x * x).max(0.0);
                let d2 = self.distortion(b, n2, left + one);
                if d2 - d + price * bits as f32 >= 0.0 {
                    refused = bits;
                    continue;
                }
                qv[qi] = with as u8;
                (noise, left, d, a, plain, any, refused) = (n2, left + one, d2, a2, plain + 1, true, i32::MAX);
            }
            if !any {
                continue;
            }
            let full_q = n / 4;
            let mut pairs = 0u32;
            for &v in &qv[..full_q] {
                let v = v as usize;
                pairs += p2[v >> 2] + p2[v & 3];
            }
            if n % 4 >= 2 {
                pairs += p2[(qv[full_q] as usize) >> 2];
            }
            let bits = if n % 4 == 0 {
                pairs.min(a.min(plain) as u32)
            } else {
                pairs
            } as f32;
            if d + price * bits < c.d[k] + price * c.r[k] {
                (c.d[k], c.r[k]) = (d, bits);
                if k >= c.stride1_hi {
                    c.stride1_hi = (k + 1).min(STEPS - 1);
                }
                modified = true;
                if best.is_some_and(|j| d + price * bits < j) {
                    best = Some(d + price * bits);
                    c.best_e = e;
                }
            }
        }
        modified
    }

    pub fn scalefactor_bits(&self, c: &Choice) -> usize {
        let [a, b] = SLEN[c.compress as usize].map(|x| x as usize);
        if self.layout.block == Block::Short {
            return 18 * (a + b);
        }
        11 * a + 10 * b
    }

    /// Slopes of the distortion of a band: per noise energy, and per energy that is left.
    #[inline(always)]
    fn slopes(&self, b: usize, (n, left): (f32, f32)) -> (f32, f32) {
        let w = &self.weight[b];
        let lost = (1.0 - left * w.energy).max(0.0);
        let noise = if w.power == 1.0 {
            w.scale * w.matter * w.noise
        } else {
            w.scale * w.matter * w.noise * w.power * fast_exp2((w.power - 1.0) * fast_log2(n * w.noise))
        };
        (noise, w.scale * w.loss * 2.0 * lost * w.energy)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn trim_fused(
        &self,
        price: f32,
        plan: &Coding,
        band_step: &[f32; 39],
        band_max: &[u16; 39],
        band_state: &mut [(f32, f32); 39],
        ix: &mut [u16; LINES],
        undo: &mut [(u16, u16); 64],
        n_undo: &mut usize,
        undo_overflow: &mut Vec<(u16, u16)>,
    ) -> (isize, bool, u64) {
        let big = plan.big_values * 2;
        let limit = big + 4 * plan.quads;
        let cuts = self.cuts(plan);
        let pow43 = &self.tables.pow43;
        let packed = &self.tables.packed;
        let nbands = self.layout.nbands;
        let mut bits_saved = 0isize;
        let mut replan = false;
        let mut changed_mask = 0u64;
        #[inline(always)]
        fn exact_dist(w: &Weight, cur_n: f32, inv_n: f32, cur_nt: f32, dn: f32, new_left: f32) -> (f32, f32) {
            let n2 = (cur_n + dn).max(0.0);
            let nt = if w.power == 1.0 {
                w.scale * w.matter * (n2 * w.noise)
            } else if inv_n > 0.0 && dn.abs() <= 0.25 * cur_n {
                let u = dn * inv_n;
                let p = w.power;
                cur_nt * (1.0 + p * u * (1.0 + 0.5 * (p - 1.0) * u * (1.0 + (p - 2.0) * (1.0 / 3.0) * u)))
            } else {
                w.scale * w.matter * fast_exp2(w.power * fast_log2(n2 * w.noise))
            };
            let lost = if w.energy == 0.0 { 0.0 } else { (1.0 - new_left * w.energy).max(0.0) };
            (nt + w.scale * w.loss * (lost * lost), nt)
        }
        #[inline(always)]
        fn crosses_table_bound(v: u16) -> bool {
            if v < 16 { ((1u32 << v) & 0x015e) != 0 } else { ((v - 15) & (v - 16)) == 0 }
        }
        let mut push_undo = |idx: usize, old: u16| {
            if *n_undo < 64 {
                undo[*n_undo] = (idx as u16, old);
                *n_undo += 1;
            } else {
                undo_overflow.push((idx as u16, old));
            }
        };

        // Phase 1: big_values pairs, band-by-band (region table is constant within every band).
        if big > 0 {
            for band in 0..nbands {
                let start = self.layout.edges[band];
                if start >= big {
                    break;
                }
                let bm = band_max[band];
                if bm == 0 {
                    continue;
                }
                let reg = (start >= cuts[0]) as usize + (start >= cuts[1]) as usize;
                let t = plan.table[reg] as usize;
                if t == 0 {
                    continue;
                }
                let end = self.layout.edges[band + 1].min(big).min(LINES);
                let book = HUFF_BOOK[t] as usize;
                let ls = &packed.len_sign[book];
                let lin = if t >= 16 { LINBITS[t] as u32 } else { 0 };
                let small_band = bm < 15;
                let step = band_step[band];
                let s2 = step * step;
                let mut state = band_state[band];
                let mut slope = self.slopes(band, state);
                let mut ref_n = state.0;
                let w = &self.weight[band];
                let exact = self.layout.band_lift[band];

                if !exact {
                    for (pair_idx, (pair, ax)) in ix[start..end].chunks_exact_mut(2).zip(self.abs_x[start..end].chunks_exact(2)).enumerate() {
                        let (a, b) = (pair[0], pair[1]);
                        if (a | b) == 0 || (a > 2 && b > 2 && a != 15 && b != 15) {
                            continue;
                        }
                        let a0 = a.saturating_sub(1);
                        let b0 = b.saturating_sub(1);
                        let (b11, b00, b01, b10) = if small_band {
                            let (au, bu, a0u, b0u) = (a as usize, b as usize, a0 as usize, b0 as usize);
                            let b11 = ls[((au << 4) | bu) & 255] as u32;
                            let b00 = ls[((a0u << 4) | b0u) & 255] as u32;
                            let b01 = ls[((a0u << 4) | bu) & 255] as u32;
                            let b10 = ls[((au << 4) | b0u) & 255] as u32;
                            if b00 >= b11 && b01 >= b11 && b10 >= b11 {
                                continue;
                            }
                            (b11, b00, b01, b10)
                        } else {
                            if a > 15 && b > 15 {
                                continue;
                            }
                            let (a1_15, b1_15) = (a.min(15) as usize, b.min(15) as usize);
                            let (ae1, be1) = ((a > 14) as u32, (b > 14) as u32);
                            let b11 = ls[(a1_15 << 4) | b1_15] as u32 + lin * (ae1 + be1);
                            let (a0_15, b0_15) = (a0.min(15) as usize, b0.min(15) as usize);
                            let (ae0, be0) = ((a0 > 14) as u32, (b0 > 14) as u32);
                            let b00 = ls[(a0_15 << 4) | b0_15] as u32 + lin * (ae0 + be0);
                            let b01 = ls[(a0_15 << 4) | b1_15] as u32 + lin * (ae0 + be1);
                            let b10 = ls[(a1_15 << 4) | b0_15] as u32 + lin * (ae1 + be0);
                            if b00 >= b11 && b01 >= b11 && b10 >= b11 {
                                continue;
                            }
                            (b11, b00, b01, b10)
                        };
                        let (win, e2, y2) =
                            eval_trim_pair(pow43, ax[0], ax[1], a, b, a0, b0, b00, b01, b10, b11, step, slope, price);
                        let best_p = if (win & 2) != 0 { a } else { a0 };
                        let best_q = if (win & 1) != 0 { b } else { b0 };
                        if best_p == a && best_q == b {
                            continue;
                        }
                        let (pa1, pb1, pa0, pb0) = ((e2[0], y2[0]), (e2[1], y2[1]), (e2[2], y2[2]), (e2[3], y2[3]));
                        let best_bits = match win {
                            0 => b00,
                            1 => b01,
                            _ => b10,
                        };
                        let (bpa, pa1_u) = if a > 0 { (if best_p != a { pa0 } else { pa1 }, pa1) } else { ((0.0, 0.0), (0.0, 0.0)) };
                        let (bpb, pb1_u) = if b > 0 { (if best_q != b { pb0 } else { pb1 }, pb1) } else { ((0.0, 0.0), (0.0, 0.0)) };
                        state = ((state.0 + bpa.0 - pa1_u.0).max(0.0), state.1 + bpa.1 - pa1_u.1);
                        state = ((state.0 + bpb.0 - pb1_u.0).max(0.0), state.1 + bpb.1 - pb1_u.1);
                        let lost = (1.0 - state.1 * w.energy).max(0.0);
                        slope.1 = w.scale * w.loss * 2.0 * lost * w.energy;
                        if w.power != 1.0 && (state.0 - ref_n).abs() > 0.05 * ref_n {
                            slope.0 = w.scale * w.matter * w.noise * w.power * fast_exp2((w.power - 1.0) * fast_log2(state.0 * w.noise));
                            ref_n = state.0;
                        }
                        bits_saved += b11 as isize - best_bits as isize;
                        let i = start + 2 * pair_idx;
                        if (i + 2 >= big && best_p <= 1 && best_q <= 1)
                            || (a == bm && best_p < a && crosses_table_bound(a))
                            || (b == bm && best_q < b && crosses_table_bound(b))
                        {
                            replan = true;
                        }
                        if best_p != a {
                            push_undo(i, a);
                        }
                        if best_q != b {
                            push_undo(i + 1, b);
                        }
                        changed_mask |= 1u64 << band;
                        (pair[0], pair[1]) = (best_p, best_q);
                    }
                } else {
                    let nv = state.0 * w.noise;
                    let mut cur_nt = w.scale * w.matter * if w.power == 1.0 { nv } else { fast_exp2(w.power * fast_log2(nv)) };
                    let lost0 = if w.energy == 0.0 { 0.0 } else { (1.0 - state.1 * w.energy).max(0.0) };
                    let mut cur_d = cur_nt + w.scale * w.loss * (lost0 * lost0);
                    let mut inv_n = if w.power != 1.0 && state.0 > 1e-20 { 1.0 / state.0 } else { 0.0 };
                    for (pair_idx, (pair, ax)) in ix[start..end].chunks_exact_mut(2).zip(self.abs_x[start..end].chunks_exact(2)).enumerate() {
                        let (a, b) = (pair[0], pair[1]);
                        if (a | b) == 0 || (a > 2 && b > 2 && a != 15 && b != 15) {
                            continue;
                        }
                        let a0 = a.saturating_sub(1);
                        let b0 = b.saturating_sub(1);
                        let (b11, b00, b01, b10) = if small_band {
                            let (au, bu, a0u, b0u) = (a as usize, b as usize, a0 as usize, b0 as usize);
                            let b11 = ls[((au << 4) | bu) & 255] as u32;
                            let b00 = ls[((a0u << 4) | b0u) & 255] as u32;
                            let b01 = ls[((a0u << 4) | bu) & 255] as u32;
                            let b10 = ls[((au << 4) | b0u) & 255] as u32;
                            if b00 >= b11 && b01 >= b11 && b10 >= b11 {
                                continue;
                            }
                            (b11, b00, b01, b10)
                        } else {
                            if a > 15 && b > 15 {
                                continue;
                            }
                            let (a1_15, b1_15) = (a.min(15) as usize, b.min(15) as usize);
                            let (ae1, be1) = ((a > 14) as u32, (b > 14) as u32);
                            let b11 = ls[(a1_15 << 4) | b1_15] as u32 + lin * (ae1 + be1);
                            let (a0_15, b0_15) = (a0.min(15) as usize, b0.min(15) as usize);
                            let (ae0, be0) = ((a0 > 14) as u32, (b0 > 14) as u32);
                            let b00 = ls[(a0_15 << 4) | b0_15] as u32 + lin * (ae0 + be0);
                            let b01 = ls[(a0_15 << 4) | b1_15] as u32 + lin * (ae0 + be1);
                            let b10 = ls[(a1_15 << 4) | b0_15] as u32 + lin * (ae1 + be0);
                            if b00 >= b11 && b01 >= b11 && b10 >= b11 {
                                continue;
                            }
                            (b11, b00, b01, b10)
                        };
                        let mut next_cur_d = cur_d;
                        let mut next_cur_nt = cur_nt;
                        let (best_p, best_q, best_bits, bpa, bpb, pa1_u, pb1_u) = if (a | b) <= 1 {
                            let (ax0, ax1) = (ax[0], ax[1]);
                            if a == 1 && b == 1 {
                                let pa0 = (ax0 * ax0, 0.0);
                                let pb0 = (ax1 * ax1, 0.0);
                                let (ea1, eb1) = (ax0 - step, ax1 - step);
                                let pa1 = (ea1 * ea1, s2);
                                let pb1 = (eb1 * eb1, s2);
                                let dn_a = pa0.0 - pa1.0;
                                let dn_b = pb0.0 - pb1.0;
                                let (d00, nt00) = exact_dist(w, state.0, inv_n, cur_nt, dn_a + dn_b, state.1 - 2.0 * s2);
                                let (d01, nt01) = exact_dist(w, state.0, inv_n, cur_nt, dn_a, state.1 - s2);
                                let (d10, nt10) = exact_dist(w, state.0, inv_n, cur_nt, dn_b, state.1 - s2);
                                let j00 = d00 + price * b00 as f32;
                                let j01 = d01 + price * b01 as f32;
                                let j10 = d10 + price * b10 as f32;
                                let j11 = cur_d + price * b11 as f32;
                                let mut bj = j00;
                                let mut win = 0u32;
                                let c01 = j01 < bj;
                                bj = if c01 { j01 } else { bj };
                                win = if c01 { 1 } else { win };
                                let c10 = j10 < bj;
                                bj = if c10 { j10 } else { bj };
                                win = if c10 { 2 } else { win };
                                if j11 < bj {
                                    continue;
                                }
                                match win {
                                    0 => {
                                        next_cur_d = d00;
                                        next_cur_nt = nt00;
                                        (0, 0, b00, pa0, pb0, pa1, pb1)
                                    }
                                    1 => {
                                        next_cur_d = d01;
                                        next_cur_nt = nt01;
                                        (0, 1, b01, pa0, pb1, pa1, pb1)
                                    }
                                    _ => {
                                        next_cur_d = d10;
                                        next_cur_nt = nt10;
                                        (1, 0, b10, pa1, pb0, pa1, pb1)
                                    }
                                }
                            } else if a == 1 {
                                let ea = ax0 - step;
                                let pa1 = (ea * ea, s2);
                                let pa0 = (ax0 * ax0, 0.0);
                                let (d0, nt0) = exact_dist(w, state.0, inv_n, cur_nt, pa0.0 - pa1.0, state.1 - s2);
                                if cur_d + price * (b11 as f32) < d0 + price * (b00 as f32) {
                                    continue;
                                }
                                next_cur_d = d0;
                                next_cur_nt = nt0;
                                (0, 0, b00, pa0, (0.0, 0.0), pa1, (0.0, 0.0))
                            } else {
                                let eb = ax1 - step;
                                let pb1 = (eb * eb, s2);
                                let pb0 = (ax1 * ax1, 0.0);
                                let (d0, nt0) = exact_dist(w, state.0, inv_n, cur_nt, pb0.0 - pb1.0, state.1 - s2);
                                if cur_d + price * (b11 as f32) < d0 + price * (b00 as f32) {
                                    continue;
                                }
                                next_cur_d = d0;
                                next_cur_nt = nt0;
                                (0, 0, b00, (0.0, 0.0), pb0, (0.0, 0.0), pb1)
                            }
                        } else {
                            let (win, e2, y2) =
                                eval_trim_pair(pow43, ax[0], ax[1], a, b, a0, b0, b00, b01, b10, b11, step, slope, price);
                            let best_p = if (win & 2) != 0 { a } else { a0 };
                            let best_q = if (win & 1) != 0 { b } else { b0 };
                            if best_p == a && best_q == b {
                                continue;
                            }
                            let (pa1, pb1, pa0, pb0) = ((e2[0], y2[0]), (e2[1], y2[1]), (e2[2], y2[2]), (e2[3], y2[3]));
                            let best_bits = match win {
                                0 => b00,
                                1 => b01,
                                _ => b10,
                            };
                            let (bpa, pa1_u) = if a > 0 { (if best_p != a { pa0 } else { pa1 }, pa1) } else { ((0.0, 0.0), (0.0, 0.0)) };
                            let (bpb, pb1_u) = if b > 0 { (if best_q != b { pb0 } else { pb1 }, pb1) } else { ((0.0, 0.0), (0.0, 0.0)) };
                            (best_p, best_q, best_bits, bpa, bpb, pa1_u, pb1_u)
                        };
                        state = ((state.0 + bpa.0 - pa1_u.0).max(0.0), state.1 + bpa.1 - pa1_u.1);
                        state = ((state.0 + bpb.0 - pb1_u.0).max(0.0), state.1 + bpb.1 - pb1_u.1);
                        if (a | b) <= 1 {
                            cur_d = next_cur_d;
                            cur_nt = next_cur_nt;
                        } else {
                            let nv = state.0 * w.noise;
                            cur_nt = w.scale * w.matter * if w.power == 1.0 { nv } else { fast_exp2(w.power * fast_log2(nv)) };
                            let lost = if w.energy == 0.0 { 0.0 } else { (1.0 - state.1 * w.energy).max(0.0) };
                            cur_d = cur_nt + w.scale * w.loss * (lost * lost);
                        }
                        if w.power != 1.0 {
                            inv_n = if state.0 > 1e-20 { 1.0 / state.0 } else { 0.0 };
                        }
                        let lost = (1.0 - state.1 * w.energy).max(0.0);
                        slope.1 = w.scale * w.loss * 2.0 * lost * w.energy;
                        if w.power != 1.0 && (state.0 - ref_n).abs() > 0.05 * ref_n {
                            slope.0 = w.scale * w.matter * w.noise * w.power * fast_exp2((w.power - 1.0) * fast_log2(state.0 * w.noise));
                            ref_n = state.0;
                        }
                        bits_saved += b11 as isize - best_bits as isize;
                        let i = start + 2 * pair_idx;
                        if (i + 2 >= big && best_p <= 1 && best_q <= 1)
                            || (a == bm && best_p < a && crosses_table_bound(a))
                            || (b == bm && best_q < b && crosses_table_bound(b))
                        {
                            replan = true;
                        }
                        if best_p != a {
                            push_undo(i, a);
                        }
                        if best_q != b {
                            push_undo(i + 1, b);
                        }
                        changed_mask |= 1u64 << band;
                        (pair[0], pair[1]) = (best_p, best_q);
                    }
                }
                band_state[band] = state;
            }
        }

        // Phase 2: count1 quads, band-by-band.
        if plan.quads > 0 {
            let len = &QUAD_LEN[plan.quad_table as usize];
            for band in 0..nbands {
                let end = self.layout.edges[band + 1];
                if end <= big {
                    continue;
                }
                let start = self.layout.edges[band];
                if start >= limit {
                    break;
                }
                if band_max[band] == 0 {
                    continue;
                }
                let lo = start.max(big);
                let hi = end.min(limit);
                let step = band_step[band];
                let s2 = step * step;
                let mut state = band_state[band];
                let w = &self.weight[band];
                let exact = self.layout.band_lift[band];
                if exact {
                    let nv = state.0 * w.noise;
                    let mut cur_nt = w.scale * w.matter * if w.power == 1.0 { nv } else { fast_exp2(w.power * fast_log2(nv)) };
                    let lost0 = if w.energy == 0.0 { 0.0 } else { (1.0 - state.1 * w.energy).max(0.0) };
                    let mut cur_d = cur_nt + w.scale * w.loss * (lost0 * lost0);
                    let mut inv_n = if w.power != 1.0 && state.0 > 1e-20 { 1.0 / state.0 } else { 0.0 };
                    let mut q = lo - ((lo - big) & 3);
                    while q < hi {
                        let v0 = (((ix[q] << 3) | (ix[q + 1] << 2) | (ix[q + 2] << 1) | ix[q + 3]) & 15) as usize;
                        if v0 != 0 {
                            let mut v = v0;
                            let k_lo = q.max(lo);
                            let k_hi = (q + 4).min(hi);
                            for k in k_lo..k_hi {
                                let bit = 8usize >> (k - q);
                                if (v & bit) != 0 {
                                    let without = v & !bit;
                                    let saved_bits = len[v & 15] as isize + 1 - len[without & 15] as isize;
                                    let ax = self.abs_x[k];
                                    let e1 = ax - step;
                                    let dn = ax * ax - e1 * e1;
                                    let new_l = state.1 - s2;
                                    let (d_without, nt_without) = exact_dist(w, state.0, inv_n, cur_nt, dn, new_l);
                                    if d_without - cur_d < price * saved_bits as f32 {
                                        state = ((state.0 + dn).max(0.0), new_l);
                                        cur_d = d_without;
                                        cur_nt = nt_without;
                                        if w.power != 1.0 {
                                            inv_n = if state.0 > 1e-20 { 1.0 / state.0 } else { 0.0 };
                                        }
                                        push_undo(k, 1);
                                        ix[k] = 0;
                                        v = without;
                                        bits_saved += saved_bits;
                                        changed_mask |= 1u64 << band;
                                        if q + 4 >= limit && without == 0 {
                                            replan = true;
                                        }
                                    }
                                }
                            }
                        }
                        q += 4;
                    }
                } else {
                    let mut slope = self.slopes(band, state);
                    let mut ref_n = state.0;
                    for i in (lo..hi).step_by(2) {
                        if ix[i] | ix[i + 1] == 0 {
                            continue;
                        }
                        let q = i - ((i - big) & 3);
                        let mut v = (((ix[q] << 3) | (ix[q + 1] << 2) | (ix[q + 2] << 1) | ix[q + 3]) & 15) as usize;
                        let mut any = false;
                        for k in i..i + 2 {
                            let bit = 8usize >> (k - q);
                            if (v & bit) != 0 {
                                let without = v & !bit;
                                let saved_bits = len[v & 15] as isize + 1 - len[without & 15] as isize;
                                let ax = self.abs_x[k];
                                let e1 = ax - step;
                                let dn = ax * ax - e1 * e1;
                                if dn * slope.0 + s2 * slope.1 < price * saved_bits as f32 {
                                    state = ((state.0 + dn).max(0.0), state.1 - s2);
                                    push_undo(k, 1);
                                    ix[k] = 0;
                                    v = without;
                                    bits_saved += saved_bits;
                                    changed_mask |= 1u64 << band;
                                    any = true;
                                    if q + 4 >= limit && without == 0 {
                                        replan = true;
                                    }
                                }
                            }
                        }
                        if any {
                            let lost = (1.0 - state.1 * w.energy).max(0.0);
                            slope.1 = w.scale * w.loss * 2.0 * lost * w.energy;
                            if w.power != 1.0 && (state.0 - ref_n).abs() > 0.05 * ref_n {
                                slope.0 = w.scale * w.matter * w.noise * w.power * fast_exp2((w.power - 1.0) * fast_log2(state.0 * w.noise));
                                ref_n = state.0;
                            }
                        }
                    }
                }
                band_state[band] = state;
            }
        }
        (bits_saved, replan || bits_saved >= 48, changed_mask)
    }
}

/// In-flight GPU curve measurement + VBR/CBR batch handle; call `finish` with the same `granules` slice.
#[cfg(all(feature = "apple", target_vendor = "apple"))]
pub struct PendingMeasureBatch {
    pending: Option<crate::apple::PendingEval>,
    meta: Vec<(usize, usize, usize, usize, usize)>,
    vbr_gr_indices: Vec<(usize, f32)>,
    cbr_gr_indices: Vec<usize>,
    need_root_copy: Vec<bool>,
    target_prices: Vec<Option<f32>>,
    floor: f32,
    hi_price: Option<f32>,
    cbr_prices: Option<([f32; 42], usize)>,
}

#[cfg(all(feature = "apple", target_vendor = "apple"))]
fn estimate_curve_delta(c: &Curve, prices: &[f32], out: &mut [(f32, f32)], sign: f32) {
    if c.first == STEPS - 1 {
        let (sd, sr) = (sign * c.d[STEPS - 1], sign * c.r[STEPS - 1]);
        for o in out.iter_mut() {
            o.0 += sd;
            o.1 += sr;
        }
        return;
    }
    let mut hull = [(0f32, 0f32); STEPS + 1];
    let mut n = 0;
    for k in (c.first..STEPS).rev() {
        let p = (c.d[k], c.r[k]);
        if n > 0 && p.0 >= hull[n - 1].0 {
            continue;
        }
        while n > 0 && p.1 <= hull[n - 1].1 {
            n -= 1;
        }
        while n > 1 && {
            let (a, b) = (hull[n - 2], hull[n - 1]);
            (a.0 - b.0) * (p.1 - b.1) <= (b.0 - p.0) * (b.1 - a.1)
        } {
            n -= 1;
        }
        hull[n] = p;
        n += 1;
    }
    if n == 1 {
        let (sd, sr) = (sign * hull[0].0, sign * hull[0].1);
        for o in out.iter_mut() {
            o.0 += sd;
            o.1 += sr;
        }
        return;
    }
    let mut slopes = [0f32; STEPS];
    for j in 0..n - 1 {
        slopes[j] = (hull[j].0 - hull[j + 1].0) / (hull[j + 1].1 - hull[j].1);
    }
    let mut i = 0;
    let last = n - 1;
    for (&price, o) in prices.iter().zip(out.iter_mut()).rev() {
        while i < last && slopes[i] > price {
            i += 1;
        }
        o.0 += sign * hull[i].0;
        o.1 += sign * hull[i].1;
    }
}

#[cfg(all(feature = "apple", target_vendor = "apple"))]
impl PendingMeasureBatch {
    pub fn finish(self, granules: &mut [&mut Granule]) {
        let Some(pending) = self.pending else {
            return;
        };
        let PendingMeasureBatch {
            meta,
            vbr_gr_indices,
            cbr_gr_indices,
            need_root_copy,
            target_prices,
            floor,
            hi_price,
            cbr_prices,
            ..
        } = self;
        pending.wait_with(|rt, out_dr, vout, cest| {
            for (vi, &(gi, price)) in vbr_gr_indices.iter().enumerate() {
                granules[gi].prebaked = Some(alloc::boxed::Box::new(PrebakedVbr { price, out: vout[vi] }));
            }
            if let Some((ref prices, lowest)) = cbr_prices {
                let first_price = prices[lowest];
                for (ci, &gi) in cbr_gr_indices.iter().enumerate() {
                    let mut est = [(0f32, 0f32); 42];
                    let base = ci * 42 * 2;
                    for l in lowest..42 {
                        est[l] = (cest[base + l * 2], cest[base + l * 2 + 1]);
                    }
                    granules[gi].prebaked_est = Some(alloc::boxed::Box::new(PrebakedCbrEst { lowest, first_price, est }));
                }
            }
            for (gi, g) in granules.iter_mut().enumerate() {
                if need_root_copy[gi] {
                    g.root.copy_from_slice(&rt[gi * LINES..(gi + 1) * LINES]);
                }
                // as `measure` leaves them: quantizing takes the largest value of a band from here
                for b in 0..g.layout.nbands {
                    let a = math::sqrt32(g.peak_x[b]);
                    g.peak_root[b] = a * math::sqrt32(a);
                }
            }
            for &(gi, b, hi, off, ns) in &meta {
                let g = &mut granules[gi];
                let tp = target_prices[gi];
                let c = &mut g.curves[b];
                let floor_n = floor * c.width;
                let mut last_valid = STEPS - 1;
                for s in 0..ns {
                    let d = out_dr[(off + s) * 2];
                    let r = out_dr[(off + s) * 2 + 1];
                    if d < 0.0 {
                        break;
                    }
                    let idx = hi - s;
                    c.d[idx] = d;
                    c.r[idx] = r;
                    c.first = idx;
                    last_valid = idx;
                    if tp.is_none() && d < floor_n {
                        break;
                    }
                }
                if last_valid < STEPS - 1 && hi < STEPS - 2 {
                    let span = (STEPS - 1 - hi) as f32;
                    let (mut dv, mut rv) = (c.d[hi], c.r[hi]);
                    let dr = (c.r[STEPS - 1] - rv) / span;
                    let mult = fast_exp2(fast_log2((c.d[STEPS - 1] / dv.max(1e-30)).max(1e-30)) / span);
                    for m in hi + 1..STEPS - 1 {
                        dv *= mult;
                        rv += dr;
                        c.d[m] = dv;
                        c.r[m] = rv;
                    }
                }
                if let Some(p) = tp {
                    let mut best_i = STEPS - 1;
                    let mut best_j = c.d[STEPS - 1] + p * c.r[STEPS - 1];
                    for k in c.first..STEPS - 1 {
                        let j = c.d[k] + p * c.r[k];
                        if j < best_j {
                            best_j = j;
                            best_i = k;
                        }
                    }
                    c.best_e = c.zero - (STEPS - 1 - best_i) as i32;
                    c.best_price = p;
                }
                if g.airy[b] {
                    let old_c = g.prebaked_est.is_some().then(|| g.curves[b].clone());
                    let mut curves = core::mem::take(&mut g.curves);
                    let mut sorted_all = [0u64; 193];
                    let mut quad_v = [0u8; 48];
                    let changed = g.lift_curve(b, &mut curves[b], tp, hi_price, &mut sorted_all, &mut quad_v);
                    if changed {
                        if let (Some(old_c), Some(ref mut pe), Some((ref prices, _))) = (old_c, &mut g.prebaked_est, &cbr_prices) {
                            let lo = pe.lowest;
                            estimate_curve_delta(&old_c, &prices[lo..], &mut pe.est[lo..], -1.0);
                            estimate_curve_delta(&curves[b], &prices[lo..], &mut pe.est[lo..], 1.0);
                            for o in &mut pe.est[lo..] {
                                o.0 = o.0.max(0.0);
                                o.1 = o.1.max(0.0);
                            }
                        }
                    }
                    g.curves = curves;
                }
            }
        });
    }
}

/// In-flight GPU polish batch handle; call `finish` with the same `items` slice to apply results.
#[cfg(all(feature = "apple", target_vendor = "apple"))]
pub struct PendingPolishBatch {
    pending: crate::apple::PendingPolish,
    long_idx: Vec<usize>,
}

#[cfg(all(feature = "apple", target_vendor = "apple"))]
impl PendingPolishBatch {
    pub fn finish(self, items: &mut [PolishItem<'_>]) {
        let long_idx = self.long_idx;
        self.pending.wait_with(|outs| {
            for (gi, &idx) in long_idx.iter().enumerate() {
                let o = &outs[gi];
                let mut m = o.changed_mask;
                if m == 0 {
                    continue;
                }
                let (g, ref mut c, price, _, ref mut db) = items[idx];
                let mut t = (*c).clone();
                let mut d_delta = 0.0f32;
                while m != 0 {
                    let b = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let start = g.layout.edges[b];
                    let end = g.layout.edges[b + 1];
                    t.ix[start..end].copy_from_slice(&o.ix[start..end]);
                    if b < 21 {
                        t.sf[b] = o.sf[b];
                    }
                    d_delta += o.d_band[b] - db[b];
                }
                t.coding = huffman::plan(&g.tables.packed, &t.ix, g.layout.regions);
                t.bits = t.coding.bits + g.scalefactor_bits(&t);
                let new_d = c.distortion + d_delta;
                t.distortion = if t.bits <= MAX_BITS { new_d } else { f32::INFINITY };
                if t.distortion + price * (t.bits as f32) < c.distortion + price * (c.bits as f32) {
                    **c = t;
                }
            }
        });
    }
}

/// A configuration of a granule before its scalefactors are chosen.
#[derive(Default)]
struct Pick {
    cost: f32,
    /// Steps of global gain below the coarsest useful one.
    at: usize,
    scale: u8,
    pre: bool,
    compress: usize,
    sub: [u8; 3],
}

/// The least element and its place, if it is below a limit.
fn below(x: &[f32], limit: f32) -> Option<(f32, usize)> {
    let mut m = [f32::MAX; 8];
    let c = x.chunks_exact(8);
    let rest = c.remainder().iter().copied().fold(f32::MAX, f32::min);
    for c in c {
        for i in 0..8 {
            m[i] = if c[i] < m[i] { c[i] } else { m[i] };
        }
    }
    let least = m.iter().copied().fold(rest, f32::min);
    (least < limit).then(|| (least, x.iter().position(|&v| v == least).unwrap_or(0)))
}

/// The least element of `a[i] + b[i]` and its place, if it is below `limit`.
#[inline]
fn below_sum(a: &[f32], b: &[f32], limit: f32) -> Option<(f32, usize)> {
    let mut m = [f32::MAX; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let mut rest = f32::MAX;
    for (&x, &y) in ca.remainder().iter().zip(cb.remainder()) {
        rest = rest.min(x + y);
    }
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            let s = x[i] + y[i];
            m[i] = if s < m[i] { s } else { m[i] };
        }
    }
    let least = m.iter().copied().fold(rest, f32::min);
    if least < limit {
        for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
            if x + y == least {
                return Some((least, i));
            }
        }
    }
    None
}

/// The least element of `a[i] + b[i]` for 16-element long-block gain arrays (pure 4-wide NEON, branchless).
#[inline(always)]
fn min_sum_16(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    let mut s = [0f32; 16];
    for i in 0..16 {
        s[i] = a[i] + b[i];
    }
    let mut m = [0f32; 8];
    for i in 0..8 {
        m[i] = if s[i + 8] < s[i] { s[i + 8] } else { s[i] };
    }
    let mut m4 = [0f32; 4];
    for i in 0..4 {
        m4[i] = if m[i + 4] < m[i] { m[i + 4] } else { m[i] };
    }
    let m01 = if m4[1] < m4[0] { m4[1] } else { m4[0] };
    let m23 = if m4[3] < m4[2] { m4[3] } else { m4[2] };
    if m23 < m01 { m23 } else { m01 }
}

/// Simultaneous `least` for both `pre = false` (offset 0) and `pre = true` (offset `pre_off`), `top = 3`,
/// with compile-time constant `SHIFT` and exact buffer size `M = G + 9*SHIFT` (no zero-init `memset`).
#[inline]
fn least_dual_n_shift<const G: usize, const M: usize, const SHIFT: usize>(
    cost: &[f32],
    pre_off: usize,
    plain: &mut [[f32; G]; 4],
    pre: &mut [[f32; G]; 4],
) {
    // n = 0: direct add from `cost` without copying.
    let sp0 = &mut plain[0];
    let sq0 = &mut pre[0];
    let cp = &cost[pre_off..pre_off + G];
    for i in 0..G {
        sp0[i] += cost[i];
        sq0[i] += cp[i];
    }
    // n = 1: initialize all `M` entries of `m` directly (dead-store eliminates zero init).
    let mut m = [0.0f32; M];
    let c0 = &cost[..M];
    let c1 = &cost[SHIFT..SHIFT + M];
    for i in 0..M {
        let (a, b) = (c0[i], c1[i]);
        m[i] = if b < a { b } else { a };
    }
    let sp1 = &mut plain[1];
    let sq1 = &mut pre[1];
    for i in 0..G {
        sp1[i] += m[i];
        sq1[i] += m[i + pre_off];
    }
    // n = 2 (by = 2*SHIFT)
    let by2 = 2 * SHIFT;
    let rest2 = M - by2;
    for i in 0..rest2 {
        let (a, b) = (m[i], m[i + by2]);
        m[i] = if b < a { b } else { a };
    }
    let sp2 = &mut plain[2];
    let sq2 = &mut pre[2];
    for i in 0..G {
        sp2[i] += m[i];
        sq2[i] += m[i + pre_off];
    }
    // n = 3 (by = 4*SHIFT)
    let by3 = 4 * SHIFT;
    let rest3 = (G + pre_off).min(M - by3);
    for i in 0..rest3 {
        let (a, b) = (m[i], m[i + by3]);
        m[i] = if b < a { b } else { a };
    }
    let sp3 = &mut plain[3];
    let sq3 = &mut pre[3];
    for i in 0..G {
        sp3[i] += m[i];
        sq3[i] += m[i + pre_off];
    }
}

/// Adds to `sum[n][i]` the least of `cost[i + SHIFT * sf]` for sf below 2^n, for n in 0..=3 (LSF high bands).
#[inline]
fn least_n3_shift<const G: usize, const M: usize, const SHIFT: usize>(cost: &[f32], sum: &mut [[f32; G]; 4]) {
    let s0 = &mut sum[0];
    for i in 0..G {
        s0[i] += cost[i];
    }
    let mut m = [0.0f32; M];
    let c0 = &cost[..M];
    let c1 = &cost[SHIFT..SHIFT + M];
    for i in 0..M {
        let (a, b) = (c0[i], c1[i]);
        m[i] = if b < a { b } else { a };
    }
    let s1 = &mut sum[1];
    for i in 0..G {
        s1[i] += m[i];
    }
    let by2 = 2 * SHIFT;
    let rest2 = M - by2;
    for i in 0..rest2 {
        let (a, b) = (m[i], m[i + by2]);
        m[i] = if b < a { b } else { a };
    }
    let s2 = &mut sum[2];
    for i in 0..G {
        s2[i] += m[i];
    }
    let by3 = 4 * SHIFT;
    for i in 0..G {
        let (a, b) = (m[i], m[i + by3]);
        m[i] = if b < a { b } else { a };
    }
    let s3 = &mut sum[3];
    for i in 0..G {
        s3[i] += m[i];
    }
}

/// Adds to `sum[n][i]` the least of `cost[i + SHIFT * sf]` for sf below 2^n, for n up to `TOP` (`3` or `4`).
/// Static unrolling ensures compile-time constant `by >= 4` and `rest` so LLVM emits pure 4-wide NEON with zero bounds checks.
#[inline]
fn least_n_shift<const G: usize, const M: usize, const SHIFT: usize, const TOP: usize>(cost: &[f32], sum: &mut [[f32; G]; 5]) {
    // n = 0: direct add from `cost`.
    let s0 = &mut sum[0];
    for i in 0..G {
        s0[i] += cost[i];
    }
    // n = 1 (by = SHIFT): write all `M` elements directly (eliminates zero-init).
    let mut m = [0.0f32; M];
    let c0 = &cost[..M];
    let c1 = &cost[SHIFT..SHIFT + M];
    for i in 0..M {
        let (a, b) = (c0[i], c1[i]);
        m[i] = if b < a { b } else { a };
    }
    let s1 = &mut sum[1];
    for i in 0..G {
        s1[i] += m[i];
    }
    // n = 2 (by = 2 * SHIFT)
    let by2 = 2 * SHIFT;
    let rest2 = M - by2;
    for i in 0..rest2 {
        let (a, b) = (m[i], m[i + by2]);
        m[i] = if b < a { b } else { a };
    }
    let s2 = &mut sum[2];
    for i in 0..G {
        s2[i] += m[i];
    }
    // n = 3 (by = 4 * SHIFT)
    let by3 = 4 * SHIFT;
    let rest3 = if TOP == 3 { G } else { M - by2 - by3 };
    for i in 0..rest3 {
        let (a, b) = (m[i], m[i + by3]);
        m[i] = if b < a { b } else { a };
    }
    let s3 = &mut sum[3];
    for i in 0..G {
        s3[i] += m[i];
    }
    // n = 4 (by = 8 * SHIFT)
    if TOP >= 4 {
        let by4 = 8 * SHIFT;
        for i in 0..G {
            let (a, b) = (m[i], m[i + by4]);
            m[i] = if b < a { b } else { a };
        }
        let s4 = &mut sum[4];
        for i in 0..G {
            s4[i] += m[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_choice_that_is_too_big_is_replaced_by_the_best_that_fits() {
        let tables = Arc::new(Tables::default());
        let layout = Arc::new(Layout::new(Block::Long, 0, &tables.shape));
        let mut seed = 1u32;
        let x: [f32; LINES] = core::array::from_fn(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 16) as f32 / 65536.0 - 0.5
        });
        let mut g = Granule::new(&x, &[1e-9; 22], &[1.0; 22], false, &layout, &tables);
        g.measure(0.0, None, None);
        assert!(g.search(1e-6, true).distortion.is_infinite());
        let c = g.fit(1e-6, true);
        assert!(c.distortion.is_finite() && c.bits <= MAX_BITS && c.bits > MAX_BITS * 3 / 4, "{} bits", c.bits);
    }

    #[test]
    fn no_step_is_too_small_for_the_largest_line() {
        let tables = Arc::new(Tables::default());
        let layout = Arc::new(Layout::new(Block::Long, 0, &tables.shape));
        // a loud pure tone near 1 kHz
        let mut x = [0f32; LINES];
        (x[45], x[46], x[47], x[48]) = (0.1, 1.0, -0.6, 0.05);
        let mut g = Granule::new(&x, &[1e-12; 22], &[1.0; 22], false, &layout, &tables);
        g.measure(0.0, None, None);
        let b = (0..22).find(|&b| layout.edges[b + 1] > 46).unwrap();
        let peak = g.root[46];
        let value = |e: i32| (peak * tables.inverse[(e + 256) as usize] + tables.shape.up) as u32;
        let last = (-UNITY..0).rev().find(|&e| value(e - 1) > MAX_VALUE as u32).unwrap();
        let mut out = [0u16; 192];
        assert!(g.code_band(b, last, None, 1e-9, &mut out).0.is_finite());
        assert_eq!(g.code_band(b, last - 1, None, 1e-9, &mut out).0, f32::INFINITY);
        assert_eq!(g.code_band(b, last - 9, None, 1e-9, &mut out).0, f32::INFINITY);
        let finish = |gain: i32| {
            let mut c = Choice { gain: gain as u8, ..Default::default() };
            g.finish(&mut c, 1e-9, true, &mut [(0.0, 0.0); 39], &mut [0.0; 39]);
            c.distortion
        };
        assert!(finish(last + UNITY).is_finite());
        assert_eq!(finish(last + UNITY - 1), f32::INFINITY);
        // and the search goes around it
        for price in [1e-14, 1e-10] {
            let c = g.fit(price, true);
            assert!(c.distortion.is_finite() && g.exponent(&c, b) >= last);
        }
    }

    #[test]
    fn noise_in_the_treble_gets_ones_for_its_largest_lines_and_a_tone_none() {
        let tables = Arc::new(Tables::default());
        let layout = Arc::new(Layout::new(Block::Long, 0, &tables.shape));
        let (low, high) = (8, 18); // 1.4 and 9.9 kHz
        let mut seed = 5u32;
        let mut x = [0f32; LINES];
        for b in [low, high] {
            for v in &mut x[layout.edges[b]..layout.edges[b + 1]] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = ((seed >> 16) as f32 / 65536.0 - 0.5) * 0.9;
            }
        }
        x[layout.edges[high + 1] + 5] = 0.45;
        let energy = |b: usize| x[layout.edges[b]..layout.edges[b + 1]].iter().map(|v| v * v).sum::<f32>();
        let allowed: [f32; 22] = core::array::from_fn(energy);
        let g = Granule::new(&x, &allowed, &[1.0; 22], false, &layout, &tables);
        assert!(g.airy[high] && !g.airy[low] && !g.airy[high + 1]);
        // with a step of 1 every line rounds to 0
        let lines = &g.abs_x[layout.edges[high]..layout.edges[high + 1]];
        let mut ix = [0u16; 192];
        let ix = &mut ix[..lines.len()];
        let (noise, left) = g.lift_band(high, 1.0, ix, (g.energy[high], 0.0), 0.0).unwrap();
        let ones = ix.iter().filter(|&&q| q == 1).count();
        assert!(ones > 0 && ix.iter().all(|&q| q <= 1) && left == ones as f32);
        assert!(left > 0.5 * g.energy[high] && left <= tables.shape.lift * g.energy[high] + 0.5, "{left} of {}", g.energy[high]);
        let expected: f32 = lines.iter().zip(ix.iter()).map(|(&x, &q)| (x - q as f32) * (x - q as f32)).sum();
        assert!((noise - expected).abs() < 1e-3 * expected);
        let least = lines.iter().zip(ix.iter()).filter(|p| *p.1 == 1).map(|p| *p.0).fold(1.0, f32::min);
        assert!(least >= tables.shape.lift_least && lines.iter().zip(ix.iter()).all(|(&x, &q)| q == 1 || x <= least));
        // and at a price that no gain is worth, none
        assert!(g.lift_band(high, 1.0, &mut [0u16; 50][..lines.len()], (g.energy[high], 0.0), 1e9).is_none());
    }

    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    #[test]
    fn gpu_vbr_search_quant_matches_cpu() {
        let tables = Arc::new(Tables::new(177.0, 2, 0, 44100.0, true));
        let layout = Arc::new(Layout::new(Block::Long, 0, &tables.shape));
        let mut seed = 777u32;
        let price = 0.006012f32;
        let mut cpu_grs: Vec<Granule> = (0..8)
            .map(|_| {
                let x: [f32; LINES] = core::array::from_fn(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = (seed >> 16) as f32 / 65536.0 - 0.5;
                    v * 0.2 * math::exp(-0.008 * i as f64) as f32
                });
                Granule::new(&x, &[1e-4; 22], &[1.0; 22], false, &layout, &tables)
            })
            .collect();
        let mut gpu_grs = cpu_grs.clone();
        let mut ptrs: Vec<&mut Granule> = gpu_grs.iter_mut().collect();
        let tps = alloc::vec![Some(price); ptrs.len()];
        assert!(Granule::measure_batch_gpu(&mut ptrs, 0.0, &tps, None, None));
        drop(ptrs);
        for (i, (cg, gg)) in cpu_grs.iter_mut().zip(&gpu_grs).enumerate() {
            cg.measure(0.0, Some(price), None);
            let cc = cg.fit(price, true);
            let gc = gg.fit(price, true);
            assert!(gc.distortion.is_finite(), "gr {i} non-finite");
            let cj = cc.distortion + price * cc.bits as f32;
            let gj = gc.distortion + price * gc.bits as f32;
            // GPU evaluates exact multi-book Huffman + stride-1 across 24 steps, so it matches or beats CPU J.
            assert!(
                gj <= cj * 1.02,
                "gr {i}: gpu J={gj} (gain={} sc={} pre={} cmp={} bits={} d={}) vs cpu J={cj} (gain={} sc={} pre={} cmp={} bits={} d={})",
                gc.gain, gc.scale, gc.preflag, gc.compress, gc.bits, gc.distortion,
                cc.gain, cc.scale, cc.preflag, cc.compress, cc.bits, cc.distortion,
            );
        }
    }

    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    #[test]
    fn gpu_cbr_estimate_matches_cpu() {
        let tables = Arc::new(Tables::new(128.0, 2, 0, 44100.0, false));
        let layout = Arc::new(Layout::new(Block::Long, 0, &tables.shape));
        let mut seed = 999u32;
        let mut prices = [0.0f32; 42];
        for (i, p) in prices.iter_mut().enumerate() {
            *p = tables.base * math::exp2(i as f64 * 0.5) as f32;
        }
        let lowest = 6usize;
        let floor = prices[lowest] * tables.shape.refine;
        let hi_price = Some(prices[(lowest + 14).min(40)]);
        let mut grs: Vec<Granule> = (0..8)
            .map(|_| {
                let x: [f32; LINES] = core::array::from_fn(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let v = (seed >> 16) as f32 / 65536.0 - 0.5;
                    v * 0.25 * math::exp(-0.004 * i as f64) as f32
                });
                Granule::new(&x, &[1e-4; 22], &[1.0; 22], false, &layout, &tables)
            })
            .collect();
        let mut ptrs: Vec<&mut Granule> = grs.iter_mut().collect();
        let tps = alloc::vec![None; ptrs.len()];
        assert!(Granule::measure_batch_gpu(&mut ptrs, floor, &tps, hi_price, Some((&prices, lowest))));
        drop(ptrs);
        for (gi, g) in grs.iter_mut().enumerate() {
            assert!(g.prebaked_est.is_some());
            let mut gpu_est = [(0f32, 0f32); 42];
            g.estimate(&prices[lowest..], &mut gpu_est[lowest..]);
            g.prebaked_est = None;
            let mut cpu_est = [(0f32, 0f32); 42];
            g.estimate(&prices[lowest..], &mut cpu_est[lowest..]);
            for l in lowest..42 {
                let (gd, gr) = gpu_est[l];
                let (cd, cr) = cpu_est[l];
                let rd = (gd - cd).abs() / cd.abs().max(1.0);
                let rr = (gr - cr).abs() / cr.abs().max(1.0);
                assert!(rd < 1e-3 && rr < 1e-3, "gr {gi} l {l}: gpu=({gd},{gr}) cpu=({cd},{cr})");
            }
        }
    }
}
