//! The encoder: analysis, bit allocation and packing.

use crate::bits::BitWriter;
use crate::fft::PsyScratch;
use crate::filterbank::{reorder, Block, Filterbank, Subbands, LINES};
use crate::huffman;
use crate::info::{Info, Sizes};
use crate::resample::{self, Resampler};
use crate::quant::{Choice, Granule, Layout, Tables};
use crate::tables::{SFB_LONG, SFB_SHORT, SLEN};
use crate::math::{self, Portable};
use crate::model::{self, quiet_db, Model, Windows};
use crate::spectrum::{fast_exp2, fast_log2};
use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;

// Groups of three in bitstream index order, also used by the band tables.
pub(crate) const RATES: [u32; 9] = [44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000];
const LSF_KBPS: [u32; 14] = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
const KBPS: [u32; 14] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
fn bitrates(hz: u32) -> &'static [u32; 14] {
    if hz < 32000 { &LSF_KBPS } else { &KBPS }
}

pub(crate) fn frame_factor(hz: u32) -> u32 {
    if hz < 32000 { 72_000 } else { 144_000 }
}

fn side_bytes(hz: u32, channels: usize) -> usize {
    match (hz < 32000, channels) {
        (true, 1) => 9,
        (true, _) | (false, 1) => 17,
        _ => 32,
    }
}

/// Samples of silence put before the input, so that the first granule has a past.
const LEAD: usize = 576;
/// First sample of the input in the output of a decoder that removes nothing.
pub const DELAY: usize = LEAD + 576 + 481;
const LEVELS: usize = 42;
const RESERVOIR: usize = 511;
/// Frames decided together, and frames looked at beyond those.
const CHUNK: usize = 192;
const AHEAD: usize = 32;
/// The same for live streams: about a second.
const LIVE_CHUNK: usize = 24;
const LIVE_AHEAD: usize = 12;
/// A price at which nothing is coded.
const DEAR: f32 = 1e9;
/// Attempts to find the exact cost of all levels that the allocator picks.
const ROUNDS: usize = 4;
/// Extra attempts allowed only when an active frame is still forced to silence.
const MAX_ROUNDS: usize = 6;
/// Attempts to find the price of an average bitrate on a part of a chunk.
const ROUNDS_ABR: usize = 6;

/// How far to look ahead so that no more than a number of bytes is left at the end.
#[derive(Debug, PartialEq)]
struct Window {
    /// Granule pairs to wait for before the next chunk is encoded.
    pairs: usize,
    /// Number of bitrates that may be used.
    rates: usize,
    reservoir: bool,
}

/// What decides about the bitrate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    /// Constant bitrate in kbps: one of 14 indexed rates for the selected MPEG version.
    Cbr(u32),
    /// Average bitrate in kbps, 32 to 320 for MPEG-1 or 8 to 160 for MPEG-2/2.5; quality stays as even as that allows.
    Abr(u32),
    /// Constant quality: 0 is the best, below 10 the smallest. The bitrates are close to those of LAME's -V.
    Vbr(f32),
}

/// How the two channels are coded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Stereo {
    /// The better of left/right and mid/side for each frame.
    #[default]
    Joint,
    /// Left and right only.
    LeftRight,
    /// Mid and side only.
    MidSide,
    /// Left and right, marked as two independent channels such as two languages.
    Dual,
}

/// The emphasis that the stream states. It only informs the player: the samples are not changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Emphasis {
    /// None, as nearly everywhere.
    #[default]
    None,
    /// 50/15 microseconds.
    Us50_15,
    /// CCITT J.17.
    J17,
}

/// What few streams need. The defaults are right for nearly all; most other choices cost quality.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Options {
    /// Of no meaning with one channel.
    pub stereo: Stereo,
    /// Highest frequency in Hz; None chooses it by the bitrate. Above half the output rate there is nothing.
    pub lowpass: Option<f32>,
    /// Removes what is below this frequency in Hz: 3 dB there, and 24 dB more per octave.
    pub highpass: Option<f32>,
    /// Smallest and largest bitrate of a frame with VBR and ABR, in kbps: indexed rates of the MPEG version, on the
    /// two sides of the target of ABR. CBR ignores them.
    pub min_kbps: Option<u32>,
    /// See `min_kbps`. A low maximum takes from the passages that need the most.
    pub max_kbps: Option<u32>,
    /// Lets no frame use room that others left. Costs much quality with CBR.
    pub no_reservoir: bool,
    /// Protects the header and the side information of each frame with a checksum of two bytes.
    pub crc: bool,
    /// The bit of the header that says "copyrighted".
    pub copyright: bool,
    /// Marks the stream as a copy rather than an original.
    pub copy: bool,
    /// The bit of the header that is free for any use.
    pub private: bool,
    /// Stated in the header.
    pub emphasis: Emphasis,
    /// `Encoder::finish` writes at most this many bytes, whatever the length of the input: for callers with a buffer of
    /// a fixed size. That counts everything that did not come out before, but not `Summary::header`. The encoder holds
    /// back only as many frames as fit, so the output also comes sooner; `Settings::live` still applies if it holds
    /// back less.
    ///
    /// 7200 is possible at every bitrate and sample rate of every mode. The smallest limit that is possible depends on
    /// both; below it the settings are refused. To fit, the encoder may have to do without the reservoir (with 7200
    /// bytes only for CBR of 144 kbps at 8000 Hz). VBR and ABR count with frames of `max_kbps` and may have to lower
    /// that (with 7200 bytes only VBR at 8000 Hz, to 128 kbps).
    ///
    /// For a `Part` this holds if it gets its input as far as `Part::input_end`.
    pub max_finish: Option<u32>,
}

/// How to encode. The default is VBR quality 2 on all processor cores.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// CBR, ABR or VBR.
    pub mode: Mode,
    /// The most threads to use; fewer work where more would not pay, as with `live`. The output is the same for any number.
    pub threads: usize,
    /// Delay the output by about one second instead of six, at a small loss in quality.
    pub live: bool,
    /// Output in Hz. Use 16000, 22050 or 24000 for MPEG-2, 8000, 11025 or 12000 for MPEG-2.5.
    /// None retains MPEG-1 defaults unless the requested bitrate requires a lower rate.
    pub output_rate: Option<u32>,
    /// Rarely needed.
    pub options: Options,
}

impl Default for Settings {
    fn default() -> Self {
        #[cfg(feature = "std")]
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        #[cfg(not(feature = "std"))]
        let threads = 1;
        Settings { mode: Mode::Vbr(2.0), threads, live: false, output_rate: None, options: Options::default() }
    }
}

/// What can be wrong with the settings or the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Not one or two channels, or channels of different lengths.
    Channels,
    /// The input is not at one of `INPUT_RATES`, or an unsupported output rate.
    SampleRate,
    /// Not a bitrate that the mode allows.
    Bitrate,
    /// Not a VBR quality from 0 to 9.999.
    Quality,
    /// Input for a stream that `Encoder::finish` has ended.
    Finished,
    /// A `Part` that does not start and end at multiples of `Part::STEP`, is empty, or needs another sample rate;
    /// or audio that is not made of whole parts.
    Part,
    /// `Options` with a frequency that is not a positive number or a high-pass above the low-pass, or with limits that
    /// are no indexed bitrates or exclude the target, or with a `max_finish` that is too small for the other settings.
    Options,
}

impl core::fmt::Display for Error {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        f.write_str(match self {
            Error::Channels => "one or two channels of the same length are needed",
            Error::SampleRate => "the input must be at 8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000, 176400 or 192000 Hz, the output at a supported rate from 8000 to 48000 Hz",
            Error::Bitrate => "unsupported bitrate for the output rate: MPEG-1 uses 32–320 kbps, MPEG-2/2.5 use 8–160 kbps",
            Error::Quality => "the VBR quality must be at least 0 and below 10",
            Error::Finished => "the stream is finished and takes no more input",
            Error::Part => "parts must start and end at multiples of 1152 samples, keep the sample rate, and be joined whole",
            Error::Options => "a limit of the frequencies, of the bitrate or of what may be left for the end is not possible with the other settings",
        })
    }
}

impl core::error::Error for Error {}

/// A part of a longer stream, to be encoded on its own. The output of all parts in order, without anything between
/// them, is one stream with the timing and the number of frames of an encoding in one go. `part_header` makes the
/// first frame for it. Positions are samples per channel of the whole input.
///
/// The encoder of a part must get the input from `input_start()` on, and to `input_end()` or as far as there is any.
/// A part without an `end` whose `start` turns out to be behind the last frame of the stream gives no output.
/// No part uses bits that another has saved, so a join costs least in a quiet passage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Part {
    /// Where the part starts: a multiple of `STEP`, and the end of the part before.
    pub start: u64,
    /// Where it ends: a multiple of `STEP`. None for the last part, which ends with its input.
    pub end: Option<u64>,
}

impl Part {
    /// Parts are made of this many samples, at any sample rate.
    pub const STEP: u64 = 1152;
    /// Input before a part. The encoder only listens to it, to judge the start of the part as if it had encoded
    /// what comes before.
    pub const BEFORE: u64 = 128 * Self::STEP;
    /// Input after a part that the last frames look at.
    pub const AFTER: u64 = Self::STEP;

    /// First sample of the input that the encoder needs.
    pub fn input_start(&self) -> u64 {
        self.start.saturating_sub(Self::BEFORE)
    }

    /// End of the input that the encoder needs; it ignores what follows.
    pub fn input_end(&self) -> Option<u64> {
        self.end.map(|e| e.saturating_add(Self::AFTER))
    }
}

/// Figures about a finished stream.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// MP3 frames, without the header.
    pub frames: usize,
    /// Average bitrate.
    pub kbps: f64,
    /// Granules (576 samples each) with short blocks.
    pub short_granules: usize,
    /// Frames in mid/side stereo.
    pub ms_frames: usize,
    /// Sum of what the encoder minimises; comparable only between runs with equal settings.
    pub distortion: f64,
}

/// Sample rate for an input rate and a bitrate. CBR and ABR keep that of the input at any bitrate, for the treble.
fn output_rate(input: u32, channels: usize, kbps: f32, vbr: bool) -> u32 {
    if vbr && kbps <= if channels == 2 { 80.0 } else { 48.0 } {
        return 32000;
    }
    match input {
        8000 | 16000 | 32000 => 32000,
        11025 | 22050 | 44100 | 88200 | 176400 => 44100,
        _ => 48000,
    }
}

/// Price of a bit at a level; each level saves bits compared with the one before.
/// The last level is an emergency exit: bits are so dear that nothing is coded.
/// `base`: price at level 0.
fn price(level: usize, base: f32) -> f32 {
    if level == LEVELS - 1 {
        return DEAR;
    }
    base * 1.21f32.p_pow(level as f32)
}

/// Value of a table at a VBR quality, in between on a logarithmic scale.
fn at_quality(table: &[f32; 10], quality: f32) -> f32 {
    let q = quality.clamp(0.0, 9.999);
    let i = (q as usize).min(8);
    table[i] * (table[i + 1] / table[i]).p_pow(q - i as f32)
}

/// Mean bitrate of LAME -V 0 to 9 with music and speech in stereo.
const VBR_KBPS: [f32; 10] = [238.0, 206.0, 177.0, 161.0, 143.0, 123.0, 107.0, 94.0, 81.0, 65.0];
/// Prices of a bit that give the same.
const VBR_PRICES: [f32; 10] = [0.001970, 0.003487, 0.006012, 0.008578, 0.012555, 0.019498, 0.029186, 0.040488, 0.066715, 0.131392];
/// The same for MPEG-2 and MPEG-2.5, as bitrates at 44.1 kHz with as many bits per line. LAME's files hardly shrink
/// from -V 7 on at these rates.
const VBR_KBPS_2: [f32; 10] = [272.0, 246.0, 216.0, 200.0, 177.0, 151.0, 133.0, 119.0, 113.0, 97.0];
const VBR_PRICES_2: [f32; 10] = [0.0020, 0.0035, 0.0060, 0.0086, 0.0126, 0.0195, 0.0290, 0.0370, 0.0430, 0.0630];
const VBR_KBPS_25: [f32; 10] = [300.0, 275.0, 247.0, 231.0, 209.0, 184.0, 166.0, 152.0, 147.0, 142.0];
const VBR_PRICES_25: [f32; 10] = [0.0058, 0.0100, 0.0170, 0.0235, 0.0340, 0.0510, 0.0680, 0.0810, 0.0870, 0.0950];

// At 44.1 and 48 kHz the last long band starts near 16 kHz. The threshold
// in quiet there is already 66 dB SPL, so it can drown out the masking model.
// Protect that band at the highest VBR settings. Phase out the change by V2.
fn treble_ceiling(q: f32) -> f32 {
    40.0 + 16.0 * (q - 0.25).max(0.0)
}

// Reprice the bits spent on treble. Keep the measured point at the VBR
// setting used for the size-matched listening test.
fn treble_price(q: f32) -> f32 {
    const MATCH: f32 = 0.213;
    const PRICE: f32 = 0.0026788197;
    let (a, b, t) = if q < MATCH {
        (0.002350, PRICE, q / MATCH)
    } else if q < 1.0 {
        (PRICE, 0.003674, (q - MATCH) / (1.0 - MATCH))
    } else {
        (0.003674, VBR_PRICES[2], q - 1.0)
    };
    a * (b / a).p_pow(t)
}

/// Threshold in quiet as energy per MDCT line, for lines scaled to a full scale of 1.
fn quiet(line: usize, rate: f32) -> f32 {
    let k = ((line as f32 + 0.5) * rate / 1152.0).max(20.0) / 1000.0;
    math::db(quiet_db(k).min(90.0) - 104.0)
}

/// A frame before its level is chosen.
struct Analysis {
    /// `[mode][granule * channels + channel]`, mode 0 is L and R, mode 1 is M and S.
    sets: Vec<Vec<Granule>>,
    blocks: [Block; 2],
    guess: [Guess; LEVELS],
    lowest: usize,
}

/// Expected result of a level.
#[derive(Clone, Copy, Default)]
struct Guess {
    ms: bool,
    distortion: f32,
    bits: f32,
    /// The other stereo mode is about as good.
    close: bool,
}

/// What the allocator needs to know about a frame at a level.
#[derive(Clone, Copy)]
struct Point {
    level: usize,
    bytes: usize,
    distortion: f32,
}

/// One frame at one level.
struct Level {
    ms: bool,
    point: Point,
    choice: Vec<Choice>,
}

/// Weight of each long band in both granules of a frame.
type Surge = [[f32; 22]; 2];

/// What the model says about a frame.
struct Frame {
    gr: [model::Granule; 2],
    blocks: [Block; 2],
    /// Factor on the threshold in quiet.
    quiet: f32,
}

struct Shared {
    channels: usize,
    stereo: Stereo,
    bank: Filterbank,
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    fb_tables: crate::apple::FbTables,
    layouts: [Arc<Layout>; 4],
    tables: Arc<Tables>,
    quiet_long: Vec<f32>,
    quiet_short: Vec<f32>,
    rate: usize,
    hz: f32,
    hush: f32,
    /// Long band at the centre of each short one.
    short_to_long: [usize; 13],
    prices: [f32; LEVELS],
    vbr: bool,
}

/// ISO 13818-3, non-intensity table 0, implicit preflag zero. The
/// quantizer's two width limits cover the first and last two partitions
/// respectively. Encode each partition with just the bits it needs.
fn lsf_partitions(c: &Choice, block: Block) -> [(&[u8], u32); 4] {
    debug_assert!(!c.preflag);
    let ends = if block == Block::Short { [9, 18, 27, 36] } else { [6, 11, 16, 21] };
    let mut start = 0;
    ends.map(|end| {
        let values = &c.sf[start..end];
        start = end;
        let used = values.iter().fold(0u8, |bits, &v| bits | v);
        (values, u8::BITS - used.leading_zeros())
    })
}

impl Shared {
    /// Whether to code left and right, from what both ways need.
    fn left_right(&self, need_lr: f32, need_ms: f32) -> bool {
        match self.stereo {
            Stereo::Joint => need_lr <= need_ms,
            other => other != Stereo::MidSide,
        }
    }

    fn allowed_of(&self, frame: &Frame, gr: usize, ch: usize, block: Block, out: &mut [f32; 39]) -> usize {
        let p = &frame.gr[gr];
        let layout = &self.layouts[block as usize];
        let nbands = layout.bands();
        const MODEL: f32 = 2.0 / (32768.0 * 32768.0);
        let q_scale = frame.quiet * self.hush;
        if block == Block::Short {
            for (b, a) in out[..nbands].iter_mut().enumerate() {
                let e = p.energy_short[ch][b / 3][b % 3];
                let t = p.allowed_short[ch][b / 3][b % 3];
                *a = (e * MODEL * (t / e.max(1e-9))).max(self.quiet_short[b / 3] * q_scale);
            }
        } else {
            let en = &p.energy_long[ch][..nbands];
            let al = &p.allowed_long[ch][..nbands];
            let ql = &self.quiet_long[..nbands];
            let mut b = 0;
            while b + 4 <= nbands {
                for l in 0..4 {
                    let bi = b + l;
                    let e = en[bi];
                    let t = al[bi];
                    out[bi] = (e * MODEL * (t / e.max(1e-9))).max(ql[bi] * q_scale);
                }
                b += 4;
            }
            while b < nbands {
                let e = en[b];
                let t = al[b];
                out[b] = (e * MODEL * (t / e.max(1e-9))).max(ql[b] * q_scale);
                b += 1;
            }
        }
        nbands
    }

    fn granule(&self, x: &[f32; LINES], frame: &Frame, matter: &[f32; 39], gr: usize, ch: usize, block: Block) -> Granule {
        let layout = &self.layouts[block as usize];
        let mut allowed = [0f32; 39];
        let nbands = self.allowed_of(frame, gr, ch, block, &mut allowed);
        Granule::new(x, &allowed[..nbands], matter, ch == 3, layout, &self.tables)
    }

    /// Rough bit need of one granule without constructing a `Granule` (used to choose L/R vs M/S upfront).
    fn fast_need(&self, x: &[f32; LINES], frame: &Frame, gr: usize, ch: usize, block: Block) -> f32 {
        let layout = &self.layouts[block as usize];
        let mut allowed = [0f32; 39];
        let nbands = self.allowed_of(frame, gr, ch, block, &mut allowed);
        let mut energies = [0f32; 39];
        let mut widths = [0f32; 39];
        for b in 0..nbands {
            let start = layout.edges[b];
            let end = layout.edges[b + 1];
            let mut e = 0.0f32;
            for &v in &x[start..end] {
                e += v * v;
            }
            energies[b] = e;
            widths[b] = (end - start) as f32;
        }
        let mut terms = [0f32; 39];
        let mut b = 0;
        while b + 4 <= nbands {
            let mut t4 = [0f32; 4];
            for (l, slot) in t4.iter_mut().enumerate() {
                let bi = b + l;
                let e = energies[bi];
                let v = widths[bi] * fast_log2(1.0 + e / allowed[bi].max(1e-20));
                *slot = if e > 1e-20 { v } else { 0.0 };
            }
            terms[b..b + 4].copy_from_slice(&t4);
            b += 4;
        }
        while b < nbands {
            let e = energies[b];
            if e > 1e-20 {
                terms[b] = widths[b] * fast_log2(1.0 + e / allowed[b].max(1e-20));
            }
            b += 1;
        }
        let mut total = 0.0f32;
        for &t in &terms[..nbands] {
            total += t;
        }
        total
    }

    /// How much more energy the bands of new frames have than the time around them.
    fn surges(&self, before: &mut [f32; 22], new: &[Frame]) -> Vec<Surge> {
        let s = &self.tables.shape;
        let channels = self.channels;
        let energy: Vec<[f32; 22]> = new
            .iter()
            .flat_map(|f| f.gr.iter().map(|g| core::array::from_fn(|b| (0..channels).map(|c| g.energy_long[c][b]).sum::<f32>() + 1.0)))
            .collect();
        // averages of the past and of the future
        let keep = math::exp(-0.5 / s.span as f64) as f32;
        let mut mean = energy.clone();
        for (m, e) in mean.iter_mut().zip(&energy) {
            for b in 0..22 {
                before[b] = if before[b] == 0.0 { e[b] } else { e[b] + keep * (before[b] - e[b]) };
                m[b] = before[b];
            }
        }
        let mut after = energy.last().copied().unwrap_or_default();
        for (m, e) in mean.iter_mut().zip(&energy).rev() {
            for b in 0..22 {
                after[b] = e[b] + keep * (after[b] - e[b]);
                m[b] = 0.5 * (m[b] + after[b]);
            }
        }
        let weight: Vec<[f32; 22]> =
            energy.iter().zip(&mean).map(|(e, m)| core::array::from_fn(|b| (e[b] / m[b]).clamp(0.01, 100.0))).collect();
        weight.chunks_exact(2).map(|w| [w[0], w[1]]).collect()
    }

    /// Prepare MDCT + Granules for one frame from precomputed GPU MDCT lines `[2 * channels * LINES]`.
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    fn analyze_prep_from_lines(&self, lr_frame: &[f32], psy: &Frame, surge: &Surge) -> (Vec<Vec<Granule>>, [Block; 2], [bool; 2], Option<f32>) {
        let channels = self.channels;
        let blocks = psy.blocks;
        let mut sets: Vec<Vec<Granule>> = vec![Vec::new(); channels];
        let mut keep = [true; 2];
        if channels == 2 && self.tables.shape.decide <= 0.0 {
            let mut lr_lines = [[[0f32; LINES]; 2]; 2];
            let mut ms_lines = [[[0f32; LINES]; 2]; 2];
            let mut matters = [[1f32; 39]; 2];
            let mut need_lr = 0.0f32;
            let mut need_ms = 0.0f32;
            const H: f32 = core::f32::consts::FRAC_1_SQRT_2;
            for (gr, &block) in blocks.iter().enumerate() {
                let shape = &self.tables.shape;
                let matter = &mut matters[gr];
                if block == Block::Short {
                    let exp = shape.surge + shape.surge_short;
                    for b in 0..13 {
                        let v = fast_exp2(exp * fast_log2(surge[gr][self.short_to_long[b]]));
                        matter[3 * b] = v;
                        matter[3 * b + 1] = v;
                        matter[3 * b + 2] = v;
                    }
                } else {
                    for b in 0..22 {
                        matter[b] = fast_exp2(shape.surge * fast_log2(surge[gr][b]));
                    }
                }
                for (ch, y) in lr_lines[gr].iter_mut().enumerate() {
                    let off = (gr * 2 + ch) * LINES;
                    y.copy_from_slice(&lr_frame[off..off + LINES]);
                    if block == Block::Short {
                        *y = reorder(y, &SFB_SHORT[self.rate]);
                    }
                }
                let [l, r] = &lr_lines[gr];
                let [m, s] = &mut ms_lines[gr];
                for i in 0..LINES {
                    m[i] = (l[i] + r[i]) * H;
                    s[i] = (l[i] - r[i]) * H;
                }
                need_lr += self.fast_need(&lr_lines[gr][0], psy, gr, 0, block) + self.fast_need(&lr_lines[gr][1], psy, gr, 1, block);
                need_ms += self.fast_need(&ms_lines[gr][0], psy, gr, 2, block) + self.fast_need(&ms_lines[gr][1], psy, gr, 3, block);
            }
            if self.left_right(need_lr, need_ms) {
                keep = [true, false];
                sets[0].reserve(4);
                for (gr, &block) in blocks.iter().enumerate() {
                    sets[0].push(self.granule(&lr_lines[gr][0], psy, &matters[gr], gr, 0, block));
                    sets[0].push(self.granule(&lr_lines[gr][1], psy, &matters[gr], gr, 1, block));
                }
            } else {
                keep = [false, true];
                sets[1].reserve(4);
                for (gr, &block) in blocks.iter().enumerate() {
                    sets[1].push(self.granule(&ms_lines[gr][0], psy, &matters[gr], gr, 2, block));
                    sets[1].push(self.granule(&ms_lines[gr][1], psy, &matters[gr], gr, 3, block));
                }
            }
        } else {
            for set in &mut sets {
                set.reserve(2 * channels);
            }
            for (gr, &block) in blocks.iter().enumerate() {
                let shape = &self.tables.shape;
                let mut matter = [1f32; 39];
                if block == Block::Short {
                    let exp = shape.surge + shape.surge_short;
                    for b in 0..13 {
                        let v = fast_exp2(exp * fast_log2(surge[gr][self.short_to_long[b]]));
                        matter[3 * b] = v;
                        matter[3 * b + 1] = v;
                        matter[3 * b + 2] = v;
                    }
                } else {
                    for b in 0..22 {
                        matter[b] = fast_exp2(shape.surge * fast_log2(surge[gr][b]));
                    }
                }
                let mut lines = [[0f32; LINES]; 2];
                for (ch, y) in lines[..channels].iter_mut().enumerate() {
                    let off = (gr * channels + ch) * LINES;
                    y.copy_from_slice(&lr_frame[off..off + LINES]);
                    if block == Block::Short {
                        *y = reorder(y, &SFB_SHORT[self.rate]);
                    }
                }
                for (ch, x) in lines[..channels].iter().enumerate() {
                    sets[0].push(self.granule(x, psy, &matter, gr, ch, block));
                }
                if channels == 2 {
                    let [l, r] = &lines;
                    const H: f32 = core::f32::consts::FRAC_1_SQRT_2;
                    let m = core::array::from_fn(|i| (l[i] + r[i]) * H);
                    let s = core::array::from_fn(|i| (l[i] - r[i]) * H);
                    sets[1].push(self.granule(&m, psy, &matter, gr, 2, block));
                    sets[1].push(self.granule(&s, psy, &matter, gr, 3, block));
                }
            }
            if channels == 2 {
                let need = [0, 1].map(|m| sets[m].iter().map(|g| g.need()).sum::<f32>() + 100.0);
                let margin = 1.0 + self.tables.shape.decide;
                keep = match self.stereo {
                    Stereo::Joint => [need[0] <= need[1] * margin, need[1] <= need[0] * margin],
                    other => [other != Stereo::MidSide, other == Stereo::MidSide],
                };
            }
        }
        let short_count = blocks.iter().filter(|&&b| b == Block::Short).count();
        let vbr_price = self.vbr.then(|| self.prices[0] * self.tables.shape.vbr_short.p_pow(0.5 * short_count as f32));
        (sets, blocks, keep, vbr_price)
    }

    /// Prepare MDCT + Granules for one frame without running `measure` / `estimate` yet.
    #[cfg_attr(all(feature = "apple", target_vendor = "apple"), allow(dead_code))]
    fn analyze_prep(&self, sb: &[&[Subbands]], psy: &Frame, surge: &Surge, first: usize) -> (Vec<Vec<Granule>>, [Block; 2], [bool; 2], Option<f32>) {
        let channels = self.channels;
        // MPEG-1 selects stereo and quantization jointly for two granules.
        // In LSF each half of the analysis pair has its own frame header.
        let granules = if self.rate >= 3 { first..first + 1 } else { 0..2 };
        let n_gr = granules.len();
        let blocks = psy.blocks;
        let mut sets: Vec<Vec<Granule>> = vec![Vec::new(); channels];
        let mut keep = [true; 2];
        if channels == 2 && self.tables.shape.decide <= 0.0 {
            const H: f32 = core::f32::consts::FRAC_1_SQRT_2;
            if self.rate >= 3 {
                // Single-granule LSF fast path: half the stack buffer and exact `Vec<Granule>` capacity.
                let gr = first;
                let block = blocks[gr];
                let shape = &self.tables.shape;
                let mut matter = [1f32; 39];
                if block == Block::Short {
                    let exp = shape.surge + shape.surge_short;
                    for b in 0..13 {
                        let v = fast_exp2(exp * fast_log2(surge[gr][self.short_to_long[b]]));
                        matter[3 * b] = v;
                        matter[3 * b + 1] = v;
                        matter[3 * b + 2] = v;
                    }
                } else {
                    for b in 0..22 {
                        matter[b] = fast_exp2(shape.surge * fast_log2(surge[gr][b]));
                    }
                }
                let mut lr_lines = [[0f32; LINES]; 2];
                let mut ms_lines = [[0f32; LINES]; 2];
                let cut = self.tables.shape.lowpass * 2.0 / self.hz;
                let max_lines = if block == Block::Short { ((cut * 192.0) as usize * 3).min(LINES) } else { ((cut * 576.0) as usize).min(LINES) };
                for (s, y) in sb.iter().zip(&mut lr_lines) {
                    self.bank.mdct_cut(&s[gr], &s[gr + 1], block, max_lines, y);
                    if block == Block::Short {
                        y[max_lines..].fill(0.0);
                        *y = reorder(y, &SFB_SHORT[self.rate]);
                    } else {
                        y[max_lines..].fill(0.0);
                    }
                }
                let [l, r] = &lr_lines;
                let [m, s] = &mut ms_lines;
                for i in 0..LINES {
                    m[i] = (l[i] + r[i]) * H;
                    s[i] = (l[i] - r[i]) * H;
                }
                let need_lr = self.fast_need(&lr_lines[0], psy, gr, 0, block) + self.fast_need(&lr_lines[1], psy, gr, 1, block);
                let need_ms = self.fast_need(&ms_lines[0], psy, gr, 2, block) + self.fast_need(&ms_lines[1], psy, gr, 3, block);
                if self.left_right(need_lr, need_ms) {
                    keep = [true, false];
                    sets[0].reserve_exact(2);
                    sets[0].push(self.granule(&lr_lines[0], psy, &matter, gr, 0, block));
                    sets[0].push(self.granule(&lr_lines[1], psy, &matter, gr, 1, block));
                } else {
                    keep = [false, true];
                    sets[1].reserve_exact(2);
                    sets[1].push(self.granule(&ms_lines[0], psy, &matter, gr, 2, block));
                    sets[1].push(self.granule(&ms_lines[1], psy, &matter, gr, 3, block));
                }
            } else {
                let mut lr_lines = [[[0f32; LINES]; 2]; 2];
                let mut ms_lines = [[[0f32; LINES]; 2]; 2];
                let mut matters = [[1f32; 39]; 2];
                let mut need_lr = 0.0f32;
                let mut need_ms = 0.0f32;
                for gr in granules.clone() {
                    let block = blocks[gr];
                    let shape = &self.tables.shape;
                    let matter = &mut matters[gr];
                    if block == Block::Short {
                        let exp = shape.surge + shape.surge_short;
                        for b in 0..13 {
                            let v = fast_exp2(exp * fast_log2(surge[gr][self.short_to_long[b]]));
                            matter[3 * b] = v;
                            matter[3 * b + 1] = v;
                            matter[3 * b + 2] = v;
                        }
                    } else {
                        for b in 0..22 {
                            matter[b] = fast_exp2(shape.surge * fast_log2(surge[gr][b]));
                        }
                    }
                    let cut = self.tables.shape.lowpass * 2.0 / self.hz;
                    let max_lines = if block == Block::Short { ((cut * 192.0) as usize * 3).min(LINES) } else { ((cut * 576.0) as usize).min(LINES) };
                    for (s, y) in sb.iter().zip(&mut lr_lines[gr]) {
                        self.bank.mdct_cut(&s[gr], &s[gr + 1], block, max_lines, y);
                        if block == Block::Short {
                            y[max_lines..].fill(0.0);
                            *y = reorder(y, &SFB_SHORT[self.rate]);
                        } else {
                            y[max_lines..].fill(0.0);
                        }
                    }
                    let [l, r] = &lr_lines[gr];
                    let [m, s] = &mut ms_lines[gr];
                    for i in 0..LINES {
                        m[i] = (l[i] + r[i]) * H;
                        s[i] = (l[i] - r[i]) * H;
                    }
                    need_lr += self.fast_need(&lr_lines[gr][0], psy, gr, 0, block) + self.fast_need(&lr_lines[gr][1], psy, gr, 1, block);
                    need_ms += self.fast_need(&ms_lines[gr][0], psy, gr, 2, block) + self.fast_need(&ms_lines[gr][1], psy, gr, 3, block);
                }
                if self.left_right(need_lr, need_ms) {
                    keep = [true, false];
                    sets[0].reserve_exact(4);
                    for gr in granules.clone() {
                        let block = blocks[gr];
                        sets[0].push(self.granule(&lr_lines[gr][0], psy, &matters[gr], gr, 0, block));
                        sets[0].push(self.granule(&lr_lines[gr][1], psy, &matters[gr], gr, 1, block));
                    }
                } else {
                    keep = [false, true];
                    sets[1].reserve_exact(4);
                    for gr in granules.clone() {
                        let block = blocks[gr];
                        sets[1].push(self.granule(&ms_lines[gr][0], psy, &matters[gr], gr, 2, block));
                        sets[1].push(self.granule(&ms_lines[gr][1], psy, &matters[gr], gr, 3, block));
                    }
                }
            }
        } else {
            for set in &mut sets {
                set.reserve_exact(n_gr * channels);
            }
            for gr in granules.clone() {
                let block = blocks[gr];
                let shape = &self.tables.shape;
                let mut matter = [1f32; 39];
                if block == Block::Short {
                    let exp = shape.surge + shape.surge_short;
                    for b in 0..13 {
                        let v = fast_exp2(exp * fast_log2(surge[gr][self.short_to_long[b]]));
                        matter[3 * b] = v;
                        matter[3 * b + 1] = v;
                        matter[3 * b + 2] = v;
                    }
                } else {
                    for b in 0..22 {
                        matter[b] = fast_exp2(shape.surge * fast_log2(surge[gr][b]));
                    }
                }
                let mut lines = [[0f32; LINES]; 2];
                let cut = self.tables.shape.lowpass * 2.0 / self.hz;
                let max_lines = if block == Block::Short { ((cut * 192.0) as usize * 3).min(LINES) } else { ((cut * 576.0) as usize).min(LINES) };
                for (s, y) in sb.iter().zip(&mut lines) {
                    self.bank.mdct_cut(&s[gr], &s[gr + 1], block, max_lines, y);
                    if block == Block::Short {
                        y[max_lines..].fill(0.0);
                        *y = reorder(y, &SFB_SHORT[self.rate]);
                    } else {
                        y[max_lines..].fill(0.0);
                    }
                }
                for (ch, x) in lines[..channels].iter().enumerate() {
                    sets[0].push(self.granule(x, psy, &matter, gr, ch, block));
                }
                if channels == 2 {
                    let [l, r] = &lines;
                    const H: f32 = core::f32::consts::FRAC_1_SQRT_2;
                    let m = core::array::from_fn(|i| (l[i] + r[i]) * H);
                    let s = core::array::from_fn(|i| (l[i] - r[i]) * H);
                    sets[1].push(self.granule(&m, psy, &matter, gr, 2, block));
                    sets[1].push(self.granule(&s, psy, &matter, gr, 3, block));
                }
            }
            if channels == 2 {
                let need = [0, 1].map(|m| sets[m].iter().map(|g| g.need()).sum::<f32>() + 100.0);
                let margin = 1.0 + self.tables.shape.decide;
                keep = match self.stereo {
                    Stereo::Joint => [need[0] <= need[1] * margin, need[1] <= need[0] * margin],
                    other => [other != Stereo::MidSide, other == Stereo::MidSide],
                };
            }
        }
        // Duplicating the block keeps the short-block price proportional
        // to its share of the frame. Only one granule is written for LSF.
        let blocks = if self.rate >= 3 { [blocks[first]; 2] } else { blocks };
        let short_count = blocks.iter().filter(|&&b| b == Block::Short).count();
        let vbr_price = self.vbr.then(|| self.prices[0] * self.tables.shape.vbr_short.p_pow(0.5 * short_count as f32));
        (sets, blocks, keep, vbr_price)
    }

    fn analyze_finish(&self, sets: Vec<Vec<Granule>>, blocks: [Block; 2], keep: [bool; 2], vbr_price: Option<f32>, lowest: usize) -> Analysis {
        let channels = self.channels;
        let mut guess = [Guess { distortion: f32::MAX, ..Default::default() }; LEVELS];
        if self.vbr {
            if channels == 1 || !(keep[0] && keep[1]) {
                guess[0] = Guess { ms: channels == 2 && keep[1], distortion: 0.0, bits: 0.0, close: false };
            } else {
                let p0 = vbr_price.unwrap();
                for (mode, set) in sets.iter().enumerate().filter(|(m, _)| keep[*m]) {
                    let (mut d, mut r) = (0f32, 0f32);
                    for g in set {
                        let (gd, gr) = g.estimate_one(p0);
                        d += gd;
                        r += gr;
                    }
                    let g = &mut guess[0];
                    let cost = d + p0 * r;
                    if g.distortion == f32::MAX {
                        *g = Guess { ms: mode == 1, distortion: d, bits: r, close: false };
                        continue;
                    }
                    let old = g.distortion + p0 * g.bits;
                    let close = (cost - old).abs() < self.tables.shape.both * old;
                    if cost < old {
                        *g = Guess { ms: mode == 1, distortion: d, bits: r, close };
                    }
                    g.close = close;
                }
            }
        } else {
            for (mode, set) in sets.iter().enumerate().filter(|(m, _)| keep[*m]) {
                let mut sum = [(0f32, 0f32); LEVELS];
                set.iter().for_each(|g| g.estimate(&self.prices[lowest..], &mut sum[lowest..]));
                for ((g, &(d, r)), price) in guess.iter_mut().zip(&sum).zip(self.prices).skip(lowest) {
                    let cost = d + price * r;
                    if g.distortion == f32::MAX {
                        *g = Guess { ms: mode == 1, distortion: d, bits: r, close: false };
                        continue;
                    }
                    let old = g.distortion + price * g.bits;
                    let close = (cost - old).abs() < self.tables.shape.both * old;
                    if cost < old {
                        *g = Guess { ms: mode == 1, distortion: d, bits: r, close };
                    }
                    g.close = close;
                }
            }
        }
        Analysis { sets, blocks, guess, lowest }
    }

    /// Extend an existing CBR `Analysis` down to `lowest = 0` in-place without re-running subbands/MDCT/Granule::new.
    fn reanalyze_lowest0(&self, a: Analysis) -> Analysis {
        let Analysis { mut sets, blocks, .. } = a;
        let keep = [
            !sets[0].is_empty() && sets[0][0].is_measured(),
            sets.len() > 1 && !sets[1].is_empty() && sets[1][0].is_measured(),
        ];
        let hi_price = (!self.vbr).then(|| self.prices[14.min(LEVELS - 2)]);
        let floor = self.prices[0] * self.tables.shape.refine;
        for (set, _) in sets.iter_mut().zip(keep).filter(|(_, keep)| *keep) {
            set.iter_mut().for_each(|g| g.extend_measure(floor, hi_price));
        }
        self.analyze_finish(sets, blocks, keep, None, 0)
    }

    /// Everything about frame `f` that does not depend on its level.
    /// `sb`: precomputed subband samples `[channel][0..3]` for granules `2*f..=2*f+2`.
    /// `lowest`: first level that is worth a look.
    fn analyze(&self, sb: &[&[Subbands]], psy: &Frame, surge: &Surge, first: usize, lowest: usize, search: (usize, f32)) -> Analysis {
        let (mut sets, blocks, keep, vbr_price) = self.analyze_prep(sb, psy, surge, first);
        // Levels that are measured step by step; the curves are coarser above. CBR stays close to `lowest`, and so does ABR
        // once its price is known. Before that the price may be far up.
        let (span, refine) = search;
        let hi_price = (!self.vbr).then(|| self.prices[(lowest + span).min(LEVELS - 2)]);
        for (set, _) in sets.iter_mut().zip(keep).filter(|(_, keep)| *keep) {
            set.iter_mut().for_each(|g| g.measure(self.prices[lowest] * refine, vbr_price, hi_price));
        }
        self.analyze_finish(sets, blocks, keep, vbr_price, lowest)
    }

    /// A frame at a price per bit. Without `full` a draft that is a few percent worse.
    fn level(&self, a: &Analysis, price: f32, full: bool) -> Level {
        // the nearest level knows the stereo mode
        let level = self.prices.partition_point(|&p| p < price * 0.92).min(LEVELS - 1).max(a.lowest);
        let g = self.guess_at(a, level);
        let l = self.code_mode(a, level, price, g.ms, full);
        if !full || !g.close || price >= DEAR {
            return l;
        }
        let other = self.code_mode(a, level, price, !g.ms, true);
        let cost = |l: &Level| l.point.distortion + price * 8.0 * l.point.bytes as f32;
        if cost(&other) < cost(&l) { other } else { l }
    }

    fn code_mode(&self, a: &Analysis, level: usize, price: f32, ms: bool, full: bool) -> Level {
        let ms = if a.sets[ms as usize].is_empty() { !ms } else { ms };
        let grs = &a.sets[ms as usize];
        let mut choice = vec![Choice::default(); grs.len()];
        for (g, c) in grs.iter().zip(&mut choice) {
            if price >= DEAR {
                g.nothing_into(c);
            } else {
                g.fit_into(price, full, c);
                if g.layout.lsf {
                    let bits: usize = lsf_partitions(c, g.layout.block).iter().map(|(v, w)| v.len() * *w as usize).sum();
                    debug_assert!(bits <= g.scalefactor_bits(c));
                    c.bits = c.coding.bits + bits;
                }
            }
        }
        let bits: usize = choice.iter().map(|c| c.bits).sum();
        let distortion = choice.iter().map(|c| c.distortion).sum();
        Level { ms, point: Point { level, bytes: bits.div_ceil(8), distortion }, choice }
    }

    fn guess_at(&self, a: &Analysis, level: usize) -> Guess {
        if self.vbr && level > 0 && a.guess[level].distortion == f32::MAX {
            if self.channels == 1 || a.sets[0].is_empty() || a.sets[1].is_empty() {
                Guess { ms: self.channels == 2 && !a.sets[1].is_empty(), distortion: 0.0, bits: 0.0, close: false }
            } else {
                // Rare VBR overflow (> max bitrate): compute exact guess at `level` on the fly.
                let p = self.prices[level];
                let mut out = Guess { distortion: f32::MAX, ..Default::default() };
                for (mode, set) in a.sets.iter().enumerate() {
                    if set.is_empty() || set[0].layout.bands() == 0 || !set[0].is_measured() {
                        continue;
                    }
                    let (mut d, mut r) = (0f32, 0f32);
                    for g in set {
                        let (gd, gr) = g.estimate_one(p);
                        d += gd;
                        r += gr;
                    }
                    let cost = d + p * r;
                    if out.distortion == f32::MAX {
                        out = Guess { ms: mode == 1, distortion: d, bits: r, close: false };
                    } else {
                        let old = out.distortion + p * out.bits;
                        let close = (cost - old).abs() < self.tables.shape.both * old;
                        if cost < old {
                            out = Guess { ms: mode == 1, distortion: d, bits: r, close };
                        }
                        out.close = close;
                    }
                }
                out
            }
        } else {
            a.guess[level]
        }
    }

    /// Like `level(a, price, true)`, but first checks the exact draft (`full = false`) byte budget `limit_bytes`
    /// and early-exits per channel if exceeded, resuming directly into full polish/trim without repeating search/quantization.
    fn level_if_under(&self, a: &Analysis, price: f32, limit_bytes: usize) -> Option<Level> {
        let level = self.prices.partition_point(|&p| p < price * 0.92).min(LEVELS - 1).max(a.lowest);
        let g = self.guess_at(a, level);
        let ms = if a.sets[g.ms as usize].is_empty() { !g.ms } else { g.ms };
        let grs = &a.sets[ms as usize];
        let mut choice = vec![Choice::default(); grs.len()];
        let mut drafts = Vec::with_capacity(grs.len());
        let mut draft_bits = 0usize;
        let limit_bits = limit_bytes * 8;
        for (gr, c) in grs.iter().zip(&mut choice) {
            let rem_bits = limit_bits.saturating_sub(draft_bits);
            match gr.prepare_draft_into(price, c, rem_bits, |ch| {
                if gr.layout.lsf {
                    lsf_partitions(ch, gr.layout.block).iter().map(|(v, w)| v.len() * *w as usize).sum()
                } else {
                    gr.scalefactor_bits(ch)
                }
            }) {
                Ok((st, actual_bits)) => {
                    draft_bits += actual_bits;
                    drafts.push(Some(st));
                }
                Err(true) => return None,
                Err(false) => {
                    gr.fit_into(price, false, c);
                    if !c.distortion.is_finite() {
                        return None;
                    }
                    if gr.layout.lsf {
                        let bits: usize = lsf_partitions(c, gr.layout.block).iter().map(|(v, w)| v.len() * *w as usize).sum();
                        debug_assert!(bits <= gr.scalefactor_bits(c));
                        c.bits = c.coding.bits + bits;
                    }
                    draft_bits += c.bits;
                    if draft_bits > limit_bits {
                        return None;
                    }
                    drafts.push(None);
                }
            }
        }
        for ((gr, c), st) in grs.iter().zip(&mut choice).zip(drafts) {
            if let Some(st) = st {
                gr.finish_full_from_draft(price, c, st);
            } else {
                gr.fit_into(price, true, c);
            }
            if gr.layout.lsf {
                let bits: usize = lsf_partitions(c, gr.layout.block).iter().map(|(v, w)| v.len() * *w as usize).sum();
                debug_assert!(bits <= gr.scalefactor_bits(c));
                c.bits = c.coding.bits + bits;
            }
        }
        let bits: usize = choice.iter().map(|c| c.bits).sum();
        let distortion = choice.iter().map(|c| c.distortion).sum();
        let l = Level { ms, point: Point { level, bytes: bits.div_ceil(8), distortion }, choice };
        if !g.close || price >= DEAR {
            return Some(l);
        }
        let other = self.code_mode(a, level, price, !g.ms, true);
        let cost = |l: &Level| l.point.distortion + price * 8.0 * l.point.bytes as f32;
        Some(if cost(&other) < cost(&l) { other } else { l })
    }

    /// A frame at a price per bit, or at the lowest one above it, to a few percent, that fits into `most` bytes. Where
    /// many frames hit a limit, no room may be left unused.
    fn level_within(&self, a: &Analysis, price: f32, full: bool, most: usize) -> Level {
        let fits = |l: &Level| l.point.bytes <= most && l.point.distortion.is_finite();
        let mut best = self.level(a, price, full);
        if fits(&best) {
            return best;
        }
        let (mut low, mut high) = (price, 2.0 * price);
        loop {
            best = self.level(a, high, full);
            if fits(&best) {
                break;
            }
            if high >= 1e6 * price {
                return self.level(a, DEAR, full);
            }
            (low, high) = (high, 2.0 * high);
        }
        for _ in 0..4 {
            let middle = math::sqrt32(low * high);
            let l = self.level(a, middle, full);
            if fits(&l) {
                (best, high) = (l, middle);
            } else {
                low = middle;
            }
        }
        best
    }

    /// Encode a batch of `(analysis, price)` frames, batching Apple Metal GPU polish across all granules in one dispatch.
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    fn levels_batch(&self, frames: &[(&Analysis, f32)], full: bool, threads: usize) -> Vec<Level> {
        if !full || frames.is_empty() || self.rate >= 3 {
            return parallel(frames.len(), threads, |k| self.level(frames[k].0, frames[k].1, full));
        }
        let mut meta: Vec<(usize, bool, bool, f32)> = Vec::with_capacity(frames.len());
        for &(a, price) in frames {
            let level = self.prices.partition_point(|&p| p < price * 0.92).min(LEVELS - 1).max(a.lowest);
            let g = if self.vbr && level > 0 && a.guess[level].distortion == f32::MAX {
                if self.channels == 1 || a.sets[0].is_empty() || a.sets[1].is_empty() {
                    Guess { ms: self.channels == 2 && !a.sets[1].is_empty(), distortion: 0.0, bits: 0.0, close: false }
                } else {
                    let p = self.prices[level];
                    let mut out = Guess { distortion: f32::MAX, ..Default::default() };
                    for (mode, set) in a.sets.iter().enumerate() {
                        if set.is_empty() || set[0].layout.bands() == 0 || !set[0].is_measured() {
                            continue;
                        }
                        let (mut d, mut r) = (0f32, 0f32);
                        for g in set {
                            let (gd, gr) = g.estimate_one(p);
                            d += gd;
                            r += gr;
                        }
                        let cost = d + p * r;
                        if out.distortion == f32::MAX {
                            out = Guess { ms: mode == 1, distortion: d, bits: r, close: false };
                        } else {
                            let old = out.distortion + p * out.bits;
                            let close = (cost - old).abs() < self.tables.shape.both * old;
                            if cost < old {
                                out = Guess { ms: mode == 1, distortion: d, bits: r, close };
                            }
                            out.close = close;
                        }
                    }
                    out
                }
            } else {
                a.guess[level]
            };
            let ms = if a.sets[g.ms as usize].is_empty() { !g.ms } else { g.ms };
            meta.push((level, ms, g.close && price < DEAR, price));
        }
        let fit_range = |lo: usize, hi: usize| -> Vec<Vec<crate::quant::FitResult>> {
            parallel(hi - lo, threads, |off| {
                let k = lo + off;
                let (a, price) = frames[k];
                let ms = meta[k].1;
                a.sets[ms as usize]
                    .iter()
                    .map(|g| {
                        if price >= DEAR {
                            (g.nothing(), [(0f32, 0f32); 39], [0f32; 39])
                        } else {
                            g.fit_unpolished(price, true)
                        }
                    })
                    .collect()
            })
        };
        let n = frames.len();
        let raw: Vec<Vec<crate::quant::FitResult>> = if n >= 16 {
            let mid = n / 2;
            let mut raw0 = fit_range(0, mid);
            let mut batch0: Vec<crate::quant::PolishItem<'_>> =
                Vec::with_capacity(mid * 2 * self.channels);
            for (k, grs) in raw0.iter_mut().enumerate() {
                let (a, price) = frames[k];
                if price >= DEAR {
                    continue;
                }
                let ms = meta[k].1;
                for (g, (c, st, db)) in a.sets[ms as usize].iter().zip(grs.iter_mut()) {
                    batch0.push((g, c, price, st, db));
                }
            }
            let pending0 = Granule::polish_batch_gpu_begin(0, &mut batch0);

            let mut raw1 = fit_range(mid, n);
            let mut batch1: Vec<crate::quant::PolishItem<'_>> =
                Vec::with_capacity((n - mid) * 2 * self.channels);
            for (off, grs) in raw1.iter_mut().enumerate() {
                let k = mid + off;
                let (a, price) = frames[k];
                if price >= DEAR {
                    continue;
                }
                let ms = meta[k].1;
                for (g, (c, st, db)) in a.sets[ms as usize].iter().zip(grs.iter_mut()) {
                    batch1.push((g, c, price, st, db));
                }
            }
            let pending1 = Granule::polish_batch_gpu_begin(1, &mut batch1);

            if let Some(p0) = pending0 {
                p0.finish(&mut batch0);
            }
            drop(batch0);
            if let Some(p1) = pending1 {
                p1.finish(&mut batch1);
            }
            drop(batch1);
            raw0.extend(raw1);
            raw0
        } else {
            let mut raw = fit_range(0, n);
            let mut batch: Vec<crate::quant::PolishItem<'_>> =
                Vec::with_capacity(n * 2 * self.channels);
            for (k, grs) in raw.iter_mut().enumerate() {
                let (a, price) = frames[k];
                if price >= DEAR {
                    continue;
                }
                let ms = meta[k].1;
                for (g, (c, st, db)) in a.sets[ms as usize].iter().zip(grs.iter_mut()) {
                    batch.push((g, c, price, st, db));
                }
            }
            Granule::polish_batch_gpu(&mut batch);
            raw
        };
        raw.into_iter()
            .enumerate()
            .map(|(k, grs)| {
                let (level, ms, close, price) = meta[k];
                let choice: Vec<Choice> = grs.into_iter().map(|(c, _, _)| c).collect();
                let bits: usize = choice.iter().map(|c| c.bits).sum();
                let distortion = choice.iter().map(|c| c.distortion).sum();
                let l = Level { ms, point: Point { level, bytes: bits.div_ceil(8), distortion }, choice };
                if !close {
                    return l;
                }
                let a = frames[k].0;
                let other_ms = if a.sets[(!ms) as usize].is_empty() { ms } else { !ms };
                let other_choice: Vec<Choice> = a.sets[other_ms as usize].iter().map(|g| g.fit(price, true)).collect();
                let obits: usize = other_choice.iter().map(|c| c.bits).sum();
                let odist = other_choice.iter().map(|c| c.distortion).sum();
                let other = Level { ms: other_ms, point: Point { level, bytes: obits.div_ceil(8), distortion: odist }, choice: other_choice };
                let cost = |l: &Level| l.point.distortion + price * 8.0 * l.point.bytes as f32;
                if cost(&other) < cost(&l) { other } else { l }
            })
            .collect()
    }

    /// Main data of a frame.
    fn write(&self, a: &Analysis, l: &Level, w: &mut BitWriter) {
        for (i, (c, g)) in l.choice.iter().zip(&a.sets[l.ms as usize]).enumerate() {
            let start = w.len();
            if g.layout.lsf {
                for (values, width) in lsf_partitions(c, g.layout.block) {
                    for &v in values {
                        w.put(v as u32, width);
                    }
                }
            } else {
                let [x, y] = SLEN[c.compress as usize].map(|x| x as u32);
                let (split, n) = if a.blocks[i / self.channels] == Block::Short { (18, 36) } else { (11, 21) };
                for (i, &s) in c.sf[..n].iter().enumerate() {
                    w.put(s as u32, if i < split { x } else { y });
                }
            }
            huffman::write(w, &g.neg, &c.ix, &c.coding, g.layout.regions);
            assert_eq!(w.len() - start, c.bits, "bit count");
        }
        w.align();
    }

    fn side_info(&self, blocks: [Block; 2], l: &Level, begin: usize, w: &mut BitWriter) {
        let channels = self.channels;
        let lsf = self.rate >= 3;
        if lsf {
            w.put(begin as u32, 8);
            w.put(0, channels as u32);
        } else {
            w.put(begin as u32, 9);
            w.put(0, if channels == 1 { 5 } else { 3 });
            // No scalefactors are shared between granules (scfsi). FFmpeg, and so Chrome, may lack the first granule
            // after a seek, and would decode the second with stale scalefactors: loud bursts.
            w.put(0, 4 * channels as u32);
        }
        for (block, choice) in blocks.into_iter().zip(l.choice.chunks_exact(channels)) {
            for c in choice {
                w.put(c.bits as u32, 12);
                w.put(c.coding.big_values as u32, 9);
                w.put(c.gain as u32, 8);
                if lsf {
                    let [a, b, x, y] = lsf_partitions(c, block).map(|(_, width)| width);
                    debug_assert!(a <= 4 && b <= 4 && x <= 3 && y <= 3);
                    w.put(16 * (5 * a + b) + 4 * x + y, 9);
                } else {
                    w.put(c.compress as u32, 4);
                }
                w.put((block != Block::Long) as u32, 1);
                if block == Block::Long {
                    c.coding.table.iter().for_each(|&t| w.put(t as u32, 5));
                    w.put(c.coding.region0 as u32, 4);
                    w.put(c.coding.region1 as u32, 3);
                } else {
                    w.put(block as u32, 2);
                    w.put(0, 1);
                    c.coding.table[..2].iter().for_each(|&t| w.put(t as u32, 5));
                    c.subblock.iter().for_each(|&s| w.put(s as u32, 3));
                }
                if !lsf {
                    w.put(c.preflag as u32, 1);
                }
                w.put(c.scale as u32, 1);
                w.put(c.coding.quad_table as u32, 1);
            }
        }
    }
}

/// How many of the threads pay for their start, when each gets at least `GRAIN` microseconds of work. Each of `n` tasks
/// takes about `each` microseconds: measured for MPEG-1 in stereo on an Apple M6. With a short window there is little
/// to share, and a thread for each core cost more than it gained.
fn worthwhile(threads: usize, n: usize, each: usize) -> usize {
    const GRAIN: usize = 100;
    threads.min(n * each / GRAIN).max(1)
}

/// Run `f` for 0..n on several threads; results in order.
#[cfg(feature = "std")]
fn parallel<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if threads <= 1 || n <= 1 {
        return (0..n).map(f).collect();
    }
    let next = core::sync::atomic::AtomicUsize::new(0);
    let mut parts: Vec<(usize, T)> = std::thread::scope(|s| {
        let run = || {
            let mut out = Vec::new();
            loop {
                let i = next.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                if i >= n {
                    return out;
                }
                out.push((i, f(i)));
            }
        };
        // Where the system gives no more threads, this one does their share: all take from the same queue.
        let handles: Vec<_> = (1..threads.min(n)).map_while(|_| std::thread::Builder::new().spawn_scoped(s, run).ok()).collect();
        let mut all = run();
        for h in handles {
            all.extend(h.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)));
        }
        all
    });
    parts.sort_unstable_by_key(|p| p.0);
    parts.into_iter().map(|p| p.1).collect()
}

#[cfg(not(feature = "std"))]
fn parallel<T: Send>(n: usize, _threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    (0..n).map(f).collect()
}

/// A frame can spend different amounts on its two granules and on each
/// channel. Reuse choices from the three nearest measured prices. They must
/// agree on stereo mode, and the byte boundary comes only after the last part.
/// Keep the indices until allocation is done, since each Choice owns 576 lines.
fn combinations(tried: &[Level], center: usize, points: &mut Vec<Point>) -> Vec<[usize; 4]> {
    let parts = tried[0].choice.len();
    let mut paths = Vec::with_capacity(tried.len());
    points.clear();
    for (i, level) in tried.iter().enumerate() {
        points.push(level.point);
        paths.push([i; 4]);
    }
    let mut near: Vec<_> = (0..tried.len()).filter(|&i| tried[i].point.level != LEVELS - 1).collect();
    near.sort_unstable_by_key(|&i| tried[i].point.level.abs_diff(center));
    near.truncate(3);
    if near.len() < 2 {
        return paths;
    }
    // Single-part frames (e.g. LSF mono) cannot form cross-part combinations.
    if parts > 1 {
        // At most 3^4 new points plus LEVELS originals. The allocator stores
        // its back pointers in bytes.
        for ms in [false, true] {
            if near.iter().filter(|&&i| tried[i].ms == ms).count() < 2 {
                continue;
            }
            let mut partial = vec![(0usize, 0.0f32, [0usize; 4])];
            let mut next = Vec::new();
            for k in 0..parts {
                next.clear();
                for &i in &near {
                    if tried[i].ms != ms {
                        continue;
                    }
                    let c = &tried[i].choice[k];
                    for &(bits, d, mut path) in &partial {
                        path[k] = i;
                        next.push((bits + c.bits, d + c.distortion, path));
                    }
                }
                // A cheaper prefix with no more distortion wins for every suffix.
                next.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
                let mut best = f32::INFINITY;
                next.retain(|&(_, d, _)| {
                    if d >= best {
                        return false;
                    }
                    best = d;
                    true
                });
                core::mem::swap(&mut partial, &mut next);
            }
            for (bits, distortion, path) in partial {
                let bytes = bits.div_ceil(8);
                if points.iter().any(|p| p.bytes <= bytes && p.distortion <= distortion) {
                    continue;
                }
                points.push(Point { level: tried[path[0]].point.level, bytes, distortion });
                paths.push(path);
            }
        }
    }
    // Prune dominated points to the exact Pareto frontier before `allocate()` runs (100% bit-exact DP result).
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_unstable_by(|&a, &b| points[a].bytes.cmp(&points[b].bytes).then(points[a].distortion.total_cmp(&points[b].distortion)));
    let mut kept_points = Vec::with_capacity(points.len());
    let mut kept_paths = Vec::with_capacity(paths.len());
    let mut best_d = f32::INFINITY;
    for idx in order {
        let p = points[idx];
        if p.distortion < best_d || !best_d.is_finite() && kept_points.is_empty() {
            best_d = p.distortion;
            kept_points.push(p);
            kept_paths.push(paths[idx]);
        }
    }
    *points = kept_points;
    kept_paths
}

#[derive(Default)]
struct AllocateScratch {
    from: Vec<u8>,
    full: Vec<usize>,
    clamps: Vec<(u16, u16)>,
    spans: Vec<(usize, usize, usize, f32, u32)>,
}

/// Choose a point per frame: least total distortion with the reservoir never overdrawn.
/// `held`: bytes in the reservoir before the first frame.
fn allocate(frames: &[Vec<Point>], capacity: &[usize], held: usize, reservoir: usize, scratch: &mut AllocateScratch) -> Vec<usize> {
    let states = reservoir + 1;
    debug_assert!(states <= RESERVOIR + 1);
    let mut cost_buf = [f32::INFINITY; RESERVOIR + 1];
    let mut next_buf = [f32::INFINITY; RESERVOIR + 1];
    let (mut cost, mut next) = (&mut cost_buf[..states], &mut next_buf[..states]);
    cost[held] = 0.0;
    let mut active_lo = held;
    let mut active_hi = held;
    let need_from = states * frames.len();
    if scratch.from.len() < need_from {
        scratch.from.resize(need_from, 0);
    }
    let from = &mut scratch.from[..need_from];
    scratch.full.clear();
    scratch.full.reserve(frames.len().saturating_sub(scratch.full.capacity()));
    let full = &mut scratch.full;
    let mut pick = [0u32; RESERVOIR + 1];
    let clamps = &mut scratch.clamps;
    let spans = &mut scratch.spans;
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn update_span(cost: &[f32], next: &mut [f32], pick: &mut [u32], r_off: usize, to_lo: usize, to_hi: usize, dist: f32, idx: u32) {
        let len = to_hi - to_lo;
        let cs = &cost[r_off..r_off + len];
        let ns = &mut next[to_lo..to_hi];
        let ps = &mut pick[to_lo..to_hi];
        for ((&c, nxt), pk) in cs.iter().zip(ns.iter_mut()).zip(ps.iter_mut()) {
            let old_n = *nxt;
            let old_p = *pk;
            let v = c + dist;
            let mask = 0u32.wrapping_sub((v < old_n) as u32);
            *nxt = f32::from_bits((v.to_bits() & mask) | (old_n.to_bits() & !mask));
            *pk = (idx & mask) | (old_p & !mask);
        }
    }
    for ((points, &cap), back) in frames.iter().zip(capacity).zip(from.chunks_exact_mut(states)) {
        next.fill(f32::INFINITY);
        clamps.clear();
        spans.clear();
        let mut next_lo = states;
        let mut next_hi = 0usize;
        for (i, p) in points.iter().enumerate() {
            if !p.distortion.is_finite() {
                continue;
            }
            let min_r = p.bytes.saturating_sub(cap);
            let r_start = active_lo.max(min_r);
            if r_start > active_hi {
                continue;
            }
            let to_start = r_start + cap - p.bytes;
            if to_start < reservoir {
                let n = (reservoir - to_start).min(active_hi - r_start + 1);
                let to_end = to_start + n;
                spans.push((r_start, to_start, to_end, p.distortion, i as u32));
                next_lo = next_lo.min(to_start);
                next_hi = next_hi.max(to_end - 1);
            }
            let clamp_start = r_start.max((reservoir + p.bytes).saturating_sub(cap));
            if clamp_start <= active_hi {
                clamps.push((clamp_start as u16, i as u16));
            }
        }
        // Batch 4 points at a time over their common overlapping `to` range (4x fewer next/pick loads & stores).
        let mut sp_chunks = spans.chunks_exact(4);
        for ch in &mut sp_chunks {
            let (r0, ts0, te0, d0, i0) = ch[0];
            let (r1, ts1, te1, d1, i1) = ch[1];
            let (r2, ts2, te2, d2, i2) = ch[2];
            let (r3, ts3, te3, d3, i3) = ch[3];
            let ov_lo = ts0.max(ts1).max(ts2).max(ts3);
            let ov_hi = te0.min(te1).min(te2).min(te3);
            if ov_lo + 8 <= ov_hi {
                for &(rs, ts, te, d, idx) in ch {
                    if ts < ov_lo {
                        update_span(cost, next, &mut pick, rs, ts, ov_lo, d, idx);
                    }
                    if ov_hi < te {
                        update_span(cost, next, &mut pick, rs + (ov_hi - ts), ov_hi, te, d, idx);
                    }
                }
                let len = ov_hi - ov_lo;
                let c0 = &cost[r0 + (ov_lo - ts0)..r0 + (ov_lo - ts0) + len];
                let c1 = &cost[r1 + (ov_lo - ts1)..r1 + (ov_lo - ts1) + len];
                let c2 = &cost[r2 + (ov_lo - ts2)..r2 + (ov_lo - ts2) + len];
                let c3 = &cost[r3 + (ov_lo - ts3)..r3 + (ov_lo - ts3) + len];
                let ns = &mut next[ov_lo..ov_hi];
                let ps = &mut pick[ov_lo..ov_hi];
                for (((((&a0, &a1), &a2), &a3), nxt), pk) in c0.iter().zip(c1).zip(c2).zip(c3).zip(ns.iter_mut()).zip(ps.iter_mut()) {
                    let mut bn = *nxt;
                    let mut bp = *pk;
                    let v0 = a0 + d0;
                    let m0 = 0u32.wrapping_sub((v0 < bn) as u32);
                    bn = f32::from_bits((v0.to_bits() & m0) | (bn.to_bits() & !m0));
                    bp = (i0 & m0) | (bp & !m0);
                    let v1 = a1 + d1;
                    let m1 = 0u32.wrapping_sub((v1 < bn) as u32);
                    bn = f32::from_bits((v1.to_bits() & m1) | (bn.to_bits() & !m1));
                    bp = (i1 & m1) | (bp & !m1);
                    let v2 = a2 + d2;
                    let m2 = 0u32.wrapping_sub((v2 < bn) as u32);
                    bn = f32::from_bits((v2.to_bits() & m2) | (bn.to_bits() & !m2));
                    bp = (i2 & m2) | (bp & !m2);
                    let v3 = a3 + d3;
                    let m3 = 0u32.wrapping_sub((v3 < bn) as u32);
                    *nxt = f32::from_bits((v3.to_bits() & m3) | (bn.to_bits() & !m3));
                    *pk = (i3 & m3) | (bp & !m3);
                }
            } else {
                for &(rs, ts, te, d, idx) in ch {
                    update_span(cost, next, &mut pick, rs, ts, te, d, idx);
                }
            }
        }
        for &(rs, ts, te, d, idx) in sp_chunks.remainder() {
            update_span(cost, next, &mut pick, rs, ts, te, d, idx);
        }
        let mut top = 0;
        if !clamps.is_empty() {
            clamps.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut cursor = active_hi + 1;
            let mut smin = f32::INFINITY;
            let mut best_val = f32::INFINITY;
            let mut best_i = usize::MAX;
            let mut best_clamp = 0usize;
            let mut best_smin = f32::INFINITY;
            for &(cs_u16, idx_u16) in clamps.iter() {
                let cs = cs_u16 as usize;
                if cs < cursor {
                    let seg_min = cost[cs..cursor].iter().copied().fold(f32::INFINITY, f32::min);
                    if seg_min < smin {
                        smin = seg_min;
                    }
                    cursor = cs;
                }
                let idx = idx_u16 as usize;
                let cand = smin + points[idx].distortion;
                if cand < best_val || (cand == best_val && idx < best_i) {
                    best_val = cand;
                    best_i = idx;
                    best_clamp = cs;
                    best_smin = smin;
                }
            }
            if best_val < next[reservoir] {
                next[reservoir] = best_val;
                pick[reservoir] = best_i as u32;
                top = best_clamp + cost[best_clamp..=active_hi].iter().position(|&c| c == best_smin).unwrap_or(0);
                next_lo = next_lo.min(reservoir);
                next_hi = reservoir;
            }
        }
        for (b, &p) in back[next_lo..=next_hi].iter_mut().zip(&pick[next_lo..=next_hi]) {
            *b = p as u8;
        }
        full.push(top);
        // keep the sums small
        let slice = &mut next[next_lo..=next_hi];
        let least = slice.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(least.is_finite(), "no level fits");
        slice.iter_mut().for_each(|c| *c -= least);
        core::mem::swap(&mut cost, &mut next);
        active_lo = next_lo;
        active_hi = next_hi;
    }
    let mut r = (0..states).min_by(|&a, &b| cost[a].total_cmp(&cost[b])).unwrap_or(0);
    let mut out = vec![0; frames.len()];
    for f in (0..frames.len()).rev() {
        let i = from[f * states + r] as usize;
        out[f] = i;
        r = if r == reservoir { full[f] } else { r + frames[f][i].bytes - capacity[f] };
    }
    out
}

/// How many of a frame's parts (granules of a channel, `bits` long) to keep, when `spare` bits follow the last one.
///
/// libmpg123 reads up to 31 bits ahead. When that crosses the end of the frame it steps back too far, and
/// decodes garbage for the next part. So a part that has another behind it must end 32 bits before the end
/// of the frame. What gets dropped to ensure that is less than 32 bits long.
fn safe_parts(bits: &[usize], spare: usize) -> usize {
    let mut after = spare;
    let mut last = None; // first of the parts with data behind the current one
    let mut keep = bits.len();
    for (i, &n) in bits.iter().enumerate().rev().filter(|(_, n)| **n > 0) {
        if let Some(l) = last.filter(|_| after < 32) {
            keep = l;
        }
        after += n;
        last = Some(i);
    }
    keep
}

/// Zeros before the first sample in the history of the input.
const FRONT: usize = 4096;
/// Where the filterbank starts to read for granule 0, and the centre of the MDCT window of granule 0.
const BASE: usize = FRONT - 480 - 576;
const CENTRE: usize = BASE + 576 + 480 - 256 + 16;
/// Samples from there on that a frame needs before it can be analysed.
const NEED: usize = 1152 + model::SHORT_REACH.1;
/// Bytes that decoders buffer.
const BUFFER: usize = 1440;

/// The part of the input that is still needed. Positions count from the zeros in front of it, less what
/// `Encoder::advance` takes off to keep them small.
struct Input {
    pcm: Vec<Vec<f32>>,
    /// Position of the first sample held.
    start: usize,
}

impl Input {
    fn at(&self, channel: usize, position: usize, len: usize) -> &[f32] {
        &self.pcm[channel][position - self.start..][..len]
    }

    /// Position after the last sample.
    fn end(&self) -> usize {
        self.start + self.pcm[0].len()
    }

    fn forget(&mut self, position: usize) {
        let n = position.saturating_sub(self.start).min(self.pcm[0].len());
        self.pcm.iter_mut().for_each(|x| drop(x.drain(..n)));
        self.start += n;
    }
}

/// A Butterworth high-pass of the fourth order: two sections of the second, by the bilinear transform.
struct Highpass {
    /// Gain, and the feedback of one and two samples before.
    sections: [[f64; 3]; 2],
    state: [[[f64; 2]; 2]; 2],
}

impl Highpass {
    fn new(hz: f32, sample_rate: u32) -> Self {
        let w = 2.0 * core::f64::consts::PI * hz as f64 / sample_rate as f64;
        let (sin, cos) = (math::sin(w), math::cos(w));
        let sections = [1.0, 3.0].map(|k| {
            // the two pairs of poles lie at 22.5 and 67.5 degrees
            let alpha = sin * math::cos(k * core::f64::consts::PI / 8.0);
            [(1.0 + cos) / 2.0 / (1.0 + alpha), 2.0 * cos / (1.0 + alpha), (alpha - 1.0) / (1.0 + alpha)]
        });
        Highpass { sections, state: [[[0.0; 2]; 2]; 2] }
    }

    fn run(&mut self, channel: usize, x: &mut [f32]) {
        for ([gain, a, b], [s, t]) in self.sections.iter().zip(&mut self.state[channel]) {
            for v in x.iter_mut() {
                let input = *v as f64 * gain;
                let y = input + *s;
                // what rings on in silence must not end in numbers that are slow to compute with
                let audible = |z: f64| if z.abs() < 1e-30 { 0.0 } else { z };
                *s = audible(-2.0 * input + a * y + *t);
                *t = audible(input + b * y);
                *v = y as f32;
            }
        }
    }
}

/// Finds the price of a bit that gives an average bitrate.
#[derive(Clone)]
struct Average {
    /// Bits of main data per frame that are wanted, and the bits of a frame that are no main data.
    target: f32,
    head: f32,
    /// Main data that the smallest frame holds.
    least: f32,
    /// Expected bits of all frames so far at each level, and their number. Frames that need next to nothing
    /// count for less or not at all, see `weight`.
    need: [f32; LEVELS],
    frames: f32,
    /// Frames so far, as far as `SPAN` asks.
    seen: f32,
    /// Bits that the stream took beyond the target: whole frames, with headers and stuffing.
    debt: f32,
    /// Bits that frames really take, relative to what was expected.
    ratio: f32,
}

impl Average {
    /// Frames over which a debt is paid back.
    const SPAN: f32 = 1500.0;
    /// Frames that count in full, about half an hour; what is older fades. Sums over a whole stream would stop
    /// changing after some days, for lack of digits.
    const MEMORY: f32 = 65536.0;

    /// Bits saved up that may be spent later, as a part of the target over `SPAN`: four seconds' worth, which
    /// lifts the bitrate by a tenth at most. Without a limit a long silence paid for minutes far above the target.
    const CREDIT: f32 = 0.1;
    /// The least that is asked of a frame, relative to the target, however large the debt.
    const FLOOR: f32 = 0.3;

    /// `front`: bytes of a frame that are no main data; `smallest`: kbps of the smallest frame.
    fn new(kbps: u32, sample_rate: u32, front: usize, smallest: u32) -> Self {
        let head = front as f32 * 8.0;
        let factor = frame_factor(sample_rate);
        let target = kbps as f32 * (factor * 8) as f32 / sample_rate as f32 - head;
        let least = (factor * smallest / sample_rate) as f32 * 8.0 - head;
        Average { target, head, least, need: [0.0; LEVELS], frames: 0.0, seen: 0.0, debt: 0.0, ratio: 1.0 }
    }

    /// How much a frame counts. The price is the one at which the frames so far would have met the target
    /// together, so those that need less pay for others. But a frame whose data fits into the smallest frame even
    /// at the lowest price, as in silence, costs the same at any price. It has nothing to give and is left out;
    /// otherwise the sound after a minute of silence got the bitrate of two. From twice as many bits on a frame
    /// counts in full. The bits are those that a price can take away: the expected bits of silence are not zero.
    fn weight(&self, a: &Analysis) -> f32 {
        let bits = a.guess[a.lowest].bits - a.guess[LEVELS - 1].bits;
        (bits / self.least - 1.0).clamp(0.0, 1.0)
    }

    /// Adds a frame to sums of expected bits and of frames.
    fn add(&self, a: &Analysis, need: &mut [f32; LEVELS], frames: &mut f32) {
        let lo_bits = a.guess[a.lowest].bits;
        let w = self.weight(a);
        for (l, (n, g)) in need.iter_mut().zip(&a.guess).enumerate() {
            *n += w * if l < a.lowest { lo_bits } else { g.bits };
        }
        *frames += w;
    }

    /// The ratio of real to expected bits, when the chunk tells.
    fn fit(&mut self, bits: f32, expected: f32) {
        if expected >= 1.0 {
            self.ratio = (bits / expected).clamp(0.2, 2.0);
        }
    }

    /// Takes note of what frames took in the stream.
    fn book(&mut self, bits: f32, frames: usize) {
        let debt = self.debt + bits - (self.target + self.head) * frames as f32;
        // What is beyond these limits is forgotten. More debt than the floor answers to would only keep it there.
        let most = (1.0 - Self::FLOOR) * Self::SPAN * self.target;
        self.debt = debt.clamp(-Self::CREDIT * self.seen * self.target, most);
    }

    /// Takes note of the next frames.
    fn learn(&mut self, frames: &[Analysis]) {
        let (mut need, mut count) = (self.need, self.frames);
        for a in frames {
            self.add(a, &mut need, &mut count);
        }
        (self.need, self.frames) = (need, count);
        self.seen = (self.seen + frames.len() as f32).min(Self::SPAN);
        if self.frames > Self::MEMORY {
            let keep = Self::MEMORY / self.frames;
            self.need.iter_mut().for_each(|n| *n *= keep);
            self.frames = Self::MEMORY;
        }
    }

    /// The price for the frames noted last, given that those of `ahead` come next.
    fn price(&self, ahead: &[Analysis], prices: &[f32; LEVELS], lowest: usize) -> f32 {
        let (mut need, mut frames) = (self.need, self.frames);
        for a in ahead {
            self.add(a, &mut need, &mut frames);
        }
        let span = Self::SPAN.min(self.seen + ahead.len() as f32);
        let want = (self.target - self.debt / span).max(self.target * Self::FLOOR) * frames / self.ratio;
        // the bits fall as the prices rise
        let start = lowest.min(LEVELS - 3);
        let l = (start + need[start..LEVELS - 1].partition_point(|&n| n > want)).clamp(1, LEVELS - 2);
        let (a, b) = (need[l - 1].max(1.0).p_log2(), need[l].max(1.0).p_log2());
        let t = if a > b { ((a - want.max(1.0).p_log2()) / (a - b)).clamp(-3.0, 3.0) } else { 0.0 };
        prices[l - 1] * (prices[l] / prices[l - 1]).p_pow(t)
    }

    /// Bits that frames are expected to take at a price, by their weights.
    fn expect(&self, frames: &[Analysis], price: f32, prices: &[f32; LEVELS], step: usize) -> f32 {
        let l = prices.partition_point(|&p| p < price).clamp(1, LEVELS - 2);
        let t = (price / prices[l - 1]).p_log2() / (prices[l] / prices[l - 1]).p_log2();
        let bit_at = |a: &Analysis, idx: usize| a.guess[idx.max(a.lowest)].bits;
        let bits = |a: &Analysis| self.weight(a) * (bit_at(a, l - 1) + t * (bit_at(a, l) - bit_at(a, l - 1)));
        frames.iter().step_by(step).map(bits).sum::<f32>()
    }
}

/// What a finished stream leaves behind.
#[derive(Clone, Debug, Default)]
pub struct Summary {
    /// Replaces the start of the stream, byte for byte, where the output allows that: with it players know the
    /// length, find positions, and cut what the encoder added. Empty for a `Part`.
    pub header: Vec<u8>,
    /// Figures about the stream.
    pub stats: Stats,
}

/// A streaming encoder.
pub struct Encoder {
    mode: Mode,
    threads: usize,
    sample_rate: u32,
    rate: usize,
    side: usize,
    /// Bytes of a frame in front of the main data: header, checksum, side information.
    front: usize,
    options: Options,
    /// The bitrates that VBR and ABR may use.
    rates: &'static [u32],
    highpass: Option<Highpass>,
    /// Granule pairs decided together, and pairs looked at beyond those.
    chunk: usize,
    look: usize,
    shared: Shared,
    model: Model,
    listener: model::State,
    /// Short windows of the last granule that was analysed, and of the one after it.
    windows: Vec<Windows>,
    convert: Option<Resampler>,
    input: Input,
    /// Samples of the input, after conversion.
    samples: u64,
    average: Option<Average>,
    /// Bytes in the reservoir.
    held: usize,
    /// Bits that the guesses miss per frame.
    bias: f32,
    lowest: usize,
    /// True after ABR has converged on a non-silent chunk, enabling a tighter analysis window.
    abr_steady: bool,
    /// The next frame, and what is known about it and those behind it. Frames and positions in the input count from
    /// frame `origin` of the stream, which moves on by `turn` frames now and then: a 32-bit `usize` holds the samples
    /// of a day only.
    first: usize,
    origin: u64,
    turn: usize,
    ahead: Vec<Analysis>,
    psy: Vec<Frame>,
    surge: Vec<Surge>,
    before: [f32; 22],
    /// Main data that is not in a frame yet; headers of the frames that wait for it, with their room.
    data: Vec<u8>,
    heads: VecDeque<(Vec<u8>, usize)>,
    sizes: Sizes,
    /// Bytes of the audio frames so far.
    bytes: u64,
    crc: u16,
    stats: Stats,
    alloc_scratch: AllocateScratch,
    started: bool,
    /// Encodes a `Part`: frames of 1152 samples at the start that are only listened to, and the one that a `Part` ends before.
    part: bool,
    skip: usize,
    stop: Option<u64>,
    /// What `finish` returned.
    end: Option<Summary>,
}

impl Encoder {
    /// `sample_rate` is that of the input, one of `INPUT_RATES`; one or two channels.
    pub fn new(sample_rate: u32, channels: usize, s: &Settings) -> Result<Self, Error> {
        if !(1..=2).contains(&channels) {
            return Err(Error::Channels);
        }
        if !resample::RATES.contains(&sample_rate) {
            return Err(Error::SampleRate);
        }
        if matches!(s.mode, Mode::Vbr(q) if !(0.0..10.0).contains(&q)) {
            return Err(Error::Quality);
        }
        // bitrate for which everything is tuned
        let kbps = match s.mode {
            Mode::Cbr(kbps) | Mode::Abr(kbps) => kbps as f32,
            Mode::Vbr(q) => at_quality(&VBR_KBPS, q) * channels as f32 / 2.0,
        };
        let vbr = matches!(s.mode, Mode::Vbr(_));
        let input_rate = sample_rate;
        let sample_rate = s.output_rate.unwrap_or_else(|| {
            let default = output_rate(input_rate, channels, kbps, vbr);
            // Preserve every existing automatic MPEG-1 choice. Use the
            // source clock family for rates only available in LSF.
            if !vbr && kbps < 16.0 {
                // At 24 kHz and 8 kbps the stereo side information leaves
                // only three bytes for audio. Prefer larger frame payloads.
                8000
            } else if !vbr && (kbps < 32.0 || s.mode == Mode::Cbr(144)) {
                if input_rate < 32000 { input_rate } else { default / 2 }
            } else {
                default
            }
        });
        let rate = RATES.iter().position(|&r| r == sample_rate).ok_or(Error::SampleRate)?;
        let rates = bitrates(sample_rate);
        match s.mode {
            Mode::Cbr(k) if !rates.contains(&k) => return Err(Error::Bitrate),
            Mode::Abr(k) if !(rates[0]..=rates[13]).contains(&k) => return Err(Error::Bitrate),
            _ => {}
        }
        let kbps = match s.mode {
            Mode::Vbr(q) if rate >= 3 => {
                // one channel takes more than half of what two do
                let all = at_quality(if rate < 6 { &VBR_KBPS_2 } else { &VBR_KBPS_25 }, q) * if channels == 1 { 0.6 } else { 1.0 };
                all * sample_rate as f32 / 44100.0
            }
            _ => kbps,
        };
        let o = s.options;
        let side = side_bytes(sample_rate, channels);
        let front = 4 + side + if o.crc { 2 } else { 0 };
        let allowed = {
            let index = |k: Option<u32>, or: usize| k.map_or(Some(or), |k| rates.iter().position(|&r| r == k));
            match (index(o.min_kbps, 0), index(o.max_kbps, 13)) {
                _ if matches!(s.mode, Mode::Cbr(_)) => &rates[..],
                (Some(a), Some(b)) if a <= b => &rates[a..=b],
                _ => return Err(Error::Options),
            }
        };
        if matches!(s.mode, Mode::Abr(k) if !(allowed[0]..=allowed[allowed.len() - 1]).contains(&k)) {
            return Err(Error::Options);
        }
        let model = Model::new(rate, sample_rate as f32, channels, kbps, matches!(s.mode, Mode::Abr(_)));
        let mut tables = Tables::new(kbps, channels, rate, sample_rate as f32, vbr);
        if [o.lowpass, o.highpass].into_iter().flatten().any(|f| !(f > 0.0 && f.is_finite())) {
            return Err(Error::Options);
        }
        if let Some(f) = o.lowpass {
            tables.shape.lowpass = f.min(sample_rate as f32 * 0.5);
        }
        if o.highpass.is_some_and(|f| f >= tables.shape.lowpass) {
            return Err(Error::Options);
        }
        let treble = match s.mode {
            Mode::Vbr(q) if q < 2.0 && sample_rate > 32000 => Some(q),
            _ => None,
        };
        let base = match s.mode {
            Mode::Cbr(_) | Mode::Abr(_) => tables.base,
            Mode::Vbr(_) if tables.shape.vbr > 0.0 => tables.shape.vbr,
            // the bits that a lower sample rate saves go into quality
            Mode::Vbr(q) => {
                let prices = [&VBR_PRICES, &VBR_PRICES_2, &VBR_PRICES_25][rate / 3];
                let price = treble.map_or_else(|| at_quality(prices, q), treble_price);
                price * if rate < 3 && sample_rate < input_rate.min(44100) { 0.62 } else { 1.0 }
            }
        };
        let ceiling = treble.map(|q| math::db(treble_ceiling(q) - 104.0));
        let band_quiet = |a: usize, b: usize, scale: usize| {
            // Short bands can straddle the cutoff. Cap each line before taking the minimum.
            let threshold = |i: usize| {
                let line = i * scale + scale / 2;
                let power = quiet(line, sample_rate as f32);
                match ceiling {
                    Some(limit) if line * sample_rate as usize >= 15900 * 1152 => power.min(limit),
                    _ => power,
                }
            };
            (a..b).map(threshold).fold(f32::MAX, f32::min) * (b - a) as f32
        };
        let layouts = [Block::Long, Block::Start, Block::Short, Block::Stop].map(|b| Arc::new(Layout::new(b, rate, &tables.shape)));
        let bank = Filterbank::new();
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        let fb_tables = bank.gpu_tables();
        let shared = Shared {
            channels,
            stereo: s.options.stereo,
            bank,
            #[cfg(all(feature = "apple", target_vendor = "apple"))]
            fb_tables,
            layouts,
            quiet_long: SFB_LONG[rate].windows(2).map(|e| band_quiet(e[0], e[1], 1)).collect(),
            quiet_short: SFB_SHORT[rate].windows(2).map(|e| band_quiet(e[0], e[1], 3)).collect(),
            rate,
            hz: sample_rate as f32,
            hush: math::db(tables.shape.hush),
            tables: Arc::new(tables),
            short_to_long: core::array::from_fn(|b| {
                let line = (SFB_SHORT[rate][b] + SFB_SHORT[rate][b + 1]) * 3 / 2;
                SFB_LONG[rate].partition_point(|&e| e <= line) - 1
            }),
            prices: core::array::from_fn(|l| price(l, base)),
            vbr,
        };
        let average = match s.mode {
            Mode::Abr(kbps) => Some(Average::new(kbps, sample_rate, front, allowed[0])),
            _ => None,
        };
        let convert = (sample_rate != input_rate).then(|| Resampler::new(input_rate, sample_rate, channels));
        let (mut chunk, mut look) = if s.live { (LIVE_CHUNK, LIVE_AHEAD) } else { (CHUNK, AHEAD) };
        if rate >= 3 {
            // Keep the duration of the analysis window similar at lower rates.
            chunk = (chunk * sample_rate as usize).div_ceil(44100);
            look = (look * sample_rate as usize).div_ceil(44100);
        }
        // the bitrate at 44.1 kHz with as many bits per line
        let like = |kbps: u32| if rate < 3 { kbps } else { kbps * 44100 / sample_rate };
        let abr_ok = average.as_ref().is_some_and(|a| a.target > 2.5 * a.least);
        let mut e = Encoder {
            mode: s.mode,
            threads: s.threads.max(1),
            sample_rate,
            rate,
            side,
            front,
            options: o,
            rates: allowed,
            highpass: o.highpass.map(|f| Highpass::new(f, sample_rate)),
            chunk,
            look,
            shared,
            model,
            listener: Default::default(),
            windows: Vec::new(),
            convert,
            input: Input { pcm: vec![vec![0.0; FRONT + LEAD]; channels], start: 0 },
            samples: 0,
            average,
            held: 0,
            bias: 0.0,
            lowest: match s.mode {
                Mode::Cbr(kbps) => {
                    let per_ch = like(kbps) / channels as u32;
                    if per_ch <= 20 {
                        18
                    } else if per_ch <= 32 {
                        14
                    } else if per_ch <= 64 {
                        8
                    } else if per_ch <= 96 {
                        4
                    } else {
                        0
                    }
                }
                Mode::Abr(kbps) if abr_ok => {
                    let per_ch = like(kbps) / channels as u32;
                    if per_ch <= 32 {
                        12
                    } else if per_ch <= 64 {
                        8
                    } else if per_ch <= 96 {
                        4
                    } else {
                        0
                    }
                }
                _ => 0,
            },
            abr_steady: false,
            first: 0,
            origin: 0,
            // a whole number of periods of the padding
            turn: sample_rate as usize,
            ahead: Vec::new(),
            psy: Vec::new(),
            surge: Vec::new(),
            before: [0.0; 22],
            data: Vec::new(),
            heads: VecDeque::new(),
            sizes: Sizes::new(),
            bytes: 0,
            crc: 0,
            stats: Stats::default(),
            alloc_scratch: AllocateScratch::default(),
            started: false,
            part: false,
            skip: 0,
            stop: None,
            end: None,
        };
        if let Some(limit) = o.max_finish {
            e.hold_back(limit as usize)?;
        }
        Ok(e)
    }

    /// Makes the window so short that `finish` has at most `limit` bytes to write.
    fn hold_back(&mut self, limit: usize) -> Result<(), Error> {
        let least = match self.mode {
            Mode::Vbr(_) => 1,
            // an average needs frames as large as itself
            Mode::Abr(kbps) => self.rates.partition_point(|&k| k < kbps) + 1,
            Mode::Cbr(_) => self.rates.len(),
        };
        // Saving bits for later frames is worth more than the largest frames, which are rare.
        let w = [true, false].into_iter()
            .flat_map(|reservoir| (least..=self.rates.len()).rev().map(move |rates| (rates, reservoir)))
            .find_map(|(rates, reservoir)| self.window(limit, rates, reservoir))
            .ok_or(Error::Options)?;
        if w.rates < self.rates.len() {
            self.rates = &self.rates[..w.rates];
            self.options.max_kbps = self.rates.last().copied();
        }
        self.options.no_reservoir |= !w.reservoir;
        if w.pairs < self.chunk + self.look {
            // A price that is fixed needs no frames to look at. Otherwise anything from a third to 70% is about as good.
            self.look = if matches!(self.mode, Mode::Vbr(_)) { 0 } else { w.pairs / 2 };
            self.chunk = w.pairs - self.look;
        }
        Ok(())
    }

    /// The longest window that leaves at most `limit` bytes for the end if only the first `rates` bitrates are used. None
    /// if there is none.
    fn window(&self, limit: usize, rates: usize, reservoir: bool) -> Option<Window> {
        let planned = self.rate >= 3 && matches!(self.mode, Mode::Abr(_));
        // the sizes that frames can have, and what may be left in the reservoir behind each
        let sizes: Vec<(usize, usize)> = match &self.mode {
            Mode::Cbr(k) => core::slice::from_ref(k),
            _ => &self.rates[..rates],
        }
        .iter()
        .flat_map(|&k| {
            let rest = if reservoir { self.reservoir(if planned { 160 } else { k }) } else { 0 };
            let padded = (planned || matches!(self.mode, Mode::Cbr(_))) && frame_factor(self.sample_rate) * k % self.sample_rate != 0;
            [(self.size(k, false), rest), (self.size(k, padded), rest)]
        })
        .filter(|s| s.0 > self.front)
        .collect();
        let largest = sizes.iter().map(|s| s.0).max()?;
        // Frames wait for main data where the reservoir is not empty: one that lacks part of its data, and behind it
        // those that lack all of it. `behind[n]`: most bytes of frames with room for up to `n` bytes together.
        let most = sizes.iter().map(|s| s.1).max()?;
        let mut behind = vec![0; most.max(1)];
        for n in 1..behind.len() {
            let fits = sizes.iter().filter(|s| s.0 - self.front <= n);
            behind[n] = fits.map(|s| s.0 + behind[n + self.front - s.0]).max().unwrap_or(0);
        }
        let waiting = sizes.iter().filter(|s| s.1 > 0).map(|s| s.0 + behind[most - 1]).max().unwrap_or(0);
        // Frames that the input makes after `pairs` of the last call to `advance`. Input is left unused until it covers
        // `pairs`; then the rest of the resampler's comes out, and the delay of the stream.
        let tail = self.convert.as_ref().map_or(0, |c| c.tail());
        let frames = |pairs: usize| {
            let unused = self.input_needed(pairs) - 1 - (FRONT + LEAD);
            (unused + tail + DELAY + 1).div_ceil(1152 / self.frames_per_pair())
        };
        let fits = |pairs: usize| waiting + frames(pairs) * largest <= limit;
        // without any input there are the first frame and those of the delay
        let empty = self.info(false).len() + (DELAY + 1).div_ceil(1152 / self.frames_per_pair()) * largest;
        let pairs = (1..=self.chunk + self.look).take_while(|&n| fits(n)).last()?;
        (empty <= limit).then_some(Window { pairs, rates, reservoir })
    }

    /// An encoder for a part of a longer stream. The output rate must be that of the input.
    pub fn for_part(sample_rate: u32, channels: usize, s: &Settings, part: Part) -> Result<Self, Error> {
        let mut e = Self::new(sample_rate, channels, s)?;
        let whole = |at: u64| at % Part::STEP == 0;
        if e.convert.is_some() || !whole(part.start) || part.end.is_some_and(|end| !whole(end) || end <= part.start) {
            return Err(Error::Part);
        }
        // count as if everything before had been encoded
        let from = part.input_start() / Part::STEP;
        e.first = (from % e.turn as u64) as usize;
        e.origin = from - e.first as u64;
        e.input.start = 1152 * e.first;
        e.samples = part.input_start();
        e.skip = (part.start / Part::STEP - from) as usize;
        e.stop = part.end.map(|end| end / Part::STEP);
        e.part = true;
        e.started = true; // the first frame belongs to the whole stream
        Ok(e)
    }

    /// Channels of the input and of the stream.
    pub fn channels(&self) -> usize {
        self.shared.channels
    }

    /// Sample rate of the output.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Highest frequency in Hz that the stream holds: that of `Options::lowpass`, or the one chosen by the bitrate.
    pub fn lowpass(&self) -> f32 {
        self.shared.tables.shape.lowpass.min(self.sample_rate as f32 * 0.5)
    }

    /// Takes samples with a full scale of 1, one slice per channel, and appends finished frames to `out`.
    /// How the input is cut up does not matter. After `finish` this is an error, and nothing is written.
    pub fn push(&mut self, pcm: &[&[f32]], out: &mut Vec<u8>) -> Result<(), Error> {
        if self.end.is_some() {
            return Err(Error::Finished);
        }
        if pcm.len() != self.channels() || pcm.iter().any(|x| x.len() != pcm[0].len()) {
            return Err(Error::Channels);
        }
        self.push_with(pcm[0].len(), |ch, i| pcm[ch][i], out);
        Ok(())
    }

    /// The same for samples of all channels in turn.
    pub fn push_interleaved(&mut self, pcm: &[f32], out: &mut Vec<u8>) -> Result<(), Error> {
        let n = self.channels();
        if self.end.is_some() {
            return Err(Error::Finished);
        }
        if pcm.len() % n != 0 {
            return Err(Error::Channels);
        }
        self.push_with(pcm.len() / n, |ch, i| pcm[i * n + ch], out);
        Ok(())
    }

    fn push_with(&mut self, len: usize, get: impl Fn(usize, usize) -> f32, out: &mut Vec<u8>) {
        self.start(out);
        let mut from = 0;
        let step = match &self.convert {
            Some(c) => c.input_batch(1152 * self.chunk),
            None => 1152 * self.chunk,
        };
        while from < len {
            // in pieces, so that a long input is never held twice
            let mut to = len.min(from + step);
            if let Some(stop) = self.stop {
                // nothing beyond what the last frame looks at
                let most = self.input_needed((stop - self.origin) as usize);
                to = to.min(from + most.saturating_sub(self.input.end()));
                if to == from {
                    return;
                }
            }
            let before = self.input.end();
            for ch in 0..self.channels() {
                let x = (from..to).map(|i| {
                    let v = get(ch, i);
                    if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 }
                });
                match &mut self.convert {
                    Some(c) => c.take(ch, x),
                    None => self.input.pcm[ch].extend(x),
                }
            }
            if let Some(c) = &mut self.convert {
                c.run_threads(false, self.threads, &mut self.input.pcm);
            }
            self.filter(before);
            self.samples += (self.input.end() - before) as u64;
            from = to;
            if self.skip > 0 && self.input.end() >= self.input_needed(self.first + self.skip) {
                self.warm_up();
            }
            let most = self.chunk + self.look;
            while self.skip == 0
                && self.input.end() >= self.input_needed(self.first + most)
                && self.stop.is_none_or(|stop| stop - self.origin >= (self.first + most) as u64)
            {
                self.advance(most, false, out);
            }
        }
    }

    /// Filters the input from position `from` on, which is new.
    fn filter(&mut self, from: usize) {
        if let Some(h) = &mut self.highpass {
            for (ch, x) in self.input.pcm.iter_mut().enumerate() {
                h.run(ch, &mut x[from - self.input.start..]);
            }
        }
    }

    /// End of the input that the frames before frame `f` take.
    fn input_needed(&self, f: usize) -> usize {
        CENTRE + 1152 * (f - 1) + NEED
    }

    /// Listens to the frames before a part, which leaves the state of the model as if they had been encoded.
    fn warm_up(&mut self) {
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        let (psy, _) = self.listen(self.first, self.skip);
        #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
        let psy = self.listen(self.first, self.skip);
        self.shared.surges(&mut self.before, &psy);
        self.first += self.skip;
        self.skip = 0;
        self.forget();
    }

    /// Drops the input that no later frame reads.
    fn forget(&mut self) {
        // the short windows reach back furthest, but those of the granules before are kept
        self.input.forget((CENTRE + 1152 * self.first - model::LONG_REACH.0).min(BASE + 1152 * self.first));
    }

    /// Encodes what is left and ends the stream. Further calls write nothing and return the same again.
    pub fn finish(&mut self, out: &mut Vec<u8>) -> Summary {
        if let Some(end) = &self.end {
            return end.clone();
        }
        self.start(out);
        let before = self.input.end();
        if let Some(c) = &mut self.convert {
            c.run_threads(true, self.threads, &mut self.input.pcm);
            self.samples += (self.input.end() - before) as u64;
        }
        let frames = self.stop.unwrap_or_else(|| (self.samples + DELAY as u64 + 1).div_ceil(1152));
        // frames to come, the next one included
        let left = |e: &Self| frames.saturating_sub(e.origin + e.first as u64) as usize;
        let end = CENTRE + 1152 * (self.first + left(self)) + NEED;
        let more = end.saturating_sub(self.input.end());
        self.input.pcm.iter_mut().for_each(|x| x.resize(x.len() + more, 0.0));
        self.filter(before);
        if left(self) <= self.skip {
            // a part that starts behind the last frame of the stream: nothing to encode
            self.first += left(self);
            self.skip = 0;
        } else if self.skip > 0 {
            self.warm_up();
        }
        while left(self) > 0 {
            self.advance(left(self), true, out);
        }
        debug_assert!(self.heads.is_empty());
        let header = if self.part { Vec::new() } else { self.info(true) };
        let audio_samples = self.sizes.frames() as f64 * (1152 / self.frames_per_pair()) as f64;
        if audio_samples > 0.0 {
            self.stats.kbps = (self.bytes + header.len() as u64) as f64 * 8.0 * self.sample_rate as f64 / audio_samples / 1000.0;
        }
        let end = Summary { header, stats: self.stats };
        self.end = Some(end.clone());
        end
    }

    /// Writes a first frame that `Summary::header` may replace.
    fn start(&mut self, out: &mut Vec<u8>) {
        if !self.started {
            self.started = true;
            out.extend(self.info(false));
        }
    }

    fn info(&self, known: bool) -> Vec<u8> {
        let info = Info {
            // without a checksum, which players do not expect in this frame
            header: [0xff, self.header_byte() | 1, (self.rate as u8 % 3) << 2 | self.options.private as u8, self.mode_byte()],
            stereo: match self.options.stereo {
                _ if self.channels() == 1 => 0,
                Stereo::LeftRight => 1,
                Stereo::Dual => 2,
                Stereo::Joint => 3,
                Stereo::MidSide => 4,
            },
            cbr: match self.mode {
                Mode::Cbr(kbps) => Some(kbps),
                _ => None,
            },
            quality: match self.mode {
                Mode::Cbr(_) | Mode::Abr(_) => 100,
                Mode::Vbr(q) => 100 - 10 * math::round32(q.clamp(0.0, 9.0)) as u32,
            },
            abr: match self.mode {
                Mode::Abr(kbps) => Some(kbps),
                _ => None,
            },
            sample_rate: self.sample_rate,
            side: self.side,
            sizes: &self.sizes,
            audio: self.bytes,
            crc: self.crc,
            samples: self.samples,
            delay: DELAY,
            lowpass: self.shared.tables.shape.lowpass,
        };
        info.frame(bitrates(self.sample_rate), known)
    }

    fn header_byte(&self) -> u8 {
        [0xfb, 0xf3, 0xe3][self.rate / 3] - self.options.crc as u8
    }

    /// The last byte of a frame header, but for the use of mid/side.
    fn mode_byte(&self) -> u8 {
        let o = &self.options;
        let mode = match o.stereo {
            _ if self.channels() == 1 => 3,
            Stereo::Joint | Stereo::MidSide => 1,
            Stereo::LeftRight => 0,
            Stereo::Dual => 2,
        };
        let emphasis = match o.emphasis {
            Emphasis::None => 0,
            Emphasis::Us50_15 => 1,
            Emphasis::J17 => 3,
        };
        mode << 6 | (o.copyright as u8) << 3 | (!o.copy as u8) << 2 | emphasis
    }

    // The filterbank and psychoacoustic model always work on pairs
    // of granules. LSF packs each granule in its own physical frame.
    fn frames_per_pair(&self) -> usize {
        if self.rate >= 3 { 2 } else { 1 }
    }

    fn size(&self, kbps: u32, pad: bool) -> usize {
        (frame_factor(self.sample_rate) * kbps / self.sample_rate) as usize + pad as usize
    }

    /// Bytes for main data.
    fn room(&self, kbps: u32, pad: bool) -> usize {
        self.size(kbps, pad) - self.front
    }

    fn reservoir(&self, kbps: u32) -> usize {
        if self.options.no_reservoir {
            return 0;
        }
        let limit = if self.rate >= 3 { 255 } else { RESERVOIR };
        limit.min(BUFFER.saturating_sub(self.size(kbps, true)))
    }

    fn padding(&self, f: usize, planned: Option<u32>) -> bool {
        let kbps = match (self.mode, planned) {
            (Mode::Cbr(k), _) | (_, Some(k)) => k,
            _ => return false,
        };
        let (n, r) = ((frame_factor(self.sample_rate) * kbps % self.sample_rate) as u64, self.sample_rate as u64);
        (f as u64 + 1) * n / r > f as u64 * n / r
    }

    /// Runs the model on `n` frames from `f` on, the ones after those of the last call.
    /// On Apple targets, also launches async GPU `subbands_mdct` right after `blocks` are known so it overlaps with CPU FFTs.
    #[cfg(all(feature = "apple", target_vendor = "apple"))]
    fn listen(&mut self, f: usize, n: usize) -> (Vec<Frame>, Option<crate::apple::PendingSubbands>) {
        let (model, input, stereo) = (&self.model, &self.input, self.shared.channels == 2);
        let slice = |ch: usize, g: usize, reach: (usize, usize)| -> &[f32] {
            input.at(ch, CENTRE + 1152 * f + 576 * g - 576 - reach.0, reach.0 + reach.1)
        };
        let short_one = |g: usize, exact: bool, atk: bool, scratch: &mut PsyScratch| {
            model.short(slice(0, g, model::SHORT_REACH), stereo.then(|| slice(1, g, model::SHORT_REACH)), exact, atk, scratch)
        };
        // Step 1: detect attacks first (very cheap) so we know block types BEFORE running short masks.
        let mut attacks = Vec::with_capacity(2 * n + 2);
        let initial = self.windows.is_empty();
        if initial {
            // it is too late for the start block that a short block here would need
            attacks.push(false);
            attacks.push(false);
        } else {
            attacks.push(self.windows[0].attack);
            attacks.push(self.windows[1].attack);
        }
        for i in 0..2 * n {
            attacks.push(model.detect_attack(
                slice(0, i + 2, model::SHORT_REACH),
                stereo.then(|| slice(1, i + 2, model::SHORT_REACH)),
            ));
        }
        // Step 2: compute block types for all `n` frames.
        let blocks: Vec<[Block; 2]> = (0..n)
            .map(|i| [1, 2].map(|k| model.block(&mut self.listener, attacks[2 * i + k], attacks[2 * i + k + 1])))
            .collect();
        // Launch GPU subbands + MDCT asynchronously right now so it runs in parallel with CPU short() + long power_into().
        // With a largest bitrate many prices are tried for each frame; that takes the curves that only the CPU keeps.
        let pending_fb = if n >= 16 && self.rate < 3 && self.options.max_kbps.is_none() {
            let n_out_gr = 2 * n;
            let n_gr = n_out_gr + 1;
            let pcm_stride = n_gr * LINES + 480;
            let pcm0 = input.at(0, BASE + 2 * f * LINES, pcm_stride);
            let pcm1 = stereo.then(|| input.at(1, BASE + 2 * f * LINES, pcm_stride));
            let blocks_u8: Vec<u8> = blocks.iter().flat_map(|b| b.iter().map(|&x| x as u8)).collect();
            let cut = self.shared.tables.shape.lowpass * 2.0 / self.shared.hz;
            let max_long = ((cut * 576.0) as usize).min(LINES);
            let max_short = ((cut * 192.0) as usize * 3).min(LINES);
            crate::apple::subbands_mdct_begin(pcm0, pcm1, &self.shared.fb_tables, &blocks_u8, n_gr, n_out_gr, max_long, max_short)
        } else {
            None
        };
        // Mark which granules in `0..2*n + 2` need exact short masks (only neighbors of Block::Short + chunk tail carryover).
        let mut need_exact = vec![false; 2 * n + 2];
        for (i, b) in blocks.iter().enumerate() {
            for (k, &blk) in b.iter().enumerate() {
                if blk == Block::Short {
                    let g = 2 * i + k;
                    need_exact[g] = true;
                    need_exact[g + 1] = true;
                    need_exact[g + 2] = true;
                }
            }
        }
        need_exact[2 * n] = true;
        need_exact[2 * n + 1] = true;

        if initial {
            let mut scratch = PsyScratch::default();
            self.windows.push(short_one(0, need_exact[0], false, &mut scratch));
            self.windows.push(short_one(1, need_exact[1], false, &mut scratch));
        }
        if self.threads <= 1 {
            let mut scratch = PsyScratch::default();
            for i in 0..2 * n {
                self.windows.push(short_one(i + 2, need_exact[i + 2], attacks[i + 2], &mut scratch));
            }
        } else {
            self.windows.extend(parallel(2 * n, self.threads, |i| {
                let mut scratch = PsyScratch::default();
                short_one(i + 2, need_exact[i + 2], attacks[i + 2], &mut scratch)
            }));
        }
        let w = &self.windows;
        let gpu_granules = if n >= 16 {
            let need_short: Vec<bool> = (0..2 * n).map(|i| blocks[i / 2][i % 2] == Block::Short).collect();
            model.granules_batch_gpu(
                2 * n,
                |i| (slice(0, i + 1, model::LONG_REACH), stereo.then(|| slice(1, i + 1, model::LONG_REACH))),
                w,
                &need_short,
            )
        } else {
            None
        };
        let mut granules = if let Some(v) = gpu_granules {
            v.into_iter()
        } else if self.threads <= 1 {
            let mut scratch = PsyScratch::default();
            (0..2 * n)
                .map(|i| {
                    model.granule(
                        slice(0, i + 1, model::LONG_REACH),
                        stereo.then(|| slice(1, i + 1, model::LONG_REACH)),
                        [&w[i], &w[i + 1], &w[i + 2]],
                        blocks[i / 2][i % 2] == Block::Short,
                        &mut scratch,
                    )
                })
                .collect::<Vec<_>>()
                .into_iter()
        } else {
            parallel(2 * n, self.threads, |i| {
                let mut scratch = PsyScratch::default();
                model.granule(
                    slice(0, i + 1, model::LONG_REACH),
                    stereo.then(|| slice(1, i + 1, model::LONG_REACH)),
                    [&w[i], &w[i + 1], &w[i + 2]],
                    blocks[i / 2][i % 2] == Block::Short,
                    &mut scratch,
                )
            })
            .into_iter()
        };
        let frames = (0..n)
            .map(|i| {
                let gr = [granules.next().unwrap(), granules.next().unwrap()];
                let quiet = model.quiet(&mut self.listener, gr[0].loud.max(gr[1].loud));
                Frame { gr, blocks: blocks[i], quiet }
            })
            .collect();
        self.windows.drain(..2 * n);
        (frames, pending_fb)
    }

    #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
    fn listen(&mut self, f: usize, n: usize) -> Vec<Frame> {
        let (model, input, stereo) = (&self.model, &self.input, self.shared.channels == 2);
        let slice = |ch: usize, g: usize, reach: (usize, usize)| -> &[f32] {
            input.at(ch, CENTRE + 1152 * f + 576 * g - 576 - reach.0, reach.0 + reach.1)
        };
        let short_one = |g: usize, exact: bool, atk: bool, scratch: &mut PsyScratch| {
            model.short(slice(0, g, model::SHORT_REACH), stereo.then(|| slice(1, g, model::SHORT_REACH)), exact, atk, scratch)
        };
        let mut attacks = Vec::with_capacity(2 * n + 2);
        let initial = self.windows.is_empty();
        if initial {
            attacks.push(false);
            attacks.push(false);
        } else {
            attacks.push(self.windows[0].attack);
            attacks.push(self.windows[1].attack);
        }
        for i in 0..2 * n {
            attacks.push(model.detect_attack(
                slice(0, i + 2, model::SHORT_REACH),
                stereo.then(|| slice(1, i + 2, model::SHORT_REACH)),
            ));
        }
        let blocks: Vec<[Block; 2]> = (0..n)
            .map(|i| [1, 2].map(|k| model.block(&mut self.listener, attacks[2 * i + k], attacks[2 * i + k + 1])))
            .collect();
        let mut need_exact = vec![false; 2 * n + 2];
        for (i, b) in blocks.iter().enumerate() {
            for (k, &blk) in b.iter().enumerate() {
                if blk == Block::Short {
                    let g = 2 * i + k;
                    need_exact[g] = true;
                    need_exact[g + 1] = true;
                    need_exact[g + 2] = true;
                }
            }
        }
        need_exact[2 * n] = true;
        need_exact[2 * n + 1] = true;

        if initial {
            let mut scratch = PsyScratch::default();
            self.windows.push(short_one(0, need_exact[0], false, &mut scratch));
            self.windows.push(short_one(1, need_exact[1], false, &mut scratch));
        }
        let threads = worthwhile(self.threads, 2 * n, 3);
        if threads <= 1 {
            let mut scratch = PsyScratch::default();
            for i in 0..2 * n {
                self.windows.push(short_one(i + 2, need_exact[i + 2], attacks[i + 2], &mut scratch));
            }
        } else {
            self.windows.extend(parallel(2 * n, threads, |i| {
                let mut scratch = PsyScratch::default();
                short_one(i + 2, need_exact[i + 2], attacks[i + 2], &mut scratch)
            }));
        }
        let w = &self.windows;
        let threads = worthwhile(self.threads, 2 * n, 7);
        let mut granules = if threads <= 1 {
            let mut scratch = PsyScratch::default();
            (0..2 * n)
                .map(|i| {
                    model.granule(
                        slice(0, i + 1, model::LONG_REACH),
                        stereo.then(|| slice(1, i + 1, model::LONG_REACH)),
                        [&w[i], &w[i + 1], &w[i + 2]],
                        blocks[i / 2][i % 2] == Block::Short,
                        &mut scratch,
                    )
                })
                .collect::<Vec<_>>()
                .into_iter()
        } else {
            parallel(2 * n, threads, |i| {
                let mut scratch = PsyScratch::default();
                model.granule(
                    slice(0, i + 1, model::LONG_REACH),
                    stereo.then(|| slice(1, i + 1, model::LONG_REACH)),
                    [&w[i], &w[i + 1], &w[i + 2]],
                    blocks[i / 2][i % 2] == Block::Short,
                    &mut scratch,
                )
            })
            .into_iter()
        };
        let frames = (0..n)
            .map(|i| {
                let gr = [granules.next().unwrap(), granules.next().unwrap()];
                let quiet = model.quiet(&mut self.listener, gr[0].loud.max(gr[1].loud));
                Frame { gr, blocks: blocks[i], quiet }
            })
            .collect();
        self.windows.drain(..2 * n);
        frames
    }

    /// Encodes one chunk. `left`: frames that the input covers.
    fn advance(&mut self, left: usize, last: bool, out: &mut Vec<u8>) {
        let first = self.first;
        let known = (self.chunk + self.look).min(left);
        let chunk = self.chunk.min(left);
        let per_pair = self.frames_per_pair();
        let have = self.ahead.len() / per_pair;
        #[cfg(all(feature = "apple", target_vendor = "apple"))]
        let (psy, pending_fb) = self.listen(first + have, known - have);
        #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
        let psy = self.listen(first + have, known - have);
        let surges = self.shared.surges(&mut self.before, &psy);
        let (shared, input, lowest) = (&self.shared, &self.input, self.lowest);
        if !psy.is_empty() {
            let n_gr = 2 * psy.len() + 1;
            let f0 = first + have;
            let channels = shared.channels;
            #[cfg(all(feature = "apple", target_vendor = "apple"))]
            let used_gpu = if let Some(pending) = pending_fb {
                let frame_stride = 2 * channels * LINES;
                let floor = shared.prices[lowest] * shared.tables.shape.refine;
                let hi_price = (!shared.vbr).then(|| shared.prices[(lowest + 14).min(LEVELS - 2)]);
                let cbr_prices = (!shared.vbr).then_some((&shared.prices, lowest));
                let n_frames = psy.len();
                if n_frames >= 32 {
                    let mid = n_frames / 2;
                    let launched = pending.wait_with(|lines_out| {
                        let mut prep0: Vec<_> = (0..mid)
                            .map(|i| shared.analyze_prep_from_lines(&lines_out[i * frame_stride..(i + 1) * frame_stride], &psy[i], &surges[i]))
                            .collect();
                        let mut gr0: Vec<&mut Granule> = Vec::with_capacity(mid * 2 * channels);
                        let mut tp0: Vec<Option<f32>> = Vec::with_capacity(mid * 2 * channels);
                        for (sets, _, keep, vp) in &mut prep0 {
                            for (set, &k) in sets.iter_mut().zip(keep.iter()) {
                                if k {
                                    for g in set.iter_mut() {
                                        gr0.push(g);
                                        tp0.push(*vp);
                                    }
                                }
                            }
                        }
                        let pend0 = Granule::measure_batch_gpu_begin(0, &mut gr0, floor, &tp0, hi_price, cbr_prices)?;
                        drop(gr0);

                        // Prep half 1 on CPU while GPU processes half 0!
                        let mut prep1: Vec<_> = (mid..n_frames)
                            .map(|i| shared.analyze_prep_from_lines(&lines_out[i * frame_stride..(i + 1) * frame_stride], &psy[i], &surges[i]))
                            .collect();
                        let mut gr1: Vec<&mut Granule> = Vec::with_capacity((n_frames - mid) * 2 * channels);
                        let mut tp1: Vec<Option<f32>> = Vec::with_capacity((n_frames - mid) * 2 * channels);
                        for (sets, _, keep, vp) in &mut prep1 {
                            for (set, &k) in sets.iter_mut().zip(keep.iter()) {
                                if k {
                                    for g in set.iter_mut() {
                                        gr1.push(g);
                                        tp1.push(*vp);
                                    }
                                }
                            }
                        }
                        let pend1 = Granule::measure_batch_gpu_begin(1, &mut gr1, floor, &tp1, hi_price, cbr_prices)?;
                        drop(gr1);
                        Some((prep0, pend0, prep1, pend1))
                    });
                    if let Some((mut prep0, pend0, mut prep1, pend1)) = launched {
                        // Finish half 0 (unpack + lift_curve + analyze_finish) while GPU processes half 1!
                        {
                            let mut gr0: Vec<&mut Granule> = Vec::with_capacity(mid * 2 * channels);
                            for (sets, _, keep, _) in &mut prep0 {
                                for (set, &k) in sets.iter_mut().zip(keep.iter()) {
                                    if k {
                                        for g in set.iter_mut() {
                                            gr0.push(g);
                                        }
                                    }
                                }
                            }
                            pend0.finish(&mut gr0);
                        }
                        self.ahead.extend(
                            prep0.into_iter().map(|(sets, blocks, keep, vp)| shared.analyze_finish(sets, blocks, keep, vp, lowest)),
                        );
                        {
                            let mut gr1: Vec<&mut Granule> = Vec::with_capacity((n_frames - mid) * 2 * channels);
                            for (sets, _, keep, _) in &mut prep1 {
                                for (set, &k) in sets.iter_mut().zip(keep.iter()) {
                                    if k {
                                        for g in set.iter_mut() {
                                            gr1.push(g);
                                        }
                                    }
                                }
                            }
                            pend1.finish(&mut gr1);
                        }
                        self.ahead.extend(
                            prep1.into_iter().map(|(sets, blocks, keep, vp)| shared.analyze_finish(sets, blocks, keep, vp, lowest)),
                        );
                        true
                    } else {
                        false
                    }
                } else {
                    let mut prepped = pending.wait_with(|lines_out| {
                        (0..n_frames)
                            .map(|i| shared.analyze_prep_from_lines(&lines_out[i * frame_stride..(i + 1) * frame_stride], &psy[i], &surges[i]))
                            .collect::<Vec<_>>()
                    });
                    let mut gr_ptrs: Vec<&mut Granule> = Vec::with_capacity(n_frames * 2 * channels);
                    let mut tp_list: Vec<Option<f32>> = Vec::with_capacity(n_frames * 2 * channels);
                    for (sets, _, keep, vp) in &mut prepped {
                        for (set, &k) in sets.iter_mut().zip(keep.iter()) {
                            if k {
                                for g in set.iter_mut() {
                                    gr_ptrs.push(g);
                                    tp_list.push(*vp);
                                }
                            }
                        }
                    }
                    if Granule::measure_batch_gpu(&mut gr_ptrs, floor, &tp_list, hi_price, cbr_prices) {
                        drop(gr_ptrs);
                        self.ahead.extend(
                            prepped
                                .into_iter()
                                .map(|(sets, blocks, keep, vp)| shared.analyze_finish(sets, blocks, keep, vp, lowest)),
                        );
                        true
                    } else {
                        false
                    }
                }
            } else {
                false
            };
            #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
            let used_gpu = false;
            if !used_gpu {
                let subbands: Vec<Vec<Subbands>> = (0..channels)
                    .map(|ch| {
                        parallel(n_gr, worthwhile(self.threads, n_gr, 1), |g| {
                            let mut s = [[0.0f32; 18]; 32];
                            shared.bank.subbands(input.at(ch, BASE + (2 * f0 + g) * LINES, LINES + 480), &mut s);
                            s
                        })
                    })
                    .collect();
                let search = if matches!(self.mode, Mode::Cbr(_)) {
                    (10, 0.75)
                } else {
                    (if self.abr_steady { 8 } else { 14 }, shared.tables.shape.refine)
                };
                self.ahead.extend(parallel(psy.len() * per_pair, worthwhile(self.threads, psy.len(), 40), |frame| {
                    let (i, first) = (frame / per_pair, frame % per_pair);
                    let sb0 = &subbands[0][2 * i..2 * i + 3];
                    if channels == 2 {
                        shared.analyze(&[sb0, &subbands[1][2 * i..2 * i + 3]], &psy[i], &surges[i], first, lowest, search)
                    } else {
                        shared.analyze(&[sb0], &psy[i], &surges[i], first, lowest, search)
                    }
                }));
            }
        }
        self.psy.extend(psy);
        self.surge.extend(surges);

        let pairs = chunk;
        // Discard an unneeded second granule only at end of stream.
        let trim = usize::from(per_pair == 2 && last && pairs == left && self.stop.is_none() && (self.samples + DELAY as u64 + 1).div_ceil(576) % 2 != 0);
        let (chunk, known) = (chunk * per_pair - trim, known * per_pair - trim);
        self.ahead.truncate(known);
        let plan = match self.mode {
            Mode::Abr(_) if per_pair == 2 => self.lsf_rates(chunk, known),
            _ => Vec::new(),
        };
        let mut levels = match self.mode {
            Mode::Cbr(kbps) => self.constant(kbps, chunk, known, &[]),
            Mode::Abr(_) if per_pair == 2 => self.constant(160, chunk, known, &plan),
            _ => self.variable(chunk, known),
        };
        let mut bodies = parallel(chunk, worthwhile(self.threads, chunk, 1), |i| {
            let mut w = BitWriter::with_capacity(levels[i].point.bytes + 8);
            self.shared.write(&self.ahead[i], &levels[i], &mut w);
            w.bytes
        });
        let mut bytes = 0;
        for (i, (body, l)) in bodies.iter_mut().zip(&mut levels).enumerate() {
            bytes += self.place(i, body, l, plan.get(i).copied());
        }
        if let Some(a) = &mut self.average {
            if per_pair == 2 {
                // Carry both over- and underspend from rounding to whole slots.
                a.debt += bytes as f32 * 8.0 - (a.target + a.head) * chunk as f32;
            } else {
                a.book(bytes as f32 * 8.0, chunk);
            }
        }
        self.first += pairs;
        if last && pairs == left {
            self.data.resize(self.data.len() + self.held, 0);
        }
        // frames whose main data is complete
        let mut used = 0;
        let from = out.len();
        while let Some((_, n)) = self.heads.front().filter(|h| used + h.1 <= self.data.len()) {
            let n = *n;
            let head = self.heads.pop_front().unwrap().0;
            self.sizes.push(head.len() + n);
            out.extend(head);
            out.extend(&self.data[used..used + n]);
            used += n;
        }
        self.crc = crate::info::crc16(self.crc, &out[from..]);
        self.bytes += (out.len() - from) as u64;
        self.data.drain(..used);
        self.ahead.drain(..chunk);
        self.psy.drain(..pairs);
        self.surge.drain(..pairs);
        self.forget();
        // The padding of the frames repeats after `turn` of them, so they may count from there.
        if self.first >= 2 * self.turn && self.input.start >= 1152 * self.turn {
            self.first -= self.turn;
            self.origin += self.turn as u64;
            self.input.start -= 1152 * self.turn;
        }
    }

    /// Puts the main data of frame `i` of the chunk into the stream, and queues its header. Returns the size of
    /// the frame.
    fn place(&mut self, i: usize, body: &mut Vec<u8>, l: &mut Level, planned: Option<u32>) -> usize {
        let held = self.held;
        let pad = self.padding(self.first * self.frames_per_pair() + i, planned);
        let kbps = match (self.mode, planned) {
            (Mode::Cbr(kbps), _) | (_, Some(kbps)) => kbps,
            _ => {
                let fits = |&&k: &&u32| self.size(k, false) > self.front && held + self.room(k, false) >= body.len();
                *self.rates.iter().find(fits).expect("frame fits the maximum rate")
            }
        };
        let room = self.room(kbps, pad);
        let bits: Vec<usize> = l.choice.iter().map(|c| c.bits).collect();
        let keep = safe_parts(&bits, (held + room) * 8 - bits.iter().sum::<usize>());
        if keep < bits.len() {
            for (c, g) in l.choice.iter_mut().zip(&self.ahead[i].sets[l.ms as usize]).skip(keep) {
                *c = g.nothing();
            }
            let mut w = BitWriter::default();
            self.shared.write(&self.ahead[i], l, &mut w);
            *body = w.bytes;
        }
        let blocks = self.ahead[i].blocks;
        let mut w = BitWriter::default();
        w.put(0xff00 | self.header_byte() as u32, 16);
        w.put(bitrates(self.sample_rate).iter().position(|&k| k == kbps).unwrap() as u32 + 1, 4);
        w.put(self.rate as u32 % 3, 2);
        w.put((pad as u32) << 1 | self.options.private as u32, 2);
        let ms = l.ms && self.channels() == 2;
        w.put(self.mode_byte() as u32 | (ms as u32) << 5, 8);
        self.shared.side_info(blocks, l, held, &mut w);
        w.align();
        if self.options.crc {
            let sum = crate::info::frame_crc(&w.bytes[2..]).to_be_bytes();
            w.bytes.splice(4..4, sum);
        }
        debug_assert_eq!(w.bytes.len(), self.front);
        self.heads.push_back((w.bytes, room));
        let left = held + room - body.len();
        self.held = left.min(self.reservoir(if planned.is_some() { 160 } else { kbps }));
        body.resize(body.len() + left - self.held, 0);
        self.data.append(body);
        // these stop rather than start over after years on a 32-bit target
        self.stats.frames = self.stats.frames.saturating_add(1);
        self.stats.ms_frames = self.stats.ms_frames.saturating_add(l.ms as usize);
        self.stats.distortion += l.point.distortion as f64;
        self.stats.short_granules = self.stats.short_granules.saturating_add(blocks[..2 / self.frames_per_pair()].iter().filter(|&&b| b == Block::Short).count());
        self.front + room
    }

    /// Levels of the chunk at a constant price, with an average bitrate or a quality in mind.
    fn variable(&mut self, chunk: usize, known: usize) -> Vec<Level> {
        let most = self.room(self.rates[self.rates.len() - 1], false);
        let limited = self.options.max_kbps.is_some();
        // the price of a frame with short blocks differs
        let of_frame = |shared: &Shared, a: &Analysis, price: f32| {
            price * shared.tables.shape.vbr_short.p_pow(0.5 * a.blocks.iter().filter(|&&b| b == Block::Short).count() as f32)
        };
        if self.average.is_none() {
            let price = self.shared.prices[0];
            if limited {
                let (shared, ahead) = (&self.shared, &self.ahead);
                return parallel(chunk, worthwhile(self.threads, chunk, 25), |i| shared.level_within(&ahead[i], of_frame(shared, &ahead[i], price), true, most));
            }
            #[cfg(all(feature = "apple", target_vendor = "apple"))]
            {
                let mut levels: Vec<Level> = {
                    let (shared, ahead, threads) = (&self.shared, &self.ahead, self.threads);
                    let batch: Vec<(&Analysis, f32)> = (0..chunk)
                        .map(|i| {
                            let short = ahead[i].blocks.iter().filter(|&&b| b == Block::Short).count();
                            let p = price * shared.tables.shape.vbr_short.p_pow(0.5 * short as f32);
                            (&ahead[i], p)
                        })
                        .collect();
                    shared.levels_batch(&batch, true, threads)
                };
                let overflow: Vec<usize> = (0..chunk)
                    .filter(|&i| levels[i].point.bytes > most || !levels[i].point.distortion.is_finite())
                    .collect();
                if !overflow.is_empty() {
                    // Batch-measure all overflowing frames ONCE on GPU so multi-step price backoff reuses curves.
                    let mut is_ov = vec![false; chunk];
                    for &i in &overflow {
                        is_ov[i] = true;
                    }
                    let mut ov_ptrs: Vec<&mut Granule> = Vec::with_capacity(overflow.len() * 4);
                    for (i, a) in self.ahead[..chunk].iter_mut().enumerate() {
                        if !is_ov[i] {
                            continue;
                        }
                        for set in &mut a.sets {
                            for g in set.iter_mut() {
                                if !g.has_curves() {
                                    g.clear_prebaked();
                                    ov_ptrs.push(g);
                                }
                            }
                        }
                    }
                    if !ov_ptrs.is_empty() {
                        let tps = vec![None; ov_ptrs.len()];
                        let floor = price * self.shared.tables.shape.refine;
                        if !Granule::measure_batch_gpu(&mut ov_ptrs, floor, &tps, Some(price * 8.0), None) {
                            for g in ov_ptrs {
                                g.measure(floor, None, Some(price * 8.0));
                            }
                        }
                    }
                    let (shared, ahead) = (&self.shared, &self.ahead);
                    for &i in &overflow {
                        let short = ahead[i].blocks.iter().filter(|&&b| b == Block::Short).count();
                        let base_p = price * shared.tables.shape.vbr_short.p_pow(0.5 * short as f32);
                        let (mut p, mut step) = (base_p * 1.1, 1.1 * 1.05);
                        loop {
                            // Fast draft pre-check skips full polish/trim when clearly still over max bitrate,
                            // and resumes directly into polish/trim without repeating search/quantization when it passes.
                            let l = if p < DEAR {
                                match shared.level_if_under(&ahead[i], p, most + 32) {
                                    Some(l) => l,
                                    None => {
                                        p = if p < 1e6 * base_p { p * step } else { DEAR };
                                        step *= 1.05;
                                        continue;
                                    }
                                }
                            } else {
                                shared.level(&ahead[i], p, true)
                            };
                            if l.point.bytes <= most && l.point.distortion.is_finite() || p >= DEAR {
                                levels[i] = l;
                                break;
                            }
                            p = if p < 1e6 * base_p { p * step } else { DEAR };
                            step *= 1.05;
                        }
                    }
                }
                return levels;
            }
            #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
            {
                let (shared, ahead, threads) = (&self.shared, &self.ahead, worthwhile(self.threads, chunk, 25));
                return parallel(chunk, threads, |i| {
                    let short = ahead[i].blocks.iter().filter(|&&b| b == Block::Short).count();
                    let base_p = price * shared.tables.shape.vbr_short.p_pow(0.5 * short as f32);
                    let (mut p, mut step) = (base_p, 1.1);
                    let mut first = true;
                    loop {
                        let l = if !first && p < DEAR {
                            match shared.level_if_under(&ahead[i], p, most + 32) {
                                Some(l) => l,
                                None => {
                                    p = if p < 1e6 * base_p { p * step } else { DEAR };
                                    step *= 1.05;
                                    continue;
                                }
                            }
                        } else {
                            first = false;
                            shared.level(&ahead[i], p, true)
                        };
                        if l.point.bytes <= most && l.point.distortion.is_finite() || p >= DEAR {
                            return l;
                        }
                        p = if p < 1e6 * base_p { p * step } else { DEAR };
                        step *= 1.05;
                    }
                });
            }
        }
        // Frames were analysed from `lowest` on, which the chunks before chose. Where the price may come near it,
        // as after a change to sound that is easier to code, they are analysed from the start: cut short, they got
        // fewer bits and less quality than the price asks for. Sums that stop at `lowest` send the price down,
        // so that this errs on the safe side.
        let before = {
            let a = self.average.as_ref().unwrap();
            let p = a.price(&self.ahead[..known], &self.shared.prices, 0);
            let level = self.shared.prices.partition_point(|&q| q < p);
            self.relax(known, level.saturating_sub(2));
            self.average.clone().unwrap()
        };
        let (shared, ahead, threads) = (&self.shared, &self.ahead, worthwhile(self.threads, chunk, 25));
        let code = |price: f32, full: bool| {
            if limited {
                return parallel(chunk, threads, |i| shared.level_within(&ahead[i], of_frame(shared, &ahead[i], price), full, most));
            }
            #[cfg(all(feature = "apple", target_vendor = "apple"))]
            {
                let batch: Vec<(&Analysis, f32)> = (0..chunk)
                    .map(|i| {
                        let short = ahead[i].blocks.iter().filter(|&&b| b == Block::Short).count();
                        (
                            &ahead[i],
                            price * shared.tables.shape.vbr_short.p_pow(0.5 * short as f32),
                        )
                    })
                    .collect();
                let mut levels = shared.levels_batch(&batch, full, threads);
                for (i, l) in levels.iter_mut().enumerate() {
                    if l.point.bytes <= most && l.point.distortion.is_finite() {
                        continue;
                    }
                    let short = ahead[i].blocks.iter().filter(|&&b| b == Block::Short).count();
                    let (mut p, mut step) = (price * shared.tables.shape.vbr_short.p_pow(0.5 * short as f32) * 1.1, 1.1 * 1.05);
                    loop {
                        let cand = shared.level(&ahead[i], p, full);
                        if cand.point.bytes <= most && cand.point.distortion.is_finite() || p >= DEAR {
                            *l = cand;
                            break;
                        }
                        p = if p < 1e6 * price { p * step } else { DEAR };
                        step *= 1.05;
                    }
                }
                levels
            }
            #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
            parallel(chunk, threads, |i| {
                // the price that was asked for; more only for frames that are too big
                let short = ahead[i].blocks.iter().filter(|&&b| b == Block::Short).count();
                let (mut p, mut step) = (price * shared.tables.shape.vbr_short.p_pow(0.5 * short as f32), 1.1);
                loop {
                    let l = shared.level(&ahead[i], p, full);
                    if l.point.bytes <= most && l.point.distortion.is_finite() || p >= DEAR {
                        return l;
                    }
                    p = if p < 1e6 * price { p * step } else { DEAR };
                    step *= 1.05;
                }
            })
        };
        // Bits of stuffing that frames of these sizes get, as `place` will choose them. A frame that is larger than
        // the smallest and leaves more over than the reservoir takes, which the largest do at 32 kHz, is dearer than
        // its data. Stuffing in the smallest frames is left out: no price changes it.
        let frame: Vec<(usize, usize)> = self.rates.iter().map(|&k| (self.room(k, false), self.reservoir(k))).collect();
        let reservoir = self.held;
        let stuffing = |bytes: &mut dyn Iterator<Item = usize>| {
            let (mut held, mut lost) = (reservoir, 0);
            for n in bytes {
                let k = frame.iter().position(|f| held + f.0 >= n).unwrap_or(frame.len() - 1);
                let left = (held + frame[k].0).saturating_sub(n);
                held = left.min(frame[k].1);
                lost += if k > 0 { left - held } else { 0 };
            }
            lost as f32 * 8.0
        };
        let a = self.average.as_mut().unwrap();
        a.learn(&ahead[..chunk]);
        // real bits, counted like the expected ones
        let weights: Vec<f32> = ahead[..chunk].iter().map(|f| a.weight(f)).collect();
        let active_weight: f32 = weights.iter().sum();
        let steady_audio = active_weight >= 0.5 * chunk as f32;
        let real = |levels: &[Level]| {
            let data = levels.iter().zip(&weights).map(|(l, w)| w * (l.point.bytes as f32 * 8.0)).sum::<f32>();
            data + stuffing(&mut levels.iter().map(|l| l.point.bytes))
        };
        // The price follows from the ratio of real to expected bits, which depends on the price: find where they agree.
        // On steady-state chunks try coding in full right away; on chunk 0 or if off by >6%, calibrate quickly
        // on a 1/4 strided draft subset before coding all frames once in full.
        let mut p = a.price(&ahead[chunk..known], &shared.prices, 0).p_log2();
        let (mut low, mut high) = (None, None);
        if a.seen > chunk as f32 {
            let p_val = p.p_exp2();
            let levels = code(p_val, true);
            a.fit(real(&levels), a.expect(&ahead[..chunk], p_val, &shared.prices, 1));
            let off = a.price(&ahead[chunk..known], &shared.prices, 0).p_log2() - p;
            if off.abs() < 0.08 {
                let wide = steady_audio && a.target > 2.5 * a.least;
                return self.settle(levels, p_val, wide, before, chunk, known);
            }
            *(if off > 0.0 { &mut low } else { &mut high }) = Some((p, off));
            p += off;
        }
        let step = if chunk >= 32 { 4 } else { 1 };
        let sample_count = chunk.div_ceil(step);
        let mut exact = false;
        // The last round still moves the price, to between the two closest that were tried.
        for _ in 0..ROUNDS_ABR {
            let p_val = p.p_exp2();
            let sample: Vec<usize> = (0..sample_count)
                .map(|k| {
                    let i = k * step;
                    if limited {
                        return shared.level_within(&ahead[i], of_frame(shared, &ahead[i], p_val), exact, most).point.bytes;
                    }
                    let short = ahead[i].blocks.iter().filter(|&&b| b == Block::Short).count();
                    let (mut pp, mut st) = (p_val * shared.tables.shape.vbr_short.p_pow(0.5 * short as f32), 1.1);
                    loop {
                        let l = shared.level(&ahead[i], pp, exact);
                        if l.point.bytes <= most && l.point.distortion.is_finite() || pp >= DEAR {
                            return l.point.bytes;
                        }
                        pp = if pp < 1e6 * p_val { pp * st } else { DEAR };
                        st *= 1.05;
                    }
                })
                .collect();
            let data = sample.iter().enumerate().map(|(k, &n)| weights[k * step] * (n as f32 * 8.0)).sum::<f32>();
            let sample_bits = data + stuffing(&mut sample.iter().copied());
            a.fit(sample_bits, a.expect(&ahead[..chunk], p_val, &shared.prices, step));
            let off = a.price(&ahead[chunk..known], &shared.prices, 0).p_log2() - p;
            if exact && off.abs() < 0.04 {
                break;
            }
            if !exact && off.abs() < 0.08 {
                // Switch from fast draft to exact (`full = true`) to remove draft bit bias on the final step.
                exact = true;
                (low, high) = (None, None);
                p += off;
                continue;
            }
            *(if off > 0.0 { &mut low } else { &mut high }) = Some((p, off));
            p = match (low, high) {
                (Some((x, a)), Some((y, b))) => x + (y - x) * (a / (a - b)).clamp(0.1, 0.9),
                _ => p + off,
            };
        }
        let p_val = p.p_exp2();
        let levels = code(p_val, true);
        a.fit(real(&levels), a.expect(&ahead[..chunk], p_val, &shared.prices, 1));
        let wide = steady_audio && a.target > 2.5 * a.least;
        self.settle(levels, p_val, wide, before, chunk, known)
    }

    /// Ends a chunk of ABR at its price: chooses the first level that the analysis of the next frames looks at.
    /// If the price ended below what frames of this chunk were analysed for, they are analysed in full and the
    /// chunk is done again, from the sums of `before`.
    fn settle(&mut self, levels: Vec<Level>, price: f32, steady: bool, before: Average, chunk: usize, known: usize) -> Vec<Level> {
        let level = self.shared.prices.partition_point(|&q| q < price);
        if self.ahead[..chunk].iter().any(|a| a.lowest > level) {
            self.relax(known, 0);
            self.average = Some(before);
            return self.variable(chunk, known);
        }
        if steady && level >= 5 && price < 1e4 {
            self.lowest = level - 5;
            self.abr_steady = true;
        } else {
            self.lowest = 0;
            self.abr_steady = false;
        }
        levels
    }

    /// Analyses the next `known` frames from the first level on, where they start above `level`.
    fn relax(&mut self, known: usize, level: usize) {
        let few: Vec<usize> = (0..known).filter(|&i| self.ahead[i].lowest > level).collect();
        if few.is_empty() {
            return;
        }
        let placeholder = || Analysis { sets: Vec::new(), blocks: [Block::Long; 2], guess: [Guess::default(); LEVELS], lowest: 0 };
        let taken: Vec<Analysis> = few.iter().map(|&i| core::mem::replace(&mut self.ahead[i], placeholder())).collect();
        let (shared, threads) = (&self.shared, worthwhile(self.threads, few.len(), 25));
        #[cfg(feature = "std")]
        let new = if threads <= 1 || few.len() <= 1 {
            taken.into_iter().map(|a| shared.reanalyze_lowest0(a)).collect::<Vec<_>>()
        } else {
            let items: Vec<_> = taken.into_iter().map(std::sync::Mutex::new).collect();
            parallel(items.len(), threads, |k| shared.reanalyze_lowest0(core::mem::replace(&mut *items[k].lock().unwrap(), placeholder())))
        };
        #[cfg(not(feature = "std"))]
        let new: Vec<Analysis> = {
            let _ = threads;
            taken.into_iter().map(|a| shared.reanalyze_lowest0(a)).collect()
        };
        for (&i, a) in few.iter().zip(new) {
            self.ahead[i] = a;
        }
    }

    /// An LSF frame can have as little as three bytes of main data, or
    /// more than a channel can spend. Control the actual slot budget rather
    /// than inferring file size from the quantizer's useful bits. Distribute
    /// upgrades between adjacent bitrate indices in order of relative need.
    fn lsf_rates(&self, chunk: usize, known: usize) -> Vec<u32> {
        let avg = self.average.as_ref().unwrap();
        let first = self.first * 2;
        let size = |i, k| self.size(k, self.padding(first + i, Some(k)));
        let mut rates = vec![self.rates[0]; known];
        // Plan the lookahead separately so it can't borrow from the chunk.
        for range in [0..chunk, chunk..known] {
            if range.is_empty() {
                continue;
            }
            let budget = (avg.target + avg.head) * range.len() as f32
                - if range.start == 0 { avg.debt } else { 0.0 };
            let bits = |level: usize| range.clone().map(|i| {
                let a = &self.ahead[i];
                a.guess[level.max(a.lowest)].bits + avg.head
            }).sum::<f32>();
            let level = (0..LEVELS - 1).find(|&l| bits(l) <= budget).unwrap_or(LEVELS - 2);
            let mut upgrades = Vec::with_capacity(13 * range.len());
            let mut left = budget / 8.0;
            for i in range {
                let a = &self.ahead[i];
                let need = a.guess[level.max(a.lowest)].bits.max(0.0) + avg.head;
                left -= size(i, rates[i]) as f32;
                for pair in self.rates.windows(2) {
                    let priority = need / (pair[0] + pair[1]) as f32;
                    upgrades.push((priority, i, pair[1]));
                }
            }
            upgrades.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            for (_, i, k) in upgrades {
                let cost = (size(i, k) - size(i, rates[i])) as f32;
                if left < cost * 0.5 {
                    break;
                }
                rates[i] = k;
                left -= cost;
            }
        }
        rates
    }

    /// Allocate against known frame capacities (CBR or a planned LSF ABR chunk).
    fn constant(&mut self, kbps: u32, chunk: usize, known: usize, plan: &[u32]) -> Vec<Level> {
        let (first, threads, reservoir) = (self.first * self.frames_per_pair(), self.threads, self.reservoir(kbps));
        let capacity: Vec<usize> = (0..known).map(|i| {
            let planned = plan.get(i).copied();
            self.room(planned.unwrap_or(kbps), self.padding(first + i, planned))
        }).collect();
        let shared = &self.shared;
        // `near`: consider only levels close to this one, and the last.
        // Prune dominated points (never pruning the emergency exit LEVELS - 1) for exact faster DP.
        let prune_points = |pts: &mut Vec<Point>| {
            pts.sort_unstable_by(|a, b| a.bytes.cmp(&b.bytes).then(a.distortion.total_cmp(&b.distortion)));
            let mut best_d = f32::INFINITY;
            let mut first = true;
            pts.retain(|p| {
                if p.level == LEVELS - 1 || p.distortion < best_d || (!best_d.is_finite() && first) {
                    if p.distortion < best_d {
                        best_d = p.distortion;
                    }
                    first = false;
                    true
                } else {
                    false
                }
            });
        };
        let guesses = |a: &Analysis, bias: f32, near: Option<usize>| -> Vec<Point> {
            let mut pts: Vec<Point> = a.guess
                .iter()
                .enumerate()
                .skip(a.lowest)
                .filter(|&(level, _)| level == LEVELS - 1 || near.is_none_or(|n| n.abs_diff(level) <= 5))
                .map(|(level, g)| {
                    let bits = if level == LEVELS - 1 { 0.0 } else { g.bits + bias };
                    Point { level, bytes: bits.max(0.0) as usize / 8, distortion: g.distortion }
                })
                .collect();
            prune_points(&mut pts);
            pts
        };
        let mut points: Vec<Vec<Point>> = self.ahead.iter().map(|a| guesses(a, self.bias, None)).collect();
        let mut chosen: Vec<usize>;
        let mut round = 0;
        let mut tried: Vec<Vec<Level>> = (0..chunk).map(|_| Vec::new()).collect();
        loop {
            chosen = allocate(&points, &capacity, self.held, reservoir, &mut self.alloc_scratch);
            let mut want: Vec<usize> = points.iter().zip(&chosen).map(|(p, &c)| p[c].level).collect();
            if round < 2 {
                // frames that could use more bits than expected: extend existing analysis down to lowest = 0 in-place
                let few: Vec<usize> = (0..known).filter(|&i| self.ahead[i].lowest > 0 && want[i] <= self.ahead[i].lowest + 1).collect();
                if !few.is_empty() {
                    let placeholder = || Analysis { sets: Vec::new(), blocks: [Block::Long; 2], guess: [Guess::default(); LEVELS], lowest: 0 };
                    let mut taken: Vec<Option<Analysis>> = few.iter().map(|&i| Some(core::mem::replace(&mut self.ahead[i], placeholder()))).collect();
                    #[cfg(feature = "std")]
                    let new = if threads <= 1 || few.len() <= 1 {
                        taken.into_iter().map(|a| shared.reanalyze_lowest0(a.unwrap())).collect::<Vec<_>>()
                    } else {
                        let items: Vec<Analysis> = taken.iter_mut().map(|a| a.take().unwrap()).collect();
                        let mutex_items: Vec<_> = items.into_iter().map(std::sync::Mutex::new).collect();
                        parallel(mutex_items.len(), worthwhile(threads, few.len(), 25), |k| {
                            let a = core::mem::replace(&mut *mutex_items[k].lock().unwrap(), placeholder());
                            shared.reanalyze_lowest0(a)
                        })
                    };
                    #[cfg(not(feature = "std"))]
                    let new: Vec<Analysis> = {
                        let _ = threads;
                        taken.iter_mut().map(|a| shared.reanalyze_lowest0(a.take().unwrap())).collect()
                    };
                    for (&i, a) in few.iter().zip(new) {
                        points[i] = guesses(&a, self.bias, None);
                        self.ahead[i] = a;
                        if i < chunk {
                            tried[i].clear();
                        }
                    }
                    round += 1;
                    continue;
                }
            }
            // If the first estimate chose silence, there is no measured level to
            // back off from. Start near the other frames, even when all estimates
            // exceed the budget. The empty point stays available for feasibility.
            let mut typical = None;
            if want.iter().zip(&tried).any(|(&w, t)| w == LEVELS - 1 && t.is_empty()) {
                let mut real: Vec<_> = want.iter().copied().filter(|&l| l < LEVELS - 1).collect();
                let mid = real.len() / 2;
                typical = Some(if real.is_empty() { LEVELS / 2 } else { *real.select_nth_unstable(mid).1 });
            }
            for (i, (w, t)) in want.iter_mut().zip(&tried).enumerate().filter(|(_, (w, _))| **w == LEVELS - 1) {
                if let Some(l) = t.iter().map(|t| t.point.level).filter(|&l| l < LEVELS - 1).max() {
                    if l < LEVELS - 2 {
                        *w = (l + 2).min(LEVELS - 2);
                    }
                } else if t.is_empty() {
                    *w = typical.unwrap().max(self.ahead[i].lowest);
                }
            }
            let new: Vec<usize> = (0..chunk).filter(|&i| !tried[i].iter().any(|t| t.point.level == want[i])).collect();
            if new.is_empty() {
                break;
            }
            #[cfg(all(feature = "apple", target_vendor = "apple"))]
            let levels = {
                let batch: Vec<(&Analysis, f32)> = new.iter().map(|&i| (&self.ahead[i], shared.prices[want[i]])).collect();
                shared.levels_batch(&batch, true, threads)
            };
            #[cfg(not(all(feature = "apple", target_vendor = "apple")))]
            let levels = parallel(new.len(), worthwhile(threads, new.len(), 25), |k| shared.level(&self.ahead[new[k]], shared.prices[want[new[k]]], true));
            let mut miss = 0.0;
            for (&i, l) in new.iter().zip(levels) {
                // correct what is expected of the other levels
                let g = self.ahead[i].guess[l.point.level];
                let more = l.point.bytes as f32 * 8.0 - 4.0 - g.bits;
                let ratio = l.point.distortion / g.distortion.max(1e-20);
                miss += more;
                let l_level = l.point.level;
                tried[i].retain(|t| t.point.level != l_level);
                tried[i].push(l);
                if l_level < LEVELS - 1 && ratio.is_finite() && round < MAX_ROUNDS {
                    points[i] = guesses(&self.ahead[i], more, Some(l_level));
                    // The distortion of silence is known exactly.
                    for p in &mut points[i] {
                        if p.level != LEVELS - 1 {
                            p.distortion *= ratio;
                        }
                    }
                }
                for l in &tried[i] {
                    points[i].retain(|p| p.level != l.point.level);
                    points[i].push(l.point);
                }
                prune_points(&mut points[i]);
            }
            if new.len() == chunk {
                self.bias = miss / chunk as f32;
                for i in chunk..known {
                    points[i] = guesses(&self.ahead[i], self.bias, Some(want[i]));
                }
            }
            round += 1;
            let has_empty = round < MAX_ROUNDS && want[..chunk].contains(&(LEVELS - 1));
            if round >= ROUNDS && !has_empty {
                // settle for what is known; the last level needs no search
                for (p, t) in points.iter_mut().zip(&tried) {
                    p.retain(|p| p.level == LEVELS - 1 || t.iter().any(|t| t.point.level == p.level));
                }
            }
        }
        let mut levels: Vec<usize> = points.iter().zip(&chosen).map(|(p, &c)| p[c].level).collect();
        let picks = {
            // The estimated lookahead remains in points[chunk..]. For the frames
            // being written, offer the allocator only actual, measured choices.
            let paths: Vec<_> = tried.iter().enumerate().map(|(i, t)| combinations(t, levels[i], &mut points[i])).collect();
            let selected = allocate(&points, &capacity, self.held, reservoir, &mut self.alloc_scratch);
            tried.into_iter().enumerate().map(|(i, mut t)| {
                let path = paths[i][selected[i]];
                let point = points[i][selected[i]];
                levels[i] = point.level;
                let n = t[0].choice.len();
                let p0 = path[0];
                if path[1..n].iter().all(|&p| p == p0) {
                    let mut lvl = t.swap_remove(p0);
                    lvl.point = point;
                    lvl
                } else {
                    let ms = t[p0].ms;
                    let choice = (0..n).map(|k| core::mem::take(&mut t[path[k]].choice[k])).collect();
                    Level { ms, point, choice }
                }
            }).collect()
        };
        levels.sort_unstable();
        #[cfg(feature = "tune")]
        if std::env::var("LEVELS").is_ok() {
            eprintln!("levels {:?}", [0, 5, 25, 50, 75, 95, 100].map(|p| levels[(levels.len() - 1) * p / 100]));
        }
        self.lowest = levels[known / 20].saturating_sub(2);
        picks
    }
}

/// The first frame for joined parts: players need it for the length, seeking and gapless playback. `audio` is the output
/// of all parts in order, `samples` the length of the whole input per channel, and the rest as for the parts.
pub fn part_header(sample_rate: u32, channels: usize, s: &Settings, samples: u64, audio: &[u8]) -> Result<Vec<u8>, Error> {
    let mut e = Encoder::for_part(sample_rate, channels, s, Part::default())?;
    let mono = channels == 1;
    let mut rest = audio;
    while !rest.is_empty() {
        let size = match *rest {
            [0xff, kind, rates, mode, ..] if kind == e.header_byte() && rates >> 2 & 3 == e.rate as u8 % 3 && (mode >> 6 == 3) == mono => {
                let kbps = (rates >> 4).checked_sub(1).and_then(|i| bitrates(e.sample_rate).get(i as usize));
                e.size(*kbps.ok_or(Error::Part)?, rates & 2 != 0)
            }
            _ => return Err(Error::Part),
        };
        rest = rest.get(size..).ok_or(Error::Part)?;
        e.sizes.push(size);
    }
    e.bytes = audio.len() as u64;
    e.crc = crate::info::crc16(0, audio);
    e.samples = samples;
    Ok(e.info(true))
}

/// Encode planar samples with a full scale of 1.
pub fn encode(pcm: &[Vec<f32>], sample_rate: u32, s: &Settings) -> Result<(Vec<u8>, Stats), Error> {
    let mut e = Encoder::new(sample_rate, pcm.len(), s)?;
    let mut out = Vec::new();
    let pcm: Vec<&[f32]> = pcm.iter().map(|x| &x[..]).collect();
    e.push(&pcm, &mut out)?;
    let end = e.finish(&mut out);
    out[..end.header.len()].copy_from_slice(&end.header);
    Ok((out, end.stats))
}

#[cfg(test)]
mod tests {
    use super::{safe_parts, Encoder, Mode, Settings};
    use alloc::vec::Vec;

    #[test]
    fn high_vbr_joins_the_standard_curve_at_v2() {
        use super::{at_quality, treble_ceiling, treble_price, VBR_PRICES};
        assert_eq!(treble_ceiling(0.213), 40.0);
        assert_eq!(treble_price(0.213), 0.0026788197);
        for i in 0..2000 {
            let q = i as f32 * 0.001;
            assert!(treble_price(q) < treble_price(q + 0.001));
            assert!(treble_ceiling(q) <= treble_ceiling(q + 0.001));
        }
        assert!((treble_price(2.0) - at_quality(&VBR_PRICES, 2.0)).abs() < 1e-8);
    }

    /// The controller of the average bitrate on frames that are all alike, for `days` at 44.1 kHz.
    /// Returns the least and the most bits of a frame after the first hour, relative to the target.
    fn steady_average(days: f64) -> (f32, f32) {
        use super::{price, Analysis, Average, Guess, LEVELS};
        use crate::filterbank::Block;
        let prices: [f32; LEVELS] = core::array::from_fn(|l| price(l, 0.01));
        let mut guess = [Guess::default(); LEVELS];
        for (l, g) in guess.iter_mut().enumerate() {
            g.bits = if l == LEVELS - 1 { 0.0 } else { 9000.0 * 0.9f32.powi(l as i32) };
        }
        let chunk: Vec<Analysis> = (0..192).map(|_| Analysis { sets: Vec::new(), blocks: [Block::Long; 2], guess, lowest: 0 }).collect();
        let mut a = Average::new(128, 44100, 36, 32);
        let target = a.target;
        let (mut low, mut high) = (f32::MAX, 0f32);
        let per_day = 86400.0 * 44100.0 / 1152.0;
        let mut frames = 0.0;
        while frames < days * per_day {
            a.learn(&chunk);
            let p = a.price(&[], &prices, 0);
            let bits = a.expect(&chunk, p, &prices, 1);
            a.book(bits + a.head * 192.0, 192);
            frames += 192.0;
            if frames > per_day / 24.0 {
                low = low.min(bits / 192.0 / target);
                high = high.max(bits / 192.0 / target);
            }
        }
        (low, high)
    }

    /// Noise in bursts over a tone, from integers.
    fn sound(samples: usize) -> [Vec<f32>; 2] {
        let mut seed = 3u32;
        [0, 1].map(|ch| {
            (0..samples)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    let noise = (seed >> 16) as f32 / 32768.0 - 1.0;
                    let tone = ((i * (40 + ch) % 4410) as f32 / 2205.0 - 1.0).abs() - 0.5;
                    0.4 * tone + noise * (7000 - i % 7000) as f32 / 30000.0
                })
                .collect()
        })
    }

    /// Encodes with an encoder that `change` has set up; the Info frame apart from the audio frames.
    fn stream(pcm: &[Vec<f32>; 2], mode: Mode, live: bool, change: impl Fn(&mut Encoder)) -> (Vec<u8>, Vec<u8>) {
        let mut e = Encoder::new(44100, 2, &Settings { mode, threads: 2, live, ..Default::default() }).unwrap();
        change(&mut e);
        let mut out = Vec::new();
        e.push(&[&pcm[0], &pcm[1]], &mut out).unwrap();
        let header = e.finish(&mut out).header;
        let audio = out.split_off(header.len());
        (header, audio)
    }

    #[test]
    fn positions_that_start_over_change_nothing() {
        let pcm = sound(300_000);
        for mode in [Mode::Cbr(128), Mode::Cbr(56), Mode::Abr(90), Mode::Vbr(4.0)] {
            for live in [false, true] {
                let usual = stream(&pcm, mode, live, |_| ());
                // 49 frames are a period of the padding at 44.1 kHz
                assert!(stream(&pcm, mode, live, |e| e.turn = 49) == usual, "{mode:?}");
                assert!(stream(&pcm, mode, live, |e| e.turn = 98) == usual, "{mode:?}");
            }
        }
    }

    #[test]
    fn a_stream_goes_on_beyond_32_bits_of_samples() {
        // as after 280 years, or after 2^50 samples
        let pcm = sound(100_000);
        let frames = 44100 << 28;
        for mode in [Mode::Cbr(128), Mode::Vbr(4.0)] {
            let usual = stream(&pcm, mode, true, |_| ());
            let late = stream(&pcm, mode, true, |e| (e.origin, e.samples) = (frames, frames * 1152));
            assert!(late.1 == usual.1, "{mode:?}");
            // the header counts the frames since, and no padding
            assert_eq!(late.0[..36 + 12], usual.0[..36 + 12]);
        }
    }

    #[test]
    fn threads_give_results_in_order_and_pass_panics_on() {
        extern crate std; // The test harness can catch panics even when the library uses no_std.
        use super::parallel;
        for threads in [1, 2, 3, 64, 100_000] {
            assert!(parallel(1000, threads, |i| i * i).into_iter().eq((0..1000).map(|i| i * i)), "{threads}");
        }
        assert!(parallel(0, 4, |i| i).is_empty());
        let panic = std::panic::catch_unwind(|| parallel(50, 4, |i| assert!(i != 31, "frame {i}"))).unwrap_err();
        assert_eq!(panic.downcast_ref::<std::string::String>().map(|s| &s[..]), Some("frame 31"));
    }

    #[test]
    fn savings_for_the_average_are_limited() {
        use super::Average;
        // an hour of the smallest frames at 128 kbps
        let mut a = Average::new(128, 44100, 36, 32);
        for _ in 0..720 {
            a.seen = (a.seen + 192.0).min(Average::SPAN);
            a.book(192.0 * 104.0 * 8.0, 192);
        }
        // four seconds' worth, which asks for a tenth more
        assert_eq!(a.debt, -150.0 * a.target);
        assert_eq!(a.target - a.debt / Average::SPAN, 1.1 * a.target);
        // and as long at 320 kbps: no more debt than the least that is asked of a frame answers to
        for _ in 0..720 {
            a.book(192.0 * 1044.0 * 8.0, 192);
        }
        assert_eq!(a.debt, 0.7 * 1500.0 * a.target);
    }

    #[test]
    fn the_average_holds_for_weeks() {
        // With sums over the whole stream the price swung by 40% after six days.
        for days in [0.2, 16.0] {
            let (low, high) = steady_average(days);
            assert!(low > 0.999 && high < 1.001, "{days} days: {low} to {high}");
        }
    }

    #[test]
    fn combinations_share_bytes_but_never_mix_stereo_modes() {
        use super::{combinations, Choice, Level, Point};
        let level = |level, ms, bits: [usize; 4], d: [f32; 4]| Level {
            ms,
            point: Point { level, bytes: bits.iter().sum::<usize>().div_ceil(8), distortion: d.iter().sum() },
            choice: bits.into_iter().zip(d).map(|(bits, distortion)| Choice { bits, distortion, ..Choice::default() }).collect(),
        };
        let tried = [
            level(3, false, [5, 5, 5, 5], [0.0, 0.0, 0.0, 0.0]),
            level(4, false, [3, 3, 3, 3], [1.0, 5.0, 1.0, 5.0]),
            level(5, true, [1, 1, 1, 1], [0.0, 8.0, 0.0, 8.0]),
        ];
        let mut points = Vec::new();
        let paths = combinations(&tried, 4, &mut points);
        let (i, p) = points.iter().enumerate().filter(|(_, p)| p.bytes <= 2)
            .min_by(|a, b| a.1.distortion.total_cmp(&b.1.distortion)).unwrap();
        assert_eq!(paths[i], [1, 0, 1, 0]);
        assert_eq!(p.distortion, 2.0);
    }

    #[test]
    fn no_part_ends_close_to_the_end_of_the_frame_with_another_behind_it() {
        assert_eq!(safe_parts(&[379, 104, 301, 11], 5), 3);
        assert_eq!(safe_parts(&[379, 104, 301, 11], 21), 4);
        assert_eq!(safe_parts(&[379, 104, 301, 0], 0), 4);
        assert_eq!(safe_parts(&[379, 9, 9, 9], 0), 1);
        assert_eq!(safe_parts(&[379, 104, 9, 30], 0), 3);
        assert_eq!(safe_parts(&[0, 0, 0, 0], 0), 4);
        assert_eq!(safe_parts(&[], 0), 0);
    }
}
