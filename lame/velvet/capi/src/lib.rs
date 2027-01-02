//! The C interface; see include/velvetmp3.h. All unsafe code of the library is here.

use encoder::{part_header, Chapter, Emphasis, Encoder, Error, Mode, Options, Part, Settings, Stereo, Tag, TagError};
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Config {
    sample_rate: u32,
    channels: u32,
    mode: i32,
    kbps: u32,
    quality: f32,
    threads: u32,
    live: i32,
    output_rate: u32,
    stereo: i32,
    lowpass: f32,
    highpass: f32,
    min_kbps: u32,
    max_kbps: u32,
    flags: u32,
    max_finish: u32,
}

const OK: u32 = 0;
const BAD_CHANNELS: u32 = 1;
const BAD_SAMPLE_RATE: u32 = 2;
const BAD_BITRATE: u32 = 3;
const BAD_QUALITY: u32 = 4;
const BAD_CALL: u32 = 5;
const INTERNAL_ERROR: u32 = 6;
const BAD_TAG: u32 = 7;
const BAD_PART: u32 = 8;
const BAD_OPTION: u32 = 9;
/// As in the header file.
const HEADER_MAX: usize = 1440;

fn code(e: Error) -> u32 {
    match e {
        Error::Channels => BAD_CHANNELS,
        Error::SampleRate => BAD_SAMPLE_RATE,
        Error::Bitrate => BAD_BITRATE,
        Error::Quality => BAD_QUALITY,
        Error::Finished => BAD_CALL,
        Error::Part => BAD_PART,
        Error::Options => BAD_OPTION,
    }
}

pub struct State {
    /// None after the end or a panic.
    encoder: Option<Encoder>,
    channels: usize,
    rate: u32,
    lowpass: f32,
    output: Vec<u8>,
    header: Vec<u8>,
    /// Samples converted to floats.
    scratch: Vec<f32>,
}

impl State {
    /// Before a push or the end: empties the output. False after the end or a panic; then nothing may change, so
    /// that the last output and the header stay readable.
    fn begin(&mut self) -> bool {
        if self.encoder.is_some() {
            self.output.clear();
        }
        self.encoder.is_some()
    }

    /// Runs `f`, which appends to the output. A panic takes back what it wrote and ends the encoder.
    fn run(&mut self, f: impl FnOnce(&mut Encoder, &mut Vec<u8>) -> Result<(), Error>) -> u32 {
        let Some(mut e) = self.encoder.take() else { return BAD_CALL };
        let before = self.output.len();
        let output = &mut self.output;
        match catch_unwind(AssertUnwindSafe(|| {
            let r = f(&mut e, output);
            (e, r)
        })) {
            Ok((e, r)) => {
                self.encoder = Some(e);
                r.map_or_else(code, |_| OK)
            }
            Err(p) => {
                std::mem::forget(p);
                self.output.truncate(before);
                INTERNAL_ERROR
            }
        }
    }
}

/// Runs `f`; `or` after a panic, which must not cross into C. The payload is not dropped: that could panic again.
fn guard<T>(or: T, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|p| {
        std::mem::forget(p);
        or
    })
}

/// A slice from C: empty for a length of 0, None for a null pointer or an impossible length.
unsafe fn slice<'a, T>(p: *const T, n: Option<usize>) -> Option<&'a [T]> {
    match n? {
        0 => Some(&[]),
        n if p.is_null() || n > isize::MAX as usize / std::mem::size_of::<T>() => None,
        n => Some(std::slice::from_raw_parts(p, n)),
    }
}

#[no_mangle]
pub extern "C" fn velvet_defaults(sample_rate: u32, channels: u32) -> Config {
    Config { sample_rate, channels, mode: 2, kbps: 192, quality: 2.0, threads: 0, live: 0, output_rate: 0, stereo: 0, lowpass: 0.0, highpass: 0.0, min_kbps: 0, max_kbps: 0, flags: 0, max_finish: 0 }
}

fn settings(c: &Config) -> Result<Settings, u32> {
    let mode = match c.mode {
        0 => Mode::Cbr(c.kbps),
        1 => Mode::Abr(c.kbps),
        2 => Mode::Vbr(c.quality),
        _ => return Err(BAD_CALL),
    };
    let threads = if c.threads == 0 { Settings::default().threads } else { c.threads as usize };
    let given = |v: u32| (v != 0).then_some(v);
    let stereo = match c.stereo {
        0 => Stereo::Joint,
        1 => Stereo::LeftRight,
        2 => Stereo::MidSide,
        3 => Stereo::Dual,
        _ => return Err(BAD_OPTION),
    };
    let flag = |bit: u32| c.flags & bit != 0;
    let emphasis = match c.flags & 96 {
        0 => Emphasis::None,
        32 => Emphasis::Us50_15,
        64 => Emphasis::J17,
        _ => return Err(BAD_OPTION),
    };
    if c.flags >= 128 {
        return Err(BAD_OPTION);
    }
    let options = Options {
        stereo,
        lowpass: (c.lowpass != 0.0).then_some(c.lowpass),
        highpass: (c.highpass != 0.0).then_some(c.highpass),
        min_kbps: given(c.min_kbps),
        max_kbps: given(c.max_kbps),
        no_reservoir: flag(1),
        crc: flag(2),
        copyright: flag(4),
        copy: flag(8),
        private: flag(16),
        emphasis,
        max_finish: given(c.max_finish),
    };
    Ok(Settings { mode, threads, live: c.live != 0, output_rate: given(c.output_rate), options })
}

unsafe fn make(config: *const Config, status: *mut u32, f: impl FnOnce(&Config, &Settings) -> Result<Encoder, Error>) -> *mut State {
    let made = guard(Err(INTERNAL_ERROR), || {
        let c = config.as_ref().ok_or(BAD_CALL)?;
        let encoder = f(c, &settings(c)?).map_err(code)?;
        let state = State { rate: encoder.sample_rate(), lowpass: encoder.lowpass(), encoder: Some(encoder), channels: c.channels as usize, output: Vec::new(), header: Vec::new(), scratch: Vec::new() };
        Ok(Box::into_raw(Box::new(state)))
    });
    let (state, code) = match made {
        Ok(s) => (s, OK),
        Err(e) => (std::ptr::null_mut(), e),
    };
    if let Some(s) = status.as_mut() {
        *s = code;
    }
    state
}

/// # Safety
/// `config` must be null or valid, `status` null or writable.
#[no_mangle]
pub unsafe extern "C" fn velvet_new(config: *const Config, status: *mut u32) -> *mut State {
    make(config, status, |c, s| Encoder::new(c.sample_rate, c.channels as usize, s))
}

/// # Safety
/// `config` must be null or valid, `status` null or writable.
#[no_mangle]
pub unsafe extern "C" fn velvet_new_part(config: *const Config, start: u64, end: u64, status: *mut u32) -> *mut State {
    let part = Part { start, end: (end != u64::MAX).then_some(end) };
    make(config, status, |c, s| Encoder::for_part(c.sample_rate, c.channels as usize, s, part))
}

/// # Safety
/// `config` must be null or valid; `audio` must cover `size` bytes, `header` `VELVET_HEADER_MAX`; `header_size` must
/// be null or writable.
#[no_mangle]
pub unsafe extern "C" fn velvet_part_header(config: *const Config, samples: u64, audio: *const u8, size: usize, header: *mut u8, header_size: *mut usize) -> u32 {
    let made = guard(Err(INTERNAL_ERROR), || {
        let c = config.as_ref().ok_or(BAD_CALL)?;
        let audio = slice(audio, Some(size)).ok_or(BAD_CALL)?;
        if header.is_null() || header_size.is_null() {
            return Err(BAD_CALL);
        }
        part_header(c.sample_rate, c.channels as usize, &settings(c)?, samples, audio).map_err(code)
    });
    let (bytes, code) = match made {
        Ok(b) if b.len() <= HEADER_MAX => (b, OK),
        Ok(_) => (Vec::new(), INTERNAL_ERROR),
        Err(e) => (Vec::new(), e),
    };
    if let Some(n) = header_size.as_mut() {
        *n = bytes.len();
        if !bytes.is_empty() {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), header, bytes.len());
        }
    }
    code
}

/// # Safety
/// `e` must be null or come from `velvet_new`; `left` and `right` must cover `frames` samples.
#[no_mangle]
pub unsafe extern "C" fn velvet_push(e: *mut State, left: *const f32, right: *const f32, frames: usize) -> u32 {
    let Some(s) = e.as_mut() else { return BAD_CALL };
    if !s.begin() {
        return BAD_CALL;
    }
    let Some(l) = slice(left, Some(frames)) else { return BAD_CALL };
    if s.channels == 1 {
        return s.run(|e, out| e.push(&[l], out));
    }
    let Some(r) = slice(right, Some(frames)) else { return BAD_CALL };
    s.run(|e, out| e.push(&[l, r], out))
}

/// # Safety
/// `e` must be null or come from `velvet_new`; `pcm` must cover `frames` times the channels.
#[no_mangle]
pub unsafe extern "C" fn velvet_push_interleaved(e: *mut State, pcm: *const f32, frames: usize) -> u32 {
    let Some(s) = e.as_mut() else { return BAD_CALL };
    if !s.begin() {
        return BAD_CALL;
    }
    let Some(x) = slice(pcm, frames.checked_mul(s.channels)) else { return BAD_CALL };
    s.run(|e, out| e.push_interleaved(x, out))
}

/// # Safety
/// `e` must be null or come from `velvet_new`; `pcm` must cover `frames` times the channels.
#[no_mangle]
pub unsafe extern "C" fn velvet_push_interleaved_i16(e: *mut State, pcm: *const i16, frames: usize) -> u32 {
    let Some(s) = e.as_mut() else { return BAD_CALL };
    if !s.begin() {
        return BAD_CALL;
    }
    let Some(mut rest) = slice(pcm, frames.checked_mul(s.channels)) else { return BAD_CALL };
    let mut scratch = std::mem::take(&mut s.scratch);
    // in pieces, each adding to the output. At least one piece, so that a push of nothing acts as with floats.
    loop {
        let (part, later) = rest.split_at(rest.len().min(1 << 16));
        scratch.clear();
        scratch.extend(part.iter().map(|&v| v as f32 / 32768.0));
        let code = s.run(|e, out| e.push_interleaved(&scratch, out));
        rest = later;
        if code != OK || rest.is_empty() {
            s.scratch = scratch;
            return code;
        }
    }
}

/// # Safety
/// `e` must be null or come from `velvet_new`.
#[no_mangle]
pub unsafe extern "C" fn velvet_finish(e: *mut State) -> u32 {
    let Some(s) = e.as_mut() else { return BAD_CALL };
    if !s.begin() {
        return BAD_CALL;
    }
    let mut header = Vec::new();
    let code = s.run(|e, out| {
        header = e.finish(out).header;
        Ok(())
    });
    s.encoder = None;
    s.header = header;
    code
}

/// # Safety
/// `e` must be null or come from `velvet_new`.
#[no_mangle]
pub unsafe extern "C" fn velvet_output(e: *const State) -> *const u8 {
    e.as_ref().map_or(std::ptr::null(), |s| s.output.as_ptr())
}

/// # Safety
/// `e` must be null or come from `velvet_new`.
#[no_mangle]
pub unsafe extern "C" fn velvet_output_size(e: *const State) -> usize {
    e.as_ref().map_or(0, |s| s.output.len())
}

/// # Safety
/// `e` must be null or come from `velvet_new`.
#[no_mangle]
pub unsafe extern "C" fn velvet_header(e: *const State) -> *const u8 {
    e.as_ref().map_or(std::ptr::null(), |s| s.header.as_ptr())
}

/// # Safety
/// `e` must be null or come from `velvet_new`.
#[no_mangle]
pub unsafe extern "C" fn velvet_header_size(e: *const State) -> usize {
    e.as_ref().map_or(0, |s| s.header.len())
}

/// # Safety
/// `e` must be null or come from `velvet_new`.
#[no_mangle]
pub unsafe extern "C" fn velvet_output_rate(e: *const State) -> u32 {
    e.as_ref().map_or(0, |s| s.rate)
}

/// # Safety
/// `e` must be null or come from `velvet_new`.
#[no_mangle]
pub unsafe extern "C" fn velvet_lowpass(e: *const State) -> f32 {
    e.as_ref().map_or(0.0, |s| s.lowpass)
}

/// # Safety
/// `e` must be null or come from `velvet_new`, and not be used again.
#[no_mangle]
pub unsafe extern "C" fn velvet_free(e: *mut State) {
    if !e.is_null() {
        guard((), || drop(Box::from_raw(e)));
    }
}

#[no_mangle]
pub extern "C" fn velvet_error_text(status: u32) -> *const c_char {
    let text: &'static [u8] = match status {
        OK => b"no error\0",
        BAD_CHANNELS => b"one or two channels are needed\0",
        BAD_SAMPLE_RATE => b"this sample rate is not supported\0",
        BAD_BITRATE => b"the mode does not allow this bitrate\0",
        BAD_QUALITY => b"the VBR quality must be at least 0 and below 10\0",
        BAD_CALL => b"null pointer, or a call after the end\0",
        BAD_TAG => b"a tag needs text frames, JPEG or PNG images, and at most 255 chapters and 256 MB\0",
        BAD_PART => b"parts must start and end at multiples of 1152 samples, keep the sample rate, and be joined whole\0",
        BAD_OPTION => b"an option is unknown, or a limit of the frequencies, of the bitrate or of what may be left for the end is not possible with the other settings\0",
        _ => b"internal error\0",
    };
    text.as_ptr().cast()
}

pub struct TagState {
    tag: Tag,
    bytes: Vec<u8>,
}

/// Runs `f` on a tag.
unsafe fn with_tag(t: *mut TagState, f: impl FnOnce(&mut TagState) -> Option<Result<(), TagError>>) -> u32 {
    let Some(t) = t.as_mut() else { return BAD_CALL };
    guard(INTERNAL_ERROR, || match f(t) {
        Some(Ok(())) => OK,
        Some(Err(_)) => BAD_TAG,
        None => BAD_CALL,
    })
}

/// Text from C. What is not UTF-8 is replaced.
unsafe fn string(p: *const c_char) -> Option<String> {
    (!p.is_null()).then(|| CStr::from_ptr(p).to_string_lossy().into_owned())
}

#[no_mangle]
pub extern "C" fn velvet_tag_new() -> *mut TagState {
    guard(std::ptr::null_mut(), || Box::into_raw(Box::new(TagState { tag: Tag::new(), bytes: Vec::new() })))
}

/// # Safety
/// `t` must be null or come from `velvet_tag_new`; `name` and `text` must be null or end with a zero.
#[no_mangle]
pub unsafe extern "C" fn velvet_tag_text(t: *mut TagState, name: *const c_char, text: *const c_char) -> u32 {
    with_tag(t, |t| Some(t.tag.text(&string(name)?, &string(text)?)))
}

/// # Safety
/// `t` must be null or come from `velvet_tag_new`; `image` must cover `size` bytes.
#[no_mangle]
pub unsafe extern "C" fn velvet_tag_cover(t: *mut TagState, image: *const u8, size: usize) -> u32 {
    with_tag(t, |t| Some(t.tag.cover(slice(image, Some(size))?)))
}

/// # Safety
/// `t` must be null or come from `velvet_tag_new`; `title` and `link` must be null or end with a zero; `image` must
/// be null or cover `size` bytes.
#[no_mangle]
pub unsafe extern "C" fn velvet_tag_chapter(t: *mut TagState, start_ms: u32, title: *const c_char, link: *const c_char, image: *const u8, size: usize) -> u32 {
    with_tag(t, |t| {
        let image = if image.is_null() { None } else { Some(slice(image, Some(size))?.to_vec()) };
        Some(t.tag.chapter(Chapter { start_ms, title: string(title)?, link: string(link), image }))
    })
}

/// # Safety
/// `t` must be null or come from `velvet_tag_new`; `size` must be null or writable.
#[no_mangle]
pub unsafe extern "C" fn velvet_tag_bytes(t: *mut TagState, duration_ms: u32, size: *mut usize) -> *const u8 {
    let code = with_tag(t, |t| {
        t.bytes.clear();
        Some(t.tag.bytes(duration_ms).map(|b| t.bytes = b))
    });
    let bytes = if code == OK { t.as_ref().map(|t| &t.bytes) } else { None };
    if let Some(n) = size.as_mut() {
        *n = bytes.map_or(0, |b| b.len());
    }
    bytes.map_or(std::ptr::null(), |b| b.as_ptr())
}

/// # Safety
/// `t` must be null or come from `velvet_tag_new`, and not be used again.
#[no_mangle]
pub unsafe extern "C" fn velvet_tag_free(t: *mut TagState) {
    if !t.is_null() {
        guard((), || drop(Box::from_raw(t)));
    }
}

/// Memory for callers without an allocator of their own, as in a browser. Multiples of 8 bytes. Null after a panic.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub extern "C" fn velvet_alloc(bytes: usize) -> *mut u64 {
    guard(std::ptr::null_mut(), || Box::into_raw(vec![0u64; bytes.div_ceil(8)].into_boxed_slice()).cast())
}

/// # Safety
/// `p` must be null or come from `velvet_alloc` with the same size.
#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn velvet_dealloc(p: *mut u64, bytes: usize) {
    if !p.is_null() {
        guard((), || drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(p, bytes.div_ceil(8)))));
    }
}
