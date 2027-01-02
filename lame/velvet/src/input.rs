//! Audio files for the command line: WAV (also RF64), AIFF and FLAC (RFC 9639).

use std::io::{self, Read, Seek};

pub type Result<T> = std::result::Result<T, String>;

/// Where the audio comes from. A file can go back to an earlier place, a pipe cannot.
pub trait Source: Read {
    /// The place in the input, if `go` can return to it.
    fn place(&mut self) -> Option<u64> {
        None
    }

    fn go(&mut self, _to: u64) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }
}

impl Source for &[u8] {}

impl Source for io::BufReader<io::Stdin> {}

impl Source for io::BufReader<std::fs::File> {
    fn place(&mut self) -> Option<u64> {
        // an error for pipes that have a name
        self.stream_position().ok()
    }

    fn go(&mut self, to: u64) -> io::Result<()> {
        self.seek(io::SeekFrom::Start(to)).map(drop)
    }
}

impl<S: Source + ?Sized> Source for Box<S> {
    fn place(&mut self) -> Option<u64> {
        (**self).place()
    }

    fn go(&mut self, to: u64) -> io::Result<()> {
        (**self).go(to)
    }
}

/// The most sound data that is kept in memory when a pipe sends it before its format.
const HELD: u64 = 1 << 28;

pub struct Input<R> {
    from: R,
    /// Sound data that had to be read before its format was known; it is read in place of `from`.
    held: Option<io::Cursor<Vec<u8>>>,
    pub rate: u32,
    pub channels: usize,
    /// Samples per channel, if the file knows.
    pub total: Option<u64>,
    kind: Kind,
}

enum PcmFmt {
    U8,
    I8,
    I16Le,
    I16Be,
    I24Le,
    I24Be,
    I32Le,
    I32Be,
    F32Le,
    F32Be,
    F64Le,
    F64Be,
}

enum Kind {
    /// Size of a sample, sample format, bytes left (without end where unknown), and reusable raw byte buffer.
    Pcm(usize, PcmFmt, u64, Vec<u8>),
    Flac(Box<Bits>, Vec<f32>),
}

fn failed(e: io::Error) -> String {
    if e.kind() == io::ErrorKind::UnexpectedEof { "the file ends too early".into() } else { e.to_string() }
}

fn bytes<const N: usize>(from: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0; N];
    from.read_exact(&mut b).map_err(failed)?;
    Ok(b)
}

fn skip(from: &mut impl Read, n: u64) -> Result<()> {
    io::copy(&mut from.take(n), &mut io::sink()).map_err(failed)?;
    Ok(())
}

/// The first bytes of a chunk, as far as they matter, and the rest skipped.
fn body(from: &mut impl Read, len: u64) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    from.take(len.min(64)).read_to_end(&mut b).map_err(failed)?;
    skip(from, len + (len & 1) - len.min(64))?;
    Ok(b)
}

impl<R: Source> Input<R> {
    pub fn open(mut from: R) -> Result<Self> {
        let mut head: [u8; 4] = bytes(&mut from).map_err(|_| "neither WAV, AIFF nor FLAC")?;
        if &head[..3] == b"ID3" {
            // some programs put a tag in front of a FLAC file
            let b: [u8; 6] = bytes(&mut from)?;
            // version 2.4 may repeat its 10 bytes of header behind the tag
            let footer = if head[3] == 4 && b[1] & 0x10 != 0 { 10 } else { 0 };
            skip(&mut from, b[2..].iter().fold(0, |n, &x| n << 7 | (x & 127) as u64) + footer)?;
            head = bytes(&mut from)?;
        }
        match &head {
            b"RIFF" | b"RF64" | b"BW64" => Self::wav(from, &head != b"RIFF"),
            b"FORM" => Self::aiff(from),
            b"fLaC" => Self::flac(from),
            _ => Err("neither WAV, AIFF nor FLAC".into()),
        }
    }

    fn wav(mut from: R, long: bool) -> Result<Self> {
        let top: [u8; 8] = bytes(&mut from)?;
        if &top[4..] != b"WAVE" {
            return Err("not a WAV file".into());
        }
        // the long kinds have their sizes in the ds64 chunk
        let mut whole = if long { 0 } else { u32::from_le_bytes(top[..4].try_into().unwrap()) as u64 };
        let mut format = None;
        let mut size64 = None;
        loop {
            let head: [u8; 8] = bytes(&mut from).map_err(|_| "no audio data")?;
            let len = u32::from_le_bytes(head[4..].try_into().unwrap());
            if &head[..4] == b"data" {
                let (tag, channels, rate, bits, block): (u16, u16, u32, u16, u16) = format.ok_or("no format before the data")?;
                // A block that is larger than its samples need says how many bytes each sample takes. The sample
                // is then at the top of them, as for wValidBitsPerSample, with padding below: the whole container
                // is read as one number. A block that is too small can only be a mistake of the writer.
                let least = (bits as usize).div_ceil(8);
                let width = match (block as usize, channels as usize) {
                    (b, c) if c > 0 && b > least * c && b % c == 0 => b / c,
                    (b, c) if c > 0 && b > least * c => return Err(format!("blocks of {b} bytes do not divide into {c} channels")),
                    _ => least,
                };
                let fmt = match (tag, bits, width) {
                    // bytes are unsigned, larger numbers signed: which of them a byte in a larger container is, nobody knows
                    (1, 1..=8, 1) => PcmFmt::U8,
                    (1, 9..=16, 2) => PcmFmt::I16Le,
                    (1, 9..=24, 3) => PcmFmt::I24Le,
                    (1, 9..=32, 4) => PcmFmt::I32Le,
                    (3, 32, 4) => PcmFmt::F32Le,
                    (3, 64, 8) => PcmFmt::F64Le,
                    _ if width != least => return Err(format!("unsupported sample format {tag}, {bits} bits in {width} bytes")),
                    _ => return Err(format!("unsupported sample format {tag}, {bits} bits")),
                };
                // Programs that write to a pipe do not know the length. They leave all ones, or zeros in both sizes;
                // an empty data chunk in a file that knows its own size is empty.
                let left = match len {
                    u32::MAX if long => size64.filter(|&n| n > 0),
                    u32::MAX => None,
                    0 if whole == 0 || whole == u32::MAX as u64 => None,
                    _ => Some(len as u64),
                };
                return Ok(Self::pcm(from, rate, channels, width, fmt, left));
            }
            let b = body(&mut from, len as u64)?;
            let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
            if &head[..4] == b"ds64" && b.len() >= 16 {
                size64 = Some(u64::from_le_bytes(b[8..16].try_into().unwrap()));
                if long {
                    whole = u64::from_le_bytes(b[..8].try_into().unwrap());
                }
            }
            if &head[..4] == b"fmt " && b.len() >= 16 {
                let tag = if u16_at(0) == 0xfffe && b.len() >= 26 { u16_at(24) } else { u16_at(0) };
                format = Some((tag, u16_at(2), u32::from_le_bytes(b[4..8].try_into().unwrap()), u16_at(14), u16_at(12)));
            }
        }
    }

    fn pcm(from: R, rate: u32, channels: u16, width: usize, fmt: PcmFmt, left: Option<u64>) -> Self {
        let channels = channels as usize;
        let total = left.map(|n| n / (width * channels).max(1) as u64);
        Input { from, held: None, rate, channels, total, kind: Kind::Pcm(width, fmt, left.unwrap_or(u64::MAX), Vec::new()) }
    }

    fn aiff(mut from: R) -> Result<Self> {
        let kind: [u8; 8] = bytes(&mut from)?;
        if &kind[4..] != b"AIFF" && &kind[4..] != b"AIFC" {
            return Err("not an AIFF file".into());
        }
        let mut format = None;
        // sound data in front of its format, which is allowed: its size, and its place or the data itself
        let mut early: Option<(u64, Option<u64>, Vec<u8>)> = None;
        loop {
            let head: [u8; 8] = bytes(&mut from).map_err(|_| if early.is_some() { "no format in the AIFF file" } else { "no audio data" })?;
            let len = u32::from_be_bytes(head[4..].try_into().unwrap()) as u64;
            if &head[..4] == b"SSND" && early.is_none() {
                if let Some(format) = format {
                    return Self::sound(from, format, len, None);
                }
                let padded = len + (len & 1);
                early = Some(match from.place() {
                    _ if len < 8 => return Err("no format before the data".into()),
                    Some(at) => {
                        from.go(at + padded).map_err(failed)?;
                        (len, Some(at), Vec::new())
                    }
                    None if len <= HELD => {
                        let mut b = Vec::new();
                        (&mut from).take(len).read_to_end(&mut b).map_err(failed)?;
                        if (b.len() as u64) < len {
                            return Err("the file ends too early".into());
                        }
                        skip(&mut from, len & 1)?;
                        (len, None, b)
                    }
                    None => return Err("the sound data comes before the format and is too long to keep in memory: this AIFF file cannot be read from a pipe".into()),
                });
                continue;
            }
            let b = body(&mut from, len)?;
            if &head[..4] == b"COMM" && b.len() >= 18 {
                // the rate is a float of 80 bits
                let power = u16::from_be_bytes([b[8], b[9]]) as i32 - 16383;
                let rate = (0..32).contains(&power).then(|| (u64::from_be_bytes(b[10..18].try_into().unwrap()) >> (63 - power)) as u32);
                let coding = if b.len() >= 22 { b[18..22].try_into().unwrap() } else { *b"NONE" };
                let f = (u16::from_be_bytes([b[0], b[1]]), u32::from_be_bytes(b[2..6].try_into().unwrap()), u16::from_be_bytes([b[6], b[7]]), rate.unwrap_or(0), coding);
                format = Some(f);
                match early.take() {
                    Some((len, Some(at), _)) => {
                        from.go(at).map_err(failed)?;
                        return Self::sound(from, f, len, None);
                    }
                    Some((len, None, data)) => return Self::sound(from, f, len, Some(data)),
                    None => {}
                }
            }
        }
    }

    /// The sound of an AIFF file: `from` is behind the head of its chunk of `len` bytes, unless the chunk is in `held`.
    fn sound(mut from: R, format: (u16, u32, u16, u32, [u8; 4]), len: u64, held: Option<Vec<u8>>) -> Result<Self> {
        let (channels, frames, bits, rate, coding) = format;
        let mut held = held.map(io::Cursor::new);
        let offset = {
            let mut from: &mut dyn Read = match &mut held {
                Some(h) => h,
                None => &mut from,
            };
            let offset = u32::from_be_bytes(bytes::<8>(&mut from)?[..4].try_into().unwrap()) as u64;
            skip(&mut from, offset)?;
            offset
        };
        let fmt = match (&coding, bits) {
            (b"NONE" | b"twos", 1..=8) => PcmFmt::I8,
            (b"NONE" | b"twos", 9..=16) => PcmFmt::I16Be,
            (b"NONE" | b"in24", 17..=24) => PcmFmt::I24Be,
            (b"NONE" | b"in32", 25..=32) => PcmFmt::I32Be,
            (b"sowt", 16) => PcmFmt::I16Le,
            (b"fl32" | b"FL32", _) => PcmFmt::F32Be,
            (b"fl64" | b"FL64", _) => PcmFmt::F64Be,
            _ => return Err(format!("unsupported sample format {}, {bits} bits", String::from_utf8_lossy(&coding))),
        };
        let width = match &coding.map(|c| c.to_ascii_lowercase()) {
            b"fl32" => 4,
            b"fl64" => 8,
            _ => bits.div_ceil(8) as usize,
        };
        let said = frames as u64 * width as u64 * channels as u64;
        let left = if len < 8 {
            // too small for its own head: written to a pipe, so the count is all there is, and no count means all
            (frames > 0).then_some(said)
        } else {
            // other chunks may follow, and some programs leave the count empty
            let there = (len - 8).saturating_sub(offset);
            Some(if frames == 0 { there } else { said.min(there) })
        };
        let mut input = Self::pcm(from, rate, channels, width, fmt, left);
        input.held = held;
        Ok(input)
    }

    fn flac(mut from: R) -> Result<Self> {
        let mut info = None;
        loop {
            let head: [u8; 4] = bytes(&mut from)?;
            let b = {
                let len = u32::from_be_bytes([0, head[1], head[2], head[3]]) as u64;
                let mut b = Vec::new();
                (&mut from).take(len.min(34)).read_to_end(&mut b).map_err(failed)?;
                skip(&mut from, len - len.min(34))?;
                b
            };
            if head[0] & 127 == 0 && b.len() == 34 {
                info = Some(u64::from_be_bytes(b[10..18].try_into().unwrap()));
            }
            if head[0] >> 7 == 1 {
                break;
            }
        }
        let info = info.ok_or("no stream information in the FLAC file")?;
        let total = info & ((1 << 36) - 1);
        let bits = Bits { depth: (info >> 36 & 31) as u32 + 1, total, ..Default::default() };
        let channels = (info >> 41 & 7) as usize + 1;
        Ok(Input { from, held: None, rate: (info >> 44) as u32, channels, total: (total > 0).then_some(total), kind: Kind::Flac(Box::new(bits), Vec::new()) })
    }

    /// Replaces the contents of `pcm` by about `frames` further samples per channel; none at the end.
    pub fn read(&mut self, frames: usize, pcm: &mut Vec<f32>) -> Result<()> {
        pcm.clear();
        match &mut self.kind {
            Kind::Pcm(width, fmt, left, bytes) => {
                let frame = *width * self.channels;
                let n = (frames as u64 * frame as u64).min(*left) as usize;
                bytes.resize(n, 0);
                let from: &mut dyn Read = match &mut self.held {
                    Some(held) => held,
                    None => &mut self.from,
                };
                let mut got = 0;
                while got < n {
                    match from.read(&mut bytes[got..n]) {
                        Ok(0) => break,
                        Ok(k) => got += k,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(failed(e)),
                    }
                }
                bytes.truncate(got);
                *left -= bytes.len() as u64;
                bytes.truncate(bytes.len() / frame * frame);
                let n_samples = bytes.len() / *width;
                pcm.reserve(n_samples);
                match fmt {
                    PcmFmt::U8 => pcm.extend(bytes.iter().map(|&b| (b as f32 - 128.0) * (1.0 / 128.0))),
                    PcmFmt::I8 => pcm.extend(bytes.iter().map(|&b| b as i8 as f32 * (1.0 / 128.0))),
                    PcmFmt::I16Le => {
                        const S: f32 = 1.0 / 32768.0;
                        let chunks = bytes.chunks_exact(8);
                        let rem = chunks.remainder();
                        for b in chunks {
                            let s0 = i16::from_le_bytes([b[0], b[1]]) as f32 * S;
                            let s1 = i16::from_le_bytes([b[2], b[3]]) as f32 * S;
                            let s2 = i16::from_le_bytes([b[4], b[5]]) as f32 * S;
                            let s3 = i16::from_le_bytes([b[6], b[7]]) as f32 * S;
                            pcm.extend_from_slice(&[s0, s1, s2, s3]);
                        }
                        pcm.extend(rem.chunks_exact(2).map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 * S));
                    }
                    PcmFmt::I16Be => pcm.extend(bytes.chunks_exact(2).map(|b| i16::from_be_bytes([b[0], b[1]]) as f32 * (1.0 / 32768.0))),
                    PcmFmt::I24Le => {
                        const S: f32 = 1.0 / 8388608.0;
                        let chunks = bytes.chunks_exact(12);
                        let rem = chunks.remainder();
                        for b in chunks {
                            let s0 = (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 * S;
                            let s1 = (i32::from_le_bytes([0, b[3], b[4], b[5]]) >> 8) as f32 * S;
                            let s2 = (i32::from_le_bytes([0, b[6], b[7], b[8]]) >> 8) as f32 * S;
                            let s3 = (i32::from_le_bytes([0, b[9], b[10], b[11]]) >> 8) as f32 * S;
                            pcm.extend_from_slice(&[s0, s1, s2, s3]);
                        }
                        pcm.extend(rem.chunks_exact(3).map(|b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 * S));
                    }
                    PcmFmt::I24Be => pcm.extend(bytes.chunks_exact(3).map(|b| (i32::from_be_bytes([b[0], b[1], b[2], 0]) >> 8) as f32 * (1.0 / 8388608.0))),
                    PcmFmt::I32Le => pcm.extend(bytes.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 * (1.0 / 2147483648.0))),
                    PcmFmt::I32Be => pcm.extend(bytes.chunks_exact(4).map(|b| i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f32 * (1.0 / 2147483648.0))),
                    PcmFmt::F32Le => pcm.extend(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))),
                    PcmFmt::F32Be => pcm.extend(bytes.chunks_exact(4).map(|b| f32::from_be_bytes([b[0], b[1], b[2], b[3]]))),
                    PcmFmt::F64Le => pcm.extend(bytes.chunks_exact(8).map(|b| f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32)),
                    PcmFmt::F64Be => pcm.extend(bytes.chunks_exact(8).map(|b| f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32)),
                }
            }
            Kind::Flac(bits, block) => {
                while pcm.len() < frames * self.channels && bits.frame(&mut self.from, self.channels, block)? {
                    pcm.append(block);
                }
            }
        }
        Ok(())
    }
}

/// Reads a FLAC stream bit by bit, using an internal byte buffer to avoid per-byte Read calls.
struct Bits {
    acc: u64,
    n: u32,
    crc: u16,
    /// Bits per sample of the stream.
    depth: u32,
    /// Samples per channel that the stream says it has, 0 if it does not know, and frames and samples so far.
    total: u64,
    frames: u64,
    done: u64,
    buf: [u8; 8192],
    pos: usize,
    len: usize,
}

impl Default for Bits {
    fn default() -> Self {
        Bits { acc: 0, n: 0, crc: 0, depth: 0, total: 0, frames: 0, done: 0, buf: [0; 8192], pos: 0, len: 0 }
    }
}

const DAMAGED: &str = "the FLAC file is damaged";

impl Bits {
    #[inline(always)]
    fn next_byte(&mut self, from: &mut impl Read) -> Result<Option<u8>> {
        if self.pos >= self.len {
            self.pos = 0;
            self.len = from.read(&mut self.buf).map_err(failed)?;
            if self.len == 0 {
                return Ok(None);
            }
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    #[inline(always)]
    fn byte(&mut self, from: &mut impl Read) -> Result<()> {
        let b = self.next_byte(from)?.ok_or_else(|| "the file ends too early".to_string())?;
        self.crc = CRC[(self.crc >> 8) as usize ^ b as usize] ^ (self.crc << 8);
        self.acc = (self.acc << 8) | b as u64;
        self.n += 8;
        Ok(())
    }

    /// Up to 32 bits.
    #[inline(always)]
    fn get(&mut self, from: &mut impl Read, bits: u32) -> Result<u32> {
        while self.n < bits {
            self.byte(from)?;
        }
        self.n -= bits;
        Ok((self.acc >> self.n & ((1u64 << bits) - 1)) as u32)
    }

    /// A signed number of up to 33 bits.
    fn signed(&mut self, from: &mut impl Read, bits: u32) -> Result<i64> {
        if bits == 0 {
            return Ok(0);
        }
        let high = bits.saturating_sub(16);
        let v = (self.get(from, high)? as u64) << (bits - high) | self.get(from, bits - high)? as u64;
        Ok((v << (64 - bits)) as i64 >> (64 - bits))
    }

    /// Zeros up to the next one.
    #[inline(always)]
    fn unary(&mut self, from: &mut impl Read) -> Result<u32> {
        let mut zeros = 0u32;
        loop {
            let rest = self.acc & ((1u64 << self.n) - 1);
            if rest != 0 {
                let at = 63 - rest.leading_zeros();
                zeros += self.n - 1 - at;
                self.n = at;
                return Ok(zeros);
            }
            zeros = zeros.checked_add(self.n).ok_or(DAMAGED)?;
            self.n = 0;
            self.byte(from)?;
        }
    }

    /// The next frame, samples of all channels in turn. False at the end.
    fn frame(&mut self, from: &mut impl Read, channels: usize, out: &mut Vec<f32>) -> Result<bool> {
        (self.n, self.crc) = (0, 0);
        let Some(first) = self.next_byte(from)? else {
            return self.end();
        };
        if first != 0xff {
            self.tail(from, first)?;
            return self.end();
        }
        self.crc = CRC[(self.crc >> 8) as usize ^ first as usize] ^ (self.crc << 8);
        self.acc = (self.acc << 8) | first as u64;
        self.n = 8;
        let head = self.get(from, 8)? << 8 | self.get(from, 8)?;
        if head >> 1 != 0xfff8 >> 1 {
            return Err(DAMAGED.into());
        }
        let (size, rate) = (self.get(from, 4)?, self.get(from, 4)?);
        let (layout, depth) = (self.get(from, 4)? as usize, self.get(from, 3)?);
        self.get(from, 1)?;
        // Frames count themselves, or say their first sample where their sizes vary: so a missing frame shows.
        if self.number(from)? != if head & 1 == 1 { self.done } else { self.frames } {
            return Err(DAMAGED.into());
        }
        let size = match size {
            1 => 192,
            2..=5 => 576 << (size - 2),
            6 => self.get(from, 8)? as usize + 1,
            7 => self.get(from, 16)? as usize + 1,
            8.. => 256 << (size - 8),
            0 => return Err(DAMAGED.into()),
        };
        self.get(from, [0, 8, 16, 16][rate.saturating_sub(11) as usize % 4])?;
        self.get(from, 8)?;
        let depth = [self.depth, 8, 12, 0, 16, 20, 24, 32][depth as usize];
        let own = if layout < 8 { layout + 1 } else { 2 };
        if own != channels || layout > 10 || depth < 4 {
            return Err(DAMAGED.into());
        }
        let mut x = vec![vec![0i64; size]; channels];
        for (ch, x) in x.iter_mut().enumerate() {
            // a difference needs one bit more
            self.channel(from, depth + matches!((layout, ch), (8 | 10, 1) | (9, 0)) as u32, x)?;
        }
        self.n = 0;
        self.get(from, 16)?;
        if self.crc != 0 {
            return Err(DAMAGED.into());
        }
        if let [a, b] = &mut x[..] {
            for (a, b) in a.iter_mut().zip(b) {
                match layout {
                    8 => *b = *a - *b,
                    9 => *a += *b,
                    10 => {
                        let mid = *a << 1 | *b & 1;
                        (*a, *b) = ((mid + *b) >> 1, (mid - *b) >> 1);
                    }
                    _ => {}
                }
            }
        }
        self.frames += 1;
        self.done += size as u64;
        if self.total > 0 && self.done > self.total {
            return Err("the FLAC file has more samples than it says".into());
        }
        let scale = 1.0 / (1u64 << (depth - 1)) as f32;
        out.extend((0..size).flat_map(|i| x.iter().map(move |x| x[i] as f32 * scale)));
        Ok(true)
    }

    /// The number of a frame or of its first sample, coded like a character of up to seven bytes.
    fn number(&mut self, from: &mut impl Read) -> Result<u64> {
        let lead = self.get(from, 8)?;
        let bytes = (lead as u8).leading_ones();
        if bytes == 1 || bytes == 8 {
            return Err(DAMAGED.into());
        }
        let mut v = (lead & (0x7f >> bytes)) as u64;
        for _ in 1..bytes {
            let b = self.get(from, 8)?;
            if b >> 6 != 2 {
                return Err(DAMAGED.into());
            }
            v = v << 6 | (b & 63) as u64;
        }
        Ok(v)
    }

    /// What may follow the last frame up to the end of the file: zeros, or an ID3v1 tag of 128 bytes.
    fn tail(&mut self, from: &mut impl Read, first: u8) -> Result<()> {
        if first != 0 && first != b'T' {
            return Err(DAMAGED.into());
        }
        let mut start = [first, 0, 0];
        let mut n = 1;
        while let Some(b) = self.next_byte(from)? {
            if if first == 0 { b != 0 } else { n == 128 } {
                return Err(DAMAGED.into());
            }
            if n < 3 {
                start[n] = b;
            }
            n += 1;
        }
        if first == 0 || (start == *b"TAG" && n == 128) {
            Ok(())
        } else {
            Err(DAMAGED.into())
        }
    }

    /// False for the end of the stream, if it is as long as it says.
    fn end(&self) -> Result<bool> {
        if self.total > 0 && self.done != self.total {
            return Err(format!("the FLAC file ends too early, after {} of {} samples", self.done, self.total));
        }
        Ok(false)
    }

    fn channel(&mut self, from: &mut impl Read, depth: u32, x: &mut [i64]) -> Result<()> {
        let kind = self.get(from, 7)?;
        let wasted = if self.get(from, 1)? == 1 { self.unary(from)? + 1 } else { 0 };
        let depth = depth.checked_sub(wasted).filter(|&d| d > 0).ok_or(DAMAGED)?;
        let order = match kind {
            8..=12 => kind as usize - 8,
            32..=63 => kind as usize - 31,
            _ => 0,
        };
        if order > x.len() {
            return Err(DAMAGED.into());
        }
        match kind {
            0 => {
                let v = self.signed(from, depth)?;
                x.fill(v);
            }
            1 => {
                for x in x.iter_mut() {
                    *x = self.signed(from, depth)?;
                }
            }
            8..=12 | 32..=63 => {
                for x in &mut x[..order] {
                    *x = self.signed(from, depth)?;
                }
                const FIXED: [&[i64]; 5] = [&[], &[1], &[2, -1], &[3, -3, 1], &[4, -6, 4, -1]];
                let mut own = [0i64; 32];
                let (weights, shift) = if kind < 32 {
                    (FIXED[order], 0)
                } else {
                    let precision = self.get(from, 4)? + 1;
                    let shift = self.get(from, 5)?;
                    if precision == 16 || shift > 15 {
                        return Err(DAMAGED.into());
                    }
                    for w in &mut own[..order] {
                        *w = self.signed(from, precision)?;
                    }
                    (&own[..order], shift)
                };
                self.residual(from, order, x)?;
                for i in order..x.len() {
                    let sum = weights.iter().zip(x[..i].iter().rev()).fold(0i64, |s, (w, x)| s.wrapping_add(w.wrapping_mul(*x)));
                    // damage must not make the numbers grow without end
                    x[i] = ((sum >> shift) + x[i]).clamp(-(1 << 33), 1 << 33);
                }
            }
            _ => return Err(DAMAGED.into()),
        }
        x.iter_mut().for_each(|x| *x <<= wasted);
        Ok(())
    }

    fn residual(&mut self, from: &mut impl Read, order: usize, x: &mut [i64]) -> Result<()> {
        let method = self.get(from, 2)?;
        let parts = 1usize << self.get(from, 4)?;
        if method > 1 || x.len() % parts != 0 || x.len() / parts < order {
            return Err(DAMAGED.into());
        }
        let width = 4 + method;
        let len = x.len() / parts;
        for (i, part) in x.chunks_exact_mut(len).enumerate() {
            let part = &mut part[if i == 0 { order } else { 0 }..];
            let k = self.get(from, width)?;
            if k == (1 << width) - 1 {
                let bits = self.get(from, 5)?;
                for x in part {
                    *x = self.signed(from, bits)?;
                }
            } else {
                for x in part {
                    let v = (self.unary(from)? as u64) << k | self.get(from, k)? as u64;
                    *x = (v >> 1) as i64 ^ -((v & 1) as i64);
                }
            }
        }
        Ok(())
    }
}

/// CRC-16 with the polynomial 0x8005.
const CRC: [u16; 256] = {
    let mut t = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u16) << 8;
        let mut k = 0;
        while k < 8 {
            c = c << 1 ^ if c >> 15 == 1 { 0x8005 } else { 0 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(file: &[u8]) -> Result<(u32, usize, Vec<f32>)> {
        let mut i = Input::open(file)?;
        let (mut all, mut some) = (Vec::new(), Vec::new());
        loop {
            i.read(1000, &mut some)?;
            if some.is_empty() {
                return Ok((i.rate, i.channels, all));
            }
            all.append(&mut some);
        }
    }

    #[test]
    fn aiff_and_wav_agree() {
        let mut wav = b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x02\0\x44\xac\0\0\0\0\0\0\x04\0\x10\0data\x08\0\0\0".to_vec();
        wav.extend([1i16, -2, 300, -32768].iter().flat_map(|x| x.to_le_bytes()));
        let mut aiff = b"FORM\0\0\0\0AIFFCOMM\0\0\0\x12\0\x02\0\0\0\x02\0\x10\x40\x0e\xac\x44\0\0\0\0\0\0SSND\0\0\0\x10\0\0\0\0\0\0\0\0".to_vec();
        aiff.extend([1i16, -2, 300, -32768].iter().flat_map(|x| x.to_be_bytes()));
        let a = samples(&wav).unwrap();
        assert_eq!((a.0, a.1, a.2.len()), (44100, 2, 4));
        assert_eq!(a, samples(&aiff).unwrap());
    }

    /// A reader without a way back that is no slice, and one with.
    struct Pipe<R>(R);

    impl<R: Read> Read for Pipe<R> {
        fn read(&mut self, to: &mut [u8]) -> io::Result<usize> {
            self.0.read(to)
        }
    }

    impl<R: Read> Source for Pipe<R> {}

    struct Disk<'a>(io::Cursor<&'a [u8]>);

    impl Read for Disk<'_> {
        fn read(&mut self, to: &mut [u8]) -> io::Result<usize> {
            self.0.read(to)
        }
    }

    impl Source for Disk<'_> {
        fn place(&mut self) -> Option<u64> {
            Some(self.0.position())
        }

        fn go(&mut self, to: u64) -> io::Result<()> {
            self.0.set_position(to);
            Ok(())
        }
    }

    fn chunk(name: &[u8; 4], body: &[u8], little: bool) -> Vec<u8> {
        let len = body.len() as u32;
        let mut c = [&name[..], &if little { len.to_le_bytes() } else { len.to_be_bytes() }, body].concat();
        c.resize(c.len() + (body.len() & 1), 0);
        c
    }

    /// The start of a WAV file up to the size of its data, with sizes as given.
    fn wav_head(kind: &[u8; 4], whole: u32, before: &[u8], format: (u16, u16, u16, u16), data: u32) -> Vec<u8> {
        let (tag, channels, bits, block) = format;
        let mut fmt = Vec::new();
        for x in [tag, channels, 44100, 0, 0, 0, block, bits] {
            fmt.extend(x.to_le_bytes());
        }
        [kind, &whole.to_le_bytes()[..], b"WAVE", before, &chunk(b"fmt ", &fmt, true), b"data", &data.to_le_bytes()].concat()
    }

    const NOISE: [i16; 6] = [1, -2, 300, -32768, 32767, 77];

    #[test]
    fn wav_lengths() {
        let data: Vec<u8> = NOISE.iter().flat_map(|x| x.to_le_bytes()).collect();
        let list = chunk(b"LIST", &[0x7f; 100], true);
        let stereo = (1, 2, 16, 4);
        let file = |kind: &[u8; 4], whole: Option<u32>, before: &[u8], len: u32| {
            let rest = [&data[..], &list].concat();
            let whole = whole.unwrap_or(4 + before.len() as u32 + 24 + 8 + rest.len() as u32);
            samples(&[wav_head(kind, whole, before, stereo, len), rest].concat()).unwrap().2.len()
        };
        let ds64 = |n: u64, whole: u64| chunk(b"ds64", &[whole.to_le_bytes(), n.to_le_bytes(), [0; 8]].concat(), true);
        // the size is believed, and what follows the data is not audio
        assert_eq!(file(b"RIFF", None, &[], 12), 6);
        assert_eq!(file(b"RF64", Some(u32::MAX), &ds64(12, 500), u32::MAX), 6);
        assert_eq!(file(b"BW64", Some(u32::MAX), &ds64(12, 500), 8), 4);
        // an empty chunk in a file that knows its size is empty
        assert_eq!(file(b"RIFF", None, &[], 0), 0);
        assert_eq!(file(b"RF64", Some(u32::MAX), &ds64(0, 500), 0), 0);
        // written to a pipe: all up to the end
        let all = (12 + 108) / 2;
        assert_eq!(file(b"RIFF", None, &[], u32::MAX), all);
        assert_eq!(file(b"RIFF", Some(0), &[], 0), all);
        assert_eq!(file(b"RIFF", Some(u32::MAX), &[], 0), all);
        assert_eq!(file(b"RF64", Some(u32::MAX), &ds64(0, 0), u32::MAX), all);
        assert_eq!(file(b"RF64", Some(u32::MAX), &[], u32::MAX), all);
        // two gigabytes and more are a length like any other
        for len in [0x7fff_f000, 0x8000_0000, 0xffff_fffe] {
            let head = wav_head(b"RIFF", len + 36, &[], stereo, len);
            assert_eq!(Input::open(&head[..]).unwrap().total, Some(len as u64 / 4));
        }
    }

    #[test]
    fn wav_samples_in_larger_containers() {
        let file = |format, data: &[u8]| samples(&[&wav_head(b"RIFF", 0, &[], format, data.len() as u32), data].concat());
        // 24 bits at the top of 4 bytes are the same as 32 bits
        let wide: Vec<u8> = [0x123456i32, -0x800000, 0x7fffff, -1].iter().flat_map(|x| (x << 8).to_le_bytes()).collect();
        let plain = file((1, 2, 32, 8), &wide).unwrap();
        assert_eq!(plain.2.len(), 4);
        assert!((plain.2[0] - 0x123456 as f32 / 8388608.0).abs() < 1e-6 && plain.2[1] == -1.0);
        assert_eq!(file((1, 2, 24, 8), &wide).unwrap(), plain);
        assert_eq!(file((1, 1, 20, 4), &wide).unwrap().2, plain.2);
        // 12 bits at the top of 2 bytes
        let short: Vec<u8> = [0x7ff0i16, -0x8000].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(file((1, 2, 12, 4), &short).unwrap().2, [0x7ff0 as f32 / 32768.0, -1.0]);
        assert_eq!(file((1, 1, 12, 4), &[0, 0, 0xf0, 0x7f, 0, 0, 0, 0x80]).unwrap().2, [0x7ff0 as f32 / 32768.0, -1.0]);
        // a block that is too small is a mistake, and the samples say enough
        assert_eq!(file((1, 2, 16, 2), &short).unwrap().2.len(), 2);
        assert_eq!(file((1, 2, 16, 0), &short).unwrap().2.len(), 2);
        // not known what is meant
        assert!(file((1, 2, 16, 7), &wide).unwrap_err().contains("blocks of 7 bytes"));
        assert!(file((1, 2, 8, 4), &wide).unwrap_err().contains("8 bits in 2 bytes"));
        assert!(file((3, 1, 32, 8), &wide).unwrap_err().contains("32 bits in 8 bytes"));
        assert!(file((1, 1, 24, 8), &wide).is_err());
    }

    /// An AIFF file with stereo sound of 16 bits, the format behind the sound if `late`.
    fn aiff(frames: u32, sound: &[u8], late: bool, after: &[u8]) -> Vec<u8> {
        let comm = chunk(b"COMM", &[&[0, 2][..], &frames.to_be_bytes(), b"\0\x10\x40\x0e\xac\x44\0\0\0\0\0\0"].concat(), false);
        // three bytes are skipped
        let ssnd = chunk(b"SSND", &[&[0, 0, 0, 3, 0, 0, 0, 0, 9, 9, 9][..], sound].concat(), false);
        let name = chunk(b"NAME", b"abc", false);
        let parts = if late { [&ssnd[..], &name, &comm] } else { [&name[..], &comm, &ssnd] };
        [b"FORM\0\0\0\0AIFF", &parts.concat()[..], after].concat()
    }

    #[test]
    fn aiff_chunks_in_any_order() {
        let sound: Vec<u8> = NOISE.iter().flat_map(|x| x.to_be_bytes()).collect();
        let good = samples(&aiff(3, &sound, false, &[])).unwrap();
        assert_eq!(good.2.len(), 6);
        let after = chunk(b"ID3 ", &[0x7f; 100], false);
        for frames in [3, 0, 1000] {
            // the sound ends with its chunk, whatever the count says
            assert_eq!(samples(&aiff(frames, &sound, false, &after)).unwrap(), good);
            // kept in memory, or found again
            let late = aiff(frames, &sound, true, &after);
            assert_eq!(samples(&late[..]).unwrap(), good);
            let mut i = Input::open(Disk(io::Cursor::new(&late))).unwrap();
            let mut pcm = Vec::new();
            i.read(1000, &mut pcm).unwrap();
            assert_eq!((pcm, i.held.is_none()), (good.2.clone(), true));
        }
        assert_eq!(samples(&aiff(2, &sound, true, &[])).unwrap().2, good.2[..4]);
        assert_eq!(samples(&aiff(3, &sound, true, &[])[..40]).unwrap_err(), "the file ends too early");
        assert_eq!(samples(&[b"FORM\0\0\0\0AIFF", &chunk(b"SSND", &[0; 20], false)[..]].concat()).unwrap_err(), "no format in the AIFF file");
        // too much to keep
        let long = [&b"FORM\0\0\0\0AIFFSSND"[..], &(HELD as u32 + 1).to_be_bytes()].concat();
        assert!(Input::open(Pipe(long.chain(io::repeat(0)))).err().unwrap().contains("cannot be read from a pipe"));
        // a sound chunk without a size, as a pipe gets it, has the samples that are counted or all there are
        let mut open = aiff(2, &sound, false, &after);
        let at = open.windows(4).position(|w| w == b"SSND").unwrap();
        open[at + 4..at + 8].fill(0);
        assert_eq!(samples(&open).unwrap().2, good.2[..4]);
        open[at - 16..at - 12].fill(0);
        assert_eq!(samples(&open).unwrap().2.len(), (12 + 108) / 2);
    }

    /// A number in a frame header of FLAC.
    fn coded(n: u64) -> Vec<u8> {
        if n < 128 {
            return vec![n as u8];
        }
        let more = (2..=7).find(|k| n < 1 << (5 * k + 1)).unwrap();
        let mut b = vec![(0xff00u32 >> more) as u8 | (n >> (6 * (more - 1))) as u8];
        b.extend((0..more - 1).rev().map(|k| 0x80 | (n >> (6 * k)) as u8 & 63));
        b
    }

    /// A FLAC frame of plain samples, mono, 16 bits.
    fn flac_frame(number: u64, varies: bool, x: &[i16]) -> Vec<u8> {
        let mut f = vec![0xff, 0xf8 | varies as u8, 0x60, 0];
        f.extend(coded(number));
        f.push(x.len() as u8 - 1);
        let crc8 = f.iter().fold(0u8, |c, &b| (0..8).fold(c ^ b, |c, _| c << 1 ^ if c >> 7 == 1 { 7 } else { 0 }));
        f.extend([crc8, 2]);
        f.extend(x.iter().flat_map(|x| x.to_be_bytes()));
        let crc = f.iter().fold(0u16, |c, &b| CRC[(c >> 8) as usize ^ b as usize] ^ (c << 8));
        f.extend(crc.to_be_bytes());
        f
    }

    fn flac_head(total: u64) -> Vec<u8> {
        let mut h = b"fLaC\x80\0\0\x22\0\x64\0\x64\0\0\0\0\0\0".to_vec();
        h.extend((44100u64 << 44 | 15 << 36 | total).to_be_bytes());
        h.extend([0; 16]);
        h
    }

    #[test]
    fn flac_must_be_whole() {
        let x: Vec<i16> = (0..450).map(|i| (i * 7919 % 2001 - 1000) as i16).collect();
        let want: Vec<f32> = x.iter().map(|&x| x as f32 / 32768.0).collect();
        for varies in [false, true] {
            // the last frame is shorter
            let frames: Vec<Vec<u8>> = x.chunks(100).enumerate().map(|(i, x)| flac_frame(if varies { i as u64 * 100 } else { i as u64 }, varies, x)).collect();
            let file = |total: u64, frames: &[&[u8]], tail: &[u8]| samples(&[&flac_head(total)[..], &frames.concat(), tail].concat()).map(|s| s.2);
            let all: Vec<&[u8]> = frames.iter().map(|f| &f[..]).collect();
            let v1 = [&b"TAG"[..], &[b'a'; 125]].concat();
            for tail in [&[][..], &[0], &[0; 5000], &v1] {
                assert_eq!(file(450, &all, tail).unwrap(), want);
                assert_eq!(file(0, &all, tail).unwrap(), want);
            }
            // tags in front, also with the footer of version 2.4
            for (flags, footer) in [(0, &[][..]), (0x10, &b"3DI\x04\0\x10\0\0\0\x07"[..])] {
                let tagged = [&[b'I', b'D', b'3', 4, 0, flags, 0, 0, 0, 7, 1, 2, 3, 4, 5, 6, 7][..], footer, &flac_head(450), &all.concat()].concat();
                assert_eq!(samples(&tagged).unwrap().2, want);
            }
            // the end is missing, at a frame or within one
            assert_eq!(file(450, &all[..3], &[]).unwrap_err(), "the FLAC file ends too early, after 300 of 450 samples");
            assert_eq!(file(450, &all[..3], &v1).unwrap_err(), "the FLAC file ends too early, after 300 of 450 samples");
            assert_eq!(file(450, &[], &[]).unwrap_err(), "the FLAC file ends too early, after 0 of 450 samples");
            assert_eq!(file(450, &[all[0], &all[1][..50]], &[]).unwrap_err(), "the file ends too early");
            assert_eq!(file(0, &all[..3], &[]).unwrap().len(), 300);
            // more than was said
            assert_eq!(file(400, &all, &[]).unwrap_err(), "the FLAC file has more samples than it says");
            // a frame is missing, or two have changed places: also where the length is not known
            for total in [0, 450, 350] {
                assert_eq!(file(total, &[all[0], all[2], all[3], all[4]], &[]).unwrap_err(), DAMAGED);
                assert_eq!(file(total, &[all[0], all[2], all[1], all[3], all[4]], &[]).unwrap_err(), DAMAGED);
                assert_eq!(file(total, &all[1..], &[]).unwrap_err(), DAMAGED);
            }
            // no frame where one must start
            let mut hit = frames[2].clone();
            hit[0] = 0;
            assert_eq!(file(450, &[all[0], all[1], &hit, all[3], all[4]], &[]).unwrap_err(), DAMAGED);
            hit[0] = b'T';
            assert_eq!(file(0, &[all[0], all[1], &hit, all[3], all[4]], &[]).unwrap_err(), DAMAGED);
            for tail in [&[0xff; 100][..], &[0, 0, 1, 0], b"TAG", &v1[1..], &[&v1[..], &[0]].concat(), b"APETAGEX", &[1]] {
                assert_eq!(file(450, &all, tail).unwrap_err(), DAMAGED, "{tail:?}");
            }
        }
        // the numbers of frames may be long
        for n in [0, 127, 128, 0x7ff, 0x800, 0xffff, 0x10000, 0x1f_ffff, 0x20_0000, 0x3ff_ffff, 0x400_0000, 0x7fff_ffff, 0xf_ffff_ffff] {
            let f = flac_frame(n, true, &x[..10]);
            let mut bits = Bits { depth: 16, done: n, ..Default::default() };
            assert!(bits.frame(&mut &f[..], 1, &mut Vec::new()).unwrap(), "{n}");
            assert_eq!(bits.done, n + 10);
        }
    }

    #[test]
    fn garbage_ends_with_an_error() {
        let mut seed = 5u32;
        for start in [&b"fLaC\x80\0\0\x22\x10\0\x10\0\0\0\0\0\0\0\x0a\xc4\x42\xf0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\xff\xf8"[..], b"FORM", b"RIFF"] {
            for _ in 0..2000 {
                let mut f = start.to_vec();
                f.extend((0..300).map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                }));
                assert!(samples(&f).is_err());
            }
        }
    }
}
