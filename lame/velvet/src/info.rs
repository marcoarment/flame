//! The Info/Xing frame: a silent first frame that tells players the length, seek points, and what to cut for
//! gapless playback.

use alloc::vec;
use alloc::vec::Vec;

/// Samples that decoders add, by convention left out of the delay in the header.
const DECODER_DELAY: usize = 529;

/// Sizes of the audio frames, for the seek table: of each frame at first, then of groups of 2, 4, 8... frames, so
/// that a stream of any length takes the same memory.
pub struct Sizes {
    /// Bytes of each group of `stride` frames; the last may lack some.
    groups: Vec<u32>,
    stride: u64,
    frames: u64,
    /// Groups that are kept.
    most: usize,
}

impl Sizes {
    /// Half an hour frame by frame; a table in 256 steps asks for far less.
    pub fn new() -> Self {
        Self::with(1 << 16)
    }

    fn with(most: usize) -> Self {
        Sizes { groups: Vec::new(), stride: 1, frames: 0, most }
    }

    /// Takes the size of the next frame.
    pub fn push(&mut self, bytes: usize) {
        if self.frames % self.stride == 0 {
            if self.groups.len() == self.most {
                self.groups = self.groups.chunks(2).map(|g| g.iter().fold(0u32, |a, &b| a.saturating_add(b))).collect();
                self.stride *= 2;
            }
            if self.frames % self.stride == 0 {
                self.groups.push(0);
            }
        }
        if let Some(g) = self.groups.last_mut() {
            *g = g.saturating_add(bytes as u32);
        }
        self.frames += 1;
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Bytes before frame `i` of 100 equal parts, given the bytes before the part of the call before.
    /// Within a group the frames count as equal.
    fn percent(&self, i: u64, done: &mut usize, at: &mut u64) -> u64 {
        let frame = i * self.frames / 100;
        let group = (frame / self.stride) as usize;
        *at += self.groups[*done..group].iter().map(|&n| n as u64).sum::<u64>();
        *done = group;
        let part = frame % self.stride;
        if part == 0 {
            return *at;
        }
        let held = self.stride.min(self.frames - group as u64 * self.stride);
        *at + self.groups[group] as u64 * part / held
    }
}

pub struct Info<'a> {
    /// The four header bytes of an audio frame, with the bitrate index and padding cleared.
    pub header: [u8; 4],
    /// Bitrate of a CBR stream.
    pub cbr: Option<u32>,
    /// 0 to 100, higher is better; by convention 100 - 10 V for VBR.
    pub quality: u32,
    /// Average bitrate that was asked for.
    pub abr: Option<u32>,
    pub sample_rate: u32,
    /// Bytes of side information.
    pub side: usize,
    /// Sizes of all audio frames.
    pub sizes: &'a Sizes,
    /// Bytes of the audio frames, and their checksum.
    pub audio: u64,
    pub crc: u16,
    pub samples: u64,
    /// First sample of the input in the output of a decoder that removes nothing.
    pub delay: usize,
    pub lowpass: f32,
    /// 0 mono, 1 left/right, 2 dual channel, 3 joint, 4 mid/side only.
    pub stereo: u8,
}

const CRC16_TABLES: [[u16; 256]; 8] = {
    let mut t = [[0u16; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u16;
        let mut k = 0;
        while k < 8 {
            c = (c >> 1) ^ if c & 1 == 1 { 0xa001 } else { 0 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = t[s - 1][i];
            t[s][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            i += 1;
        }
        s += 1;
    }
    t
};

pub fn crc16(mut crc: u16, data: &[u8]) -> u16 {
    let chunks = data.chunks_exact(8);
    let rem = chunks.remainder();
    for c in chunks {
        let lo = crc ^ u16::from_le_bytes([c[0], c[1]]);
        crc = CRC16_TABLES[7][(lo & 0xff) as usize]
            ^ CRC16_TABLES[6][(lo >> 8) as usize]
            ^ CRC16_TABLES[5][c[2] as usize]
            ^ CRC16_TABLES[4][c[3] as usize]
            ^ CRC16_TABLES[3][c[4] as usize]
            ^ CRC16_TABLES[2][c[5] as usize]
            ^ CRC16_TABLES[1][c[6] as usize]
            ^ CRC16_TABLES[0][c[7] as usize];
    }
    for &b in rem {
        crc = (crc >> 8) ^ CRC16_TABLES[0][((crc as u8) ^ b) as usize];
    }
    crc
}

/// Checksum of a frame (ISO 11172-3, 2.4.3.1): the polynomial 0x8005, high bit first, from 0xffff on. `data`: the last
/// two bytes of the header, and the side information.
pub fn frame_crc(data: &[u8]) -> u16 {
    let mut c = 0xffffu16;
    for &b in data {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = c << 1 ^ if c & 0x8000 != 0 { 0x8005 } else { 0 };
        }
    }
    c
}

impl Info<'_> {
    /// `known`: the stream is complete. Otherwise the frame says only what is certain from the start.
    pub fn frame(&self, bitrates: &[u32], known: bool) -> Vec<u8> {
        const BASIC: usize = 4 + 4 + 4 + 4; // name, flags, frames, bytes
        const SEEK: usize = 100 + 4; // table, quality
        const EXTRA: usize = 36;
        let size = |kbps: u32| (crate::encoder::frame_factor(self.sample_rate) * kbps / self.sample_rate) as usize;
        let start = 4 + self.side;
        // A CBR stream keeps its bitrate, for players that trust the first frame. Its seek table says nothing new,
        // so it goes when the frame is small.
        let full = start + BASIC + SEEK + EXTRA;
        // Very small LSF frames cannot hold even the basic gapless tag.
        // Only the metadata frame may need a higher bitrate index.
        let minimum = if self.cbr.is_some() { start + BASIC + EXTRA } else { full + NOTE.len() };
        let kbps = self.cbr.filter(|&k| size(k) >= minimum)
            .unwrap_or_else(|| *bitrates.iter().find(|&&k| size(k) >= minimum).unwrap());
        let seek = size(kbps) >= full;
        let index = bitrates.iter().position(|&k| k == kbps).unwrap() + 1;

        let mut f = vec![0u8; start];
        f[..4].copy_from_slice(&self.header);
        f[2] |= (index as u8) << 4;
        // 64 bits wide: on a 32-bit target the products below would wrap for files of 16 MB.
        let total = size(kbps) as u64 + self.audio;
        let frames = self.sizes.frames();
        // CoreAudio takes the length of a CBR file not from the count of frames but from the count of bytes and the
        // bitrate, and rounds up. Where the bytes are a whole number of frames it often finds one frame too many,
        // and plays 1152 samples of the padding: for 18% of all lengths at 32 kHz and for some at 44.1 kHz, as
        // `afinfo` shows. With one byte less it is right for every length, so that is what a CBR file states.
        let stated = (total - (known && self.cbr.is_some()) as u64).min(u32::MAX as u64) as u32;
        f.extend(if self.cbr.is_some() { b"Info" } else { b"Xing" });
        f.extend((if !known { 0u32 } else if seek { 15 } else { 3 }).to_be_bytes());
        if known {
            f.extend((frames.min(u32::MAX as u64) as u32).to_be_bytes());
            f.extend(stated.to_be_bytes());
        }
        if known && seek {
            let (mut done, mut at) = (0, size(kbps) as u64);
            for percent in 0..100 {
                let before = self.sizes.percent(percent, &mut done, &mut at);
                f.push((before.saturating_mul(256) / total).min(255) as u8);
            }
            f.extend(self.quality.to_be_bytes());
        }
        let delay = self.delay - DECODER_DELAY;
        let samples_per_frame = if self.sample_rate < 32000 { 576 } else { 1152 };
        let padding = if !known { 0 } else { (frames * samples_per_frame).saturating_sub(delay as u64 + self.samples).min(4095) as usize };
        f.extend(NAME);
        f.push(if self.cbr.is_some() { 1 } else if self.abr.is_some() { 2 } else { 4 });
        f.push((self.lowpass / 100.0).min(255.0) as u8);
        f.extend([0; 8]); // peak and gains: unknown
        f.push(0);
        f.push(self.cbr.or(self.abr).unwrap_or(0).min(255) as u8);
        f.extend([(delay >> 4) as u8, (delay << 4) as u8 | (padding >> 8) as u8, padding as u8]);
        // stereo mode and sample rate of the source
        let source = match self.sample_rate {
            0..=32000 => 0,
            32001..=44100 => 1,
            _ => 2u8,
        };
        f.push(source << 6 | self.stereo << 2);
        f.extend([0; 3]); // gain and preset
        f.extend(stated.to_be_bytes());
        f.extend(self.crc.to_be_bytes());
        let crc = crc16(0, &f);
        f.extend(crc.to_be_bytes());
        if f.len() + NOTE.len() <= size(kbps) {
            f.extend(NOTE);
        }
        f.resize(size(kbps), 0);
        f
    }
}

/// Name of the encoder, nine bytes. FFmpeg, and so Chrome, cuts the padding only if the name starts with "LAME",
/// "Lavf" or "Lavc", and CoreAudio does not for the last two.
const NAME: &[u8; 9] = b"LAME/VMP3";
/// Full name for readers of the file. Its length also determines the size of the Xing frame.
const NOTE: &[u8; 20] = b"Velvet MP3: LAME tag";

#[cfg(test)]
mod tests {
    use super::*;

    const KBPS: [u32; 14] = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];

    fn info(sizes: &Sizes, cbr: Option<u32>, audio: u64) -> Info<'_> {
        Info { header: [0xff, 0xfb, 0, 0x44], cbr, quality: 100, abr: None, sample_rate: 44100, side: 32, sizes, audio, crc: 0, samples: 50000, delay: 1105, lowpass: 16000.0, stereo: 3 }
    }

    /// The seek table of a frame.
    fn table(f: &[u8]) -> &[u8] {
        assert_eq!(f[36 + 7], 15);
        &f[36 + 16..][..100]
    }

    #[test]
    fn seek_table_of_a_file_beyond_4_gb() {
        // 2^24 frames of 320 bytes: 5 GB, 13 hours at 64 kbps
        let mut sizes = Sizes::new();
        (0..1 << 24).for_each(|_| sizes.push(320));
        assert_eq!((sizes.groups.len(), sizes.stride), (1 << 16, 256));
        let f = info(&sizes, None, 320 << 24).frame(&KBPS, true);
        assert_eq!(f[36 + 8..36 + 16], [1, 0, 0, 0, 0xff, 0xff, 0xff, 0xff]);
        for (percent, &t) in table(&f).iter().enumerate() {
            assert_eq!(t as usize, percent * 256 / 100, "{percent}%");
        }
    }

    #[test]
    fn groups_of_frames_give_the_same_seek_table() {
        let mut seed = 1u32;
        let frames: Vec<usize> = (0..10007)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                104 + (seed >> 22) as usize + i / 20
            })
            .collect();
        let audio = frames.iter().sum::<usize>() as u64;
        let (mut exact, mut thin) = (Sizes::new(), Sizes::with(256));
        for &n in &frames {
            exact.push(n);
            thin.push(n);
        }
        assert_eq!((exact.stride, thin.stride, thin.frames, thin.groups.len()), (1, 64, 10007, 157));
        assert_eq!(thin.groups.iter().sum::<u32>() as u64, audio);
        let exact = info(&exact, None, audio).frame(&KBPS, true);
        let thin = info(&thin, None, audio).frame(&KBPS, true);
        // by hand: the bytes before the first frame of each hundredth
        let total = exact.len() + audio as usize;
        for (percent, &t) in table(&exact).iter().enumerate() {
            let before = exact.len() + frames[..percent * 10007 / 100].iter().sum::<usize>();
            assert_eq!(t as usize, before * 256 / total);
        }
        assert!(table(&exact).iter().zip(table(&thin)).all(|(a, b)| a.abs_diff(*b) <= 1));
        assert_eq!(exact[..36 + 16], thin[..36 + 16]);
    }

    #[test]
    fn a_cbr_file_states_one_byte_less() {
        let mut sizes = Sizes::new();
        (0..12).for_each(|_| sizes.push(576));
        let field = |f: &[u8], at: usize| u32::from_be_bytes([f[at], f[at + 1], f[at + 2], f[at + 3]]);
        for (cbr, less) in [(Some(128), 1), (None, 0)] {
            let f = Info { sample_rate: 32000, ..info(&sizes, cbr, 12 * 576) }.frame(&KBPS, true);
            let bytes = f.len() as u32 + 12 * 576 - less;
            // after the flags and the frames, and behind the name with its 19 bytes
            let name = f.windows(9).position(|w| w == NAME).unwrap();
            assert_eq!((field(&f, 36 + 12), field(&f, name + 28)), (bytes, bytes), "{cbr:?}");
            // the checksum covers the frame up to itself
            assert_eq!(crc16(0, &f[..name + 34]), u16::from_be_bytes([f[name + 34], f[name + 35]]));
            assert_eq!(field(&f, 36 + 8), 12);
        }
    }

    #[test]
    fn every_bitrate_has_room() {
        let mut sizes = Sizes::new();
        (0..50).for_each(|_| sizes.push(400));
        for sample_rate in [32000, 44100, 48000] {
            for (side, header) in [(17, [0xff, 0xfb, 0, 0xc4]), (32, [0xff, 0xfb, 0, 0x44])] {
                for cbr in KBPS.map(Some).into_iter().chain([None]) {
                    let i = Info { header, cbr, quality: 100, abr: None, sample_rate, side, sizes: &sizes, audio: 20000, crc: 0, samples: 50000, delay: 1105, lowpass: 16000.0, stereo: 3 };
                    let f = i.frame(&KBPS, true);
                    assert_eq!(f.len(), i.frame(&KBPS, false).len());
                    let kbps = KBPS[(f[2] >> 4) as usize - 1];
                    assert_eq!(f.len(), (144_000 * kbps / sample_rate) as usize);
                    assert!(cbr.is_none_or(|k| k == kbps));
                }
            }
        }
    }

    #[test]
    fn crc_matches_the_published_check_value() {
        assert_eq!(crc16(0, b"123456789"), 0xbb3d); // CRC-16/ARC
        assert_eq!(frame_crc(b"123456789"), 0xaee7); // CRC-16/CMS
    }
}
