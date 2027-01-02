//! ID3v2.3 tags, the version that everything reads, with chapters. They go in front of the MP3 stream.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// What to put into a tag. Nothing is written for an empty one.
#[derive(Clone, Debug, Default)]
pub struct Tag {
    frames: Vec<u8>,
    chapters: Vec<Chapter>,
}

/// A chapter lasts until the next one starts.
#[derive(Clone, Debug, Default)]
pub struct Chapter {
    /// Milliseconds from the start.
    pub start_ms: u32,
    /// What players show.
    pub title: String,
    /// A web address.
    pub link: Option<String>,
    /// JPEG or PNG.
    pub image: Option<Vec<u8>>,
}

/// Why something cannot go into a tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagError {
    /// The name of a text frame has the form `T` and three capital letters or digits, or is `COMM`.
    Name,
    /// An image is neither JPEG nor PNG.
    Image,
    /// More than 256 MB, or more than 255 chapters.
    Size,
}

impl core::fmt::Display for TagError {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        f.write_str(match self {
            TagError::Name => "not the name of a text frame",
            TagError::Image => "an image must be JPEG or PNG",
            TagError::Size => "the tag is too big",
        })
    }
}

impl core::error::Error for TagError {}

fn frame(out: &mut Vec<u8>, id: &[u8], body: &[u8]) {
    out.extend(id);
    out.extend((body.len() as u32).to_be_bytes());
    out.extend([0, 0]);
    out.extend(body);
}

fn utf16(out: &mut Vec<u8>, s: &str) {
    out.extend([0xff, 0xfe]);
    // a zero would end the text
    out.extend(s.encode_utf16().filter(|&c| c != 0).flat_map(u16::to_le_bytes));
}

fn text(out: &mut Vec<u8>, id: &[u8], text: &str) {
    let mut body = vec![1];
    if id == b"COMM" {
        body.extend(b"eng");
        utf16(&mut body, "");
        body.extend([0, 0]);
    }
    utf16(&mut body, text);
    frame(out, id, &body);
}

/// Takes out the frames of one name, so that a later one replaces an earlier: the standard allows one of each kind.
fn remove(frames: &mut Vec<u8>, id: &[u8]) {
    let mut at = 0;
    while at + 10 <= frames.len() {
        let end = at + 10 + u32::from_be_bytes([frames[at + 4], frames[at + 5], frames[at + 6], frames[at + 7]]) as usize;
        if &frames[at..at + 4] == id {
            frames.drain(at..end);
        } else {
            at = end;
        }
    }
}

/// An address for a field of Latin-1: what is not printable ASCII goes in as `%XX` over its UTF-8 bytes.
fn address(out: &mut Vec<u8>, link: &str) {
    for b in link.bytes() {
        if (0x21..0x7f).contains(&b) {
            out.push(b);
        } else {
            out.extend([b'%', b"0123456789ABCDEF"[(b >> 4) as usize], b"0123456789ABCDEF"[(b & 15) as usize]]);
        }
    }
}

fn image(out: &mut Vec<u8>, image: &[u8]) -> Result<(), TagError> {
    let kind: &[u8] = match image {
        [0xff, 0xd8, ..] => b"image/jpeg",
        [0x89, b'P', b'N', b'G', ..] => b"image/png",
        _ => return Err(TagError::Image),
    };
    if image.len() >= 1 << 28 {
        return Err(TagError::Size);
    }
    let mut body = vec![0];
    body.extend(kind);
    body.extend([0, 3, 0]); // front cover, no description
    body.extend(image);
    frame(out, b"APIC", &body);
    Ok(())
}

impl Tag {
    /// An empty tag.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets a text by the name of its frame, such as `TIT2` title, `TPE1` artist, `TALB` album, `TYER` year,
    /// `TRCK` track, `TCON` genre, `COMM` comment. A text of the same name that was set before is replaced.
    pub fn text(&mut self, name: &str, value: &str) -> Result<(), TagError> {
        let id = name.as_bytes();
        let fits = id.len() == 4 && id[0] == b'T' && id != b"TXXX" && id.iter().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
        if !fits && id != b"COMM" {
            return Err(TagError::Name);
        }
        remove(&mut self.frames, id);
        text(&mut self.frames, id, value);
        Ok(())
    }

    /// Sets the cover, a JPEG or PNG file. It replaces a cover that was set before.
    pub fn cover(&mut self, data: &[u8]) -> Result<(), TagError> {
        let mut frame = Vec::new();
        image(&mut frame, data)?;
        remove(&mut self.frames, b"APIC");
        self.frames.append(&mut frame);
        Ok(())
    }

    /// Adds a chapter. The order does not matter.
    pub fn chapter(&mut self, chapter: Chapter) -> Result<(), TagError> {
        if self.chapters.len() == 255 {
            return Err(TagError::Size);
        }
        if let Some(i) = &chapter.image {
            image(&mut Vec::new(), i)?;
        }
        let at = self.chapters.partition_point(|c| c.start_ms <= chapter.start_ms);
        self.chapters.insert(at, chapter);
        Ok(())
    }

    /// The tag. `duration_ms`, where the last chapter ends, does not change its size: it may be a guess that is
    /// corrected after encoding.
    pub fn bytes(&self, duration_ms: u32) -> Result<Vec<u8>, TagError> {
        let mut out = b"ID3\x03\0\0\0\0\0\0".to_vec();
        out.extend(&self.frames);
        if !self.chapters.is_empty() {
            let id = |i: usize| format!("ch{i}\0").into_bytes();
            // the table is at the top and in order
            let mut body = b"toc\0\x03".to_vec();
            body.push(self.chapters.len() as u8);
            body.extend((0..self.chapters.len()).flat_map(id));
            frame(&mut out, b"CTOC", &body);
            for (i, c) in self.chapters.iter().enumerate() {
                let end = self.chapters.get(i + 1).map_or(duration_ms.max(c.start_ms), |n| n.start_ms);
                let mut body = id(i);
                body.extend(c.start_ms.to_be_bytes());
                body.extend(end.to_be_bytes());
                body.extend([0xff; 8]); // times count, not bytes
                text(&mut body, b"TIT2", &c.title);
                if let Some(link) = &c.link {
                    // an empty description, then the address in Latin-1
                    let mut b = vec![0, 0];
                    address(&mut b, link);
                    frame(&mut body, b"WXXX", &b);
                }
                if let Some(i) = &c.image {
                    image(&mut body, i)?;
                }
                frame(&mut out, b"CHAP", &body);
            }
        }
        let n = out.len() - 10;
        if n == 0 {
            return Ok(Vec::new());
        }
        if n >= 1 << 28 {
            return Err(TagError::Size);
        }
        out[6..10].copy_from_slice(&[21, 14, 7, 0].map(|s| (n >> s & 127) as u8));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_add_up_and_do_not_depend_on_the_duration() {
        let mut t = Tag::new();
        assert!(t.bytes(0).unwrap().is_empty());
        t.text("TIT2", "Zoë").unwrap();
        t.cover(&[0xff, 0xd8, 1, 2]).unwrap();
        let late = Chapter { start_ms: 5000, title: "two".into(), link: Some("https://example.com".into()), image: Some(vec![0x89, b'P', b'N', b'G']) };
        t.chapter(late).unwrap();
        t.chapter(Chapter { title: "one".into(), ..Default::default() }).unwrap();
        let (a, b) = (t.bytes(9000).unwrap(), t.bytes(0).unwrap());
        assert_eq!(a.len(), b.len());
        let size = a[6..10].iter().fold(0, |n, &x| n << 7 | x as usize);
        assert_eq!(size + 10, a.len());
        // walk over the frames
        let (mut at, mut ids) = (10, Vec::new());
        while at < a.len() {
            ids.push(String::from_utf8(a[at..at + 4].to_vec()).unwrap());
            if ids.last().unwrap() == "CHAP" {
                let time = |k: usize| u32::from_be_bytes(a[at + 14 + k..at + 18 + k].try_into().unwrap());
                assert_eq!([time(0), time(4)], if ids.contains(&"done".into()) { [5000, 9000] } else { [0, 5000] });
                ids.push("done".into());
            }
            at += 10 + u32::from_be_bytes(a[at + 4..at + 8].try_into().unwrap()) as usize;
        }
        assert_eq!(at, a.len());
        assert_eq!(ids, ["TIT2", "APIC", "CTOC", "CHAP", "done", "CHAP", "done"]);
    }

    /// Names of the frames at the top of a tag.
    fn names(tag: &[u8]) -> Vec<String> {
        let (mut at, mut ids) = (10, Vec::new());
        while at < tag.len() {
            ids.push(String::from_utf8(tag[at..at + 4].to_vec()).unwrap());
            at += 10 + u32::from_be_bytes(tag[at + 4..at + 8].try_into().unwrap()) as usize;
        }
        assert_eq!(at, tag.len());
        ids
    }

    fn holds(all: &[u8], part: &[u8]) -> bool {
        all.windows(part.len()).any(|w| w == part)
    }

    #[test]
    fn a_later_value_replaces_an_earlier_one() {
        let mut t = Tag::new();
        t.text("TIT2", "first").unwrap();
        t.text("TPE1", "artist").unwrap();
        t.cover(&[0xff, 0xd8, 1, 2]).unwrap();
        t.text("COMM", "one").unwrap();
        t.text("TIT2", "second").unwrap();
        t.cover(&[0x89, b'P', b'N', b'G', 7]).unwrap();
        t.text("COMM", "two").unwrap();
        // a cover that is refused leaves the old one
        assert_eq!(t.cover(b"GIF89a"), Err(TagError::Image));
        let b = t.bytes(0).unwrap();
        assert_eq!(names(&b), ["TPE1", "TIT2", "APIC", "COMM"]);
        let wide = |s: &str| s.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<u8>>();
        assert!(holds(&b, &wide("second")) && !holds(&b, &wide("first")));
        assert!(holds(&b, &wide("two")) && !holds(&b, &wide("one")));
        assert!(holds(&b, b"image/png") && !holds(&b, b"image/jpeg"));
    }

    #[test]
    fn links_are_plain_ascii() {
        let mut t = Tag::new();
        let link = Some("https://example.com/caf\u{e9} au lait?x=1%20&y=\u{1f600}\0\n".into());
        t.chapter(Chapter { link, ..Default::default() }).unwrap();
        let b = t.bytes(0).unwrap();
        let at = b.windows(4).position(|w| w == b"WXXX").unwrap();
        let len = u32::from_be_bytes(b[at + 4..at + 8].try_into().unwrap()) as usize;
        assert_eq!(&b[at + 10..at + 10 + len], b"\0\0https://example.com/caf%C3%A9%20au%20lait?x=1%20&y=%F0%9F%98%80%00%0A");
    }

    #[test]
    fn nonsense_is_refused() {
        let mut t = Tag::new();
        assert_eq!(t.text("tit2", ""), Err(TagError::Name));
        assert_eq!(t.text("TXXX", ""), Err(TagError::Name));
        assert_eq!(t.cover(b"GIF89a"), Err(TagError::Image));
        assert_eq!(t.chapter(Chapter { image: Some(vec![]), ..Default::default() }), Err(TagError::Image));
    }
}
