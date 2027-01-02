mod input;

use velvet::{Chapter, Emphasis, Encoder, Mode, Settings, Stereo, Tag, INPUT_RATES};
use input::{Input, Result, Source};
use std::ffi::OsString;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, IsTerminal, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const HELP: &str = "usage: velvetmp3 [options] IN [OUT.mp3]
       velvetmp3 [options] -o FOLDER IN...

  IN is a WAV, AIFF or FLAC file, or - for standard input. OUT.mp3 may be - for standard output; without it the
  name follows from IN.

  -V QUALITY   constant quality, 0 (best) to 9.999 (smallest), with sizes like those of LAME; default: 2
  -b KBPS      MPEG-1 CBR:   32 40 48 56 64 80 96 112 128 160 192 224 256 320
               MPEG-2/2.5:   8 16 24 32 40 48 56 64 80 96 112 128 144 160
  -a KBPS      average bitrate: MPEG-1 32 to 320, MPEG-2/2.5 8 to 160
  -r HZ        MPEG-1: 32000 44100 48000, MPEG-2: 16000 22050 24000, MPEG-2.5: 8000 11025 12000
               automatic output uses MPEG-1 when the requested bitrate allows it
  -m           mix stereo down to mono
  -t THREADS   default: all processor cores
  --live       delay the output by about one second instead of six, at a small loss in quality
  -o FOLDER    encode any number of files into a folder, one per processor core at a time
  -v           show statistics
  -q           show nothing but errors

  --title --artist --album --year --track --genre --comment TEXT, --cover IMAGE (JPEG or PNG)
  --chapters FILE   one chapter per line, as in: 1:02:03.5 Title <https://example.com>
                    (the link is optional)

  Rarely needed; most of these cost quality:
  --stereo WAY      joint (default), left-right, mid-side, or dual for two independent channels
  --lowpass HZ      highest frequency; default: by the bitrate
  --highpass HZ     remove what is below
  --min, --max KBPS limits for the frames of -V and -a: bitrates as for -b
  --max-finish BYTES  leave at most this much output for the end of the input, e.g. 7200; also shortens the delay
  --no-reservoir    let no frame use room that others left
  --crc             a checksum in each frame
  --copyright --copy --private --emphasis none|50/15|j17   only set bits in the header";

/// Milliseconds of a time like 1:02:03.5, 2:03 or 123.
fn time(s: &str) -> Option<u32> {
    let parts: Vec<&str> = s.split(':').collect();
    let (last, first) = parts.split_last()?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit() || b == b'.');
    if first.len() > 2 || !parts.iter().all(|p| digits(p)) {
        return None;
    }
    let minutes = first.iter().try_fold(0u32, |n, p| n.checked_mul(60)?.checked_add(p.parse().ok()?))?;
    let ms = minutes as f64 * 60_000.0 + last.parse::<f64>().ok()? * 1000.0;
    (ms < u32::MAX as f64).then_some(ms.round() as u32)
}

/// Whether a text looks like an address: a scheme as in `https:`, something behind it, and no spaces.
fn is_link(s: &str) -> bool {
    let Some((scheme, rest)) = s.split_once(':') else {
        return false;
    };
    scheme.starts_with(|c: char| c.is_ascii_alphabetic())
        && scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+.-".contains(c))
        && !rest.is_empty()
        && !rest.contains(char::is_whitespace)
}

/// Chapters, one per line: a time and a title, which may end with a link in angle brackets.
fn chapters(text: &str, tag: &mut Tag) -> Result<()> {
    for line in text.trim_start_matches('\u{feff}').lines().map(str::trim).filter(|l| !l.is_empty()) {
        let (at, title) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
        let start_ms = time(at).ok_or(format!("not a chapter: {line}"))?;
        let (title, link) = match title.trim().strip_suffix('>').and_then(|t| t.rsplit_once('<')) {
            // a title may end in brackets too
            Some((t, l)) if is_link(l) => (t.trim(), Some(l.to_string())),
            _ => (title.trim(), None),
        };
        tag.chapter(Chapter { start_ms, title: title.into(), link, image: None }).map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// A file that gets its name once it is complete. Until then, and after an error, what was there before stays.
struct Fresh {
    temp: PathBuf,
    to: PathBuf,
    done: bool,
}

impl Fresh {
    fn keep(mut self) -> io::Result<()> {
        std::fs::rename(&self.temp, &self.to)?;
        self.done = true;
        Ok(())
    }
}

impl Drop for Fresh {
    fn drop(&mut self) {
        if !self.done {
            let _ = std::fs::remove_file(&self.temp);
        }
    }
}

/// Opens the output: a new file beside the one to replace, or a device or named pipe itself.
fn create(output: &Path) -> io::Result<(File, Option<Fresh>)> {
    let old = std::fs::metadata(output).ok();
    if old.as_ref().is_some_and(|m| !m.is_file()) {
        return Ok((File::create(output)?, None));
    }
    // behind a link, the file that it leads to is replaced
    let linked = std::fs::symlink_metadata(output).is_ok_and(|m| m.file_type().is_symlink());
    let to = if linked { std::fs::canonicalize(output).unwrap_or(output.into()) } else { output.to_path_buf() };
    let Some(name) = to.file_name() else {
        return Ok((File::create(output)?, None));
    };
    if old.is_some() {
        // a file that may not be written is not replaced either
        std::fs::OpenOptions::new().write(true).open(&to)?;
    }
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let mut hidden = OsString::from(".");
    if name.len() <= 200 {
        hidden.push(name);
    } else {
        // the longest names leave no room
        hidden.push(format!("velvetmp3-{}", COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
    }
    hidden.push(format!(".{}.tmp", std::process::id()));
    let temp = to.with_file_name(hidden);
    // left by a run that was killed
    let _ = std::fs::remove_file(&temp);
    let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&temp).map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", temp.display())))?;
    let fresh = Fresh { temp, to, done: false };
    if let Some(old) = old {
        let _ = std::fs::set_permissions(&fresh.temp, old.permissions());
    }
    Ok((file, Some(fresh)))
}

/// What tells one file from all others, if it exists: by this, two names or a link are known to mean the same.
#[cfg(unix)]
fn identity(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;
    std::fs::metadata(path).ok().map(|m| (m.dev(), m.ino()))
}

#[cfg(not(unix))]
fn identity(path: &Path) -> Option<PathBuf> {
    std::fs::canonicalize(path).ok()
}

fn is_dash(path: &Path) -> bool {
    path.as_os_str() == "-"
}

/// Refuses an output that would destroy audio: one of the inputs under any name, or another file of their kind.
fn guard<T: PartialEq>(output: &Path, inputs: &[Option<T>], identity: impl Fn(&Path) -> Option<T>) -> Result<()> {
    if is_dash(output) {
        return Ok(());
    }
    let own = identity(output);
    if own.is_some() && inputs.contains(&own) {
        return Err(format!("{} is the input itself, and would be overwritten with the MP3 file", output.display()));
    }
    // as when a pattern names two files
    let kind = output.extension().unwrap_or_default().to_ascii_lowercase();
    let mut start = [0; 4];
    let regular = std::fs::metadata(output).is_ok_and(|m| m.is_file());
    let audio = regular && File::open(output).and_then(|mut f| f.read_exact(&mut start)).is_ok() && matches!(&start, b"RIFF" | b"RF64" | b"BW64" | b"FORM" | b"fLaC");
    let named = ["wav", "wave", "rf64", "bw64", "aif", "aiff", "aifc", "flac"].iter().any(|k| kind == *k);
    if audio || named {
        let what = if audio { "is a WAV, AIFF or FLAC file" } else { "has the name of a WAV, AIFF or FLAC file" };
        return Err(format!("{} {what}, and would be overwritten with an MP3 file; use -o FOLDER to encode several files", output.display()));
    }
    Ok(())
}

enum Output {
    File(BufWriter<File>, Option<Fresh>),
    Pipe(io::Stdout),
}

impl Output {
    fn write(&mut self, data: &[u8]) -> io::Result<()> {
        match self {
            Output::File(f, _) => f.write_all(data),
            Output::Pipe(p) => p.write_all(data),
        }
    }
}

#[derive(Default)]
struct Options {
    settings: Settings,
    mono: bool,
    verbose: bool,
    quiet: bool,
    tag: Tag,
}

fn run() -> Result<()> {
    let mut files = Vec::new();
    let mut folder = None;
    let mut o = Options::default();
    let (s, tag) = (&mut o.settings, &mut o.tag);
    let mut args = std::env::args_os().skip(1);
    while let Some(a) = args.next() {
        // the names of files may be anything, options are text
        let a = match a.to_str() {
            Some(a) if a.starts_with('-') && a != "-" => a.to_string(),
            _ => {
                files.push(PathBuf::from(a));
                continue;
            }
        };
        let mut path = || args.next().ok_or(format!("{a} needs a value"));
        let mut value = || path()?.into_string().map_err(|_| format!("the value of {a} is not valid text"));
        let mut text = |id: &str, v: String| tag.text(id, &v).map_err(|e| e.to_string());
        fn number<T: std::str::FromStr>(v: Result<String>) -> Result<T> {
            v.and_then(|v| v.parse().map_err(|_| format!("not a valid number: {v}")))
        }
        let named = |path: &OsString, e: &dyn std::fmt::Display| format!("{}: {e}", Path::new(path).display());
        match a.as_str() {
            "-b" => s.mode = Mode::Cbr(number(value())?),
            "-a" => {
                let kbps = number(value())?;
                if !(8..=320).contains(&kbps) {
                    return Err(format!("the average bitrate of -a goes from 8 to 320 kbps: {kbps} is outside"));
                }
                s.mode = Mode::Abr(kbps);
            }
            "-V" => s.mode = Mode::Vbr(number(value())?),
            "-r" => s.output_rate = Some(number(value())?),
            "-t" => s.threads = number(value())?,
            "-m" => o.mono = true,
            "-v" => o.verbose = true,
            "-q" => o.quiet = true,
            "-o" => folder = Some(PathBuf::from(path()?)),
            "--live" => s.live = true,
            "--stereo" => {
                s.options.stereo = match &value()?[..] {
                    "joint" => Stereo::Joint,
                    "left-right" => Stereo::LeftRight,
                    "mid-side" => Stereo::MidSide,
                    "dual" => Stereo::Dual,
                    v => return Err(format!("--stereo takes joint, left-right, mid-side or dual, not {v}")),
                }
            }
            "--lowpass" => s.options.lowpass = Some(number(value())?),
            "--highpass" => s.options.highpass = Some(number(value())?),
            "--min" => s.options.min_kbps = Some(number(value())?),
            "--max" => s.options.max_kbps = Some(number(value())?),
            "--max-finish" => s.options.max_finish = Some(number(value())?),
            "--no-reservoir" => s.options.no_reservoir = true,
            "--crc" => s.options.crc = true,
            "--copyright" => s.options.copyright = true,
            "--copy" => s.options.copy = true,
            "--private" => s.options.private = true,
            "--emphasis" => {
                s.options.emphasis = match &value()?[..] {
                    "none" => Emphasis::None,
                    "50/15" => Emphasis::Us50_15,
                    "j17" => Emphasis::J17,
                    v => return Err(format!("--emphasis takes none, 50/15 or j17, not {v}")),
                }
            }
            "--title" => text("TIT2", value()?)?,
            "--artist" => text("TPE1", value()?)?,
            "--album" => text("TALB", value()?)?,
            "--year" => text("TYER", value()?)?,
            "--track" => text("TRCK", value()?)?,
            "--genre" => text("TCON", value()?)?,
            "--comment" => text("COMM", value()?)?,
            "--cover" => {
                let path = path()?;
                tag.cover(&std::fs::read(&path).map_err(|e| named(&path, &e))?).map_err(|e| named(&path, &e))?;
            }
            "--chapters" => {
                let path = path()?;
                chapters(&std::fs::read_to_string(&path).map_err(|e| named(&path, &e))?, tag).map_err(|e| named(&path, &e))?;
            }
            "-h" | "--help" => {
                println!("{HELP}");
                return Ok(());
            }
            "--version" => {
                println!("Velvet MP3 {}", env!("CARGO_PKG_VERSION"));
                return Ok(());
            }
            _ => return Err(format!("unknown option {a}; see velvetmp3 --help")),
        }
    }
    if let Some(folder) = folder {
        return batch(&files, &folder, o);
    }
    let (input, output) = match &files[..] {
        [i] if is_dash(i) => (i, PathBuf::from("-")),
        [i] => (i, i.with_extension("mp3")),
        [i, o] => (i, o.clone()),
        _ => return Err(HELP.into()),
    };
    guard(&output, &[identity(input).filter(|_| !is_dash(input))], identity)?;
    encode(input, &output, &o)
}

/// Encodes files side by side, each with one thread: that is the fastest way.
fn batch(files: &[PathBuf], folder: &Path, mut o: Options) -> Result<()> {
    if files.is_empty() {
        return Err("-o FOLDER needs files to encode; see velvetmp3 --help".into());
    }
    let inputs: Vec<_> = files.iter().map(|f| identity(f).filter(|_| !is_dash(f))).collect();
    let mut jobs: Vec<(&PathBuf, PathBuf, String)> = Vec::new();
    for f in files {
        let name = f.file_stem().ok_or(format!("{} is not a file", f.display()))?;
        let mut out = folder.join(name);
        out.as_mut_os_string().push(".mp3");
        // many disks take names that differ in their capital letters for one
        let key = name.to_string_lossy().to_lowercase();
        if let Some((other, ..)) = jobs.iter().find(|j| j.2 == key) {
            let case = if other.file_stem() == Some(name) { "" } else { ", as capital letters make no difference on many disks" };
            return Err(format!("{} and {} would both become {}{case}", other.display(), f.display(), out.display()));
        }
        guard(&out, &inputs, identity)?;
        jobs.push((f, out, key));
    }
    std::fs::create_dir_all(folder).map_err(|e| format!("{}: {e}", folder.display()))?;
    let workers = o.settings.threads.clamp(1, jobs.len().max(1));
    o.settings.threads = (o.settings.threads / workers).max(1);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::atomic::AtomicUsize::new(0);
    let one = Options { quiet: true, ..o };
    std::thread::scope(|t| {
        for _ in 0..workers {
            t.spawn(|| {
                while let Some((input, output, _)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    match encode(input, output, &one) {
                        Ok(()) if !o.quiet => eprintln!("{}", output.display()),
                        Ok(()) => {}
                        Err(e) => {
                            eprintln!("velvetmp3: {e}");
                            failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    match failed.into_inner() {
        0 => Ok(()),
        n => Err(format!("{n} of {} files failed", jobs.len())),
    }
}

fn encode(input: &Path, output: &Path, o: &Options) -> Result<()> {
    let (s, tag, mono, quiet) = (&o.settings, &o.tag, o.mono, o.quiet);
    let (input_name, output_name) = (input.display(), output.display());
    if is_dash(output) && io::stdout().is_terminal() {
        return Err("an MP3 file does not go to a terminal: name a file, or send the output to a file or a program".into());
    }
    let from: Box<dyn Source> = if is_dash(input) {
        Box::new(BufReader::with_capacity(1 << 18, io::stdin()))
    } else {
        Box::new(BufReader::with_capacity(1 << 18, File::open(input).map_err(|e| format!("{input_name}: {e}"))?))
    };
    let mut audio = Input::open(from).map_err(|e| format!("{input_name}: {e}"))?;
    if !INPUT_RATES.contains(&audio.rate) || !(1..=2).contains(&audio.channels) {
        return Err(format!("{input_name}: {} Hz with {} channels is not supported", audio.rate, audio.channels));
    }
    let mono = mono && audio.channels == 2;
    let mut e = Encoder::new(audio.rate, if mono { 1 } else { audio.channels }, s).map_err(|e| e.to_string())?;
    let all = audio.total;
    let rate = audio.rate;
    let seconds = |n: u64| n as f64 / rate as f64;
    let tagged = |frames: u64| tag.bytes((seconds(frames) * 1000.0).round() as u32).map_err(|e| e.to_string());
    let front = tagged(all.unwrap_or(0))?;
    let fail = |e: io::Error| format!("{output_name}: {e}");
    // nothing is created before the input and the settings are known to be good
    let mut to = if is_dash(output) {
        Output::Pipe(io::stdout())
    } else {
        let (file, fresh) = create(output).map_err(fail)?;
        Output::File(BufWriter::new(file), fresh)
    };
    to.write(&front).map_err(fail)?;

    let start = std::time::Instant::now();
    let (mut pcm, mut out) = (Vec::new(), Vec::new());
    let mut frames = 0u64;
    let mut shown = start;
    let soon = s.live || s.options.max_finish.is_some();
    loop {
        audio.read(if soon { 4096 } else { 1 << 18 }, &mut pcm).map_err(|e| format!("{input_name}: {e}"))?;
        if pcm.is_empty() {
            break;
        }
        frames += (pcm.len() / audio.channels) as u64;
        if mono {
            pcm = pcm.chunks_exact(2).map(|x| 0.5 * (x[0] + x[1])).collect();
        }
        e.push_interleaved(&pcm, &mut out).map_err(|e| e.to_string())?;
        to.write(&out).map_err(fail)?;
        if let (Output::Pipe(p), true) = (&mut to, soon) {
            p.flush().map_err(fail)?;
        }
        out.clear();
        if !quiet && io::stderr().is_terminal() && shown.elapsed().as_secs_f32() > 0.5 {
            shown = std::time::Instant::now();
            let done = all.map_or(String::new(), |a| format!("{:3.0}%, ", 100.0 * frames as f64 / a.max(1) as f64));
            eprint!("\r{done}{:.0}x real time ", seconds(frames) / start.elapsed().as_secs_f64());
        }
    }
    let end = e.finish(&mut out);
    to.write(&out).map_err(fail)?;
    match to {
        Output::File(mut f, fresh) => {
            // a device cannot go back, and needs no header
            if f.seek(SeekFrom::Start(0)).is_ok() {
                // now the length is certain
                f.write_all(&tagged(frames)?).map_err(fail)?;
                f.write_all(&end.header).map_err(fail)?;
            }
            // closed before it gets its name
            drop(f.into_inner().map_err(|e| fail(e.into_error()))?);
            if let Some(fresh) = fresh {
                fresh.keep().map_err(fail)?;
            }
        }
        Output::Pipe(mut p) => p.flush().map_err(fail)?,
    }
    if shown != start {
        eprint!("\r{:40}\r", "");
    }
    if o.verbose {
        eprintln!("{output_name}: {:?}, {} Hz, {:.0}x real time", end.stats, e.sample_rate(), seconds(frames) / start.elapsed().as_secs_f64());
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{}{e}", if e.starts_with("usage") { "" } else { "velvetmp3: " });
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_addresses_are_links() {
        for (l, is) in [("https://example.com/a?b=c", true), ("mailto:a@example.com", true), ("x-app+1.0:go", true)] {
            assert_eq!(is_link(l), is, "{l}");
        }
        for l in ["not a link: really", "see: this", "http://a b", "1:2", "nothing", ":x", "https:", "a_b:c", ""] {
            assert!(!is_link(l), "{l}");
        }
        let mut tag = Tag::new();
        chapters("\u{feff}0 Title <not a link: really>\n1:00 Two <https://example.com/2>\n2:00 <tag>\n", &mut tag).unwrap();
        let bytes = tag.bytes(0).unwrap();
        let holds = |part: &[u8]| bytes.windows(part.len()).filter(|w| *w == part).count();
        let wide = |s: &str| s.encode_utf16().flat_map(u16::to_le_bytes).collect::<Vec<u8>>();
        assert_eq!(holds(b"WXXX"), 1);
        assert_eq!(holds(b"\0\0https://example.com/2"), 1);
        assert_eq!(holds(&wide("Title <not a link: really>")), 1);
        assert_eq!(holds(&wide("<tag>")), 1);
    }

    #[test]
    fn outputs_that_are_audio_are_refused() {
        let same = |p: &Path| Some(p.to_string_lossy().to_lowercase());
        let inputs = [same(Path::new("A.dat")), None];
        assert!(guard(Path::new("a.DAT"), &inputs, same).is_err());
        for name in ["b.wave", "b.WAV", "b.aiff", "b.flac"] {
            assert!(guard(Path::new(name), &inputs, same).is_err(), "{name}");
        }
        assert!(guard(Path::new("b.mp3"), &inputs, same).is_ok());
        assert!(guard(Path::new("-"), &[same(Path::new("-"))], same).is_ok());
    }
}
