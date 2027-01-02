__Note: FLAME has been superseded by [Velvet MP3](https://github.com/marcoarment/velvet-mp3), which achieves even higher quality with a complete public-domain rewrite.__

# FLAME

FLAME is the [Velvet MP3](https://github.com/marcoarment/velvet-mp3) encoder inside [LAME](https://lame.sourceforge.io/). Programs that use `libmp3lame` or the `lame` command get Velvet’s quality and speed without being changed.

- **Velvet MP3 does all the encoding.** It is an independent encoder, written from scratch in Rust, and it scores above LAME at every CBR bitrate tested. Its source is in [`lame/velvet`](lame/velvet).
- **LAME 4.1 provides everything around it:** the C interface, the command line, ID3 tags, ReplayGain and the decoder.
- **The result is standard MP3,** in CBR, ABR and VBR, from 8 to 48 kHz.

[Forecast](https://overcast.fm/forecast) encodes podcasts with this library, and this repository contains the source of its `libmp3lame.dylib`. If you don’t need LAME’s interface, use [Velvet MP3](https://github.com/marcoarment/velvet-mp3) directly: it is smaller, in the public domain, and has its own C, Rust, Swift and browser interfaces.

Listen for yourself: [blind test](https://marcoarment.github.io/velvet-mp3-comparisons/) · [encode in the browser](https://marcoarment.github.io/velvet-mp3/encoder/)

FLAME’s modifications and most of this documentation were written by AI.

## Quality

These are Velvet’s measurements. They apply to FLAME because both write the same audio frames: we compared `lame` with `velvetmp3` in 41 combinations of settings and sample rates, and every frame was identical. Programs that use the library with its default settings get [slightly less](#what-the-librarys-default-costs).

All scores are predictions by models of hearing, not listening tests.

### Constant bitrate

At **64 kbps**, Velvet scores about as well as LAME at **91 kbps**, and at **128 kbps** as well as LAME at **184 kbps**. The graph estimates the bitrate that LAME needs for the same score, from four measures on 24 clips of speech, music and speech over music.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/velvet/cbr-dark.svg">
  <img alt="LAME-equivalent bitrate for Velvet MP3, LAME, HE-AAC and Opus (VBR) at targets from 32 to 320 kbps" src="benchmarks/velvet/cbr-light.svg">
</picture>

The four measures one by one. At 64 kbps, Velvet beats LAME on all four; Opus (VBR) leads both, with 6% more bits. Arrows show which direction is better:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/velvet/cbr-metrics-dark.svg">
  <img alt="ViSQOL, CDPAM, spectral error and magnitude NMR by target bitrate on the 24 clips" src="benchmarks/velvet/cbr-metrics-light.svg">
</picture>

A separate test used 77 to 80 clips per bitrate that were never used for tuning. Its score is a blend of 15 measures on a scale from 0 to 100, on which twice the bitrate is worth about 40 points at 48 kbps and 32 at 128. Both encoders kept the sample rate of the input:

| kbps | Points above LAME | Clips where Velvet leads |
|---:|---:|---:|
| 32 | +12.8 | 71 of 78 |
| 48 | +24.9 | 79 of 80 |
| 64 | +22.4 | 78 of 78 |
| 80 | +18.9 | 78 of 78 |
| 96 | +15.7 | 77 of 77 |
| 128 | +14.2 | 77 of 77 |
| 192 | +12.7 | 78 of 78 |
| 320 | +11.9 | 77 of 77 |

At the lowest bitrates, LAME does better if it may lower the sample rate, as it does by default: in an earlier test of that, Velvet’s lead was 1.8 points at 32 kbps (44 of 78 clips) and 9.4 at 40. From 192 kbps up, nearly everything is hard to tell from the original anyway. LAME still wins on some clips, mostly with fast, dense attacks such as castanets and hi-hats.

### Variable bitrate

With the quality set so that all files together are as large as LAME’s, Velvet leads by 7.7 points against `-V 0` (90 of 91 clips), 8.4 against `-V 2` (88 of 91) and 10.6 against `-V 4` (90 of 91). At the same `-V` number, its files are 4 to 7% larger than LAME’s from `-V 0` to `-V 4`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/velvet/music-high-dark.svg">
  <img alt="Four quality measures for Velvet MP3, LAME and Opus at high VBR rates, with a reference line at LAME V0" src="benchmarks/velvet/music-high-light.svg">
</picture>

### More results

- [Interactive graphs](https://marcoarment.github.io/velvet-mp3/VELVET-COMPARISON.html#cbr), by measure, kind of clip and single encode
- [All bitrates and a second model](https://github.com/marcoarment/velvet-mp3#listener-model-results), and [MPEG-2 and MPEG-2.5](https://github.com/marcoarment/velvet-mp3#lower-sample-rates), where Velvet is compared with the better of LAME 4.1 and 3.100
- [Methods and data](https://github.com/marcoarment/velvet-mp3/blob/main/benchmarks/README.md)

### What the library’s default costs

LAME promises programs that 7200 bytes are enough for the end of a file. To keep that promise, the library looks less far ahead than `lame` and Forecast do. Compared with the results above, on 273 clips per bitrate in points of the same kind:

| CBR | Average | Worst clip |
|---:|---:|---:|
| 64 kbps | -0.22 | -2.4 |
| 96 kbps | -0.18 | -1.6 |
| 128 kbps | -0.19 | -2.4 |

ABR loses 0.4 on average at 64 kbps and 0.1 at 128, but 7.9 on its worst clip. VBR loses nothing, and its files are 1% larger. A program with room for a larger last buffer avoids this with one line: see [`"max_flush"`](#options-for-the-encoder).

## Speed

Multiples of real time on an Apple M6 with 12 cores, for a 20-minute stereo file at 44.1 kHz, as the median of five runs with reading and writing of the files. `velvetmp3` is Velvet’s own command, so the difference is what LAME’s interface costs:

| Setting | FLAME, 1 thread | `velvetmp3`, 1 thread | FLAME, all cores | `velvetmp3`, all cores |
|:---|---:|---:|---:|---:|
| `-b 64` | 231 | 237 | 681 | 703 |
| `-b 128` | 202 | 207 | 631 | 652 |
| `-b 320` | 197 | 202 | 621 | 641 |
| `-V 0` | 300 | 311 | 1,051 | 1,172 |
| `-V 2` | 407 | 427 | 1,218 | 1,380 |

Velvet’s [own measurements](https://github.com/marcoarment/velvet-mp3#speed) compare it with stock LAME 4.1, on an Apple M5 Max and with another recording. With one thread each, Velvet reached 218 times real time against LAME’s 185 at 64 kbps, 195 against 137 at 128 kbps, 176 against 117 at 320 kbps, and 249 against 252 at `-V 0`. With all 18 cores it reached 765 to 1,185.

`lame` uses all cores. The library uses one unless told otherwise, as LAME does, because many programs run several encoders at once.

## Using FLAME

[Build it](#source-and-building), and encode a 64 kbps podcast with

```sh
lame/frontend/lame -b 64 input.wav output.mp3
```

or from C:

```c
lame_t enc = lame_init();
lame_set_in_samplerate(enc, 44100);
lame_set_num_channels(enc, 2);
lame_set_mode(enc, JOINT_STEREO);
lame_set_VBR(enc, vbr_off);
lame_set_brate(enc, 64);
lame_set_flame_option(enc, "max_flush", 0); /* slightly better sound, but needs a large last buffer */
if (lame_init_params(enc) < 0) return;      /* settings that are not possible */

/* ... lame_encode_buffer() and the others, as with LAME ... */

static unsigned char end[LAME_FLAME_FLUSH_BUFFER_SIZE];
int n = lame_encode_flush(enc, end, sizeof end);
```

Without the line with `"max_flush"`, the 7200 bytes that LAME’s documentation asks for are enough for `lame_encode_flush`.

### Options for the encoder

These are set with `lame_set_flame_option(gfp, name, value)` before `lame_init_params`, or on the command line.

| Name | Command line | Meaning |
|:---|:---|:---|
| `"max_flush"` | | The most bytes that `lame_encode_flush` may have to write. The encoder looks only as far ahead as this allows. 0: no limit, so about six seconds (224 frames), for a slightly better sound. Default: 7200 in the library, 0 in `lame`, which has room for it |
| `"live"` | `--live` | 1: hold back about one second of output at most (36 frames). 0: as much as `"max_flush"` allows. Default: 0 |
| `"threads"` | `--threads n` | Processor cores to use, 0 for all. The output is the same for any number. Default: 1 in the library, 0 in `lame` |
| `"flush_partial"` | | What a flush does if its buffer is too small, see below. Default: 1 |
| `"reset_frame"` | | The frame with this index takes nothing from the bit reservoir, so that the stream can be cut in front of it. Works in all modes. Needs an output at the sample rate of the input, and an even number below 32 kHz |
| `"velvet"` | `--encoder velvet\|old` | 1: Velvet (default). 0: the previous encoder |

All other names belong to the previous encoder. They are accepted, and Velvet ignores them.

## Differences from LAME

- **A large last buffer pays.** As LAME documents, 7200 bytes are enough for `lame_encode_flush`, if the calls before had buffers of the documented size too. To keep to that, Velvet looks less far ahead: 13 frames at 128 kbps and 44.1 kHz, 29 at 64 kbps, 3 at 320 kbps and with ABR, instead of 224. This [costs a little quality](#what-the-librarys-default-costs). So set `"max_flush"` to 0 if you can, above all for ABR, and give the flush `LAME_FLAME_FLUSH_BUFFER_SIZE` bytes. An ID3v1 tag needs 128 bytes more than the 7200 at a few of the highest bitrates.
- **A last buffer that is too small gets what fits.** The next calls of the flush return the rest, until one returns 0. If nobody asks for it, `lame_close` reports how many bytes were lost. With `"flush_partial"` set to 0, the flush returns -1 instead and writes nothing, and a second call with a larger buffer gets everything.
- **Output comes in bursts.** `lame_encode_buffer` returns nothing for a while and then many frames. What does not fit into the buffer waits for the next call and is no error.
- **The delay is 1104 samples**, not 576. `lame_get_encoder_delay` and the tag say so, and players that read the tag play the exact length. Programs with a fixed 576 in them cut at the wrong place.
- **The sample rate that is chosen without `lame_set_out_samplerate`** is that of the input more often. As with LAME it is never above it, but LAME also lowers it at low bitrates, such as to 24 kHz for 64 kbps in stereo. Velvet does so only below 32 kbps. Input above 48 kHz becomes 48 or 44.1 kHz. CBR at 144 kbps exists only below 32 kHz.
- **Nothing but standard bitrates.** `lame_init_params` returns an error for free format, for the reserved emphasis 2, and for a minimum bitrate above the maximum. Limits between two standard bitrates are moved outwards to the next one. They are always kept, also in silence. MPEG-2.5 goes up to 160 kbps, as MPEG-2 does.
- **The tag frame** is already filled in part while the stream is written. Before, it was an empty frame until `lame_mp3_tags_fid`. So a stream that cannot be rewritten, as in a pipe, tells players the delay, but not the length.
- **CBR and ABR presets do not turn the volume down.** LAME’s lower the input by up to 5% against clipping.
- **Floating point input beyond full scale is clipped** before it is encoded, so the peak that `lame_set_decode_on_the_fly` measures is never far above 1.
- **`lame_encode_flush_nogap`** ends the file up to two frames before the end of its samples; the next file starts with those left. All files together are one stream without a seam. Each can be decoded alone. A file shorter than two frames can come out empty; its samples are in the next one. If the output has another sample rate than the input, this is not possible: then each file is complete by itself, with a short gap between them.
- **Frame statistics** (`lame_get_frameNum`, the histograms) count the frames that were encoded, so they jump with the bursts.

## All settings of `lame.h`

“Ignored” means that the value is stored and its getter returns it, but that it does not change the output.

| Functions | With Velvet |
|:---|:---|
| `lame_init`, `lame_init_params`, `lame_close`, `lame_init_old` | As in LAME. `lame_init_params` can be called again after an error |
| `lame_set_num_samples` | Used for `lame_get_totalframes`, as in LAME |
| `lame_set_in_samplerate` | Any. Velvet takes 8 to 192 kHz at the common rates; others are first brought to an MP3 rate by LAME’s resampler |
| `lame_set_out_samplerate` | Any MP3 rate, resampled by Velvet. 0: see above |
| `lame_set_num_channels` | 1 or 2 |
| `lame_set_scale`, `lame_set_scale_left`, `lame_set_scale_right` | Applied before Velvet. Presets do not change the scale |
| `lame_set_analysis` | Only turns the tag frame off. There is no data from inside the encoder; `mp3x` uses the previous one |
| `lame_set_bWriteVbrTag` | 0 leaves out the first frame |
| `lame_set_decode_only`, `lame_set_ogg` | As in LAME |
| `lame_set_quality` | Ignored: Velvet has one level of quality, apart from `"max_flush"` and `"live"` |
| `lame_set_mode`, `lame_set_force_ms` | Joint stereo, left/right, dual channel and mono; with `force_ms`, all frames are mid/side. Two channels are mixed to mono before Velvet |
| `lame_set_mode_automs` | Ignored, as in LAME |
| `lame_set_free_format` | An error from `lame_init_params`, except in the modes where LAME ignores it |
| `lame_set_findReplayGain`, `lame_set_ReplayGain_input`, `lame_set_ReplayGain_decode`, `lame_set_decode_on_the_fly`, `lame_set_findPeakSample`, `lame_get_RadioGain`, `lame_get_AudiophileGain`, `lame_get_PeakSample`, `lame_get_noclipGainChange`, `lame_get_noclipScale` | As in LAME, measured by LAME’s analysis and written into the tag frame |
| `lame_set_nogap_total`, `lame_set_nogap_currentindex` | Stated in the tag frame, as in LAME |
| `lame_set_errorf`, `lame_set_debugf`, `lame_set_msgf` | As in LAME |
| `lame_set_brate`, `lame_set_compression_ratio` | CBR at the nearest standard bitrate |
| `lame_set_VBR` | `vbr_off`: CBR. `vbr_abr`: ABR. All others: the VBR mode of Velvet |
| `lame_set_VBR_q`, `lame_set_VBR_quality` | 0 to 9.999, with sizes similar to those of LAME |
| `lame_set_VBR_mean_bitrate_kbps` | Any bitrate from 32 to 320, or 8 to 160 below 32 kHz |
| `lame_set_VBR_min_bitrate_kbps`, `lame_set_VBR_max_bitrate_kbps` | Moved outwards to standard bitrates |
| `lame_set_VBR_hard_min` | Ignored: the minimum is always kept |
| `lame_set_preset` | Sets the bitrate or the VBR quality; what it sets for psychoacoustics is ignored |
| `lame_set_asm_optimizations`, `lame_set_vector_routines`, `lame_get_vector_routines`, `lame_get_num_vector_routines`, `lame_get_vector_routines_name` | Only for LAME’s resampler, the ReplayGain analysis and the previous encoder. Velvet chooses its own code for the processor |
| `lame_set_copyright`, `lame_set_original`, `lame_set_error_protection`, `lame_set_extension`, `lame_set_emphasis` | Written into each frame. Emphasis 2 is an error |
| `lame_set_disable_reservoir` | Each frame uses only its own bytes |
| `lame_set_padding_type`, `lame_set_strict_ISO` | Ignored; frames are padded as the standard says |
| `lame_set_lowpassfreq`, `lame_set_highpassfreq` | As in LAME: 0 for automatic, -1 for off |
| `lame_set_lowpasswidth`, `lame_set_highpasswidth` | Ignored |
| `lame_set_quant_comp`, `lame_set_quant_comp_short`, `lame_set_experimentalX`, `lame_set_experimentalY`, `lame_set_experimentalZ`, `lame_set_exp_nspsytune`, `lame_set_msfix`, `lame_set_preset_expopts`, `lame_set_cwlimit`, `lame_set_useTemporal`, `lame_set_interChRatio` | Ignored |
| `lame_set_ATHonly`, `lame_set_ATHshort`, `lame_set_noATH`, `lame_set_ATHtype`, `lame_set_ATHlower`, `lame_set_athaa_type`, `lame_set_athaa_loudapprox`, `lame_set_athaa_sensitivity` | Ignored |
| `lame_set_allow_diff_short`, `lame_set_no_short_blocks`, `lame_set_force_short_blocks`, `lame_set_short_threshold_lrm` | Ignored |
| `lame_set_hf_masking_cap`, `lame_set_hf_masking_cap_freq`, `lame_set_near_mono_side_reduction`, `lame_set_cbr_keep_bit_budget`, `lame_set_noise_shaping_amp` | Ignored: FLAME’s settings for the previous encoder |
| `lame_set_flame_option` | See [Options for the encoder](#options-for-the-encoder) |
| `lame_encode_buffer`, `lame_encode_buffer_interleaved`, `lame_encode_buffer_float`, `lame_encode_buffer_ieee_float`, `lame_encode_buffer_interleaved_ieee_float`, `lame_encode_buffer_ieee_double`, `lame_encode_buffer_interleaved_ieee_double`, `lame_encode_buffer_long`, `lame_encode_buffer_long2`, `lame_encode_buffer_int`, `lame_encode_buffer_interleaved_int` | All sample formats, as in LAME. A buffer size of 0 means “not checked”: then a call writes no more than LAME’s documented worst case |
| `lame_encode_flush`, `lame_encode_flush_nogap`, `lame_encode_finish` | See above. A size of 0 writes everything without a check. `lame_encode_finish` closes the encoder even if its buffer was too small |
| `lame_init_bitstream` | Starts the next file, as in LAME |
| `lame_get_encoder_delay`, `lame_get_encoder_padding` | 1104, and what the tag says, after the flush |
| `lame_get_version`, `lame_get_framesize`, `lame_get_frameNum`, `lame_get_totalframes`, `lame_get_mf_samples_to_encode`, `lame_get_size_mp3buffer`, `lame_get_maximum_number_of_samples` | As in LAME. `lame_get_size_mp3buffer` is what waits for the caller |
| `lame_bitrate_hist`, `lame_bitrate_kbps`, `lame_stereo_mode_hist`, `lame_bitrate_stereo_mode_hist`, `lame_block_type_hist`, `lame_bitrate_block_type_hist` | Read from the encoded frames. There are never mixed blocks |
| `lame_mp3_tags_fid`, `lame_get_lametag_frame` | Velvet’s tag frame, with the peak and ReplayGain of LAME |
| `lame_print_config`, `lame_print_internals` | Name the encoder |
| `get_lame_version`, `get_lame_short_version`, `get_lame_very_short_version`, `get_psy_version`, `get_lame_url`, `get_lame_os_bitness`, `get_lame_version_numerical`, `lame_get_bitrate`, `lame_get_samplerate` | As in LAME |
| `lame_set_write_id3tag_automatic`, `lame_get_id3v1_tag`, `lame_get_id3v2_tag`, `id3tag_*` | As in LAME |
| `hip_*`, `lame_decode*` | As in LAME |

Where a function begins with `lame_set_`, the line is also about the `lame_get_` of the same name.

## The previous encoder

Before Velvet, FLAME was a much modified version of LAME’s own encoder. It is still in the source for comparisons: choose it with `lame --encoder old` or by setting the option `"velvet"` to 0. [Its design and measurements](PREVIOUS-ENCODER.md) are on a page of their own.

## Source and building

[`lame/`](lame/) contains the complete modified source, based on [LAME 4.1 beta 1](https://svn.code.sf.net/p/lame/svn/trunk/lame) at SVN revision 7153. [CHANGES.patch](CHANGES.patch) contains the changes to that revision, apart from `lame/velvet`. Apply it with `patch -p1` in a clean checkout of r7153 and copy `lame/velvet` there.

[`lame/velvet`](lame/velvet) is an unmodified copy of the Velvet MP3 sources at the commit named in [`lame/velvet/COMMIT`](lame/velvet/COMMIT). [`update-velvet.sh`](update-velvet.sh) replaces it with another version. [`velvet_adapter.c`](lame/libmp3lame/velvet_adapter.c) connects the two.

**Velvet needs a Rust toolchain**, version 1.82 or later, from [rustup.rs](https://rustup.rs) or your system’s packages. It has no dependencies, so nothing is downloaded during the build.

On macOS with Xcode’s command-line tools, run

```sh
rustup target add x86_64-apple-darwin aarch64-apple-darwin
./build-dylib.sh
```

This builds a universal `libmp3lame.dylib` for macOS 10.12 on Intel and 11.0 on ARM (Rust supports no older ones; before Velvet it was 10.11) with install name `@executable_path/../Frameworks/libmp3lame.dylib`. To use your build in Forecast, replace the copy in `Forecast.app/Contents/Frameworks` and re-sign the app, for example with `codesign --force --sign - Forecast.app`.

To build the command-line encoder from a Git checkout, on macOS or Linux, run

```sh
cd lame
sh configure --disable-shared --enable-static
make
```

`configure` has these options for the encoder:

- `--with-velvet=/path/to/libvelvetmp3.a` uses a finished library instead of Rust, for example one built on another computer with `cargo rustc --release --lib --crate-type staticlib` in `lame/velvet/capi`.
- `--without-velvet` builds only the previous encoder and needs no Rust.
- `VELVET_TARGET=...` names Rust’s target if it does not follow from `--host`.

The Visual Studio, Watcom and other project files that LAME comes with do not know Velvet and build only the previous encoder.

`make check` after `configure --enable-unit-tests` runs the tests (needs [CMocka](https://cmocka.org)).

## License

[Velvet MP3](lame/velvet) is in the public domain (CC0-1.0 or 0BSD).

The LAME library and FLAME modifications are licensed under the GNU Library General Public License, version 2 or, at your option, any later version. See [COPYING](COPYING).
