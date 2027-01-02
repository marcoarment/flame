# FLAME

FLAME is [Forecast](https://overcast.fm/forecast)’s version of the [LAME](https://lame.sourceforge.io/) MP3 encoder, optimized for podcasts.

It has the C interface, the command line, the ID3 tags and the decoder of LAME 4.1. The encoding itself is done by [Velvet MP3](https://github.com/marcoarment/velvet-mp3), an independent encoder written in Rust, which FLAME contains in [`lame/velvet`](lame/velvet). Programs that use `libmp3lame` or `lame` keep working, with the differences listed under [Differences from LAME](#differences-from-lame).

Before, FLAME used a much modified version of LAME’s own encoder. It is still in the source, for comparisons only. **The charts and measurements on this page describe that previous encoder. They say nothing about Velvet.**

This repository contains the source for Forecast’s `libmp3lame.dylib`. FLAME’s modifications and most of this documentation were written by AI.

## Using FLAME

Build it as described under [Source and building](#source-and-building), and encode a 64 kbps podcast with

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
| `"flush_partial"` | | What a flush does if its buffer is too small, see below. Default: 0, or 1 if configured with `--enable-partial-flush` |
| `"reset_frame"` | | The frame with this index takes nothing from the bit reservoir, so that the stream can be cut in front of it. Works in all modes. Needs an output at the sample rate of the input, and an even number below 32 kHz |
| `"velvet"` | `--encoder velvet\|old` | 1: Velvet (default). 0: the previous encoder |

All other names belong to the previous encoder. They are accepted, and Velvet ignores them.

## Differences from LAME

- **A large last buffer pays.** As LAME documents, 7200 bytes are enough for `lame_encode_flush`, if the calls before had buffers of the documented size too. To keep to that, Velvet looks less far ahead: 13 frames at 128 kbps and 44.1 kHz, 29 at 64 kbps, 3 at 320 kbps and with ABR, instead of 224. [Measured](https://github.com/marcoarment/velvet-mp3/blob/main/DESIGN.md#a-limit-for-the-end) with a model of the ear, CBR loses about 0.2 points by that, where twice the bitrate is worth 32 to 40; single clips lose up to 2.4, and with ABR up to 8. VBR loses nothing. So set `"max_flush"` to 0 if you can, above all for ABR, and give the flush `LAME_FLAME_FLUSH_BUFFER_SIZE` bytes. An ID3v1 tag needs 128 bytes more than the 7200 at a few of the highest bitrates.
- **A last buffer that is too small gets nothing.** The flush then returns -1 and prints the size that it needs. Nothing is lost at that point: a second call with a larger buffer gets everything. With `"flush_partial"`, the flush returns as much as fits, and the next calls return the rest, until one returns 0.
- **Output comes in bursts.** `lame_encode_buffer` returns nothing for a while and then many frames. What does not fit into the buffer waits for the next call and is no error.
- **The delay is 1104 samples**, not 576. `lame_get_encoder_delay` and the tag say so, and players that read the tag play the exact length. Programs with a fixed 576 in them cut at the wrong place.
- **The sample rate that is chosen without `lame_set_out_samplerate`** depends only on the bitrate: 32 kbps and more gives at least 32 kHz (44.1 kHz for input at 22.05 kHz), less gives 8 to 24 kHz. LAME keeps a low input rate. CBR at 144 kbps exists only below 32 kHz.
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

Everything from here to [Source and building](#source-and-building) describes FLAME’s previous encoder, which `lame --encoder old` and the option `"velvet"` = 0 select.

### Quality of the previous encoder compared to LAME

For each of the cross-codec measures (outlined in greater detail below), we estimate the bitrate at which stock LAME reaches the same mean score on the same material. The graph shows the median of those estimates:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/equivalent-bitrate-dark.svg">
  <img alt="Estimated equivalent stock LAME bitrate by target bitrate on the balanced set" src="benchmarks/equivalent-bitrate-light.svg">
</picture>

[Download the interactive comparison](https://raw.githubusercontent.com/marcoarment/flame/main/FLAME-COMPARISON.html) and open it in a browser, or open [the file in this repository](FLAME-COMPARISON.html) locally.

In short:

* The previous FLAME effectively matches LAME's 128k quality at 96k, and is extremely competitive even at 80k and 64k.
* It closes much of the gap between MP3 and the much more advanced [Opus](https://opus-codec.org/), while still generating standard MP3 files.

The vast majority of major podcasts are encoded at 128k today.

With that encoder, they could perceptually match their current quality at 96k, and most listeners wouldn't notice any difference at 80k. Speech podcasts without complex stereo music even encode well at 64k.

And it's faster, too.

### Settings of the previous encoder

The CLI, library and Forecast share the same CBR defaults, selected from the bitrate, output channel count and sample rate during `lame_init_params()`. Explicit settings take precedence, including zero-valued overrides. Forecast separately handles tags, progress and reservoir resets when joining independently encoded segments.

At 44.1 and 48 kHz, FLAME keeps the input sample rate and runs its quantizer through 160 kbps per output channel. Input above 48 kHz is resampled to 48 kHz, or to 44.1 kHz if it is a multiple of that, and encoded the same way. Input below 44.1 kHz is left to LAME’s standard encoder. At 32 kHz or above that bitrate per channel it uses the fallback CBR loop (the `"enabled"` option allows explicit quantizer activation at 32 kHz, or setting `"enabled"` to `0` disables FLAME and restores LAME’s standard CBR defaults). VBR and ABR modes are unchanged.

### What it changes in LAME

- **Default CBR tuning.** `lame_init_params()` applies FLAME’s CBR defaults automatically for `vbr_off`, covering frequency cutoffs, masking, transient detection, joint stereo, noise shaping and the reservoir.
- **Rate–distortion optimization.** The quantizer estimates the bit cost and audible error of multiple ways to encode each frequency band. It searches global gain, scalefactors, rounding, subblock gains and other coding choices together, sharing a bit budget across channels and both granules of the frame.
- **48 frames of lookahead.** A dynamic program estimates how much each byte in the MP3 bit reservoir will help later frames. This lets the encoder save bits during easy passages for difficult sounds such as the start of a theme song.
- **Exact Huffman costs.** The encoder checks the cost of changing individual coefficients, pairs and groups of four. It can complete sparse `count1` groups, trim trailing zeros, reconsider region boundaries and refine short blocks.
- **Scalefactor representation.** FLAME checks whether shorter scalefactor representations free more bits. It can also search for scalefactors the two granules can share using MP3’s `scfsi` flags, but this is off by default: a decoder that starts mid-stream, as after a seek, can skip the first granule and apply stale scalefactors to the second, which in FFmpeg and Chrome produces bursts well above full scale.
- **Perceptual weighting.** The error model accounts for tonality, masking across frequency bands, and how far noise lies above or below the masking threshold. It penalizes conspicuous gaps in the spectrum and rapid switching between coded and silent bands.
- **Speech and stereo.** The encoder can move bits from a nearly silent stereo difference channel to the center. It also supports frequency-dependent mid/side decisions and energy-preserving folding of high-frequency stereo information where the channel balance permits.
- **Transients.** Attack detection and handling of start and stop windows let the encoder respond to short, sharp sounds while retaining frequency resolution elsewhere. Mixed long and short blocks are available but off by default, because Chrome’s MP3 decoder renders them as full-scale bursts.
- **Treble detail.** For diffuse sounds such as cymbals, FLAME can preserve energy across a band even when it cannot represent every coefficient accurately. It uses sparse groups of four, temporal dithering and separate treatment for short blocks. At 64 and 80 kbps stereo this also applies to the side channel.
- **High tuning for stereo.** At 64 and 80 kbps, at 44.1 and 48 kHz, the preset concentrates diffuse treble energy on stronger coefficients, protects the midrange and gives extra weight to frequencies above 12 kHz, especially in the side channel. Requested low-pass cutoffs are 18.5 and 19 kHz respectively, with a 1 kHz transition. These cutoffs do not guarantee audible detail all the way to those frequencies.
- **Optional neural weighting.** The source includes a multiscale convolutional model trained on podcast material, with separate predictions for stereo and reservoir allocation. The shared preset leaves neural weighting off.
- **Decoder compatibility.** For CBR frames where a tiny final granule could trigger error concealment in mpg123, FLAME retries allocation with four bytes of headroom.
- **ARM acceleration.** NEON routines accelerate psychoacoustic analysis, transforms, quantization and the bit search. The universal macOS build also includes LAME’s Intel SIMD routines, and on Intel FLAME’s quantizer runs the same vector code as on ARM, compiled to SSE, so both make the same decisions up to floating-point rounding.
- **Library controls.** The [public header](lame/include/lame.h) exposes tuning for high-frequency masking, near-mono side reduction, short-block thresholds, noise shaping and the CBR bit budget. The [quantizer source](lame/libmp3lame/flame_quant.h) describes the search and lookahead in detail.

### Detailed quality comparison of the previous encoder

The test covers **271 excerpts and 3,958 encodes**. The charts below use a balanced set of 24 uncompressed stereo excerpts, eight each of speech, music and speech over music. FLAME and stock LAME 4.1 beta 1 use joint stereo CBR at quality 2 and the original 44.1 or 48 kHz sample rate. Apple MP3 uses Compressor 6.0 with CBR and joint stereo enabled at the same sample rate. Opus 1.6.1 uses VBR at complexity 10. We tested these four encoders at all 14 standard MPEG-1 Layer III bitrates from 32 to 320 kbps. Apple HE-AAC v1 covers 32 through 80 kbps.

The page also reports three groups separately at **64 and 80 kbps**.

| Group | Excerpts | What it measures |
|:---|---:|:---|
| WAV and FLAC library | 133 | One passage per source file |
| Stereo width | 9 | Narrow, intermediate and wide stereo passages from a 48 kHz mix |
| Top 500 podcasts | 105 | The additional loss from encoding an already compressed feed MP3 again |

For the Top 500 group, the reference is decoded podcast audio. That test cannot measure any damage from the first compression. The results describe our collection, which includes material used during encoder development. They are objective estimates, and small differences may be inaudible.

#### Cross-codec measurements

ViSQOL Audio estimates perceived quality. CDPAM estimates perceptual distance. Log-spectral distance (LSD) measures changes in the spectral envelope. Magnitude Bark noise-to-mask ratio (NMR) estimates how large spectral errors are relative to masking. Each measure has different limits. For example, the CDPAM input sample rate is 22.05 kHz, so it cannot directly evaluate the highest octave.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/quality-metrics-dark.svg">
  <img alt="ViSQOL, CDPAM, spectral envelope error and magnitude Bark noise-to-mask ratio on the balanced set" src="benchmarks/quality-metrics-light.svg">
</picture>

<!-- results -->

| Target | Encoder | ViSQOL ↑ | CDPAM ×1,000 ↓ | LSD (dB) ↓ | Mag. NMR (dB) ↓ |
|---:|:---|---:|---:|---:|---:|
| 64 kbps | FLAME | 4.238 | 30.89 | 2.57 | -1.54 |
| 64 kbps | Stock LAME | 2.863 | 65.01 | 8.53 | 0.69 |
| 64 kbps | Apple MP3 | 3.701 | 64.94 | 6.87 | 0.93 |
| 64 kbps | Opus | 4.524 | 18.78 | 1.32 | -3.61 |
| 64 kbps | HE-AAC | 4.425 | 44.44 | 1.99 | -1.63 |
| 80 kbps | FLAME | 4.381 | 18.09 | 1.52 | -3.75 |
| 80 kbps | Stock LAME | 3.561 | 30.94 | 4.75 | -1.40 |
| 80 kbps | Apple MP3 | 4.145 | 26.37 | 3.81 | -1.08 |
| 80 kbps | Opus | 4.561 | 14.75 | 1.04 | -5.25 |
| 80 kbps | HE-AAC | 4.442 | 40.15 | 1.34 | -2.92 |

On the balanced set, FLAME’s combined estimate is **87 kbps** at 64 kbps and **105 kbps** at 80 kbps on the stock LAME scale.

#### How often does the previous FLAME score better than stock LAME?

Each cell counts the clips where FLAME scored strictly better at the same bitrate. Ties are excluded. The interactive page also shows ties and losses and lets you choose a different comparison encoder.

| Group | Target | Clips | ViSQOL | CDPAM | LSD | Mag. NMR |
|:---|---:|---:|---:|---:|---:|---:|
| Balanced | 64 kbps | 24 | 24 | 22 | 24 | 24 |
| Balanced | 80 kbps | 24 | 24 | 21 | 24 | 24 |
| WAV / FLAC library | 64 kbps | 133 | 133 | 92 | 133 | 133 |
| WAV / FLAC library | 80 kbps | 133 | 133 | 115 | 132 | 133 |
| Stereo width | 64 kbps | 9 | 9 | 4 | 9 | 9 |
| Stereo width | 80 kbps | 9 | 9 | 9 | 9 | 9 |
| Top 500 transcodes | 64 kbps | 105 | 105 | 86 | 105 | 104 |
| Top 500 transcodes | 80 kbps | 105 | 105 | 92 | 105 | 105 |

<!-- /results -->

#### MP3-only diagnostics

HAAQI, wideband PESQ and waveform Bark NMR compare FLAME, stock LAME and Apple MP3. They are excluded from the combined estimate. PESQ is designed for speech, and waveform NMR is sensitive to phase changes that a listener might barely notice.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/mp3-metrics-dark.svg">
  <img alt="HAAQI, PESQ wideband and waveform Bark NMR for FLAME, stock LAME and Apple MP3" src="benchmarks/mp3-metrics-light.svg">
</picture>

[Methods and reproduction](benchmarks/comparison/README.md) · [All group means](benchmarks/comparison/means.csv) · [Per-clip measurements](benchmarks/comparison/scores.csv) · [Sample manifest](benchmarks/comparison/samples.csv)

### Encoding speed of the previous encoder

Speed is measured in multiples of real time on the same Apple M6. Higher is faster. Each figure is the median of five runs after a warm-up. The stereo test combines all three 44.1 kHz reels into one 253-second file. The mono test uses the 92-second speech reel.

FLAME, stock LAME and Opus include CLI startup and file I/O. Opus uses VBR at complexity 10. The MP3 encoders use CBR. Apple MP3 uses Compressor 6.0’s per-file processing time, which excludes batch submission, queueing and preflight.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/encoding-speed-dark.svg">
  <img alt="Encoding speed in multiples of real time for FLAME, stock LAME, Apple MP3 and Opus" src="benchmarks/encoding-speed-light.svg">
</picture>

<!-- speed -->

| Target | FLAME | Stock LAME | Apple MP3 | Opus |
|:---|---:|---:|---:|---:|
| 64 kbps stereo | 213.4× | 187.3× | 289.8× | 164.8× |
| 80 kbps stereo | 200.2× | 186.5× | 276.5× | 157.9× |
| 128 kbps stereo | 174.8× | 110.0× | 284.6× | 142.3× |
| 48 kbps mono | 317.5× | 333.5× | 386.6× | 138.1× |
| 64 kbps mono | 309.9× | 295.1× | 334.5× | 266.0× |

<!-- /speed -->

[Individual timings](benchmarks/comparison/timing.csv)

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
- `--enable-partial-flush` makes `"flush_partial"` the default.
- `VELVET_TARGET=...` names Rust’s target if it does not follow from `--host`.

The Visual Studio, Watcom and other project files that LAME comes with do not know Velvet and build only the previous encoder.

`make check` after `configure --enable-unit-tests` runs the tests (needs [CMocka](https://cmocka.org)).

## License

[Velvet MP3](lame/velvet) is in the public domain (CC0-1.0 or 0BSD).

The LAME library and FLAME modifications are licensed under the GNU Library General Public License, version 2 or, at your option, any later version. See [COPYING](COPYING).
