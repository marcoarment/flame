# FLAME

FLAME is [Forecast](https://overcast.fm/forecast)'s modified version of the [LAME](https://lame.sourceforge.io/) MP3 encoder, with optimizations specifically tuned for speech and podcasts at lower bitrates.

Its main addition is a rate-distortion optimized CBR quantizer with 48-frame lookahead (including exact-Huffman line-level and 4-tuple RDOQ with Pass 2b `count1` quad-completion and short-block RDOQ, ISO/IEC 11172-3 mixed blocks, start/stop window folding, joint `gr0`/`gr1` scalefactor sharing and post-solve `scfsi` polish with length-drop search, per-band piecewise sub/above-masking distortion exponents, temporal anti-birdie band hysteresis, high-frequency masking rolloff, frequency-shaped M/S stereo switching, balance-gated energy-preserving HF side folding above ~7 kHz at ≤64 kbps stereo, an embedded bidirectional multi-scale 1D Bark convolutional neural perceptual model with Squeeze-and-Excitation attention, dedicated side-channel and 48-frame reservoir-salience neural heads trained on multi-producer 44.1/48 kHz uncompressed podcasts, and frequency-ramped diffuse `count1` HF air coding with dynamic 4-tuple quad-packing, temporal dithering, and short-block transient air) that replaces LAME's CBR iteration loop when enabled. It also adds a few tuning options optimized for speech.

This repository is the complete source of the `libmp3lame.dylib` that ships in Forecast, published as the LGPL requires.

FLAME's modifications, and most of this README, were entirely AI-written.

## Benchmarks

The shared stereo CBR preset keeps 44.1 and 48 kHz sources at their input rate. [Stereo CBR experiments and decoder regression results](benchmarks/stereo-cbr/README.md)

### High at 44.1 kHz stereo

At 64 and 80 kbps the 44.1 kHz preset uses High, selected in listening tests. It concentrates diffuse treble energy on stronger MDCT coefficients, protects the midrange and increases the weight of bands above 12 kHz, especially in the stereo side channel. The requested low-pass cutoffs are 18.5 and 19 kHz respectively, with a 1 kHz transition. The CLI and library apply these settings automatically. Explicit filter settings take precedence.

The shared preset reproduced all 136 High comparison files byte for byte across 68 clips at both bitrates. The measurements below predate High.

### Earlier stereo air update

Forecast enables `stereo_air=1` at 64 and 80 kbps stereo CBR. The quantizer starts its diffuse-band energy model at long scalefactor band 14 and applies it to the stereo side channel. This helps retain the width of cymbals and other diffuse sounds at low bitrates.

Paired production-library measurements on the balanced 24-clip suite (8 speech, 8 music, 8 speech over music) compare the previous preset with the updated preset.

| Stereo CBR | ViSQOL ↑ | CDPAM ×1000 ↓ | Full-band spectral error ↓ | Magnitude Bark NMR ↓ |
|---|---:|---:|---:|---:|
| 64 kbps | 4.146 → 4.164 | 41.53 → 37.47 | 2.582 → 2.541 dB | −2.106 → −1.987 dB |
| 80 kbps | 4.310 → 4.322 | 23.81 → 20.81 | 1.542 → 1.519 dB | −4.433 → −4.338 dB |

On the eight music clips, mean absolute error in the 5–16 kHz side-to-mid energy ratio fell from 5.81 to 3.46 dB at 64 kbps and from 4.25 to 2.67 dB at 80 kbps. This diagnostic uses active windows with reference side-to-mid ratio above −25 dB and clips ratios to [−35, +15] dB. On 40 additional clips (35 speech, 5 music), average CDPAM fell by 2.91 and 1.88 points at 64 and 80 kbps respectively. These are objective scores. [Per-clip measurements](benchmarks/stereo-air-scores.csv)

The [Needle Drops regression suite](benchmarks/needle-drops/README.md) exercises the current 64 and 80 kbps stereo presets on nine additional passages from a 48 kHz podcast master.

### Cross-codec comparison

The following charts and tables use the December 13 Forecast preset at commit `de4f00c`. Objective quality comparison of **FLAME** against **stock LAME 4.1** (CBR, joint stereo, quality 2), **Apple CoreAudio HE-AAC v1** (`afconvert -d aach -s 1 -q 127`, 32–80 kbps), and **Opus 1.6.1** (`opusenc --vbr --comp 10`, 32–320 kbps) across a balanced **24-clip uncompressed multi-producer podcast suite** (**8 speech-only · 8 music-only · 8 music + speech**, 44.1 & 48 kHz stereo) from 32 to 320 kbps.

Cross-codec benchmarks and combined Equivalent Stock LAME Bitrate use **four full-band, phase-fair perceptual metrics**: **Google ViSQOL v3** (48 kHz Audio Mode, MOS-LQO 1–5 ↑), **CDPAM** (learned human-JND timbral distance ×1000 ↓), **Full-Band Spectral Envelope LSD** (0–20 kHz dB ↓), and **Magnitude-Only Bark NMR** (0–20 kHz phase-invariant dB ↓).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/equivalent-bitrate-dark.svg">
  <img alt="Equivalent Stock LAME 4.1 Bitrate (32–320 kbps stereo)" src="benchmarks/equivalent-bitrate-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/quality-metrics-dark.svg">
  <img alt="Cross-Codec Full-Band Quality Benchmarks (ViSQOL v3, CDPAM, Full-Band LSD, Magnitude-Only Bark NMR across MP3, HE-AAC, and Opus)" src="benchmarks/quality-metrics-light.svg">
</picture>

| Bitrate | Equiv. Stock LAME (FLAME / Opus / HE-AAC) | ViSQOL v3 ↑ (FLAME / Opus / HE-AAC / Stock) | CDPAM ↓ (FLAME / Opus / HE-AAC / Stock) | Full-Band LSD dB ↓ (FLAME / Opus / HE-AAC / Stock) | Mag Bark NMR dB ↓ (FLAME / Opus / HE-AAC / Stock) |
|---:|---:|---:|---:|---:|---:|
| **32 kbps** | 51k / **87k** / 72k | 2.87 / **4.17** / 3.58 / 1.88 | 166.4 / **38.4** / 65.3 / 253.6 | 11.99 / **2.12** / 3.82 / 16.49 | +3.34 / **+0.86** / +2.84 / +4.82 |
| **48 kbps** | 70k / **99k** / 79k | 3.68 / **4.37** / 4.17 / 2.05 | 76.1 / **26.6** / 58.5 / 226.9 | 5.92 / **1.59** / 2.89 / 12.61 | +0.46 / **−1.60** / +0.49 / +2.74 |
| **56 kbps** | 81k / **104k** / 84k | 4.01 / **4.44** / 4.41 / 2.58 | 54.2 / **21.6** / 49.6 / 131.4 | 3.53 / **1.45** / 2.49 / 10.15 | −0.71 / **−2.57** / −0.68 / +1.66 |
| **64 kbps** | 90k / **110k** / 92k | 4.15 / **4.49** / 4.42 / 2.86 | 42.4 / **18.8** / 44.4 / 65.0 | 2.58 / **1.32** / 1.99 / 8.55 | −2.10 / **−3.61** / −1.63 / +0.70 |
| **80 kbps** | 112k / **127k** / 106k | 4.31 / **4.53** / 4.44 / 3.56 | 23.3 / **14.8** / 40.2 / 30.5 | 1.54 / **1.04** / 1.34 / 4.76 | −4.43 / **−5.25** / −2.92 / −1.38 |
| **96 kbps** | 126k / **144k** / — | 4.39 / **4.56** / — / 4.14 | 16.1 / **12.3** / — / 19.0 | 1.03 / **0.88** / — / 2.28 | −6.51 / **−6.78** / — / −3.32 |
| **128 kbps** | 174k / **184k** / — | 4.50 / **4.60** / — / 4.45 | 8.6 / **7.8** / — / 14.2 | **0.62** / 0.65 / — / 1.07 | **−10.07** / −9.88 / — / −5.51 |
| **160 kbps** | **215k** / 207k / — | 4.53 / **4.65** / — / 4.51 | **4.0** / 6.5 / — / 10.3 | **0.37** / 0.53 / — / 0.72 | **−13.14** / −12.33 / — / −7.89 |
| **192 kbps** | **259k** / 235k / — | 4.60 / **4.65** / — / 4.57 | **2.8** / 5.0 / — / 7.2 | **0.24** / 0.44 / — / 0.44 | **−16.25** / −14.75 / — / −10.71 |

> **Codec notes:** Modern non-MP3 codecs (Opus 1.6.1 and Apple HE-AAC v1) retain a clear advantage at 32–64 kbps, especially on dense stereo music, while FLAME closes much of the gap over stock LAME 4.1 across the entire MP3 bitrate range — matching stock LAME at ~70 kbps from 48 kbps, ~90 kbps from 64 kbps (and outperforming HE-AAC on CDPAM and Magnitude Bark NMR at 64–80 kbps), ~112 kbps from 80 kbps, and ~174 kbps from 128 kbps (where FLAME passes Opus on full-band LSD and Magnitude Bark NMR, and leads overall equivalent bitrate from 160 kbps up). At 64 kbps stereo, strict-CBR Opus (`--hard-cbr`) scores nearly identically to VBR (`ViSQOL 4.50`, `CDPAM 22.3`, `LSD 1.43 dB`, `magNMR −3.00 dB`). On speech-only clips at 64–96 kbps, FLAME reaches 95k / 141k / 172k equivalent Stock LAME quality (surpassing Opus on speech CDPAM and Magnitude Bark NMR from 80 kbps up).

### MP3-Only Speech & Waveform Metrics

HAAQI, PESQ wideband (ITU-T P.862.2, speech-calibrated), and phase-sensitive Waveform Bark NMR are reported separately for **MP3 formats only** and **excluded from the combined cross-codec metrics above**, because they focus on narrower frequency bands (≤7–10 kHz) and penalize parametric/band-folded coding in HE-AAC SBR and Opus CELT more harshly than human listeners perceive.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/mp3-metrics-dark.svg">
  <img alt="MP3-Only Speech and Waveform Metrics (HAAQI, PESQ-WB, Waveform Bark NMR for FLAME vs Stock LAME 4.1)" src="benchmarks/mp3-metrics-light.svg">
</picture>

Open [`FLAME-COMPARISON.html`](FLAME-COMPARISON.html) in a browser for the full interactive 32–320 kbps charts, **Overall / Speech Only / Music Only / Music + Speech** category filters, hover readouts, and complete tables for both the cross-codec full-band metrics and the separate MP3-only metrics.

### Encoding Speed

Single-core throughput on an M5 Max, in multiples of real time. Each cell gives the previous preset followed by the updated preset. The benchmark used the production libraries and the median elapsed time of five measured runs per workload after warm-up, alternating encoder order.

| Stereo CBR | Mixed (115 s) | Music (46 s) | Speech (92 s) |
|---|---:|---:|---:|
| 64 kbps | 155.0× → 146.1× | 138.8× → 129.3× | 165.9× → 157.5× |
| 80 kbps | 141.9× → 133.9× | 125.9× → 118.1× | 152.7× → 144.7× |

The updated preset took 5.3–7.3% longer. Earlier measurements on the same machine recorded 117.7× real time at 128 kbps stereo and 206.1× / 198.1× at 48 / 64 kbps mono.

## Contents

- `lame/`: the library source, LAME 4.1 beta 1, SVN trunk r7153
  (`https://svn.code.sf.net/p/lame/svn/trunk/lame`, checked out 2026-12-04), with the changes applied.
- `CHANGES.patch`: every change from that revision. Apply it with `patch -p1` in a checkout of r7153.
- `build-dylib.sh`: the script that builds the universal (x86_64 and arm64) `libmp3lame.dylib` as Forecast ships it.
- `FLAME-COMPARISON.html`: interactive objective quality comparison of FLAME against stock LAME 4.1, Apple HE-AAC, and Opus 1.6.1 across balanced speech, music, and mixed podcast clips (32–320 kbps).
- `benchmarks/`: light- and dark-theme SVG charts embedded in this README.
- `COPYING`: the license.

## Changes

New file:

- `libmp3lame/flame_quant.h`: the FLAME quantizer. The comment at its top describes how it works.

Modified files (each says so at its top, except `include/libmp3lame.sym`, a symbol list that cannot hold comments):

- `include/lame.h`, `include/libmp3lame.sym`: the new API, documented in `lame.h`:
  - `lame_set_flame_option()` enables FLAME and sets its options.
  - `lame_set_hf_masking_cap()` and `lame_set_hf_masking_cap_freq()` stop audible high-frequency bands from being
    quantized away.
  - `lame_set_near_mono_side_reduction()` moves the side channel's bits to the mid channel when the side carries
    almost nothing.
  - `lame_set_short_threshold_lrm()` sets the attack threshold for short blocks.
  - `lame_set_cbr_keep_bit_budget()` restores LAME 3.100's CBR bit budget in the noise-shaping search.
  - `lame_set_noise_shaping_amp()` overrides the noise-shaping amplification.
- `libmp3lame/quantize.c`, `quantize_pvt.c`, `quantize_pvt.h`: where FLAME and the options above take effect (plus ARM NEON `init_xrpow_core_neon`).
- `libmp3lame/psymodel.c`, `newmdct.c`, `fft.c`: ARM NEON vectorization of psychoacoustic masking/energy/attack analysis, frequency-shaped M/S switching (`msfix_hi_hz`), subband windowing & MDCT aliasing butterflies, and split-radix FHT inner stages.
- `libmp3lame/lame.c`, `lame_global_flags.h`, `set_get.c`, `util.c`, `util.h`, `encoder.c`: setup, defaults, state
  and FLAME's lookahead queue.
- `libmp3lame/Makefile.am`, `Makefile.in`: list `flame_quant.h`.

### Using the shared CBR preset

Use `lame --flame -b 64 input.wav output.mp3` with this fork’s CLI, or select the preset once through the library. The library resolves bitrate, output channels and sample rate during initialization. It supplies Forecast’s frequency cutoff, masking, transient, stereo, quantizer and reservoir settings. Explicit parameter setters take precedence, including zero-valued overrides.

```c
lame_t lame = lame_init();
lame_set_in_samplerate(lame, sample_rate);
lame_set_num_channels(lame, channels);
lame_set_VBR(lame, vbr_off);
lame_set_brate(lame, 64);
lame_set_flame_option(lame, "podcast", 1);
lame_init_params(lame);
```

The preset selects the FLAME quantizer at 44.1 and 48 kHz through 160 kbps per output channel. At 32 kHz or higher mono bitrates it uses Forecast’s CBR fallback. Directly selecting `"enabled", 1` also loads the shared defaults at supported rates and retains explicit quantizer activation elsewhere. Plain LAME calls retain their stock defaults. Forecast separately configures file tags, progress reporting and the reservoir reset needed to join independently encoded segments.

## Building

On macOS with Xcode's command-line tools:

    ./build-dylib.sh

This writes `libmp3lame.dylib`. Its install name is the one Forecast loads it by
(`@executable_path/../Frameworks/libmp3lame.dylib`). To use your own build in Forecast, replace the copy in
`Forecast.app/Contents/Frameworks` (and re-sign the app, e.g. with `codesign --force --sign - Forecast.app`). Elsewhere, build from `lame/` with LAME's usual `./configure && make`.

## License

The LAME library is licensed under the GNU Library General Public License, version 2 or (at your option) any later
version; see `COPYING`. FLAME and the other changes here are under the same license.
