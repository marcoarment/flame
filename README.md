# FLAME

FLAME is [Forecast](https://overcast.fm/forecast)'s modified version of the [LAME](https://lame.sourceforge.io/) MP3 encoder, with optimizations specifically tuned for speech and podcasts at lower bitrates.

Its main addition is a rate-distortion optimized CBR quantizer with 48-frame lookahead (including exact-Huffman 2D-pair and 4-tuple line-level RDOQ with Pass 2b `count1` quad-completion and short-block RDOQ, ISO/IEC 11172-3 mixed blocks, start/stop window folding, joint `gr0`/`gr1` scalefactor sharing and post-solve `scfsi` polish with length-drop search and post-polish RDOQ, per-band piecewise sub/above-masking distortion exponents, temporal anti-birdie band hysteresis, high-frequency masking rolloff, frequency-shaped M/S stereo switching, balance-gated energy-preserving HF side folding above ~7 kHz at ≤64 kbps stereo, an embedded bidirectional multi-scale 1D Bark convolutional neural perceptual model with Squeeze-and-Excitation attention, dedicated side-channel and 48-frame reservoir-salience neural heads trained on multi-producer 44.1/48 kHz uncompressed podcasts, and frequency-ramped diffuse `count1` HF air coding with dynamic 4-tuple quad-packing, temporal dithering, and short-block transient air) that replaces LAME's CBR iteration loop when enabled. It also adds a few tuning options optimized for speech.

This repository is the complete source of the `libmp3lame.dylib` that ships in Forecast, published as the LGPL requires.

FLAME's modifications, and most of this README, were entirely AI-written.

## Benchmarks

Objective quality comparison of **FLAME** (with Forecast's settings) against **stock LAME 4.1** (CBR, joint stereo, quality 2), **Fraunhofer** (Logic Pro exports), **Apple CoreAudio HE-AAC v1** (`afconvert -d aach -s 1 -q 127`, 32–80 kbps), and **Opus 1.6.1** (`opusenc --vbr --comp 10`, 32–320 kbps) across 23 stereo 44.1 kHz podcast excerpts (speech and stereo music segments) from 32 to 320 kbps, plus generalization across **32 top podcasts** (64 clips, 44.1 & 48 kHz) at 48–80 kbps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/equivalent-bitrate-dark.svg">
  <img alt="Equivalent Stock LAME 4.1 Bitrate (32–320 kbps stereo)" src="benchmarks/equivalent-bitrate-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/quality-metrics-dark.svg">
  <img alt="Objective Quality Benchmarks (HAAQI, PESQ wideband, Noise-to-mask ratio, and 32 Top Podcasts across MP3, HE-AAC, and Opus)" src="benchmarks/quality-metrics-light.svg">
</picture>

| Bitrate | Equiv. Stock LAME (FLAME / Opus / HE-AAC) | HAAQI (FLAME / Opus / HE-AAC / Stock) | PESQ-WB (FLAME / Opus / HE-AAC / Stock) | Bark NMR dB ↓ (FLAME / Opus / HE-AAC / Stock) |
|---:|---:|---:|---:|---:|
| **32 kbps** | **49k** / **64k** / 42k | 0.541 / **0.688** / 0.474 / 0.270 | 3.78 / **4.44** / 3.53 / 2.64 | **+3.65** / +6.77 / +7.64 / +6.02 |
| **48 kbps** | **89k** / 87k / 61k | 0.782 / **0.799** / 0.692 / 0.545 | 4.43 / **4.52** / 4.07 / 3.92 | **+1.54** / +6.23 / +4.73 / +3.86 |
| **56 kbps** | **112k** / 84k / 68k | **0.841** / 0.782 / 0.765 / 0.591 | **4.51** / 4.38 / 4.14 / 4.02 | +0.57 / **−0.57** / +3.34 / +3.22 |
| **64 kbps** | **142k** / 94k / 83k | **0.885** / 0.821 / 0.833 / 0.658 | **4.55** / 4.43 / 4.26 / 4.20 | −0.36 / **−1.93** / +2.63 / +2.45 |
| **80 kbps** | **171k** / 121k / 151k | **0.931** / 0.874 / 0.919 / 0.747 | **4.59** / 4.50 / 4.54 / 4.38 | −2.67 / **−3.61** / +1.60 / +0.96 |
| **96 kbps** | **188k** / 147k / — | **0.956** / 0.910 / — / 0.814 | **4.61** / 4.53 / — / 4.46 | −5.02 / **−5.41** / — / −0.63 |
| **128 kbps** | **212k** / 177k / — | **0.970** / 0.952 / — / 0.870 | **4.62** / 4.58 / — / 4.52 | −9.29 / **−9.32** / — / −2.15 |
| **192 kbps** | **302k** / 213k / — | **0.987** / 0.979 / — / 0.959 | **4.64** / 4.61 / — / 4.62 | **−16.05** / −15.39 / — / −7.66 |

> **Codec notes:** Apple HE-AAC v1 is evaluated over its spec-supported 32–80 kbps stereo range; its Spectral Band Replication (SBR) parametrically synthesizes high frequencies without preserving waveform phase, which waveform-referenced Bark NMR penalizes more harshly than human listeners perceive. Opus 1.6.1 uses hybrid SILK + CELT speech coding at 32–48 kbps (where it leads HAAQI and PESQ-WB at 32–48 kbps) and switches to full-band CELT at ≥56 kbps (where FLAME MP3 leads HAAQI, PESQ-WB, and eSTOI while Opus leads Bark NMR from 56–128 kbps).

Across **64 clips from 32 top podcasts** (44.1 and 48 kHz, covering mono-in-stereo speech and stereo music), FLAME wins HAAQI, PESQ-WB, and Bark NMR vs stock LAME 4.1 across all four bitrates, and outperforms both Apple HE-AAC v1 and Opus 1.6.1 on HAAQI across 48–80 kbps (`48k: 0.763 vs Opus 0.742 / HE-AAC 0.675`; `56k: 0.829 vs 0.750 / 0.743`; `64k: 0.876 vs 0.790 / 0.816`; `80k: 0.927 vs 0.851 / 0.903`, where FLAME leads all five metrics including Bark NMR `−3.58` vs Opus `−2.81 dB`). At 48 kbps (`HAAQI 0.763 / PESQ 4.43`) FLAME outperforms stock LAME 4.1 at 64 kbps (`0.734 / 4.33`), and at 56 kbps (`0.829 / 4.52`) it outperforms stock LAME 4.1 at 80 kbps (`0.808 / 4.46`). Across **40 additional held-out high-bitrate (192–320 kbps) podcast clips** (20 distinct shows, 44.1 & 48 kHz) and **37 strictly unseen multi-producer uncompressed podcast clips** (5 held-out 44.1/48 kHz shows from 3 producers, speech and stereo music), FLAME generalizes consistently across 32–96 kbps stereo and 32–64 kbps mono under both `libmpg123` and Apple CoreAudio `afconvert` decoding.

Open [`FLAME-COMPARISON.html`](FLAME-COMPARISON.html) in a browser for the full interactive 32–320 kbps charts, hover readouts, and complete tables across all five objective quality models (HAAQI, PESQ wideband, eSTOI, and long/short-window Bark noise-to-mask ratio) for FLAME, stock LAME 4.1, Fraunhofer, Apple HE-AAC, and Opus 1.6.1.

### Encoding Speed

Single-core encoding throughput on Apple Silicon (M5 Max, median of 5 runs on 23-second 44.1 kHz mixed speech + stereo music and speech podcast excerpts):

| Bitrate | Mode | Stock LAME 4.1 (mix / speech) | FLAME (mix / speech) |
|---:|---|---:|---:|
| **64 kbps** | Stereo CBR | 218.2× / 212.4× RT | **79.7× / 82.8× RT** |
| **80 kbps** | Stereo CBR | 219.3× / 194.5× RT | **76.1× / 77.8× RT** |
| **128 kbps** | Stereo CBR | 117.1× / 110.0× RT | **77.9× RT** |
| **48 / 64 kbps** | Mono CBR | 357× / 309× RT | **103.6× / 93.2× RT** |

On pure wide-stereo music, FLAME encodes at **73.5× / 66.1× RT** at 64 / 80 kbps single-core.

## Contents

- `lame/`: the library source, LAME 4.1 beta 1, SVN trunk r7153
  (`https://svn.code.sf.net/p/lame/svn/trunk/lame`, checked out 2026-12-04), with the changes applied.
- `CHANGES.patch`: every change from that revision. Apply it with `patch -p1` in a checkout of r7153.
- `build-dylib.sh`: the script that builds the universal (x86_64 and arm64) `libmp3lame.dylib` as Forecast ships it.
- `FLAME-COMPARISON.html`: interactive objective quality comparison of FLAME against stock LAME 4.1, Fraunhofer, Apple HE-AAC, and Opus 1.6.1 (32–320 kbps).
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

All options default to off, so a program that doesn't set them gets stock LAME 4.1. FLAME applies to CBR at MPEG-1
sample rates (32, 44.1 and 48 kHz):

```c
lame_t lame = lame_init();
lame_set_VBR(lame, vbr_off);
lame_set_brate(lame, 64);
lame_set_flame_option(lame, "enabled", 1);
lame_init_params(lame);
```

## Building

On macOS with Xcode's command-line tools:

    ./build-dylib.sh

This writes `libmp3lame.dylib`. Its install name is the one Forecast loads it by
(`@executable_path/../Frameworks/libmp3lame.dylib`). To use your own build in Forecast, replace the copy in
`Forecast.app/Contents/Frameworks` (and re-sign the app, e.g. with `codesign --force --sign - Forecast.app`). Elsewhere, build from `lame/` with LAME's usual `./configure && make`.

## License

The LAME library is licensed under the GNU Library General Public License, version 2 or (at your option) any later
version; see `COPYING`. FLAME and the other changes here are under the same license.
