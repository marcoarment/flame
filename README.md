# FLAME

FLAME is [Forecast](https://overcast.fm/forecast)'s modified version of the [LAME](https://lame.sourceforge.io/) MP3 encoder, with optimizations specifically tuned for speech and podcasts at lower bitrates.

Its main addition is a rate-distortion optimized CBR quantizer with lookahead (including exact-Huffman 2D-pair and 4-tuple line-level RDOQ, joint `gr0`/`gr1` scalefactor sharing, post-solve scalefactor polish with length-drop search and post-polish RDOQ, per-band piecewise sub/above-masking distortion exponents, temporal anti-birdie band hysteresis, high-frequency masking rolloff, smoothed stereo-passage adaptation, an embedded bidirectional multi-scale 1D Bark convolutional neural perceptual model with Squeeze-and-Excitation attention, a loudness-invariant 2-frame lookahead universal residual perceptual model trained on multi-producer 44.1/48 kHz uncompressed podcasts, and a stereo-gated residual music specialist with tonality-weighted hybrid waveform/envelope HF distortion and quad-clustered `count1` air coding) that replaces LAME's CBR iteration loop when enabled. It also adds a few tuning options optimized for speech.

This repository is the complete source of the `libmp3lame.dylib` that ships in Forecast, published as the LGPL requires.

FLAME's modifications, and most of this README, were entirely AI-written.

## Benchmarks

Objective quality comparison of **FLAME** (with Forecast's settings) against **stock LAME 4.1** (CBR, joint stereo, quality 2) and **Fraunhofer** (Logic Pro exports) across 23 stereo 44.1 kHz podcast excerpts (speech and stereo music segments) from 32 to 320 kbps, plus generalization across **32 top podcasts** (64 clips, 44.1 & 48 kHz) at 48–80 kbps.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/equivalent-bitrate-dark.svg">
  <img alt="Equivalent Stock LAME 4.1 Bitrate (32–320 kbps stereo CBR)" src="benchmarks/equivalent-bitrate-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="benchmarks/quality-metrics-dark.svg">
  <img alt="Objective Quality Benchmarks (HAAQI, PESQ wideband, Noise-to-mask ratio, and 32 Top Podcasts)" src="benchmarks/quality-metrics-light.svg">
</picture>

| Bitrate | Equivalent Stock LAME | HAAQI (FLAME / Stock / Fhg) | PESQ-WB (FLAME / Stock / Fhg) | Bark NMR dB ↓ (FLAME / Stock / Fhg) |
|---:|---:|---:|---:|---:|
| **32 kbps** | **48 kbps** | **0.540** / 0.270 / 0.267 | **3.80** / 2.64 / 1.80 | **+3.67** / +6.02 / +6.66 |
| **48 kbps** | **86 kbps** | **0.778** / 0.545 / 0.349 | **4.41** / 3.92 / 2.68 | **+1.25** / +3.86 / +5.52 |
| **56 kbps** | **106 kbps** | **0.834** / 0.591 / 0.392 | **4.50** / 4.02 / 3.03 | **+0.11** / +3.22 / +5.05 |
| **64 kbps** | **137 kbps** | **0.875** / 0.658 / 0.511 | **4.54** / 4.20 / 3.69 | **−1.03** / +2.45 / +3.69 |
| **80 kbps** | **167 kbps** | **0.923** / 0.747 / 0.599 | **4.59** / 4.38 / 4.05 | **−3.29** / +0.96 / +2.47 |
| **96 kbps** | **181 kbps** | **0.946** / 0.814 / 0.692 | **4.60** / 4.46 / 4.35 | **−5.69** / −0.63 / +1.11 |
| **128 kbps** | **211 kbps** | **0.970** / 0.870 / 0.849 | **4.63** / 4.52 / 4.55 | **−9.14** / −2.15 / −1.78 |
| **192 kbps** | **306 kbps** | **0.987** / 0.959 / 0.946 | **4.64** / 4.62 / 4.61 | **−15.87** / −7.66 / −6.22 |

Across **64 clips from 32 top podcasts** (44.1 and 48 kHz, covering mono-in-stereo speech and stereo music), FLAME wins HAAQI, PESQ-WB, and Bark NMR on **64/64 clips** at 56, 64, and 80 kbps (and 63/64 HAAQI, 64/64 PESQ-WB & Bark NMR at 48 kbps): at 48 kbps (`HAAQI 0.763 / PESQ 4.42`) it outperforms stock LAME 4.1 at 64 kbps (`0.734 / 4.33`), and at 56 kbps (`0.828 / 4.51`) it outperforms stock LAME 4.1 at 80 kbps (`0.808 / 4.46`). Across **40 additional held-out high-bitrate (192–320 kbps) podcast clips** (20 distinct shows, 44.1 & 48 kHz), FLAME at 64 kbps (`HAAQI 0.843 / PESQ 4.53 / NMR −1.45 dB`) outperforms stock LAME 4.1 at 80 kbps (`0.779 / 4.43 / −0.55 dB`) on every metric. Across **37 strictly unseen multi-producer uncompressed podcast clips** (5 held-out 44.1/48 kHz shows from 3 producers, speech and stereo music), FLAME at 56 kbps stereo (`HAAQI 0.809 / PESQ 4.50 / NMR −0.39 dB`) outperforms stock LAME 4.1 at 80 kbps (`0.769 / 4.44 / −0.13 dB`), and on mono podcasts FLAME at 48 kbps (`HAAQI 0.817 / PESQ 4.50 / NMR −0.47 dB`) beats stock LAME 4.1 at 64 kbps (`0.802 / 4.46 / −0.65 dB` on HAAQI & PESQ). On **13 held-out wide-stereo music excerpts**, FLAME reaches `0.800 HAAQI` at 64 kbps while recovering `+2.37 dB` of 8–16.8 kHz high-frequency airiness (cutting HF spectral holes from `48.0%` to `37.6%` and closing `60%` of the 64→80 kbps HF envelope-correlation gap) and reducing midrange crunch (`−0.41 dB` MidESR).

Open [`FLAME-COMPARISON.html`](FLAME-COMPARISON.html) in a browser for the full interactive 32–320 kbps charts, hover readouts, and complete tables across all five objective quality models (HAAQI, PESQ wideband, eSTOI, and long/short-window Bark noise-to-mask ratio).

### Encoding Speed

Single-core encoding throughput on Apple Silicon (M5 Max, median of 5 runs on a 115-second 44.1 kHz mixed speech + stereo music podcast excerpt and a 92-second speech excerpt):

| Bitrate | Mode | Stock LAME 4.1 (mix / speech) | FLAME (mix / speech) |
|---:|---|---:|---:|
| **48 kbps** | Stereo CBR | 250.5× / 239.7× RT | **124.6× / 138.7× RT** |
| **56 kbps** | Stereo CBR | 227.8× / 218.6× RT | **114.7× / 128.9× RT** |
| **64 kbps** | Stereo CBR | 218.2× / 212.4× RT | **106.0× / 119.2× RT** |
| **80 kbps** | Stereo CBR | 219.3× / 194.5× RT | **108.8× / 111.1× RT** |
| **128 kbps** | Stereo CBR | 117.1× / 110.0× RT | **87.0× / 86.8× RT** |
| **32 / 48 / 64 kbps** | Mono CBR | 437× / 357× / 309× RT | **177× / 149× / 136× RT** |

On pure wide-stereo music, FLAME encodes at **108.5× / 98.5× / 89.1× / 102.0× RT** at 48 / 56 / 64 / 80 kbps single-core.

## Contents

- `lame/`: the library source, LAME 4.1 beta 1, SVN trunk r7153
  (`https://svn.code.sf.net/p/lame/svn/trunk/lame`, checked out 2026-12-04), with the changes applied.
- `CHANGES.patch`: every change from that revision. Apply it with `patch -p1` in a checkout of r7153.
- `build-dylib.sh`: the script that builds the universal (x86_64 and arm64) `libmp3lame.dylib` as Forecast ships it.
- `FLAME-COMPARISON.html`: interactive objective quality comparison of FLAME against stock LAME 4.1 and Fraunhofer (32–320 kbps).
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
- `libmp3lame/psymodel.c`, `newmdct.c`, `fft.c`: ARM NEON vectorization of psychoacoustic masking/energy/attack analysis, subband windowing & MDCT aliasing butterflies, and split-radix FHT inner stages.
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
