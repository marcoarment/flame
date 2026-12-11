# FLAME

FLAME is [Forecast](https://overcast.fm/forecast)'s modified version of the [LAME](https://lame.sourceforge.io/) MP3 encoder, with optimizations specifically tuned for speech and podcasts at lower bitrates.

Its main addition is a rate-distortion optimized CBR quantizer with lookahead (including exact-Huffman line-level RDOQ, joint `gr0`/`gr1` scalefactor sharing, post-solve scalefactor polish, high-frequency masking rolloff, and smoothed stereo-passage adaptation) that replaces LAME's CBR iteration loop when enabled. It also adds a few tuning options optimized for speech.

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
| **32 kbps** | **47 kbps** | **0.534** / 0.270 / 0.267 | **3.66** / 2.64 / 1.80 | **+3.73** / +6.02 / +6.66 |
| **48 kbps** | **82 kbps** | **0.769** / 0.545 / 0.349 | **4.38** / 3.92 / 2.68 | **+1.32** / +3.86 / +5.52 |
| **56 kbps** | **100 kbps** | **0.826** / 0.591 / 0.392 | **4.47** / 4.02 / 3.03 | **+0.16** / +3.22 / +5.05 |
| **64 kbps** | **117 kbps** | **0.859** / 0.658 / 0.511 | **4.51** / 4.20 / 3.69 | **−0.91** / +2.45 / +3.69 |
| **80 kbps** | **156 kbps** | **0.905** / 0.747 / 0.599 | **4.58** / 4.38 / 4.05 | **−2.98** / +0.96 / +2.47 |
| **96 kbps** | **174 kbps** | **0.935** / 0.814 / 0.692 | **4.60** / 4.46 / 4.35 | **−5.19** / −0.63 / +1.11 |
| **128 kbps** | **203 kbps** | **0.966** / 0.870 / 0.849 | **4.62** / 4.52 / 4.55 | **−8.72** / −2.15 / −1.78 |
| **192 kbps** | **306 kbps** | **0.988** / 0.960 / 0.946 | **4.64** / 4.62 / 4.61 | **−15.94** / −7.66 / −6.22 |

Across **64 clips from 32 top podcasts** (44.1 and 48 kHz, covering mono-in-stereo speech and stereo music), FLAME wins HAAQI, PESQ-WB, and Bark NMR on **64/64 clips** at every bitrate tested (48, 56, 64, and 80 kbps): at 48 kbps (`HAAQI 0.753 / PESQ 4.38`) it outperforms stock LAME 4.1 at 64 kbps (`0.734 / 4.33`), and at 56 kbps (`0.818 / 4.48`) it outperforms stock LAME 4.1 at 80 kbps (`0.808 / 4.46`).

Open [`FLAME-COMPARISON.html`](FLAME-COMPARISON.html) in a browser for the full interactive 32–320 kbps charts, hover readouts, and complete tables across all five objective quality models (HAAQI, PESQ wideband, eSTOI, and long/short-window Bark noise-to-mask ratio).

### Encoding Speed

Single-core encoding throughput on Apple Silicon (M5 Max, median of 5 runs on a 115-second 44.1 kHz mixed speech + stereo music podcast excerpt and a 92-second speech excerpt):

| Bitrate | Mode | Stock LAME 4.1 (mix / speech) | FLAME (mix / speech) |
|---:|---|---:|---:|
| **48 kbps** | Stereo CBR | 206.7× / 199.6× RT | **205.7× / 218.3× RT** |
| **56 kbps** | Stereo CBR | 190.5× / 184.6× RT | **188.6× / 199.8× RT** |
| **64 kbps** | Stereo CBR | 183.2× / 179.7× RT | **200.3× / 204.9× RT** |
| **80 kbps** | Stereo CBR | 182.9× / 165.7× RT | **183.3× / 191.7× RT** |
| **128 kbps** | Stereo CBR | 106.4× / 100.8× RT | **136.5× / 133.8× RT** |
| **32 / 48 / 64 kbps** | Mono CBR | 399× / 330× / 289× RT | **294× / 242× / 225× RT** |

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
