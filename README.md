# FLAME

FLAME is [Forecast](https://overcast.fm/forecast)'s modified version of the [LAME](https://lame.sourceforge.io/) MP3 encoder, with optimizations specifically tuned for speech and podcasts at lower bitrates.

Its main addition is a rate-distortion optimized CBR quantizer with lookahead (including exact-Huffman 2D-pair and 4-tuple line-level RDOQ with Pass 2b `count1` quad-completion, joint `gr0`/`gr1` scalefactor sharing, post-solve scalefactor polish with length-drop search and post-polish RDOQ, per-band piecewise sub/above-masking distortion exponents, temporal anti-birdie band hysteresis, high-frequency masking rolloff, smoothed stereo-passage adaptation, balance-gated energy-preserving HF side folding above ~7 kHz at ≤64 kbps stereo, an embedded bidirectional multi-scale 1D Bark convolutional neural perceptual model with Squeeze-and-Excitation attention, a loudness-invariant 2-frame lookahead universal residual perceptual model trained on multi-producer 44.1/48 kHz uncompressed podcasts, and frequency-ramped diffuse `count1` HF air coding with dynamic 4-tuple quad-packing, temporal dithering, and short-block transient air) that replaces LAME's CBR iteration loop when enabled. It also adds a few tuning options optimized for speech.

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
| **48 kbps** | **88 kbps** | **0.777** / 0.545 / 0.349 | **4.43** / 3.92 / 2.68 | **+1.59** / +3.86 / +5.52 |
| **56 kbps** | **111 kbps** | **0.837** / 0.591 / 0.392 | **4.51** / 4.02 / 3.03 | **+0.65** / +3.22 / +5.05 |
| **64 kbps** | **141 kbps** | **0.880** / 0.658 / 0.511 | **4.55** / 4.20 / 3.69 | **−0.33** / +2.45 / +3.69 |
| **80 kbps** | **171 kbps** | **0.929** / 0.747 / 0.599 | **4.59** / 4.38 / 4.05 | **−2.76** / +0.96 / +2.47 |
| **96 kbps** | **186 kbps** | **0.953** / 0.814 / 0.692 | **4.61** / 4.46 / 4.35 | **−5.13** / −0.63 / +1.11 |
| **128 kbps** | **211 kbps** | **0.970** / 0.870 / 0.849 | **4.63** / 4.52 / 4.55 | **−9.14** / −2.15 / −1.78 |
| **192 kbps** | **306 kbps** | **0.987** / 0.959 / 0.946 | **4.64** / 4.62 / 4.61 | **−15.87** / −7.66 / −6.22 |

Across **64 clips from 32 top podcasts** (44.1 and 48 kHz, covering mono-in-stereo speech and stereo music), FLAME wins HAAQI, PESQ-WB, and Bark NMR on **64/64 clips** at 56, 64, and 80 kbps (and 63/64 HAAQI, 64/64 PESQ-WB & Bark NMR at 48 kbps): at 48 kbps (`HAAQI 0.764 / PESQ 4.44`) it outperforms stock LAME 4.1 at 64 kbps (`0.734 / 4.33`), and at 56 kbps (`0.828 / 4.52`) it outperforms stock LAME 4.1 at 80 kbps (`0.808 / 4.46`). At 64 kbps stereo (`HAAQI 0.872 / PESQ 4.56 / 6.3%` HF holes), FLAME recovers `+4.2–4.4 dB` of 12–16 kHz airiness across both top-podcast sets while cutting 8–16 kHz spectral holes by `~8%`. Across **40 additional held-out high-bitrate (192–320 kbps) podcast clips** (20 distinct shows, 44.1 & 48 kHz), FLAME at 64 kbps (`HAAQI 0.846 / PESQ 4.54 / NMR −0.92 dB / 7.1%` HF holes) outperforms stock LAME 4.1 at 80 kbps (`0.779 / 4.43 / −0.55 dB`) on every metric while recovering `+3.6 dB` of 12–16 kHz detail and keeping 0–4 kHz stereo width untouched. Across **37 strictly unseen multi-producer uncompressed podcast clips** (5 held-out 44.1/48 kHz shows from 3 producers, speech and stereo music), FLAME at 64 kbps stereo cuts 8–16 kHz holes by `6.2%` (`+3.4 dB` brighter 12–16 kHz, `+0.0061` HAAQI on wide-stereo music), and at 48 kbps mono (`+4.5 dB` brighter 12–16 kHz, `−10.4%` 8–16 kHz holes) beats stock LAME 4.1 at 64 kbps on HAAQI and PESQ.

Open [`FLAME-COMPARISON.html`](FLAME-COMPARISON.html) in a browser for the full interactive 32–320 kbps charts, hover readouts, and complete tables across all five objective quality models (HAAQI, PESQ wideband, eSTOI, and long/short-window Bark noise-to-mask ratio).

### Encoding Speed

Single-core encoding throughput on Apple Silicon (M5 Max, median of 5 runs on 23-second 44.1 kHz mixed speech + stereo music and speech podcast excerpts):

| Bitrate | Mode | Stock LAME 4.1 (mix / speech) | FLAME (mix / speech) |
|---:|---|---:|---:|
| **48 kbps** | Stereo CBR | 250.5× / 239.7× RT | **107.3× / 108.9× RT** |
| **56 kbps** | Stereo CBR | 227.8× / 218.6× RT | **99.8× / 102.8× RT** |
| **64 kbps** | Stereo CBR | 218.2× / 212.4× RT | **93.8× / 97.1× RT** |
| **80 kbps** | Stereo CBR | 219.3× / 194.5× RT | **91.9× / 93.2× RT** |
| **128 kbps** | Stereo CBR | 117.1× / 110.0× RT | **88.3× / 88.4× RT** |
| **32 / 48 / 64 kbps** | Mono CBR | 437× / 357× / 309× RT | **148× / 123× / 110× RT** |

On pure wide-stereo music, FLAME encodes at **106.1× / 97.9× / 90.4× / 89.9× RT** at 48 / 56 / 64 / 80 kbps single-core.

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
