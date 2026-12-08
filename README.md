# FLAME

FLAME is [Forecast](https://overcast.fm/forecast)'s modified version of the [LAME](https://lame.sourceforge.io/) MP3 encoder, with optimizations specifically tuned for speech and podcasts at lower bitrates.

Its main addition is a rate-distortion optimized CBR quantizer with lookahead that replaces LAME's CBR iteration loop when enabled. It also adds a few tuning options optimized for speech.

This repository is the complete source of the `libmp3lame.dylib` that ships in Forecast, published as the LGPL
requires.

FLAME's modifications, and most of this README, were entirely AI-written.

## Contents

- `lame/`: the library source, LAME 4.1 beta 1, SVN trunk r7153
  (`https://svn.code.sf.net/p/lame/svn/trunk/lame`, checked out 2026-12-04), with the changes applied.
- `CHANGES.patch`: every change from that revision. Apply it with `patch -p1` in a checkout of r7153.
- `build-dylib.sh`: the script that builds the universal (x86_64 and arm64) `libmp3lame.dylib` as Forecast ships it.
- `FLAME-COMPARISON.html`: objective quality measurements of FLAME against stock LAME 4.1 and Fraunhofer.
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
- `libmp3lame/quantize.c`, `quantize_pvt.c`, `quantize_pvt.h`: where FLAME and the options above take effect.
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
