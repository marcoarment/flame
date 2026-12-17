# Preserving treble in 44.1 kHz stereo MP3

Two experimental patches for FLAME `0b68529` change how the encoder spends bits on diffuse sounds. Both use a single pass and ordinary MPEG-1 Layer III stereo CBR at 64 or 80 kbps. Both run at the source rate for 44.1 kHz material.

**Texture** is the stronger candidate for music. **Focus** trades some of the treble improvement for more accurate 1–5 kHz spectral levels. The listening question is whether the extra high-frequency energy sounds natural, particularly when cymbals and vocals compete for bits.

## How it works

A cymbal spreads its energy over many transform coefficients. At low bitrates, independently rounding most of them to zero can leave audible holes. The encoder can change which coefficients carry that energy before it chooses the quantization step.

* In ordinary long mid/side blocks, Texture groups eight neighboring MDCT lines, about 306 Hz at 44.1 kHz. Above 6.7 kHz it gradually shrinks weak coefficients toward zero, then restores the original energy of each group before quantization. Mid and side get separate energy budgets. It skips groups dominated by a single tone and fades out this step on near-mono audio. The MP3 decoder receives ordinary coefficients.
* The quantizer measures how broadly energy is distributed within each scalefactor band using the squared sum of absolute amplitudes divided by the number of lines times their energy. Dense bands get more freedom to preserve amplitude at the expense of exact waveform shape. This also works on short blocks. The allowed tradeoff increases with frequency.
* For a band that falls short of its target, a blend of linear and squared amplitude error gives the search an incentive to correct small deficits. Silence and overshoot keep their previous costs. The same rule applies during candidate generation, bit allocation and final coefficient refinement.
* Focus reduces the envelope contribution by up to 35% around the presence range and increases the distortion weight there by up to 38%.

Five screening and ablation runs produced 7,656 clip/bitrate encodes, including controls and repeated configurations. The search tested packing over individual quads, pairs of quads and whole bands, channel-specific packing, varying treatment of tones and noise, asymmetric energy penalties and stereo weighting. Aggressive whole-band packing increased high-frequency dropouts. Optimizing only spectral error could also make the ATP theme worse on CDPAM. The default preset bypassed the optional neural lookahead path, so a proposed change in that path had no effect and was removed. All 136 Texture outputs matched the tested version byte for byte after removal.

## Results

The 56 validation clips exclude the 12 used for screening. Texture was fixed before measuring these 56. Focus was designed after inspecting Texture’s results, so its measurements are exploratory. Multiple excerpts share shows, and earlier FLAME development used some of these recordings. These are paired objective measurements. They do not establish listener preference.

| Validation metric | 64 current | 64 Texture | 64 Focus | 80 current | 80 Texture | 80 Focus |
|---|---:|---:|---:|---:|---:|---:|
| CDPAM ×1000 ↓ | 28.04 | 20.09 | 22.80 | 16.05 | 11.92 | 13.36 |
| ViSQOL ↑ | 4.164 | 4.228 | 4.193 | 4.306 | 4.360 | 4.340 |
| Full-band spectral error, dB ↓ | 2.598 | 2.459 | 2.504 | 1.586 | 1.510 | 1.527 |
| 1–5 kHz error, dB ↓ | 1.522 | 1.564 | 1.445 | 0.982 | 0.969 | 0.930 |
| 5–20 kHz error, dB ↓ | 3.751 | 3.474 | 3.515 | 2.137 | 2.045 | 1.988 |
| 8–16 kHz dropouts, % ↓ | 7.73 | 4.82 | 6.26 | 3.25 | 1.83 | 2.40 |
| Side/mid ratio error, dB ↓ | 3.90 | 3.18 | 3.66 | 2.08 | 1.60 | 1.82 |
| Magnitude Bark NMR, dB ↓ | −2.77 | −2.52 | −2.57 | −5.17 | −4.78 | −4.82 |

Texture improved ViSQOL on 55 of 56 validation clips at each bitrate. The median paired gains were 0.046 and 0.049 points at 64 and 80 kbps, respectively. Texture improved CDPAM on 47 of 56 validation clips at 64 kbps and 38 at 80 kbps. A few music tracks contributed disproportionately to the mean. Median paired CDPAM improvements were 3.12 and 1.33 points. On the 35 validation recordings already at 44.1 kHz, mean CDPAM fell from 32.03 to 22.01 at 64 and from 19.23 to 13.11 at 80. The magnitude noise-to-mask ratio worsened on 52 of 54 eligible clips at 64 and 53 of 54 at 80. This measure penalizes changes in individual spectral magnitudes even when local energy is preserved.

On the eight music clips in the balanced suite, Texture reduced mean CDPAM from 51.22 to 31.19 at 64 and 26.56 to 20.28 at 80. The two ATP theme excerpts averaged 82.55 → 45.20 and 41.78 → 29.23 respectively. At 64, their mean 1–5 kHz error rose from 1.78 to 2.06 dB with Texture and 1.83 dB with Focus. The eight speech clips at 80 kbps also exposed a tradeoff. CDPAM rose from 7.49 to 9.11 with Texture and 9.13 with Focus.

## Method

The 68 excerpts include 24 evenly divided between speech, music and mixed podcasts, nine passages with varying stereo width, eight further podcast excerpts, 22 EBU SQAM excerpts and five additional music excerpts. Of those, 43 started at 44.1 kHz. The other 25 were converted from 48 kHz with SoXR VHQ before any encoder saw them. Every input was a 44.1 kHz stereo PCM24 WAV. The scored regions are 11.5 or 12 seconds with context on both sides.

The [per-clip scores](scores.csv) use a single least-squares gain for both decoded channels. CDPAM uses complete four-second windows at 22.05 kHz. ViSQOL uses the average of the two ears in 48 kHz audio mode. Spectral error uses the repository’s 2,048-point Hann analysis and Bark bands with an audibility threshold. A dropout is an audible 8–16 kHz band and time window more than 6 dB below reference. SQAM 57 and 68 had no qualifying activity for the Bark measurements. Width error uses a 1,024-point Hann analysis with logarithmic bands and measures absolute error in the side/mid power ratio in dB where both components are active and the reference ratio exceeds −25.2 dB. There were 36 eligible validation clips. Blank cells indicate unavailable scores. Waveform error is the ratio of mean squared residual to mean squared reference, in dB.

A fresh rebuild of the original encoder reproduced all 136 control streams byte for byte. All 408 files passed frame rate, bitrate, stereo, sample count and mpg123 1.33.6 checks. Both patches also passed the eight synthetic decoder cases with mpg123 1.32.10. Eighteen control encodes covering other rates, mono and 48 kHz matched the original byte for byte.

## Encoding speed

On agent2’s Apple M5 Max the 359-second balanced reel encoded at the following multiples of real time. Each value is the median of five single-process CLI runs. Iteration zero in the [raw measurements](timing.csv) was a warm-up. Order alternated between forward and reverse. Differences around 1% should be treated as timing variation.

| Stereo CBR | Current | Texture | Focus |
|---|---:|---:|---:|
| 64 kbps | 139.9× | 141.1× | 141.5× |
| 80 kbps | 128.8× | 130.2× | 130.2× |

## Rebuild

Run these commands at the repository root in a clean checkout of `0b68529`. For Focus, apply `focus.patch` immediately after `texture.patch`, before building. Use the same build without patches for the control.

```sh
git apply benchmarks/stereo-cbr/texture/texture.patch
cd lame
./configure --disable-shared --enable-static --disable-decoder
make -j12
frontend/lame --flame --cbr -b 64 input.wav output.mp3
```

The patches use the existing `stereo_air` option, 44.1 kHz output rate and 64 or 80 kbps stereo CBR as their activation conditions.

## Listening follow-up on upper treble

Listening feedback favored Focus and identified a loss of air in Texture. The previous dropout metric ended at 16 kHz. On two ATP theme excerpts at 64 kbps, the 16–17 kHz band measured 17.75 dB below the source with current FLAME, 22.17 dB below with Texture and 25.11 dB below with Focus. At 80 kbps Texture retained more energy than current FLAME in that band. Band energy alone cannot establish how natural the treble sounds.

**Wide** uses the Focus build with a higher low-pass cutoff and a narrower transition. **High** uses the same commands with [high.patch](high.patch) applied after Focus. It also increases the weight of bands centered above 12 kHz, particularly in the side channel, and gives more weight to preserving their energy. The following commands take 44.1 kHz stereo input.

```sh
frontend/lame --flame --cbr -b 64 --lowpass 18.5 --lowpass-width 1 input.wav output64.mp3
frontend/lame --flame --cbr -b 80 --lowpass 19 --lowpass-width 1 input.wav output80.mp3
```

On the two ATP clips at 64 kbps, Wide brought 16–17 kHz energy to 4.28 dB below reference and High to 2.98 dB below. Their 1–5 kHz spectral errors were 1.85 and 1.97 dB respectively, versus 1.83 dB for Focus. At 80 kbps, Wide brought the 17–18 kHz band from 9.04 dB below reference to 4.79 dB below, and High to 3.74 dB below.

The [68-clip comparison](air.csv) reports mean left/right level differences after matching total stereo RMS. It uses 1 kHz bands, a 1,024-sample Hann window and 50% overlap. Bands with mean reference power at or below 10⁻⁹ are blank. The remaining columns use the gain and Bark methodology above. All 272 new encodes passed the frame and decoder checks. This follow-up reused excerpts from the earlier comparison.

On a nine-clip reel with four measured runs after warm-up, Focus, Wide and High reached 138.1×, 135.9× and 135.0× real time at 64 kbps and 126.8×, 126.6× and 125.5× at 80 kbps. [Timing runs](airtime.csv)
