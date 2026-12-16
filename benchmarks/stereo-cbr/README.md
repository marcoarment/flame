# Stereo CBR experiments at 64 and 80 kbps

## 64 kbps stereo release profile

The 64 kbps CBR preset now uses 32 kHz stereo with a 15.6 kHz low-pass. On agent2, the shared CLI reduced mean active-bin log-energy error by 0.25 dB in 2–6 kHz and 0.81 dB in 10–16 kHz versus the previous native-rate preset over 41 clips. Above 16 kHz the output has no bandwidth. All 41 ordinary 80 kbps encodes and all 41 explicit native-rate 64 kbps encodes matched the previous build byte for byte. [Per-clip differences](64k-release.csv)

The 44.1 and 48 kHz streaming filters use integer-offset impulse responses sampled from SoXR VHQ, with fractional phases computed at encoder initialization. On seeded stereo noise the sample-rate conversion agreed with the listening reference to 105 and 108 dB signal-to-error ratio respectively after matching LAME's input gain. The first and last 512 input samples were silent in that measurement. The MP3s can differ from an encode made from a separate SoXR-converted 24-bit WAV.

Forecast's native export code encoded the complete 42-minute Needle Drops master in 18 segments. The joined file decoded without mpg123 diagnostics and contained 80,888,275 stereo sample pairs. Its audio frames were all 64 kbps at 32 kHz. Parallel, serial, and sample-limited exports also passed sample-count checks with 44.1 and 48 kHz test sources.


## Decoder compatibility

On some near-mono stereo passages, mpg123 discarded PCM when a very short final granule began within the last four bytes of the physical frame. The same scalefactors and Huffman payloads decoded successfully after repacking them into larger frames. Apple AudioToolbox also accepted the original files. The encoder now retries the bit allocation on the affected frame with four bytes of headroom. This runs inside the shared FLAME encoder and requires no application setting.

Each rate was tested on 88 stereo excerpts comprising 24 balanced podcast clips, nine Needle Drops clips, 23 other podcast excerpts, eight excerpts from two additional shows, two constructed speech/music transitions, and 22 EBU SQAM tracks. Every MPEG frame was checked for length and bitrate. The decoder was mpg123 1.32.10. A separate regression check used version 1.33.6. The EBU tracks were used for research and are available directly from the [EBU SQAM catalogue](https://qc.ebu.io/testmaterials/523/).

| CBR | Frames decoded | Frame errors before → after | Byte-identical files | Mean change in CDPAM ×1000 |
|---|---:|---:|---:|---:|
| 64 kbps | 60,376 | 1 → 0 | 78 / 88 | +0.012 |
| 80 kbps | 60,376 | 6 → 0 | 74 / 88 | −0.071 |

Lower CDPAM indicates a smaller model-estimated difference from the source. Repacking the same payloads into larger frames for both sides of the comparison isolated the effect of changing the quantization from the decoder’s error concealment. The mean changes under that check were +0.018 and +0.014, respectively. The reason for the change is to prevent occasional lost audio. [Per-excerpt results](decoder-results.csv)

On the original 24-bit Needle Drops master (42:07.759, 48 kHz), a CLI encode produced one decoder error at 80 kbps and zero at 64 kbps. The revised CLI produced zero at both rates. A separate test of the same episode converted to PCM16 produced one error at 64 kbps with the previous encoder and zero with the revision. Differences in input precision affect which frames reach this boundary.

To run the synthetic near-mono regression, use Python 3 with NumPy, a FLAME-enabled CLI and mpg123. The test checks decoder diagnostics because mpg123 can return success after concealing a frame.

```sh
python3 check_decode.py /path/to/lame /path/to/mpg123
```

## Experimental offline encoding

[perceptual_encode.py](perceptual_encode.py) runs a FLAME CLI on the original and on a candidate with bounded spectral correction. It compares the decodes with the original over four-second windows at two-second intervals. A window selects correction when it reduces the average of the two ears’ CDPAM distances by more than 12% plus 0.001. When adjacent decisions differ, the encoder interpolates between the two PCM inputs and encodes a continuous MP3. A program with no selected windows keeps the original encode. This is an optional Python experiment. The shared podcast preset uses the ordinary single-pass encoder.

The spectral correction measures the first decode’s energy error in approximately logarithmic frequency bands with a 1,024-sample STFT. It smooths across time and frequency, compensates 80% of the measured error up to ±6 dB, and tapers correction below 1 kHz and above 15.5 kHz. The encoder receives a lossless original and always emits a standard CBR MP3.

Keep [rolling_feedback.py](rolling_feedback.py) beside the driver. The driver accepts stereo WAV input at 44.1 or 48 kHz, at least four seconds long. NumPy, SciPy, SoundFile with MP3 decoding, soxr, PyTorch and CDPAM are required. Apple Silicon uses MPS by default. Intermediate PCM files are created beside the output and removed after encoding. On a 42-minute 48 kHz episode, allow roughly 3 GB of temporary disk space.

```sh
python3 perceptual_encode.py --encoder /path/to/flame-enabled/lame --kbps 64 input.wav output.mp3
```

The table gives paired mean changes relative to the shared FLAME podcast preset at commit `6b13e8a`. The excerpt prototype measured the alternatives in memory. The episode-length implementation processes PCM in bounded chunks and uses the FLAME CLI. CDPAM participates in the decision. ViSQOL and magnitude Bark NMR are independent checks. CDPAM uses RMS-matched audio, scaled by 1,000. ViSQOL uses the mean of the two aligned ears. The podcast music excerpts include repeated show themes.

| Excerpts | CBR | CDPAM ↓ | ViSQOL ↑ | Magnitude Bark NMR, dB ↓ |
|---|---:|---:|---:|---:|
| 23 held-out podcast excerpts | 64 | −6.36 | +0.025 | +0.122 |
| 23 held-out podcast excerpts | 80 | −4.60 | +0.017 | +0.097 |
| 8 excerpts from 2 additional shows | 64 | −0.94 | +0.011 | +0.049 |
| 8 excerpts from 2 additional shows | 80 | −0.53 | +0.003 | +0.027 |
| 22 EBU SQAM recordings | 64 | −1.75 | +0.048 | +0.153 |
| 22 EBU SQAM recordings | 80 | −0.67 | +0.021 | −0.051 |
| 2 constructed speech/music transitions | 64 | −11.21 | +0.054 | +0.230 |
| 2 constructed speech/music transitions | 80 | −9.65 | +0.037 | +0.164 |

Two quiet SQAM excerpts had no eligible analysis frames for Bark NMR. On the 18 held-out speech excerpts, mean wideband PESQ changed by −0.009 at 64 kbps and +0.002 at 80 kbps. Extended STOI changed by less than 0.001 at both rates. No blinded listener preference is assumed. [Per-excerpt measurements](offline-per-clip.csv)

On the ATP theme, the CLI version reduced the 12–16 kHz energy deficit from 0.59 to 0.09 dB at 64 kbps. The mean absolute envelope error in that band fell from 0.88 to 0.66 dB. At the same time, the 2–6 kHz envelope error increased from 0.32 to 0.41 dB. At 80 kbps the treble deficit fell from 0.46 to 0.26 dB. These measurements use level-matched decodes. [Listening-clip band measurements](listening-band-errors.csv)

On the original 42:07.759 Needle Drops master, the CLI driver selected 284 of 1,263 windows at 64 kbps and 233 at 80 kbps. Elapsed times on agent2’s Mac Studio were 15:14 and 16:39 with concurrent benchmark jobs. The ordinary CLI took 39 and 40 seconds under load. The offline and ordinary files had identical sizes at each rate, 20,222,592 and 25,278,240 bytes respectively. Each offline file contained 105,326 frames at the requested bitrate and decoded cleanly with mpg123 1.33.6.

## Quantizer and bit-allocation trials

The main search made 6,196 candidate/rate/excerpt comparisons on agent2 across screening (2,486), confirmation (1,540), held-out podcast evaluation (1,610), and two additional shows (560). Each comparison scored the left and right ears separately with ViSQOL and measured spectral envelope, temporal flux and stereo error. The screening and confirmation sets together cover the balanced 24-clip suite and all nine Needle Drops excerpts. Parameter selection and fixed-candidate holdout evaluation used separate excerpts. Multiple passages can come from one program or share a theme.

* **Two-pass bit allocation** measured where the first decode lost energy in frequency bands and in the side channel, then changed the quantizer’s distortion weights on the original PCM. On 31 podcast excerpts, the stereo-aware allocator improved mean ViSQOL by 0.009 and 0.007 at 64 and 80 kbps. Mean high-frequency width error fell by 0.219 and 0.103 dB on excerpts with qualifying stereo content. Mean magnitude Bark NMR worsened by 0.029 and 0.028 dB. These comparisons used a production-configuration library with a matched control.
* **Marginal bit allocation** added a higher-bitrate probe to estimate which bands could benefit from more bits. It improved mean CDPAM at 64 kbps but worsened it at 80 kbps. A separate randomized search perturbed neighboring time/frequency weights, encoded both directions, and measured the local response.
* **Pulse placement** moved unit-magnitude coefficients among nearby lines to better match local spectral energy while retaining the pulse count. Reassigning coefficient signs to match short-range spectral correlations could preserve Huffman length exactly. On 23 held-out podcast excerpts, mean ViSQOL gains from pulse placement were 0.001 at 64 and 0.002 at 80 kbps. The sign search moved mean ViSQOL by less than 0.001 at either rate.
* **Quantization error feedback** added phase-coherence-gated complex residuals from an earlier decode. Its variants all lost to the ordinary encoder on the screening criterion at both rates. Feedback based on band energies performed better on the podcast themes.
* **Single-pass search** covered 71 configurations, including alternate weighting functions based on band occupancy, as well as interactions among masking exponents, hysteresis, attack threshold, quantizer rounding, reservoir lookahead and bandwidth. The 80 kbps finalist improved all five held-out podcast music excerpts on CDPAM, while worsening five of six EBU speech excerpts. The 64 kbps finalist improved CDPAM on the balanced suite and Needle Drops, with a stereo-width tradeoff.

The matching baseline matters for these comparisons. Experimental native builds used a different compiler configuration from the shipped library. Pulse and sign figures above use their own build controls. The stereo-aware allocator and shortlisted single-pass settings were also tested directly against a release-configuration control.

### Separate masking weights for the stereo side channel

The most promising single-pass follow-up at 64 kbps adjusted the quantizer’s sensitivity to frame-level masking and within-band masking by different amounts for the mid and side channels. On 86 excerpts it improved mean ViSQOL by 0.035, CDPAM by 1.19 points and eligible high-frequency width error by 0.27 dB. Temporal flux error worsened by 0.028 dB. The 24 balanced clips and nine Needle Drops clips served in selection. The other 53 excerpts were used to evaluate the selected weights.

On the first ATP theme excerpt, ViSQOL rose by 0.012 and width error fell by 0.27 dB, but CDPAM worsened by 3.68 points. On the eight excerpts from two additional shows CDPAM worsened by 0.32 on average. Conditioning the adjustment on a rolling measure of stereo width also worsened CDPAM on both ATP theme excerpts. The candidate is available separately for listening and further work. [Channel-masking measurements](channel-masking.csv)

To try the fixed weights, apply the [experimental patch](channel-masking.patch) to a separate checkout of this FLAME source and rebuild. It changes FLAME’s 64 kbps stereo CBR path. The ordinary build and the offline driver above use the standard masking weights.

```sh
git apply benchmarks/stereo-cbr/channel-masking.patch
./build-dylib.sh
```

[Search summary](search-summary.csv) contains the fixed-candidate, matched-baseline, per-excerpt selection and diagnostic results. Each delta is relative to the shipped production control. Use the `native_base` rows as a second reference for experimental native builds. `offline` in this CSV selects on a weighted combination of spectral, timing and spatial errors. The CDPAM-guided driver is evaluated separately in [offline-per-clip.csv](offline-per-clip.csv).
