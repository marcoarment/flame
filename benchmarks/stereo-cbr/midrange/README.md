# Midrange experiment at 64 kbps

This is an audition candidate for FLAME High at commit `daaea6c`, 44.1 kHz joint stereo CBR. The shipped encoder and Forecast remain unchanged. The small measured improvements do not establish a listening preference.

## What changed

The [patch](midrange.patch) adds a final pass over normal mid/side blocks in stereo passages. It works within long-block scalefactor bands 6–14, about 919–5130 Hz. It uses the original left/right power imbalance and the signed quantization error of the other component to estimate how a one-step change in a coefficient will affect the quieter ear. It also penalizes changes to a band's energy and dropping a coefficient from a weak reconstruction.

The pass considers one cost-neutral change and pairs of changes costing and saving the same number of Huffman bits, up to six bits each. It discards proposals for any codeword already changed. Each granule and channel keeps its original bit count. It never edits scalefactors, the bass or treble coefficients outside these bands, or the reservoir plan. A second gate checks actual mid and side energy to exclude quiet and nearly mono segments. The gate does not classify speech. Stereo speech can still be affected.

## Results on agent2

| Mean across eight music clips | High 64 | Candidate 64 | LAME 128 |
|---|---:|---:|---:|
| 90th percentile midrange error, dB | −10.866 | −10.988 | −15.575 |
| Mean midrange error, dB | −14.587 | −14.631 | −19.875 |
| Local level error, dB | 1.231 | 1.220 | 0.712 |
| Change in local level error per hop, dB | 1.569 | 1.560 | 0.933 |
| Side energy error, dB | 0.546 | 0.522 | 0.258 |
| 5.2–14 kHz error, dB | −6.540 | −6.540 | −11.137 |

Lower is better in every row. On the eight speech-over-music clips, the 90th percentile moved from −10.809 to −10.939 dB. The candidate reduced that measure on 20 of 21 podcast music and mixed clips including five additional music excerpts. Across all 68 clips, it improved on 39. Twenty-four entire MP3s were byte-identical, including all eight speech controls. The ATP theme excerpts improved by 0.093 and 0.141 dB. These measures are proxies for roughness, with no established audibility threshold. The screen and final evaluation share material.

There are tradeoffs. Across the same 21 music and mixed clips, ViSQOL Audio moved from 4.19651 to 4.19667 (higher is better) and CDPAM × 1000 moved from 42.307 to 42.425 (lower is better). CDPAM moved against the candidate on both ATP theme clips. Across 68 clips the share of active midrange cells more than 6 dB too quiet rose from 0.667% to 0.676%. Bark log-spectral error above 5 kHz rose by 0.0024 dB on average. The analysis windows and gain matching can show small differences outside the edited frequency range.

Eight alternating runs on a 359-second 24-bit stereo reel on an Apple M5 Max gave median wall times of 2.635 s for High and 2.659 s for the candidate, about 0.9% extra time. Median throughput was 136.2× and 135.0× real time. The CLI was built with optimization and fast math. One candidate run took 2.84 s. See [timings](timing.csv).

## Test records

- [Spectral measurements](spectral.csv) include the two FLAME builds and the same CLI in ordinary LAME mode at 128 kbps. IDs 0–7 are speech, 8–15 music, 16–23 mixed, 24–32 stereo width, 33–40 additional podcast material, 41–62 SQAM and 63–67 additional music.
- [Screening](screening.csv) gives mean changes from High for IDs 8, 10, 12, 14, 16, 18, 21 and 26. Run names identify exploratory builds. Some settings repeat across families. Directly boosting midrange weights took bits from bass and treble. An unrestricted search extending to 6.2 kHz also affected treble and took about 6% longer. The final patch implements the stereo-gated approach with a silence floor. Only the final candidate is supplied as buildable code.
- [Bark measurements](bark.csv) use 2048-sample windows and 50% overlap. [Perceptual measurements](perceptual.csv) use per-channel ViSQOL Audio at 48 kHz and CDPAM on four-second chunks at 22.05 kHz. The perceptual and Bark checks fit a single least-squares gain per excerpt. The spectral diagnostic uses RMS matching.
- [Frame checks](frames.csv) cover 39,870 frames. Each MP3 retained High's frame sizes and first 36 bytes per frame (header and side information). All 68 files passed mpg123 decoding with no error messages and matched the source sample counts in SoundFile. All 68 stereo 80 kbps controls, 36 other format controls and four ordinary LAME controls matched byte for byte. The separate eight-file near-mono decoder test also passed.

## Repeating the spectral measurement

Apply the patch from the FLAME root in a separate copy of the baseline. Rebuild the CLI, including the object that includes flame_quant.h. Encode each 44.1 kHz source using the same flags on both builds. Omit `--flame` and use `-b 128` for the LAME comparison. The private WAVs are external to this directory.

```sh
git apply benchmarks/stereo-cbr/midrange/midrange.patch
# After rebuilding the CLI
lame/frontend/lame --silent --cbr -q 2 -m j --flame -b 64 mus_01_atp_theme_a.wav candidate.mp3
python3 benchmarks/stereo-cbr/midrange/measure.py mus_01_atp_theme_a.wav candidate.mp3
```

[measure.py](measure.py) requires NumPy and SoundFile with gapless MP3 decoding. [meta.json](meta.json) records the scored window for each file. The script compares magnitudes of 1024-sample Hann windows with a 512-sample hop. It sums squared magnitude differences from 950 Hz to 5.2 kHz and divides by reference power for each active window and ear before taking 10 log10. The burst score is the 90th percentile of those dB values within each clip. Local level changes use six-bin cells. The separate width measure tracks absolute side-channel level error.
