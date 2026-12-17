# Stereo width regression suite

Nine 12-second excerpts come from a single 48 kHz, 24-bit stereo podcast mix. The source file has SHA-256 digest `30501d04d8ea99992168481319c9f712e8805d32f2d73bf390625b30d4da34a7`.

The [manifest](excerpts.json) records the scored start time in seconds, pre-roll and duration in samples, and source side-to-mid energy ratio in dB. In each third of the recording, we sampled active, non-overlapping windows near the 10th, 50th and 95th percentiles of that ratio. Width labels are relative to the windows in each third. The first six excerpts form the tuning set. The last three are held out. The original balanced 24-clip suite retains its equal weighting of speech, music and mixed content.

## Reproduce on agent2

Use the existing `flame-lab` Python environment and `flame-fair-bench` scoring harness. The runner reads a private master WAV supplied with `--source`, extracts stereo PCM16 to match the lab encoder driver, and includes two seconds of pre-roll and one second of run-out. The WAVs and anonymized manifest are written to `~/flame-fair-bench/stereo_width/`. Metrics use the central 12 seconds. The encoder is the driver linked to the universal library from Forecast commit `7639cf1`.

```sh
# From the FLAME repository root, set MASTER to the private WAV path.
~/flame-lab/venv/bin/python benchmarks/stereo-width/run.py --source "$MASTER" > stereo_width_baseline.jsonl
~/flame-lab/venv/bin/python benchmarks/stereo-width/run.py --source "$MASTER" --option fl.erb_mix=0.55 --option fl.mid_boost=0.9 > stereo_width_blend.jsonl
```

Each output row identifies the clip and bitrate and includes ViSQOL, magnitude Bark noise-to-mask ratio, spectral error and high-frequency hole rate. The lab’s validation pass also scored CDPAM in four-second windows. [Experimental scores](scores.csv)

## December 15 results

Five candidates varied frequency weighting, spectral-hole penalties, stereo mode selection, or distortion weighting. The frequency-weighting candidate (`erb_mix=0.55`, `mid_boost=0.9`) and the stereo mode candidate (`rdo_ms=1`, `ms_bias=1.1`) advanced to validation. The table gives mean paired changes for frequency weighting relative to Forecast's current stereo-air preset.

| Suite | kbps | ViSQOL ↑ | CDPAM ×1000 ↓ | Spectral error, dB ↓ | Magnitude NMR, dB ↓ |
|---|---:|---:|---:|---:|---:|
| Stereo width, 3 held out | 64 | +0.028 | −1.83 | −0.066 | −0.061 |
| Stereo width, 3 held out | 80 | +0.011 | +1.04 | −0.015 | −0.030 |
| Balanced, 24 | 64 | +0.015 | −0.02 | −0.014 | −0.023 |
| Balanced, 24 | 80 | +0.011 | −0.46 | +0.013 | −0.005 |
| Additional episodes, 12 clips | 64 | +0.012 | +0.83 | +0.019 | −0.004 |
| Additional episodes, 12 clips | 80 | +0.012 | −0.82 | +0.034 | +0.030 |

The additional clips comprise five music excerpts and seven speech excerpts. CDPAM worsened by 1.92 on that speech subset at 64 kbps. The results support a listening trial on this master, with stronger agreement at 64 kbps than at 80 kbps. Forecast keeps its current production settings.
