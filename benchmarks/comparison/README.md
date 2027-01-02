# Podcast encoder measurements

The [interactive comparison](../../FLAME-COMPARISON.html) and all charts in [PREVIOUS-ENCODER.md](../../PREVIOUS-ENCODER.md) use the same measured data. They describe the encoder that FLAME used before Velvet MP3. The comparison uses FLAME’s default command-line CBR settings (with `scfsi` and mixed blocks off by default for decoder compatibility), with no app-side tuning or experimental patches.

## Data

- [scores.csv](scores.csv) contains one record per clip, rate and encoder. A blank is an unavailable or inapplicable result. For example, non-MP3 records have no PESQ score.
- [means.csv](means.csv) contains the plotted values, with one arithmetic mean per group, bitrate and encoder. Each excerpt has equal weight. The balanced group pools speech, music and mixed clips only. The equivalent-bitrate column is derived from those means.
- [samples.csv](samples.csv) gives the sample rates, lengths and SHA-256 digests of the reference WAV files. `pre` and `dur` count samples per channel. `extract_start`, when present, is the first sample of the extracted file in the longer recording, including preroll.
- [timing.csv](timing.csv) includes warm-ups as iteration zero. The summary uses the median of five subsequent measurements per encoder, channel count and bitrate. The script reverses the requested job order on alternate passes. Compressor can reorder jobs, so its first actual encode for each target is the warm-up.

Run `python3 benchmarks/comparison/build.py` from the repository root to regenerate the tables, interactive data and SVGs from the CSVs. This step uses only the Python standard library.

## Sampling

| Group | Source | Scored audio per excerpt | Rates | Encodes |
|:---|:---|---:|:---|---:|
| Balanced | 8 speech, 8 music, 8 speech with music | 11.5–12 s | 32–320 | 1,488 |
| Library | 133 WAV and FLAC recordings | 8 s | 64, 80 | 1,330 |
| Stereo width | 9 passages from one stereo mix | 12 s | 64, 80 | 90 |
| Feed transcodes | 105 Top 500 feed MP3s | 8 s | 64, 80 | 1,050 |

The balanced and stereo width excerpts are stereo PCM16 with two seconds of preroll and one second of tail. The [stereo width test](../stereo-width/excerpts.json) samples narrow, intermediate and wide passages in each third of the recording. Those nine excerpts share a single source.

The library test uses one excerpt per file from a collection dominated by ATP and Top Four. The feed sample starts with 484 available MP3s from a Top 500 snapshot. We excluded 169 IDs found in the encoder lab’s training and evaluation lists, sorted the remaining IDs, and took every third entry starting with the second. The manifest gives the numeric feed identifiers from that snapshot. The list is a sample of the collection, with no guarantee of independence from all material used in development.

For both large groups we cycled between positions at 5 seconds, 37% and 67% of file duration. We tried the other positions if a passage was too quiet or unreadable. Each ear needed at least one active Bark analysis window. One feed (467) had no eligible windows at the two interior positions, so all encoders and metrics used the opening passage for that episode. The scored eight seconds start two seconds into an eleven-second stereo PCM24 extraction. The feeds were decoded with SoundFile. Two library files and thirteen feeds were mono and were duplicated to stereo for every encoder. Lossy input scores measure the difference from the decoded feed, including artifacts already present in it. They cannot tell us how that feed compares to the original recording.

## Measurement

FLAME and stock LAME used the same configuration and compiler flags, the input sample rate, joint stereo and quality 2. Stock is the upstream source obtained by reversing [CHANGES.patch](../../CHANGES.patch). We disabled the MP3 info tag on both builds.

**Apple MP3** is the output of Apple Compressor 6.0. We used the [exported preset](run/MP3.compressorsetting) with VBR off, joint stereo enabled, smart encoding adjustments on and the subsonic filter enabled. We set the bitrate and sample rate explicitly for each job. Of the 271 source WAVs, 238 use 44.1 kHz and 33 use 48 kHz. The encoder determines the stereo mode of each frame. We could not verify a Fraunhofer implementation.

We checked frame headers, lengths and mpg123 diagnostics for all 2,490 MP3 files. The files include encoder delay and final padding. We measure actual file bitrate as eight times the complete encoded size divided by the untrimmed input duration in milliseconds. Compressor writes a 4,096-byte ID3 tag. This adds about 2.2 kbps to a 15-second file and 3.0 kbps to an 11-second file. It affects the file bitrate table only.

Opus uses unconstrained VBR at complexity 10. Apple HE-AAC v1 uses Core Audio’s `aach` encoder with `-s 1 -q 127`, through 80 kbps.

We cross-correlate the downmixes within ±4,500 samples, cut the scored interval and fit a single least-squares gain across both channels. We evaluate the resulting stereo PCM at the source sample rate except where a model requires resampling.

- **ViSQOL Audio** uses 48 kHz PCM16, the SVR audio model and the mean of both channel scores.
- **CDPAM** uses 22.05 kHz and averages complete four-second windows from both channels. We multiply the distance by 1,000. A clip’s reference embedding is reused across encodes.
- **Log-spectral distance** uses 2,048-sample Hann windows with a 50% hop and Bark-spaced bands. We measure the RMS level error of active, audible cells up to 20 kHz, clipping differences to ±30 dB. The 1–5 and 5–20 kHz columns use the same procedure. The dropout column reports the percentage of eligible 8–16 kHz cells attenuated by more than 6 dB. Missing sub-band results are excluded from that measure’s mean.
- **Magnitude Bark NMR** compares squared magnitude differences to a reference-derived masking estimate with asymmetric spreading and a hearing floor. It is a custom diagnostic. **Waveform Bark NMR** uses squared complex differences, which also respond to phase changes.
- **HAAQI** uses a normal-hearing audiogram and averages both channels. **PESQ wideband** uses the 16 kHz mono downmix. Interpret PESQ on speech. Both measures and waveform NMR are restricted to MP3.

For each balanced category, we fit equal-weight monotonic curves to stock LAME’s means for ViSQOL, CDPAM, full-band log-spectral distance and magnitude NMR. For each competitor we invert each curve by interpolating in log bitrate, then take the median of the four rates. A flat match uses the lowest matching rate. We clip each estimate to 32–320 kbps before taking the median. The bound column flags clipping of the middle two estimates. Stock LAME itself lies on the identity line. The diagnostic sub-bands, file sizes and MP3-only measures never enter this calculation. Equivalent bitrate summarizes these tests and does not predict listening-test equivalence.

## Repeating the audio tests

The private audio is external to this repository. The scripts in [run](run/) are for a macOS working directory containing the two CLI builds, reference audio and a `results` directory. They write intermediates to the working directory. Use an empty working directory for each run. For example, set `REPO` to the root of this checkout and run the following there to create a separate build directory.

```sh
REPO="$PWD"
WORK=$(mktemp -d)
cp -R lame "$WORK/lame"
cp -R lame "$WORK/stock"
cd "$WORK"
(cd stock && patch -R -p1 < "$REPO/CHANGES.patch")
for tree in lame stock; do
    (cd "$tree" && CFLAGS="-O3 -ffast-math -fomit-frame-pointer" sh configure --disable-shared --enable-static --disable-decoder && make -j8)
done
SCRIPTS="$REPO/benchmarks/comparison/run"
mkdir results
```

The input directories are `clips`, `stereo_width`, `library` and `feeds`. Each contains WAV files and a `meta.json` array with `name` (WAV stem), `category`, `sr`, `pre` and `dur` fields. The [stereo width runner](../stereo-width/README.md) extracts the nine passages and writes `stereo_width/meta.json` under its lab directory. For the library and feed groups, `python3 "$SCRIPTS/excerpts.py" library feeds` builds the inputs from the WAV and FLAC collection in `~/wavs` and `~/flacs` and the selected numeric MP3s in `raw/`.

### Apple Compressor

Run [compressor.py](run/compressor.py) on a Mac with Compressor 6.0. Quit the graphical app before submission so it releases the analysis queue. The script verifies the source SHA-256 digests against the manifest, creates the 28 sample rate and bitrate combinations from the preset, submits batches and waits for them to finish. Use a new output directory inside Movies, which Compressor can write to. The source can also be a directory containing the same WAVs in `Balanced` and `Extended` subdirectories.

```sh
BATCH="$HOME/Movies/FLAME-$(date +%Y%m%d-%H%M%S)"
python3 "$SCRIPTS/compressor.py" "$WORK" "$BATCH"
mkdir -p "$WORK/encoded"
cp "$BATCH"/encoded/*.mp3 "$WORK/encoded/"
```

If using a second Mac for scoring, copy those 830 MP3s to its `encoded` directory. The next step validates these files alongside the local encodes. To measure only the imported files in an existing experiment, set `COMPARISON_CODECS=compressor` for the encoding, validation and scoring commands, use separate JSONL output names and unset it before combining all results with `export.py`.

### Encoding and scoring

We used Python 3.11, NumPy 2.4.6, SciPy 1.17.1, SoundFile 0.14.0, soxr 1.2.0, pyclarity 0.9.0, pesq 0.0.4, cdpam 0.0.6 and PyTorch 2.15.0 with MPS. External tools were macOS 27.2.1 Core Audio, opus-tools 0.2 with libopus 1.6.1, mpg123 1.33.6 and ViSQOL at revision `aeb3559`. Set `VISQOL_HOME` to the ViSQOL checkout containing `bazel-bin/visqol` and `model/libsvm_nu_svr_model.txt`.

```sh
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 "$SCRIPTS/encode.py"
python3 "$SCRIPTS/decoder.py" mpg123
python3 "$SCRIPTS/common.py" > results/manifest.jsonl
python3 "$SCRIPTS/quality.py" visqol > results/visqol.jsonl
python3 "$SCRIPTS/quality.py" spectral > results/spectral.jsonl
python3 "$SCRIPTS/distance.py" > results/distance.jsonl
python3 "$SCRIPTS/export.py"
```

### Encoding speed

We timed all three MP3 encoders and Opus on one Apple M6 under macOS 27.2.1. The test uses a continuous 253-second stereo file assembled from the speech, music and mixed PCM16 reels, plus a 92-second mono speech file. Both run at 44.1 kHz. For each target we divide the duration by the elapsed wall time for the entire file, then take the median of five measured passes following a warm-up. These workloads are independent of the selected quality test group.

FLAME and stock LAME use the same quality-2 CBR builds as the quality tests. Both CLIs explicitly request 44.1 kHz to prevent automatic downsampling. Opus uses the same `opusenc --vbr --comp 10` settings as the quality tests, with `--bitrate` set to each target. We time all three CLIs from launch through exit, including file I/O. Opus uses a variable bitrate, so its actual file size depends on the audio.

Compressor 6.0 uses the same MP3 preset with the channel layout set to match the input. Its service log gives the start and end of each output’s `_processRequest` to the millisecond. This includes file processing and excludes queueing, preflight and polling. After timing, we check each MP3 for the expected bitrate, sample rate, channel count and duration. We decode each Opus file at 44.1 kHz with `opusdec` and check its channel count and exact sample count. Allow additional time for submitting a Compressor batch.

To repeat the measurements, quit the Compressor GUI, place the four WAVs in `speed/` under the names in [speed.py](run/speed.py) and run on an idle Mac with the two LAME builds in the working directory and `opusenc` and `opusdec` on the path.

```sh
OUT="$HOME/Movies/FLAME-speed-$(date +%Y%m%d-%H%M%S)"
python3 "$SCRIPTS/speed.py" "$OUT"
cp "$OUT/timing.csv" .
```

To publish a new run, review and copy the scores, samples and timing CSVs into this directory and run [build.py](build.py).
