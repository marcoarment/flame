"""Measure stock LAME, FLAME, Apple MP3 and Opus VBR on identical PCM inputs."""

import argparse
import csv
import json
import re
import shutil
import subprocess
import tempfile
import time
import wave
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlparse

import compressor
from mp3_frames import validate_mp3

JOBS = [("stereo", b) for b in (64, 80, 128)] + [("mono", b) for b in (48, 64)]
REELS = {"stereo": ["sph_92s", "mus_46s", "mix_115s"], "mono": ["mono_92s"]}
LOG = (
    Path.home()
    / "Library/Logs/Compressor/servicecontroller:com.apple.stomp.transcoder.stomp.log"
)


def assemble(folder, mode):
    filename = folder / f"{mode}.wav"
    with wave.open(str(filename), "wb") as output:
        channels = 1 if mode == "mono" else 2
        output.setparams((channels, 2, 44100, 0, "NONE", "not compressed"))
        for reel in REELS[mode]:
            with wave.open(f"speed/bench_{reel}.wav", "rb") as src:
                assert src.getparams()[:3] == (channels, 2, 44100)
                output.writeframes(src.readframes(src.getnframes()))
        seconds = output.getnframes() / 44100
    return seconds


def apple_times(folder, app):
    # Distinct sources and outputs prevent Compressor from reusing previous jobs.
    cmd = [app, "-outputformat", "json", "-batchname", "MP3 speed"]
    targets = {}
    for run in range(6):
        for mode, rate in JOBS if run % 2 == 0 else JOBS[::-1]:
            src = folder / f"{mode}-{run}.wav"
            if not src.exists():
                shutil.copyfile(folder / f"{mode}.wav", src)
            setting = compressor.preset(folder, 44100, rate, mono=mode == "mono")
            dest = folder / f"compressor-{mode}-{rate}-{run}.mp3"
            targets[dest] = (mode, rate, run)
            cmd.extend(
                ["-jobpath", src, "-settingpath", setting, "-locationpath", dest]
            )
    batch = json.loads(compressor.submit(cmd))["batch"]["batchID"]
    print("Compressor batch", batch, flush=True)
    compressor.wait_for_batch(app, batch)

    # Use the service's per-output processing interval. Queueing, preflight
    # and status polling can take much longer than the actual encode.
    pattern = re.compile(
        r'tms="([\d.]+)".*msg="(starting|Done) _processRequest for job target: ([^"]+)"'
    )
    starts = {}
    times = {}
    for line in LOG.read_text().splitlines():
        match = pattern.search(line)
        if not match:
            continue
        ts, event, uri = match.groups()
        dest = Path(unquote(urlparse(uri).path))
        if dest not in targets:
            continue
        key = targets[dest]
        if event == "starting":
            if key in starts:
                raise ValueError(f"Repeated transcode for {dest}")
            starts[key] = float(ts)
        else:
            times[key] = round(float(ts) - starts[key], 3)
    for dest, key in targets.items():
        if times.get(key, 0) <= 0 or dest.stat().st_size < 4096:
            raise ValueError(f"Missing transcode or timing for {dest}")
    # The controller may reorder jobs. Exclude the first actual encode
    # for each target, regardless of submission order.
    order = Counter()
    measured = {}
    for key in sorted(times, key=starts.get):
        mode, rate, _ = key
        measured[mode, rate, order[mode, rate]] = times[key]
        order[mode, rate] += 1
    return measured


def opus_times(folder, duration, writer):
    outputs = []
    for run in range(6):
        for mode, rate in JOBS if run % 2 == 0 else JOBS[::-1]:
            dest = folder / f"opus-{mode}-{rate}-{run}.opus"
            cmd = [
                "opusenc",
                "--vbr",
                "--comp",
                "10",
                "--bitrate",
                str(rate),
                "--quiet",
                folder / f"{mode}.wav",
                dest,
            ]
            start = time.monotonic()
            subprocess.run(cmd, check=True)
            elapsed = time.monotonic() - start
            writer.writerow(
                ["opus", mode, rate, run, round(elapsed, 6), duration[mode]]
            )
            outputs.append((mode, dest))

    # VBR has no fixed frame bitrate. Check decoded length and channels
    # at the input sample rate after completing all timed runs.
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "decoded.wav"
        for mode, dest in outputs:
            subprocess.run(
                ["opusdec", "--quiet", "--rate", "44100", dest, wav], check=True
            )
            with wave.open(str(wav), "rb") as decoded:
                assert decoded.getframerate() == 44100, dest
                assert decoded.getnchannels() == (1 if mode == "mono" else 2), dest
                assert decoded.getnframes() == round(duration[mode] * 44100), dest
            wav.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="New working directory under Movies")
    parser.add_argument("--app", default=compressor.APP)
    parser.add_argument("--cli-only", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True)
    duration = {mode: assemble(folder, mode) for mode in REELS}
    with (folder / "timing.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["codec", "channels", "kbps", "iteration", "seconds", "audio_seconds"]
        )
        if not args.cli_only:
            for (mode, rate, run), elapsed in apple_times(folder, args.app).items():
                w.writerow(["compressor", mode, rate, run, elapsed, duration[mode]])
            f.flush()
        for run in range(6):
            for mode, rate in JOBS if run % 2 == 0 else JOBS[::-1]:
                for codec in ["stock", "flame"] if run % 2 == 0 else ["flame", "stock"]:
                    cmd = (
                        ["stock/frontend/lame"]
                        if codec == "stock"
                        else ["lame/frontend/lame", "--flame"]
                    )
                    dest = folder / f"{codec}-{mode}-{rate}-{run}.mp3"
                    cmd += [
                        "--silent",
                        "--resample",
                        "44100",
                        "--cbr",
                        "-q",
                        "2",
                        "-b",
                        str(rate),
                        "-m",
                        "m" if mode == "mono" else "j",
                        folder / f"{mode}.wav",
                        dest,
                    ]
                    start = time.monotonic()
                    subprocess.run(cmd, check=True)
                    elapsed = time.monotonic() - start
                    w.writerow(
                        [codec, mode, rate, run, round(elapsed, 6), duration[mode]]
                    )
                    f.flush()
        opus_times(folder, duration, w)
    # Keep validation outside the timed runs. LAME may otherwise select
    # a lower sample rate automatically at these bitrates.
    codecs = ["flame", "stock"] if args.cli_only else ["flame", "stock", "compressor"]
    for mode, rate in JOBS:
        for codec in codecs:
            for run in range(6):
                dest = folder / f"{codec}-{mode}-{rate}-{run}.mp3"
                validate_mp3(
                    dest,
                    rate,
                    44100,
                    1 if mode == "mono" else 2,
                    round(duration[mode] * 44100),
                )


if __name__ == "__main__":
    main()
