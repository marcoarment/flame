"""Submit the MP3 comparison to Apple Compressor using its macOS command line."""

import argparse
import csv
import hashlib
import json
import subprocess
import time
from pathlib import Path

from mp3_frames import RATES

HERE = Path(__file__).resolve().parent
APP = "/Applications/Compressor.app/Contents/MacOS/Compressor"


def preset(folder, sr, rate, mono=False):
    if sr not in (44100, 48000):
        raise ValueError(f"Unsupported sample rate: {sr}")
    name = f"MP3-{sr}-{rate}"
    if mono:
        name += "-mono"
    dest = folder / (name + ".compressorsetting")
    xml = (HERE / "MP3.compressorsetting").read_text()
    if mono:
        xml = xml.replace(" 2 16 44100 N 6619138 N", " 1 16 44100 N 6553601 N")
        xml = xml.replace("<UseJointStere>yes", "<UseJointStere>no")
    xml = xml.replace("Custom%20MP3", name).replace("44100", str(sr))
    dest.write_text(xml.replace("<StereoBitrate>64<", f"<StereoBitrate>{rate}<"))
    return dest


def submit(cmd):
    # Between batches the local job controller can still be restarting.
    for attempt in range(4):
        try:
            return subprocess.check_output(cmd, stderr=subprocess.PIPE)
        except subprocess.CalledProcessError as exc:
            message = exc.stderr.decode(errors="replace")
            transient = ("Unable to submit to queue", "cluster could not be found")
            if attempt == 3 or not any(text in message for text in transient):
                raise RuntimeError(message) from exc
            time.sleep(8)


def wait_for_batch(app, batch_id):
    missing = 0
    while True:
        data = subprocess.check_output(
            [app, "-monitor", "-format", "json", "-batchid", batch_id, "-once"]
        )
        # Immediately after submission the controller may return an empty
        # array followed by a text diagnostic until the batch is registered.
        reports, _ = json.JSONDecoder().raw_decode(data.decode().lstrip())
        if not reports:
            missing += 1
            if missing > 6:
                raise RuntimeError(f"Cannot find Compressor batch {batch_id}: {data!r}")
            time.sleep(5)
            continue
        status = reports[0]["batchStatus"]
        missing = 0
        state = status["status"]
        if state == "Successful":
            return
        if (
            "fail" in state.lower()
            or "cancel" in state.lower()
            or "error" in state.lower()
        ):
            raise RuntimeError(f"Compressor batch {batch_id}: {status}")
        time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Root of the reference WAV folders")
    parser.add_argument("output", type=Path, help="New batch folder under Movies")
    parser.add_argument("--app", default=APP)
    args = parser.parse_args()
    root = args.output.resolve()
    jobs = []
    for row in csv.DictReader((HERE.parent / "samples.csv").open()):
        group = row["category"]
        balanced = group in ("speech", "mixed", "music")
        name = row["clip"]
        src = args.source / ("clips" if balanced else group) / (name + ".wav")
        if not src.is_file():
            src = (
                args.source / ("Balanced" if balanced else "Extended") / (name + ".wav")
            )
        if hashlib.sha256(src.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Reference differs from samples.csv: {src}")
        jobs.append((src.resolve(), int(row["sr"]), RATES if balanced else (64, 80)))

    root.mkdir(parents=True)
    (root / "presets").mkdir()
    (root / "encoded").mkdir()
    pairs = {(sr, br) for _, sr, rates in jobs for br in rates}
    presets = {key: preset(root / "presets", *key) for key in pairs}
    # Keep all targets for each input in the same job and bound command length.
    batch = []
    number = 0
    for idx, (src, sr, rates) in enumerate(jobs):
        for rate in rates:
            out = root / "encoded" / f"{src.stem}-{rate}-compressor.mp3"
            batch.extend(
                [
                    "-jobpath",
                    src,
                    "-settingpath",
                    presets[sr, rate],
                    "-locationpath",
                    out,
                ]
            )
        if len(batch) >= 6 * 40 or idx == len(jobs) - 1:
            number += 1
            cmd = [
                args.app,
                "-outputformat",
                "json",
                "-batchname",
                f"FLAME MP3 {number}",
            ]
            result = submit(cmd + batch)
            (root / f"batch-{number}.json").write_bytes(result)
            batch_id = json.loads(result)["batch"]["batchID"]
            print(number, batch_id, len(batch) // 6, flush=True)
            batch.clear()
            # Submitting the whole suite at once can stall Compressor's queue.
            wait_for_batch(args.app, batch_id)
    for src, _, rates in jobs:
        for rate in rates:
            out = root / "encoded" / f"{src.stem}-{rate}-compressor.mp3"
            if not out.is_file() or not out.stat().st_size:
                raise FileNotFoundError(out)


if __name__ == "__main__":
    main()
