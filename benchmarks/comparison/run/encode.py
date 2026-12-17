"""Prepare the comparison encodes on macOS. Each clip includes preroll and tail."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf
from mp3_frames import RATES, validate_mp3

MP3 = ("flame", "stock", "compressor")
CODECS = (*MP3, "opus", "heaac")


def tasks(folders):
    selected = os.environ.get("COMPARISON_CODECS")
    codecs = selected.split(",") if selected else CODECS
    if set(codecs) - set(CODECS) or len(set(codecs)) != len(codecs):
        raise ValueError(f"Invalid COMPARISON_CODECS: {selected}")
    for folder in ("clips", "stereo_width", "library", "feeds"):
        if folders and folder not in folders:
            continue
        records = json.loads(Path(folder, "meta.json").read_text())
        for rate in RATES if folder == "clips" else (64, 80):
            for m in records:
                for codec in codecs:
                    if codec == "heaac" and rate > 80:
                        continue
                    yield folder, m, rate, codec


def paths(task):
    folder, m, rate, codec = task
    suffix = "mp3" if codec in MP3 else "m4a" if codec == "heaac" else "opus"
    return Path(folder, m["name"] + ".wav"), Path(
        "encoded", f"{m['name']}-{rate}-{codec}.{suffix}"
    )


def encode(task):
    _folder, m, rate, codec = task
    src, dest = paths(task)
    if codec == "compressor":
        if not dest.is_file():
            raise FileNotFoundError(
                f"Missing {dest}. Import the compressor.py outputs first."
            )
    elif codec in MP3:
        prefix = (
            ["lame/frontend/lame", "--flame"]
            if codec == "flame"
            else ["stock/frontend/lame"]
        )
        args = prefix + [
            "--silent",
            "-t",
            "--cbr",
            "-q",
            "2",
            "-m",
            "j",
            "-b",
            str(rate),
            "--resample",
            str(m["sr"]),
        ]
    elif codec == "heaac":
        args = [
            "afconvert",
            "-f",
            "m4af",
            "-d",
            "aach",
            "-s",
            "1",
            "-q",
            "127",
            "-b",
            str(rate * 1000),
        ]
    else:
        args = [
            "opusenc",
            "--vbr",
            "--comp",
            "10",
            "--bitrate",
            str(rate),
            "--quiet",
        ]
    if codec != "compressor":
        subprocess.run([*args, src, dest], check=True)
    if codec in MP3:
        info = sf.info(dest)
        assert info.samplerate == m["sr"] and info.channels == 2
        validate_mp3(dest, rate, m["sr"], 2, sf.info(src).frames)
    return dest


if __name__ == "__main__":
    Path("encoded").mkdir(exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        for dest in pool.map(encode, tasks(sys.argv[1:])):
            print(dest, flush=True)
