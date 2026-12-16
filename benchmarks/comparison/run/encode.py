"""Prepare the comparison encodes on macOS. Each clip includes preroll and tail."""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

RATES = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
MP3 = ("flame", "stock", "compressor")
CODECS = (*MP3, "opus", "opus_cbr", "heaac")


def tasks(folders):
    selected = os.environ.get("COMPARISON_CODECS")
    codecs = selected.split(",") if selected else CODECS
    if set(codecs) - set(CODECS) or len(set(codecs)) != len(codecs):
        raise ValueError(f"Invalid COMPARISON_CODECS: {selected}")
    for folder in ("clips", "needle", "library", "feeds"):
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
            "--hard-cbr" if codec == "opus_cbr" else "--vbr",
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
        data = dest.read_bytes()
        offset = 0
        if data.startswith(b"ID3"):
            # Compressor writes a leading ID3v2 tag with a synchsafe size.
            assert data[3] in (2, 3, 4) and not data[5] & 16, dest
            for byte in data[6:10]:
                assert byte < 128, dest
                offset = offset * 128 + byte
            offset += 10
        assert offset < len(data), dest
        frames = 0
        while offset < len(data):
            header = int.from_bytes(data[offset : offset + 4], "big")
            assert header >> 17 == 0x7FFD and (header >> 6) & 3 != 3, dest
            assert (header >> 12) & 15 == RATES.index(rate) + 1, dest
            assert (header >> 10) & 3 == (44100, 48000).index(m["sr"]), dest
            offset += 144000 * rate // m["sr"] + ((header >> 9) & 1)
            frames += 1
        assert offset == len(data), dest
        # The complete file should contain only a few extra frames for
        # encoder delay and padding, even without a gapless playback tag.
        assert 0 <= frames * 1152 - sf.info(src).frames < 4 * 1152, dest
    return dest


if __name__ == "__main__":
    Path("encoded").mkdir(exist_ok=True)
    with ThreadPoolExecutor(12) as pool:
        for dest in pool.map(encode, tasks(sys.argv[1:])):
            print(dest, flush=True)
