"""Join measurements by sample, encoder and bitrate. Fail on missing or duplicate scores."""

import csv
import hashlib
import json
import math
from pathlib import Path

from encode import MP3, paths, tasks

SCORES = ["visqol", "cdpam", "lsd", "mag_nmr"]
MP3_ONLY = ["haaqi", "pesq", "wf_nmr"]
FIELDS = [
    "clip",
    "category",
    "sr",
    "br",
    "codec",
    "lag",
    "gain",
    "file_kbps",
    *SCORES,
    *MP3_ONLY,
    "lsd_mid",
    "lsd_hi",
    "hole_8_16",
]


def combine(files):
    rows = {}
    for path in files:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            key = record["clip"], record["br"], record["codec"]
            row = rows.setdefault(key, {})
            duplicates = row.keys() & record.keys() - {"clip", "br", "codec"}
            if duplicates:
                raise ValueError((path, key, duplicates))
            row.update(record)
    output = []
    for task in tasks([]):
        folder, m, rate, codec = task
        key = m["name"], rate, codec
        row = rows.pop(key)
        assert all(math.isfinite(row[k]) for k in SCORES + ["file_kbps", "gain"]), key
        assert row["category"] == (m["category"] if folder == "clips" else folder)
        if codec in MP3:
            assert all(math.isfinite(row[k]) for k in MP3_ONLY), key
        else:
            assert not set(MP3_ONLY).intersection(row), key
        for k, v in row.items():
            if isinstance(v, float):
                assert math.isfinite(v), key
                row[k] = round(v, 7)
        output.append(row)
    if rows:
        raise ValueError("Unexpected measurements")
    return output


def samples():
    seen = set()
    for task in tasks([]):
        folder, m, rate, codec = task
        if m["name"] in seen:
            continue
        seen.add(m["name"])
        path, _ = paths(task)
        source = m.get("src", "")
        if folder == "feeds":
            source = Path(source).stem
        elif folder == "library":
            source = (
                "ATP"
                if source.startswith("atp")
                else "Top Four"
                if source.startswith("topfour")
                else "WAV/FLAC"
            )
        elif folder == "stereo_width":
            source = "Stereo width"
        else:
            source = m["show"]
        yield [
            m["name"],
            m["category"] if folder == "clips" else folder,
            source,
            m["sr"],
            m.get("source_channels", ""),
            m["pre"],
            m["dur"],
            m.get("start", ""),
            hashlib.sha256(path.read_bytes()).hexdigest(),
        ]


if __name__ == "__main__":
    rows = combine(sorted(Path("results").glob("*.jsonl")))
    with open("scores.csv", "w") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with open("samples.csv", "w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "clip",
                "category",
                "source",
                "sr",
                "source_channels",
                "pre",
                "dur",
                "extract_start",
                "sha256",
            ]
        )
        writer.writerows(samples())
