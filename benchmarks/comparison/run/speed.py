"""Measure wall time for one CLI process, with a warm-up per job."""

import csv
import subprocess
import time
from pathlib import Path

import soundfile as sf

jobs = [(kind, k) for kind in ("sph_92s", "mus_46s", "mix_115s") for k in (64, 80, 128)]
jobs.extend([("mono_92s", 48), ("mono_92s", 64)])
with open("timing.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["workload", "kbps", "iteration", "seconds", "audio_seconds"])
    for run in range(6):
        for kind, k in jobs if run % 2 == 0 else jobs[::-1]:
            src = Path("speed") / ("bench_" + kind + ".wav")
            seconds = sf.info(src).duration
            t = time.monotonic()
            subprocess.run(
                [
                    "lame/frontend/lame",
                    "--silent",
                    "--flame",
                    "--cbr",
                    "-q",
                    "2",
                    "-b",
                    str(k),
                    "-m",
                    "m" if kind.startswith("mono") else "j",
                    src,
                    "speed.mp3",
                ],
                check=True,
            )
            w.writerow([kind, k, run, round(time.monotonic() - t, 6), seconds])
            f.flush()
