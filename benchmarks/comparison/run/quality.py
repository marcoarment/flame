"""Score the aligned PCM files. Write one JSON object per completed task."""

import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from common import get_nmr_bank, read
from encode import MP3, tasks
from scipy.signal import stft


def visqol(x, y, sr):
    root = Path(os.environ.get("VISQOL_HOME", Path.home() / "tools/visqol"))
    with tempfile.TemporaryDirectory() as td:
        scores = []
        for c in range(2):
            if (
                c
                and np.array_equal(x[:, 0], x[:, 1])
                and np.array_equal(y[:, 0], y[:, 1])
            ):
                return scores[0]
            for k, data in [("r", x), ("d", y)]:
                samples = (
                    soxr.resample(data[:, c], sr, 48000) if sr != 48000 else data[:, c]
                )
                sf.write(Path(td, k + ".wav"), samples, 48000, subtype="PCM_16")
            cmd = [
                root / "bazel-bin/visqol",
                "--reference_file",
                Path(td, "r.wav"),
                "--degraded_file",
                Path(td, "d.wav"),
                "--similarity_to_quality_model",
                root / "model/libsvm_nu_svr_model.txt",
            ]
            out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
            scores.append(float(re.search(r"MOS-LQO:\s*([0-9.]+)", out)[1]))
        return np.mean(scores)


def spectral(x, y, sr, mp3):
    n = 2048
    _, bank, fc, _, ath, spread = get_nmr_bank(sr, n)

    def transform(z):
        return stft(z, fs=sr, window="hann", nperseg=n, noverlap=n // 2, boundary=None)[
            2
        ] * (n / 2)

    def channel(ref, deg):
        r, d = transform(ref), transform(deg)
        ar, ad = np.abs(r), np.abs(d)
        er, ed = bank @ (ar**2), bank @ (ad**2)
        mask = spread @ er + ath[:, None]
        active = er.sum(0) > ath.sum() * 10
        audible = (er > ath[:, None] * 10) & active[None, :]

        def nmr(diff):
            noise = bank @ np.square(np.abs(diff))
            return 10 * np.log10(np.mean(noise[:, active] / mask[:, active]) + 1e-12)

        db = 10 * np.log10((er + 1e-15) / (ed + 1e-15))
        result = dict(mag_nmr=nmr(ad - ar))
        for name, lo, hi in [
            ("lsd", 0, 20000),
            ("lsd_mid", 1000, 5000),
            ("lsd_hi", 5000, 20000),
        ]:
            idx = audible & ((fc >= lo) & (fc < hi))[:, None]
            if idx.any():
                result[name] = np.sqrt(np.mean(np.clip(db[idx], -30, 30) ** 2))
        hf = audible & ((fc >= 8000) & (fc < 16000))[:, None]
        if hf.any():
            result["hole_8_16"] = np.mean(db[hf] > 6) * 100
        if mp3:
            result["wf_nmr"] = nmr(d - r)
        return result

    rows = [channel(x[:, c], y[:, c]) for c in (0, 1)]
    scores = {k: np.mean([r[k] for r in rows if k in r]) for k in set().union(*rows)}
    if mp3:
        from clarity.evaluator.haaqi import compute_haaqi
        from clarity.utils.audiogram import Audiogram
        from pesq import pesq

        audiogram = Audiogram(
            levels=np.zeros(8),
            frequencies=np.array([250, 500, 1000, 2000, 3000, 4000, 6000, 8000]),
        )
        scores["pesq"] = float(
            pesq(
                16000,
                soxr.resample(x.mean(1), sr, 16000),
                soxr.resample(y.mean(1), sr, 16000),
                "wb",
            )
        )
        np.random.seed(2026)
        scores["haaqi"] = np.mean(
            [
                compute_haaqi(
                    y[:, c],
                    x[:, c],
                    sr,
                    sr,
                    audiogram,
                    equalisation=1,
                    level1=65 - 20 * np.log10(np.sqrt(np.mean(x[:, c] ** 2)) + 1e-9),
                )
                for c in (0, 1)
            ]
        )
    return scores


def evaluate(task):
    folder, m, br, codec = task
    row = dict(clip=m["name"], br=br, codec=codec)
    x, y, sr = read(task)
    if sys.argv[1] == "visqol":
        row["visqol"] = visqol(x, y, sr)
    else:
        row.update(spectral(x, y, sr, codec in MP3))
    return row


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("visqol", "spectral"):
        raise SystemExit(
            "usage: quality.py {visqol,spectral} [clips stereo_width library feeds]"
        )
    folder = sys.argv[2:]
    jobs = list(tasks(folder))
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 16))) as pool:
        for row in pool.map(evaluate, jobs):
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
