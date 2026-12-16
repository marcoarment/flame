"""Comparison measurements. Stage aligned PCM once for all scoring passes."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from encode import MP3, paths
from scipy.signal import correlate


def hz_to_bark(f):
    return 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)


def ath_db(f):
    fk = np.maximum(f, 20.0) / 1000.0
    return 3.64 * (fk**-0.8) - 6.5 * np.exp(-0.6 * ((fk - 3.3) ** 2)) + 1e-3 * (fk**4)


_NMR_CACHE = {}


def get_nmr_bank(sr, nfft):
    key = (sr, nfft)
    if key in _NMR_CACHE:
        return _NMR_CACHE[key]
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    barks = hz_to_bark(freqs)
    z_max = min(24.5, hz_to_bark(sr * 0.49))
    edges = np.linspace(0.0, z_max, 49)
    nb = len(edges) - 1
    zc = 0.5 * (edges[:-1] + edges[1:])
    band_mat = np.zeros((nb, len(freqs)), dtype=np.float64)
    for b in range(nb):
        mask = (barks >= edges[b]) & (barks < edges[b + 1])
        if b == nb - 1:
            mask = (barks >= edges[b]) & (barks <= edges[b + 1])
        if np.any(mask):
            band_mat[b, mask] = 1.0
    valid = band_mat.sum(axis=1) > 0
    band_mat = band_mat[valid]
    zc = zc[valid]
    nb = len(zc)
    fc = np.array([freqs[band_mat[b] > 0].mean() for b in range(nb)])
    ath_spl = ath_db(fc)
    ath_pow = (10.0 ** ((ath_spl - 92.0) / 10.0)) * (nfft * 0.25)
    dz = zc[:, None] - zc[None, :]
    spread_db = np.where(dz >= 0, -12.0 * dz, 27.0 * dz)
    spread = 10.0 ** (spread_db / 10.0)
    spread_norm = spread / np.maximum(spread.sum(axis=1, keepdims=True), 1e-12)
    mask_offset = 10.0 ** (-1.0)
    res = (freqs, band_mat, fc, zc, ath_pow, spread_norm * mask_offset)
    _NMR_CACHE[key] = res
    return res


def align(ref, deg, pre, dur, maxlag=4500):
    r = ref[pre : pre + dur].mean(1)
    d = deg.mean(1)
    lo = max(0, pre - maxlag)
    hi = min(len(d), pre + dur + maxlag)
    seg = d[lo:hi]
    if len(seg) < len(r):
        return 0
    c = correlate(seg, r, mode="valid", method="fft")
    return int(np.argmax(c)) + lo - pre


def prepare(task):
    folder, m, rate, codec = task
    wav, path = paths(task)
    ref, sr = sf.read(wav)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td, "decoded.wav")
        if codec in MP3:
            deg, dsr = sf.read(path)
        else:
            if codec == "heaac":
                cmd = ["afconvert", "-f", "WAVE", "-d", "LEF32"]
            else:
                cmd = ["opusdec", "--rate", str(sr), "--float", "--quiet"]
            subprocess.run([*cmd, path, out], check=True)
            deg, dsr = sf.read(out)
    if sr != dsr:
        deg = soxr.resample(deg, dsr, sr)
    assert sr == m["sr"] and ref.shape[1] == deg.shape[1] == 2
    pre, dur = m["pre"], m["dur"]
    lag = align(ref, deg, pre, dur)
    x = ref[pre : pre + dur]
    y = deg[pre + lag : pre + lag + dur]
    assert len(y) == len(x) == dur and abs(lag) < 4500, path
    gain = float(np.sum(x * y) / np.sum(y * y))
    assert 0.3 < gain < 1.7, (path, gain, lag)
    sf.write(Path("pcm", path.stem + ".wav"), y * gain, sr, subtype="FLOAT")
    return dict(
        clip=m["name"],
        category=m["category"] if folder == "clips" else folder,
        sr=sr,
        br=rate,
        codec=codec,
        lag=lag,
        gain=gain,
        file_kbps=path.stat().st_size * 8 * sr / len(ref) / 1000,
    )


def read(task):
    wav, path = paths(task)
    m = task[1]
    x, sr = sf.read(wav, start=m["pre"], frames=m["dur"])
    y, dsr = sf.read(Path("pcm", path.stem + ".wav"))
    assert sr == dsr and x.shape == y.shape
    return x, y, sr


if __name__ == "__main__":
    import json
    from concurrent.futures import ProcessPoolExecutor

    from encode import tasks

    Path("pcm").mkdir(exist_ok=True)
    with ProcessPoolExecutor(12) as pool:
        for row in pool.map(prepare, tasks(sys.argv[1:])):
            print(json.dumps(row), flush=True)
