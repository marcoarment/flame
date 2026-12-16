"""Make independent test passages from the supplied library and podcast feeds."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf


from common import get_nmr_bank
from scipy.signal import stft


def scoreable(x, sr):
    """Require at least one active Bark window per ear before comparing encoders."""
    _, bank, _, _, ath, _ = get_nmr_bank(sr, 2048)
    for c in x.T:
        z = stft(c, fs=sr, nperseg=2048, noverlap=1024, boundary=None)[2]
        power = bank @ (np.abs(z * 1024) ** 2)
        if not np.any(power.sum(axis=0) > ath.sum() * 10):
            return False
    return True


def excerpt(task):
    folder, i, src = task
    info = sf.info(src)
    sr = info.samplerate
    if sr not in (44100, 48000) or info.channels not in (1, 2) or info.duration < 24:
        return
    # Alternate between opening and interior, with two fallback positions for silence.
    positions = (5, info.duration * 0.37, info.duration * 0.67)
    for j in (i % 3, (i + 1) % 3, (i + 2) % 3):
        start = min(int(positions[j] * sr), info.frames - 11 * sr)
        try:
            a, _ = sf.read(src, start=start, frames=11 * sr, always_2d=True)
        except sf.LibsndfileError as err:
            print(src.name, err, file=sys.stderr)
            continue
        if len(a) != 11 * sr:
            continue
        if info.channels == 1:
            a = np.repeat(a, 2, axis=1)
        x = a[2 * sr : 10 * sr]
        levels = np.mean(x.reshape(8, sr, 2) ** 2, axis=(1, 2))
        if np.sum(levels > 1e-6) < 6 or levels.mean() < 1e-5:
            continue
        if not scoreable(x, sr):
            continue
        name = f"{folder}_{i:03d}"
        sf.write(Path(folder, name + ".wav"), a, sr, subtype="PCM_24")
        return dict(
            name=name,
            category=folder,
            src=src.name,
            source_channels=info.channels,
            sr=sr,
            start=start,
            pre=2 * sr,
            dur=8 * sr,
        )


if __name__ == "__main__":
    home = Path.home()
    library = sorted((home / "flacs").glob("*.flac")) + sorted(
        p for p in (home / "wavs").rglob("*") if p.suffix.lower() in (".flac", ".wav")
    )
    for folder, files in [
        ("library", library),
        ("feeds", sorted(Path("raw").glob("*.mp3"))),
    ]:
        if folder not in sys.argv[1:]:
            continue
        Path(folder).mkdir(exist_ok=True)
        with ThreadPoolExecutor(4) as pool:
            rows = list(
                filter(
                    None,
                    pool.map(excerpt, [(folder, i, f) for i, f in enumerate(files, 1)]),
                )
            )
        Path(folder, "meta.json").write_text(json.dumps(rows, indent=2))
        print(folder, len(rows), flush=True)
