"""Cache the CDPAM reference embedding once per excerpt."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

import cdpam
import numpy as np
import soxr
import torch
from common import read
from encode import tasks


def pack(a, sr):
    z = soxr.resample(a, sr, 22050).T.astype("f") * 32768.0
    n = 4 * 22050
    return np.stack([c[i : i + n] for c in z for i in range(0, len(c) - n + 1, n)])


def buffers(task):
    x, y, sr = read(task)
    return task, pack(x, sr), pack(y, sr)


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = cdpam.CDPAM(dev="cpu").model.to(device)

    def embed(z):
        wav = torch.from_numpy(z).to(device).unsqueeze(1)
        return torch.nn.functional.normalize(model.base_encoder.forward(wav)[1], dim=1)

    jobs = list(tasks(sys.argv[1:]))
    refs = {}
    with torch.no_grad(), ThreadPoolExecutor(2) as pool:
        for i in range(0, len(jobs), 16):
            for (folder, m, rate, codec), x, y in pool.map(buffers, jobs[i : i + 16]):
                key = m["name"]
                if key not in refs:
                    refs[key] = embed(x)
                score = (
                    1000.0 * model.model_dist.forward(refs[key], embed(y)).mean().item()
                )
                print(
                    json.dumps(
                        dict(clip=key, br=rate, codec=codec, cdpam=score),
                        allow_nan=False,
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    main()
