"""Check all MP3 decodes for errors, including concealment on successful exit."""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from encode import MP3, paths, tasks


def check(task):
    path = paths(task)[1]
    p = subprocess.run(
        [sys.argv[1], "-s", path],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    if b"error:" in p.stderr.lower():
        print(path, p.stderr.decode(errors="replace")[-600:], flush=True)
        return 1
    return 0


if __name__ == "__main__":
    jobs = [t for t in tasks(sys.argv[2:]) if t[3] in MP3]
    with ThreadPoolExecutor(3) as pool:
        n = sum(pool.map(check, jobs))
    print(f"{len(jobs)} files, {n} with errors")
    sys.exit(bool(n))
