"""Check low-bitrate stereo FLAME output with mpg123 on near-mono synthetic audio.

Usage: python3 check_decode.py /path/to/flame-enabled/lame /path/to/mpg123
Requires NumPy. The fixture contains no third-party audio.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np


def write_fixture(path, seed):
    rate = 44100 if seed % 2 == 0 else 48000
    rng = np.random.default_rng(seed)
    t = np.arange(12 * rate) / rate
    pitch_interval = rate // 4
    pitches = 100 + 200 * rng.random(len(t) // pitch_interval + 1)
    phase = 2 * np.pi * np.cumsum(np.repeat(pitches, pitch_interval)[:len(t)]) / rate
    envelope = .1 + .9 * np.sin(2 * np.pi * 1.8 * t) ** 4
    mid = envelope * (.35 * np.sin(phase) + .22 * np.sin(2 * phase)
                      + .12 * np.sin(4 * phase) + .06 * np.sin(11 * phase))
    noise = rng.normal(size=len(t))
    noise[1:] -= .7 * noise[:-1].copy()
    mid += .02 * noise * envelope
    side = .002 * np.sin(2 * np.pi * (20 + seed) * t) + .0001 * rng.normal(size=len(t))
    pcm = np.column_stack((mid + side, mid - side))
    with wave.open(str(path), 'wb') as wav:
        wav.setparams((2, 2, rate, 0, 'NONE', 'not compressed'))
        wav.writeframes(np.clip(np.floor(32768 * pcm), -32768, 32767).astype('<i2').tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('encoder')
    parser.add_argument('decoder')
    args = parser.parse_args()
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        wav, mp3 = Path(tmp) / 'in.wav', Path(tmp) / 'out.mp3'
        for seed in (0, 1, 8, 15):
            write_fixture(wav, seed)
            for rate in (64, 80):
                subprocess.run([args.encoder, '--silent', '--flame', '--cbr', '-b', str(rate),
                                str(wav), str(mp3)], check=True)
                result = subprocess.run([args.decoder, '-s', str(mp3)], stdout=subprocess.DEVNULL,
                                        stderr=subprocess.PIPE, check=True)
                # mpg123 returns success after concealing a damaged granule.
                messages = [line for line in result.stderr.decode(errors='replace').splitlines()
                            if 'error:' in line.lower()]
                if messages:
                    failures.append(f'seed {seed}, {rate} kbps: {messages[0]}')
    if failures:
        raise SystemExit('\n'.join(failures))
    print('All eight stereo CBR files decoded cleanly.')


if __name__ == '__main__':
    main()
