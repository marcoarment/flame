"""Experimental selective two-pass FLAME encoder for stereo 44.1/48 kHz WAVs.

Usage: python rolling_feedback.py --encoder /path/to/lame --kbps 64 input.wav output.mp3
Dependencies: numpy, scipy and soundfile (libsndfile with MP3 decoding).
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import correlate, istft, stft

HOP = 256


def decoder_delay(src, dec):
    window = min(src.samplerate, len(src) // 4)
    best_energy = -1
    for pos in np.linspace(0, len(src) - window, 7, dtype=int):
        src.seek(pos)
        samples = src.read(window, always_2d=True)
        energy = np.sum(samples ** 2, axis=0)
        channel = int(np.argmax(energy))
        if energy[channel] > best_energy:
            start, best_energy = int(pos), energy[channel]
            signal, ear = samples[:, channel], channel
    dec.seek(start)
    segment = dec.read(window + 3500, always_2d=True)[:, ear]
    if len(segment) < window:
        raise ValueError("Short first-pass decode")
    return int(np.argmax(correlate(segment, signal, mode="valid", method="fft")))


def band_power(spectrum, frequencies):
    edges = np.geomspace(90, 19500, 29)
    bank = (frequencies >= edges[:-1, None]) & (frequencies < edges[1:, None])
    return bank.astype(float) @ np.abs(spectrum) ** 2


def difficulty(reference, decoded, rate):
    decoded = decoded * (np.sum(reference * decoded) / (np.sum(decoded * decoded) + 1e-18))
    def powers(samples):
        freq, _, z = stft(samples.T, fs=rate, nperseg=1024, noverlap=512, boundary=None)
        return band_power(z, freq)
    a, b = powers(reference), powers(decoded)
    peak = a.max()
    audible = a > max(peak * 1e-5, 1e-13)
    if not audible.any():
        return 0.
    floor = max(peak * 1e-8, 1e-15)
    diff = 10 * np.log10(np.maximum(b[audible], floor) / np.maximum(a[audible], floor))
    return np.mean(np.minimum(np.abs(diff), 24))


def correction(reference, decoded, rate):
    opts = dict(fs=rate, nperseg=1024, noverlap=768)
    freq, _, target = stft(reference.T, **opts)
    _, _, pilot = stft(decoded.T, **opts)
    bands = np.clip((7 * np.log2(1 + freq / 280)).astype(int), 0, 48)
    bank = (np.arange(bands.max() + 1)[:, None] == bands).astype(float)
    def power(z):
        return gaussian_filter1d(gaussian_filter1d(bank @ np.abs(z)**2, 1.1, axis=-1), .7, axis=-2)
    a, b = power(target), power(pilot)
    floor = max(a.max() * 2e-7, 1e-12)
    err = np.clip(8 * np.log10((a + floor) / (b + floor)), -6, 6)
    taper = np.clip((freq - 300) / 700, 0, 1) * np.clip((17500 - freq) / 2000, 0, 1)
    gain = 10 ** (err[:, bands] * taper[None, :, None] / 20)
    _, delta = istft(target * (gain - 1), **opts)
    return delta.T[:len(reference)]


def prepare(infile, pilot, output):
    with sf.SoundFile(infile) as src, sf.SoundFile(pilot) as dec:
        rate, length = src.samplerate, len(src)
        if rate not in (44100, 48000) or src.channels != 2 or length < 4096:
            raise ValueError("Expected stereo 44.1 or 48 kHz and at least 4096 input samples")
        if dec.samplerate != rate or dec.channels != 2:
            raise ValueError("Encoder changed the sample rate or channel count")
        lag = decoder_delay(src, dec)
        if len(dec) < lag + length:
            raise ValueError("First-pass decode does not cover source duration")

        def read_pair(start, end):
            src.seek(start)
            dec.seek(start + lag)
            return src.read(end - start), dec.read(end - start)

        # Evaluate overlapping 6-second segments every 2 seconds; interpolate
        # decisions sample by sample to avoid a gain discontinuity.
        centers = list(range(0, length, 2 * rate))
        if centers[-1] != length - 1:
            centers.append(length - 1)
        active = []
        for center in centers:
            ref, coded = read_pair(max(0, center - 3 * rate), min(length, center + 3 * rate))
            active.append(int(difficulty(ref, coded, rate) >= .75))
        if not any(active):
            return False
        block = HOP * 1024
        padding = HOP * 12
        with sf.SoundFile(output, 'w', rate, 2, subtype="PCM_16") as sink:
            for start in range(0, length, block):
                end = min(length, start + block)
                a, b = max(0, start - padding), min(length, end + padding)
                ref, coded = read_pair(a, b)
                weight = np.interp(np.arange(start, end), centers, active)
                core = slice(start - a, end - a)
                signal = ref[core]
                if weight.any():
                    signal = signal + weight[:, None] * correction(ref, coded, rate)[core]
                sink.write(np.clip(signal, -1, 32767 / 32768))
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", required=True)
    parser.add_argument("--kbps", choices=(64, 80), type=int, required=True)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Use a separate output file")
    def encode(src, dest):
        subprocess.run([args.encoder, "--silent", "--flame", "--cbr", "-b", str(args.kbps),
                        str(src), str(dest)], check=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as td:
        work = Path(td)
        pilot, shaped, final = work / 'pilot.mp3', work / 'shaped.wav', work / 'final.mp3'
        encode(args.input, pilot)
        if prepare(args.input, pilot, shaped):
            encode(shaped, final)
        else:
            final = pilot
        os.replace(final, args.output)


if __name__ == '__main__':
    main()
