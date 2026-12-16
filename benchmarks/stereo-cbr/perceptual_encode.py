"""Experimental reference-guided offline encoder for 64/80 kbps stereo WAV files.

Requires a FLAME CLI, NumPy, SciPy, SoundFile, soxr, torch, cdpam and the
adjacent rolling_feedback.py. Temporary storage scales with episode length.
"""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import cdpam
import numpy as np
import soundfile as sf
import soxr
import torch

from rolling_feedback import correction, decoder_delay

BLOCK = 256 * 1024
PAD = 256 * 12


def decode_to_wave(mp3, wav, source):
    with sf.SoundFile(mp3) as decoded:
        if decoded.samplerate != source.samplerate or decoded.channels != 2:
            raise ValueError('Unexpected decoded format')
        with sf.SoundFile(wav, 'w', decoded.samplerate, 2, format='RF64', subtype='FLOAT') as dst:
            for frames in decoded.blocks(blocksize=BLOCK):
                dst.write(frames)


def make_candidate(src, pilot, delay, dest):
    with sf.SoundFile(dest, 'w', src.samplerate, 2, format='RAW', subtype='PCM_16', endian='LITTLE') as out:
        for start in range(0, len(src), BLOCK):
            a = max(0, start - PAD)
            b = min(len(src), start + BLOCK + PAD)
            src.seek(a)
            pilot.seek(a + delay)
            ref, decoded = src.read(b - a), pilot.read(b - a)
            if len(ref) != len(decoded):
                raise ValueError('Truncated pilot')
            section = slice(start - a, min(start + BLOCK, len(src)) - a)
            shaped = (ref + correction(ref, decoded, src.samplerate))[section]
            out.write(np.clip(shaped, -1, 32767 / 32768))


def decisions(src, pilot, probe, offsets, device):
    model = cdpam.CDPAM(dev='cpu')
    model.model = model.model.to(device)
    model.device = torch.device(device)
    rate = src.samplerate
    length = 4 * rate
    starts = list(range(0, len(src) - length + 1, 2 * rate))
    if starts[-1] != len(src) - length:
        starts.append(len(src) - length)
    selected = []

    def samples(file, start, offset):
        file.seek(start + offset)
        frames = file.read(length)
        if len(frames) != length:
            raise ValueError('Truncated first-pass decode')
        return soxr.resample(frames, rate, 22050).T.astype('float32') * 32768

    for first in range(0, len(starts), 4):
        batch = starts[first:first + 4]
        ref = np.concatenate([samples(src, pos, 0) for pos in batch])
        ref_energy = np.sum(ref**2, axis=1, keepdims=True)
        errors = []
        for decoded, lag in zip((pilot, probe), offsets):
            x = np.concatenate([samples(decoded, pos, lag) for pos in batch])
            gain = np.sqrt(ref_energy / np.maximum(np.sum(x**2, axis=1, keepdims=True), 1e-9))
            with torch.no_grad():
                d = model.forward(torch.from_numpy(ref), torch.from_numpy(x * gain))
            errors.append(d.detach().cpu().numpy().reshape(-1, 2).mean(axis=1))
        selected.extend(errors[1] + .001 < errors[0] * .88)
    return np.array(starts) + 2 * rate, np.asarray(selected, dtype=float)


def blend(src, shaped, centers, selected, dest):
    src.seek(0)
    with sf.SoundFile(shaped, samplerate=src.samplerate, channels=2, format='RAW', subtype='PCM_16',
                      endian='LITTLE') as candidate, sf.SoundFile(
            dest, 'w', src.samplerate, 2, format='RAW', subtype='PCM_16', endian='LITTLE') as out:
        for start in range(0, len(src), BLOCK):
            ref = src.read(BLOCK)
            relative_gain = np.interp(np.arange(start, start + len(ref)), centers, selected)[:, None]
            out.write(np.clip(ref + relative_gain * (candidate.read(len(ref)) - ref), -1, 32767 / 32768))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encoder', required=True)
    parser.add_argument('--kbps', required=True, type=int, choices=(64, 80))
    parser.add_argument('--device', choices=('cpu', 'mps', 'cuda'))
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error('Use a separate output file')
    device = args.device or ('mps' if torch.backends.mps.is_available() else 'cpu')

    def encode(wav, mp3, raw_rate=None):
        raw = [] if raw_rate is None else ['-r', '--signed', '--little-endian', '--bitwidth', '16',
                                           '-s', str(raw_rate / 1000)]
        subprocess.run([args.encoder, '--silent', '--flame', '--cbr', '-b', str(args.kbps),
                        *raw, str(wav), str(mp3)], check=True)

    with tempfile.TemporaryDirectory(dir=args.output.parent) as td, sf.SoundFile(args.input) as src:
        if src.channels != 2 or src.samplerate not in (44100, 48000) or len(src) < 4 * src.samplerate:
            parser.error('Expected at least four seconds of 44.1 or 48 kHz stereo')
        root = Path(td)
        pilot, probe = root / 'stock.mp3', root / 'probe.mp3'
        shaped = root / 'shaped.pcm'
        encode(args.input, pilot)
        decode_to_wave(pilot, root / 'stock.wav', src)
        with sf.SoundFile(root / 'stock.wav') as baseline:
            lag = decoder_delay(src, baseline)
            make_candidate(src, baseline, lag, shaped)
            encode(shaped, probe, src.samplerate)
            decode_to_wave(probe, root / 'probe.wav', src)
            with sf.SoundFile(root / 'probe.wav') as trial:
                centers, selected = decisions(src, baseline, trial, (lag, decoder_delay(src, trial)), device)
        if not np.any(selected):
            final = pilot
        elif np.all(selected):
            final = probe
        else:
            final = root / 'final.mp3'
            blend(src, shaped, centers, selected, root / 'mixed.pcm')
            encode(root / 'mixed.pcm', final, src.samplerate)
        os.replace(final, args.output)
        print(f'{int(np.sum(selected))}/{len(selected)} windows selected spectral correction')


if __name__ == '__main__':
    main()
