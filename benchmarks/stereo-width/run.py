"""Score both current Forecast stereo presets on the stereo width regression suite."""
import argparse
import json
import sys
from tempfile import NamedTemporaryFile
from pathlib import Path

import soundfile as sf

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--lab", type=Path, default=Path.home() / "flame-fair-bench")
parser.add_argument("--encoder", type=Path, default=Path.home() / "flame-dec14/enc_release")
parser.add_argument("--source-dir", type=Path, default=Path.home() / "flacs")
parser.add_argument("--source", type=Path, help="Path to the private stereo master WAV")
parser.add_argument("--option", action="append", default=[], metavar="KEY=VALUE")
args = parser.parse_args()
sys.path.insert(0, str(args.lab))
from run_fair_bench_24 import eval_one

manifest = json.loads(Path(__file__).with_name("excerpts.json").read_text())
dataset = args.lab / "stereo_width"
dataset.mkdir(exist_ok=True)
for clip in manifest:
    with sf.SoundFile(args.source or args.source_dir / clip["source"]) as source:
        sr = clip["sr"]
        if source.samplerate != sr or source.channels != 2:
            raise ValueError("Source format differs from the excerpt manifest")
        source.seek(clip["start_seconds"] * sr - clip["pre"])
        frames = clip["pre"] + clip["dur"] + sr
        audio = source.read(frames)
        if len(audio) != frames:
            raise ValueError("Incomplete excerpt: " + clip["name"])
        with NamedTemporaryFile(dir=dataset, suffix=".wav", delete=False) as tmp:
            temp_path = Path(tmp.name)
        try:
            sf.write(temp_path, audio, sr, subtype="PCM_16")
            temp_path.replace(dataset / (clip["name"] + ".wav"))
        finally:
            temp_path.unlink(missing_ok=True)
    for bitrate in (64, 80):
        scores, _, _ = eval_one(
            ("flame", bitrate, clip),
            dataset=dataset,
            flame_encoder=str(args.encoder),
            extra_args=["fl.stereo_air=1", *args.option],
            mp3_metrics=False,
        )
        print(json.dumps(scores), flush=True)

(dataset / "meta.json").write_text(json.dumps(manifest, indent=2) + "\n")
