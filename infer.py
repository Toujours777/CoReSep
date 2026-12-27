"""Separate or extract speakers from your own recordings.

    # separation, known number of speakers
    python infer.py --mixture mix.wav --n_spk 2 --out_dir output
    # separation, unknown number of speakers (up to 4)
    python infer.py --mixture mix.wav --out_dir output
    # target speaker extraction
    python infer.py --mixture mix.wav --enroll enroll.wav --out_dir output
"""
import argparse
import os
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from omegaconf import OmegaConf

from utils.pipeline import SAMPLE_RATE, CoReSep


def load_audio(path):
    """Any format soundfile can read -> (L,) float32, first channel, 16 kHz."""
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = torch.from_numpy(wav[:, 0].copy())
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    return wav.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mixture", required=True, help="Mixture audio file")
    parser.add_argument("--enroll", default=None, help="Enrollment of the target speaker; switches to TSE")
    parser.add_argument("--n_spk", type=int, default=None, help="Number of speakers (SS). Default: estimated")
    parser.add_argument("--tau", type=float, default=0.1, help="Silence threshold for speaker counting")
    parser.add_argument("--out_dir", default="output")
    parser.add_argument("--config", default="configs/infer.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.enroll is not None and args.n_spk is not None:
        parser.error("--n_spk applies to separation only; drop it when --enroll is given")

    count_speakers = args.enroll is None and args.n_spk is None
    model = CoReSep(OmegaConf.load(args.config), args.device, need_teacher=count_speakers)

    mixture = load_audio(args.mixture)
    if args.enroll is not None:
        outputs = {"target": model.extract(mixture, load_audio(args.enroll))}
    else:
        streams = model.separate(mixture, n_copies=args.n_spk)
        if count_speakers:
            scores = model.silence_scores(streams, len(mixture))
            streams = [s for s, score in zip(streams, scores) if score > args.tau]
            print(f"Estimated number of speakers: {len(streams)}")
        outputs = {f"spk{i + 1}": s for i, s in enumerate(streams)}

    os.makedirs(args.out_dir, exist_ok=True)
    for name, stream in outputs.items():
        path = os.path.join(args.out_dir, f"{Path(args.mixture).stem}_{name}.wav")
        sf.write(path, model.generate(mixture, stream, seed=args.seed), SAMPLE_RATE)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
