"""Run CoReSep on a LibriMix-style test set and list the outputs with their references.

    python evaluate_librimix.py --mix_dir Libri2Mix/wav16k/min/test/mix_both --n_spk 2 --out_dir results/libri2mix_both

`--mix_dir` must have the sibling folders s1 ... s{n_spk} with the clean sources.

Outputs
    <out_dir>/tse/        TSE: every speaker extracted in turn
    <out_dir>/ss_k{K}/    SS with K mixture copies
each with the enhanced wavs and inf.scp / ref.scp ("<mixture>_s<i> <path>").

SS outputs are matched to the references by PIT in the WavLM layer-24 space,
since generated waveforms are not sample-aligned with the references.

With `--count_speakers`, SS runs with K = k_max and keeps every stream whose
silence score exceeds `--tau`; references are only used afterwards to match the
kept outputs. inf.scp / ref.scp then hold the matched pairs, missing.scp the
references without an output, and spurious.scp the outputs without a reference.
"""
import argparse
import hashlib
import itertools
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from utils.pipeline import SAMPLE_RATE, CoReSep


# ---------------------------------------------------------------------- #
# data
# ---------------------------------------------------------------------- #
def make_seed(uid):
    return int(hashlib.md5(str(uid).encode("utf-8")).hexdigest()[:8], 16)


def read_wav(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == SAMPLE_RATE, f"Expected {SAMPLE_RATE} Hz, got {sr} ({path})"
    return wav[:, 0].copy()


def crop_or_pad(wav, length, start=0):
    if len(wav) > length:
        return wav[start:start + length]
    return np.pad(wav, (0, length - len(wav)))


def speaker_ids(stem, n_spk):
    """'61-70968-0000_672-122797-0005' -> ['61', '672']"""
    parts = stem.split("_")
    assert len(parts) == n_spk, f"{stem} has {len(parts)} speakers, but --n_spk is {n_spk}"
    return [p.split("-")[0] for p in parts]


def build_spk2utt(s_dirs):
    """speaker id -> sorted clean utterances of that speaker in the test set"""
    spk2utt = defaultdict(set)
    for f in Path(s_dirs[0]).glob("*.wav"):
        for d, spk in zip(s_dirs, speaker_ids(f.stem, len(s_dirs))):
            spk2utt[spk].add(str(Path(d) / f.name))
    return {spk: sorted(paths) for spk, paths in spk2utt.items()}


def select_enroll(stem, idx, spk2utt, s_dirs, enroll_len):
    """Deterministic enrollment: another utterance of speaker `idx` (0-based)."""
    spk = speaker_ids(stem, len(s_dirs))[idx]
    candidates = [p for p in spk2utt[spk] if Path(p).stem != stem]
    rng = np.random.default_rng(make_seed(f"{stem}_{idx + 1}"))
    if candidates:
        path = candidates[rng.integers(0, len(candidates))]
    else:  # the speaker has only this utterance
        path = os.path.join(s_dirs[idx], f"{stem}.wav")
    enroll = read_wav(path)
    n = int(enroll_len * SAMPLE_RATE)
    return crop_or_pad(enroll, n, int(rng.integers(0, max(len(enroll) - n, 1))))


def write_scp(path, rows):
    with open(path, "w") as f:
        for uid, wav in rows:
            f.write(f"{uid} {wav}\n")


# ---------------------------------------------------------------------- #
# matching
# ---------------------------------------------------------------------- #
def match(streams, targets):
    """Minimum-cost one-to-one matching in the feature space.
    Returns min(len(streams), len(targets)) pairs (stream index, target index)."""
    a, b = len(streams), len(targets)
    if a == 0:
        return []
    cost = np.array([[((s - t) ** 2).mean().item() for t in targets] for s in streams])
    if a >= b:
        best = min(itertools.permutations(range(a), b), key=lambda p: sum(cost[p[j], j] for j in range(b)))
        return [(best[j], j) for j in range(b)]
    best = min(itertools.permutations(range(b), a), key=lambda p: sum(cost[i, p[i]] for i in range(a)))
    return [(i, best[i]) for i in range(a)]


# ---------------------------------------------------------------------- #
# tasks
# ---------------------------------------------------------------------- #
def run_tse(model, stems, mix_dir, s_dirs, out_dir, enroll_len):
    os.makedirs(out_dir, exist_ok=True)
    spk2utt = build_spk2utt(s_dirs)
    inf, ref = [], []
    for stem in tqdm(stems, desc="TSE"):
        mixture = read_wav(os.path.join(mix_dir, f"{stem}.wav"))
        for i, s_dir in enumerate(s_dirs):
            uid = f"{stem}_s{i + 1}"
            enroll = select_enroll(stem, i, spk2utt, s_dirs, enroll_len)
            path = os.path.join(out_dir, f"{uid}.wav")
            sf.write(path, model.generate(mixture, model.extract(mixture, enroll), seed=make_seed(uid)), SAMPLE_RATE)
            inf.append((uid, path))
            ref.append((uid, os.path.join(s_dir, f"{stem}.wav")))
    write_scp(os.path.join(out_dir, "inf.scp"), inf)
    write_scp(os.path.join(out_dir, "ref.scp"), ref)


@torch.inference_mode()
def run_ss(model, stems, mix_dir, s_dirs, out_dir, n_copies, tau=None):
    """tau: silence threshold; None -> keep exactly one stream per reference."""
    os.makedirs(out_dir, exist_ok=True)
    inf, ref, missing, spurious = [], [], [], []
    counts = Counter()
    for stem in tqdm(stems, desc="SS"):
        mixture = read_wav(os.path.join(mix_dir, f"{stem}.wav"))
        ref_paths = [os.path.join(d, f"{stem}.wav") for d in s_dirs]
        streams = model.separate(mixture, n_copies=n_copies)
        kept = list(range(len(streams)))
        if tau is not None:
            scores = model.silence_scores(streams, len(mixture))
            kept = [i for i in kept if scores[i] > tau]
            counts[len(kept)] += 1

        targets = [model.teacher(model.tensor(crop_or_pad(read_wav(p), len(mixture)))) for p in ref_paths]
        pairs = [(kept[i], j) for i, j in match([streams[i] for i in kept], targets)]
        stream2ref = dict(pairs)

        for i in (kept if tau is not None else [i for i, _ in pairs]):
            j = stream2ref.get(i)
            uid = f"{stem}_s{j + 1}" if j is not None else f"{stem}_x{i}"
            path = os.path.join(out_dir, f"{uid}.wav")
            sf.write(path, model.generate(mixture, streams[i], seed=make_seed(f"{stem}_stream{i}")), SAMPLE_RATE)
            if j is None:
                spurious.append((uid, path))
            else:
                inf.append((uid, path))
                ref.append((uid, ref_paths[j]))
        found = set(stream2ref.values())
        missing += [(f"{stem}_s{j + 1}", p) for j, p in enumerate(ref_paths) if j not in found]

    write_scp(os.path.join(out_dir, "inf.scp"), inf)
    write_scp(os.path.join(out_dir, "ref.scp"), ref)
    if tau is not None:
        write_scp(os.path.join(out_dir, "missing.scp"), missing)
        write_scp(os.path.join(out_dir, "spurious.scp"), spurious)
        print(f"Speaker counting accuracy: {counts[len(s_dirs)] / len(stems):.4f} "
              f"(estimated counts: {dict(sorted(counts.items()))})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mix_dir", required=True, help="Folder with the mixtures")
    parser.add_argument("--n_spk", type=int, required=True, help="Number of speakers in the test set")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--mode", default="both", choices=["both", "ss", "tse"])
    parser.add_argument("--count_speakers", action="store_true", help="SS without knowing the speaker count")
    parser.add_argument("--tau", type=float, default=0.1, help="Silence threshold for --count_speakers")
    parser.add_argument("--enroll_len", type=float, default=3.0, help="Enrollment length in seconds")
    parser.add_argument("--ratio", type=float, default=1.0, help="Fraction of the test set to run")
    parser.add_argument("--config", default="configs/infer.yaml")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    s_dirs = [str(Path(args.mix_dir).parent / f"s{i + 1}") for i in range(args.n_spk)]
    for d in s_dirs:
        assert os.path.isdir(d), f"missing source folder {d}"
    stems = sorted(f.stem for f in Path(args.mix_dir).glob("*.wav"))
    assert stems, f"no .wav files in {args.mix_dir}"
    if args.ratio < 1.0:
        k = max(1, round(len(stems) * args.ratio))
        stems = [stems[i] for i in sorted(random.Random(0).sample(range(len(stems)), k))]

    model = CoReSep(OmegaConf.load(args.config), args.device, need_teacher=args.mode != "tse")
    assert args.n_spk <= model.k_max, f"the model separates at most {model.k_max} speakers"

    if args.mode in ("both", "tse"):
        run_tse(model, stems, args.mix_dir, s_dirs, os.path.join(args.out_dir, "tse"), args.enroll_len)
    if args.mode in ("both", "ss"):
        K = model.k_max if args.count_speakers else args.n_spk
        name = f"ss_k{K}" + ("_count" if args.count_speakers else "")
        run_ss(model, stems, args.mix_dir, s_dirs, os.path.join(args.out_dir, name), K,
               tau=args.tau if args.count_speakers else None)


if __name__ == "__main__":
    main()
