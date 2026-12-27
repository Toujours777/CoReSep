"""
On-the-fly Dataloader for the unified Speech Separation (SS) + Target Speaker
Extraction (TSE) task, with BATCH-LEVEL RANDOM SEGMENT LENGTH and a VARIABLE
NUMBER OF SPEAKERS under a FIXED k_max + SILENCE-TARGET convention.

Multi-speaker convention (fixed k_max + silence targets)
--------------------------------------------------------
`num_speakers` accepts either an int (fixed count) or a list of counts, e.g.
[2, 3, 4], optionally weighted by `num_speakers_prob`. The ACTIVE count n is
drawn per item, or once per batch with `batch_level_n_active=True` (needed to
train SS with exactly n mixture copies):

    sources : (k_max, 1, L)  ALWAYS — this is the batching invariant.
        sources[0]        = enroll-capable target (TSE anchor)
        sources[1 : n]    = SIR-scaled interferers (the exact components
                            present in the mixture)
        sources[n : k_max] = EXACT-ZERO waveforms ("no speaker in this slot")

Why exact zeros: a zero waveform is mathematically transparent to the shared
normalization (0 * factor = 0, contributes 0 to the joint peak), and
teacher(zeros) is a deterministic "silence semantics" sequence, so the
supervision of inactive streams is well-defined — the same principle as the
zero reference in silent regions of partially-overlapped mixing.

`k_max` defaults to max(num_speakers) but can be set larger (e.g. a 4-stream
model trained on 2-3 speaker data still needs 4 source slots).

n = 1 is allowed and degenerates to single-speaker (+ optional noise), i.e.
speech enhancement: the interferer loop simply runs zero times.

`info['n_active']` carries the true count. Note for the training script:
teacher outputs for all zero slots of one batch are identical (same length),
so they can be computed once and broadcast if efficiency matters.

Length randomization
--------------------
`seg_len` accepts either a float (fixed length) or a
(min, max) tuple in seconds. With a tuple, ONE length is drawn per BATCH SLOT
and every item in that slot is cropped to it, so a batch is always uniform in
length: no padding, no loss masking, no attention masks.

    seg_len = 4.0         -> fixed 4 s
    seg_len = (4.0, 10.0) -> each batch uniformly samples a length in [4, 10] s

REQUIREMENT (this is what makes the slot lookup correct):
    The DataLoader must NOT shuffle:
      - single GPU : DataLoader(..., shuffle=False)
      - DDP        : DistributedSampler(dataset, shuffle=False)
    This loses nothing: sample_data_per_epoch() already re-randomizes the
    epoch composition, so DataLoader-level shuffling was redundant. With
    shuffling disabled, the indices inside one batch are consecutive (single
    GPU) or a fixed interleave (DDP), and the batch slot of every index is
        slot = idx // (batch_size * world_size)
    which is what `batch_size_hint` and `world_size` configure below.

    The length table is drawn from a deterministic RNG seeded by
    (seed, epoch counter), so every DDP rank builds the identical table.

Pipeline per item
------------------
1. Draw the active speaker count n from `num_speakers` (per item). Pick n
   distinct speakers; sources[0] is the enroll-capable target (>= 2
   utterances), the rest are interferers.
2. For each speaker pick one random utterance; crop/pad to this slot's length.
3. Overlay each interferer onto the target at a random SIR from `sir_range`
   (dB, per-interferer, relative to the target). The SIR-SCALED interferer is
   what lands in the mixture, so it is exactly what we keep as that speaker's
   clean reference.
4. Fill the remaining k_max - n source slots with exact-zero waveforms.
5. With probability `add_noise_prob`, add one WHAM! noise clip at a random
   SNR from `noise_snr_range` (dB, relative to the speech mixture). Noise is
   NOT part of any source -> all streams must treat it as residual.
6. Pick a different utterance of the target speaker as enrollment
   (fixed `enroll_len`, independent of the segment length).
7. Random-scale normalization: the mixture AND every clean source share ONE
   gain; the enrollment is scaled by an INDEPENDENT gain.

Returns
-------
    mixture (1, L)            float32   L = this batch slot's length
    sources (k_max, 1, L)     float32   sources[0] = target (enroll-capable),
                                        sources[n_active:] = zeros
    enroll  (1, L')           float32   enrollment of the target speaker
    info    (dict)                      includes 'n_active'
"""
import random
import numpy as np
import soundfile as sf
from pathlib import Path
from torch.utils import data
from collections import defaultdict
from typing import List, Optional, Tuple, Union


def parse_spk_id(path: str) -> str:
    """LibriSpeech filename '<spk>-<chapter>-<utt>.flac' -> '<spk>'."""
    return Path(path).stem.split('-')[0]


def _read_audio(path: str, sample_rate: int, channel: int = 0) -> np.ndarray:
    """Read an audio file -> (1, L) float32. Multi-channel (e.g. WHAM!) keeps one channel."""
    wav, sr = sf.read(path, dtype='float32', always_2d=True)  # (L, C)
    assert sr == sample_rate, f"Expected {sample_rate} Hz, got {sr} at {path}"
    ch = channel if wav.shape[1] > channel else 0
    return wav[:, ch][np.newaxis, :]  # (1, L)


def _fit_length(wav: np.ndarray, length: Optional[int], rng: np.random.Generator) -> np.ndarray:
    """Random-crop or zero-pad (1, L) -> (1, length). length=None keeps original length."""
    L = wav.shape[1]
    if length is None or L == length:
        return wav
    if L > length:
        start = int(rng.integers(0, L - length + 1))
        return wav[:, start:start + length]
    pad = length - L
    left = int(rng.integers(0, pad + 1))
    return np.pad(wav, ((0, 0), (left, pad - left)))


def _scale_to_snr(ref: np.ndarray, sig: np.ndarray, snr_db: float, eps: float = 1e-8) -> np.ndarray:
    """Scale `sig` so that power(ref) / power(scaled sig) == 10**(snr_db / 10)."""
    p_ref = float(np.mean(ref ** 2)) + eps
    p_sig = float(np.mean(sig ** 2)) + eps
    scale = np.sqrt(p_ref / (p_sig * (10.0 ** (snr_db / 10.0))))
    return sig * scale


class OnTheFlyMixDataset(data.Dataset):
    def __init__(
        self,
        librispeech_root: str,
        wham_noise_root: Optional[str] = None,
        subset: Union[str, List[str]] = 'train-clean-100',
        noise_subset: str = 'tr',
        sample_rate: int = 16000,
        num_speakers: Union[int, List[int]] = 2,
        num_speakers_prob: Optional[List[float]] = None,
        k_max: Optional[int] = None,
        seg_len: Union[float, Tuple[float, float]] = 3.0,
        enroll_len: float = 3.0,
        sir_range: Tuple[float, float] = (-5.0, 5.0),
        add_noise_prob: float = 0.8,
        noise_snr_range: Tuple[float, float] = (-5.0, 10.0),
        num_per_epoch: int = 10000,
        mode: str = 'train',
        seed: int = 0,
        scale_range: Tuple[float, float] = (0.5, 0.9),
        batch_size_hint: int = 1,
        world_size: int = 1,
        batch_level_n_active: bool = False,
    ):
        """
        Args:
            librispeech_root: Path containing subset dirs (train-clean-100, dev-clean, ...).
            wham_noise_root: Path containing tr/cv/tt. None disables noise.
            subset: One subset or a list of subsets to pool together.
            noise_subset: WHAM! split to draw noise from ('tr' for train, 'cv' for valid).
            sample_rate: 16000 (LibriSpeech / WHAM! native).
            num_speakers: Active speaker count(s) per mixture.
                int    -> fixed count.
                [a,b,..] -> per-item random count drawn from this list.
                n = 1 is allowed (degenerates to enhancement: target + noise).
            num_speakers_prob: Sampling weights matching `num_speakers` when it
                is a list (normalized internally). None -> uniform.
            k_max: Number of source slots in the returned tensor; slots beyond
                the active count are exact-zero waveforms (silence targets).
                None -> max(num_speakers). Must be >= max(num_speakers).
            seg_len: Mixture & source length in seconds.
                float  -> fixed length; 0 means full target length (variable;
                          needs batch_size=1 or a custom collate_fn).
                (a, b) -> batch-level random length, uniform in [a, b] seconds.
                          Requires shuffle-free loading (see module docstring)
                          and correct batch_size_hint / world_size.
            enroll_len: Enrollment length in seconds (fixed). 0 -> full length.
            sir_range: (min, max) dB; per-interferer SIR relative to the target.
            add_noise_prob: Probability of adding WHAM! noise to a mixture.
            noise_snr_range: (min, max) dB; noise SNR relative to the speech mixture.
            num_per_epoch: Number of items per epoch (== __len__).
            mode: 'train' (random) or anything else (deterministic per index).
            seed: Base seed for deterministic (valid/test) item sampling AND for
                the per-epoch length table (train included, so DDP ranks agree).
            scale_range: (min, max) target peak for random-scale normalization.
            batch_size_hint: MUST equal the DataLoader's batch_size when seg_len
                is a range. Used to map item index -> batch slot.
            world_size: Number of DDP ranks (1 for single GPU). With
                DistributedSampler(shuffle=False), one global batch spans
                batch_size * world_size consecutive indices.
            batch_level_n_active: If True, draw the active count ONCE per batch
                slot (same slot mapping and shuffle-free requirement as the
                seg_len range; needs correct batch_size_hint / world_size), so
                an SS batch with known count can use exactly n mixture copies.
                False -> per-item draw.
        """
        super().__init__()
        self.sample_rate = sample_rate
        self.enroll_samples = int(enroll_len * sample_rate) if enroll_len and enroll_len > 0 else None
        self.sir_range = tuple(sir_range)
        self.add_noise_prob = add_noise_prob
        self.noise_snr_range = tuple(noise_snr_range)
        self.num_per_epoch = num_per_epoch
        self.mode = mode
        self.seed = seed
        self.scale_range = tuple(scale_range)

        # ---- active speaker count: fixed or per-item random ----
        # duck-typed: also matches OmegaConf ListConfig from YAML `[2, 3, 4]`
        if hasattr(num_speakers, '__len__') and not isinstance(num_speakers, str):
            choices = [int(n) for n in num_speakers]
        else:
            choices = [int(num_speakers)]
        assert choices and all(n >= 1 for n in choices), \
            f"num_speakers entries must be >= 1, got {choices}"

        if num_speakers_prob is None:
            probs = np.full(len(choices), 1.0 / len(choices))
        else:
            probs = np.asarray([float(p) for p in num_speakers_prob], dtype=np.float64)
            assert len(probs) == len(choices), \
                f"num_speakers_prob has {len(probs)} entries for {len(choices)} counts"
            assert np.all(probs >= 0) and probs.sum() > 0, f"Invalid num_speakers_prob: {probs}"
            probs = probs / probs.sum()

        self.spk_count_choices = choices
        self.spk_count_probs = probs
        self.batch_level_n_active = bool(batch_level_n_active)
        self._slot_n_active: Optional[np.ndarray] = None
        self.k_max = int(k_max) if k_max is not None else max(choices)
        assert self.k_max >= max(choices), \
            f"k_max={self.k_max} < max active count {max(choices)}"

        # ---- segment length: fixed or batch-level random ----
        # duck-typed: also matches OmegaConf ListConfig from YAML `[4.0, 10.0]`
        is_range = hasattr(seg_len, '__len__') and not isinstance(seg_len, str)
        if is_range:
            assert len(seg_len) == 2, f"seg_len range must have 2 elements, got {seg_len}"
            lo, hi = float(seg_len[0]), float(seg_len[1])
            assert 0 < lo <= hi, f"Invalid seg_len range: {seg_len}"
            self.seg_len_range: Optional[Tuple[float, float]] = (lo, hi)
            self.seg_samples: Optional[int] = None
        else:
            seg_len = float(seg_len)
            self.seg_len_range = None
            self.seg_samples = int(seg_len * sample_rate) if seg_len > 0 else None
        # batch-slot size, used by the seg_len range and batch_level_n_active
        self.samples_per_slot = int(batch_size_hint) * int(world_size)
        assert self.samples_per_slot >= 1, "batch_size_hint * world_size must be >= 1"
        self._epoch_counter = 0
        self._slot_lengths: Optional[np.ndarray] = None

        subsets = [subset] if isinstance(subset, str) else list(subset)

        # ---- scan LibriSpeech -> spk2utt ----
        spk2utt = defaultdict(list)
        root = Path(librispeech_root)
        for sub in subsets:
            sub_dir = root / sub
            assert sub_dir.exists(), f"LibriSpeech subset not found: {sub_dir}"
            files = sorted(sub_dir.glob("*/*/*.flac"))
            assert files, f"No .flac found under {sub_dir}"
            for f in files:
                spk2utt[parse_spk_id(f.name)].append(str(f))
            print(f"[{mode}] {sub}: {len(files)} utterances")

        self.spk2utt = {s: sorted(set(u)) for s, u in spk2utt.items()}
        self.speakers = sorted(self.spk2utt.keys())
        # target speaker must have a *different* utterance available for enrollment
        self.target_speakers = [s for s in self.speakers if len(self.spk2utt[s]) >= 2]
        # flat pool of target anchors (speaker, utterance); sampled by sample_data_per_epoch
        self.target_utts = [(s, u) for s in self.target_speakers for u in self.spk2utt[s]]

        # the pool must cover the LARGEST possible active count
        assert len(self.speakers) >= max(choices), \
            f"Need >= {max(choices)} speakers, found {len(self.speakers)}"
        assert self.target_speakers, "No speaker has >= 2 utterances (needed for enrollment)."

        # ---- scan WHAM! noise ----
        self.noise_files: List[str] = []
        if wham_noise_root is not None:
            ndir = Path(wham_noise_root) / noise_subset
            assert ndir.exists(), f"WHAM noise dir not found: {ndir}"
            self.noise_files = sorted(str(p) for p in ndir.glob("*.wav"))
            assert self.noise_files, f"No .wav found under {ndir}"

        n_utt = sum(len(v) for v in self.spk2utt.values())
        seg_desc = (f"seg_len={self.seg_len_range}s (batch-level random, "
                    f"{self.samples_per_slot} samples/slot)"
                    if self.seg_len_range else "seg_len fixed")
        print(f"[{mode}] {len(self.speakers)} speakers "
              f"({len(self.target_speakers)} enroll-capable), {n_utt} utterances, "
              f"{len(self.noise_files)} noise clips, "
              f"num_speakers={choices} p={np.round(probs, 3).tolist()} k_max={self.k_max} "
              f"({'per batch' if self.batch_level_n_active else 'per item'}), "
              f"num_per_epoch={num_per_epoch}, {seg_desc}")

        self.sample_data_per_epoch(mode)

    def sample_data_per_epoch(self, mode: str = 'train'):
        """Compose this epoch's target anchors AND (if seg_len is a range) this
        epoch's per-batch-slot length table.

        Re-call between epochs in training. The length table is seeded by
        (seed, epoch counter) so every DDP rank builds the identical table.
        For non-train modes both the anchors and the table are fixed.
        """
        if mode != 'train':
            random.seed(0)
        self.samples = random.choices(self.target_utts, k=self.num_per_epoch)

        epoch = 0 if mode != 'train' else self._epoch_counter
        n_slots = (self.num_per_epoch + self.samples_per_slot - 1) // self.samples_per_slot
        if self.seg_len_range is not None:
            rng = np.random.default_rng(self.seed + 1_000_003 * epoch)
            lens_sec = rng.uniform(self.seg_len_range[0], self.seg_len_range[1], size=n_slots)
            self._slot_lengths = (lens_sec * self.sample_rate).astype(np.int64)
        if self.batch_level_n_active:
            # separate stream so the length table is unchanged by this option
            rng_n = np.random.default_rng([self.seed, epoch, 1])
            self._slot_n_active = rng_n.choice(self.spk_count_choices, size=n_slots,
                                               p=self.spk_count_probs).astype(np.int64)
        self._epoch_counter += 1

    def _seg_samples_for(self, idx: int) -> Optional[int]:
        if self.seg_len_range is None:
            return self.seg_samples
        return int(self._slot_lengths[idx // self.samples_per_slot])

    def __len__(self) -> int:
        return len(self.samples)

    def _pick_utt(self, spk: str, rng: np.random.Generator, exclude: Optional[str] = None) -> str:
        utts = self.spk2utt[spk]
        if exclude is not None and len(utts) > 1:
            utts = [u for u in utts if u != exclude]
        return utts[int(rng.integers(len(utts)))]

    def __getitem__(self, idx: int):
        # train -> fresh entropy (diverse); valid/test -> seeded per index (reproducible)
        rng = (np.random.default_rng() if self.mode == 'train'
               else np.random.default_rng(self.seed + idx))

        # target (speaker + utterance) is fixed by this epoch's composition
        tgt_spk, tgt_utt = self.samples[idx]
        seg_samples = self._seg_samples_for(idx)

        # --- draw this item's ACTIVE speaker count ---
        # (per item: the count does not affect tensor shapes, so unlike the
        #  segment length it needs no batch-level coordination)
        if self.batch_level_n_active:
            n_active = int(self._slot_n_active[idx // self.samples_per_slot])
        elif len(self.spk_count_choices) == 1:
            n_active = self.spk_count_choices[0]
        else:
            n_active = int(rng.choice(self.spk_count_choices, p=self.spk_count_probs))

        # --- interferers: (n_active - 1) distinct speakers different from the target ---
        others = [s for s in self.speakers if s != tgt_spk]
        sel = rng.choice(len(others), size=n_active - 1, replace=False)
        int_spks = [others[int(i)] for i in np.atleast_1d(sel)]

        # --- enrollment: a different utterance of the target speaker ---
        enroll_utt = self._pick_utt(tgt_spk, rng, exclude=tgt_utt)

        # --- read & crop target; this fixes the mixture length ---
        target = _fit_length(_read_audio(tgt_utt, self.sample_rate), seg_samples, rng)
        seg = target.shape[1]

        # --- overlay interferers at random SIR; keep the SCALED component as the
        #     clean reference for that speaker (this is what is actually in the mix) ---
        sources = [target]                  # sources[0] = target (enroll-capable)
        speech_mix = target.copy()
        sirs: List[float] = []
        for spk in int_spks:
            utt = self._pick_utt(spk, rng)
            inter = _fit_length(_read_audio(utt, self.sample_rate), seg, rng)
            sir = float(rng.uniform(*self.sir_range))
            inter_scaled = _scale_to_snr(target, inter, sir)
            speech_mix = speech_mix + inter_scaled
            sources.append(inter_scaled)
            sirs.append(round(sir, 2))

        # --- fill inactive slots with EXACT-ZERO waveforms ---
        # Zeros are transparent to the shared normalization below (0 * factor
        # = 0, contribute 0 to the joint peak) and give the teacher a
        # deterministic "silence semantics" target for inactive streams.
        for _ in range(self.k_max - n_active):
            sources.append(np.zeros_like(target))

        # --- optional WHAM! noise at random SNR (reference = speech mixture).
        #     Noise belongs to no source; it is residual all streams must remove. ---
        mixture = speech_mix
        noise_path: Optional[str] = None
        noise_snr: Optional[float] = None
        if self.noise_files and rng.random() < self.add_noise_prob:
            noise_path = self.noise_files[int(rng.integers(len(self.noise_files)))]
            noise = _fit_length(_read_audio(noise_path, self.sample_rate), seg, rng)
            noise_snr = float(rng.uniform(*self.noise_snr_range))
            mixture = speech_mix + _scale_to_snr(speech_mix, noise, noise_snr)

        # --- random-scale normalization (level robustness) ---
        # mixture & EVERY source share ONE factor: all SNR/SIR relations are
        # preserved and each source stays exactly the component inside the mixture.
        # The joint peak (over mixture and all sources) guarantees nothing clips.
        scale = float(rng.uniform(*self.scale_range))
        peak = max(float(np.max(np.abs(mixture))),
                   max(float(np.max(np.abs(s))) for s in sources))
        factor = scale / (peak + 1e-8)
        mixture = mixture * factor
        sources = [s * factor for s in sources]

        # --- enrollment: normalized with an INDEPENDENT scale, so its absolute level
        #     carries no information about the target's level ---
        enroll = _fit_length(_read_audio(enroll_utt, self.sample_rate), self.enroll_samples, rng)
        enroll_scale = float(rng.uniform(*self.scale_range))
        enroll = enroll * (enroll_scale / (float(np.max(np.abs(enroll))) + 1e-8))

        # (k_max, 1, L); sources[0] = target, sources[1:n_active] = interferers,
        # sources[n_active:] = zeros (silence targets)
        sources = np.stack(sources, axis=0)

        spk_ids = [tgt_spk] + int_spks
        info = {
            'id': f"{Path(tgt_utt).stem}_x{n_active}",
            'n_active': n_active,
            'tgt_spk': tgt_spk,
            'spk_ids': ",".join(spk_ids),
            'tgt_path': tgt_utt,
            'enroll_path': enroll_utt,
            'int_spks': ",".join(int_spks),
            'sir_db': ",".join(map(str, sirs)),
            'noise_path': noise_path or "",
            'noise_snr_db': -1.0 if noise_snr is None else round(noise_snr, 2),
            'mix_scale': round(scale, 3),
            'enroll_scale': round(enroll_scale, 3),
            'seg_samples': seg,
        }
        return (mixture.astype(np.float32),
                sources.astype(np.float32),
                enroll.astype(np.float32),
                info)
