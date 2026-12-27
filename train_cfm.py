# Copyright (c) 2025 Xiaobin-Rong.
# Adapted under the MIT license.
# Source: https://github.com/Xiaobin-Rong/SEtrain, through
#         https://github.com/cisco-open/pase (stupase/train/train_flow.py)

"""Stage 2: train the flow-matching (CFM) decoder on the frozen CoReSep encoder.

The CFM generates the mel spectrogram of ONE speaker, conditioned on the mixture
and on that speaker's encoder stream, so it does not depend on the speaker count
and needs no PIT itself. Only the stream-source pairing has to be resolved:

  - TSE (probability p_tse): the single stream belongs to sources[:, 0].
  - SS : K-way PIT in WavLM layer-24 space against a frozen teacher, the same
         rule the encoder was trained with. K follows p_ss_known_k as in stage 1.

All (mixture, stream, source) pairs of a batch are flattened into one CFM batch.
Pairs of inactive (silent) sources are dropped, so the effective batch size is
the total number of active speakers and varies per step.
"""
import os
import torch
import shutil
import random
import argparse
import numpy as np
import torch.distributed as dist
import soundfile as sf
from datetime import datetime
from tqdm import tqdm
from glob import glob
from pathlib import Path
from omegaconf import OmegaConf
from torch.utils.tensorboard import SummaryWriter
from utils.distributed_utils import reduce_value

from loaders.dataloader import OnTheFlyMixDataset
from models.flow.cfm import CFM
from models.wavlm.coresep_encoder import CoReSepEncoder, pit_best_perm
from models.wavlm.feature_extractor import WavLMFeature
from models.vocoder.vocos.vocoder import VocosVocoder
from utils.checkpoint import read_state_dict
from utils.scheduler import LinearWarmupCosineAnnealingLR as WarmupLR


seed = 34
random.seed(seed)
os.environ['PYTHONHASHSEED'] = str(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)


def run(rank, config, args):
    if args.world_size > 1:
        os.environ['MASTER_ADDR'] = 'localhost'
        os.environ['MASTER_PORT'] = str(args.port)
        dist.init_process_group("nccl", rank=rank, world_size=args.world_size)
        torch.cuda.set_device(rank)
        dist.barrier()

    args.rank = rank
    args.device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    # shuffle MUST stay False: the segment length of a batch is looked up by index
    # (the epoch composition is already random, see loaders/dataloader.py)
    train_dataset = OnTheFlyMixDataset(**config['train_dataset'],
                                       batch_size_hint=config['train_dataloader']['batch_size'],
                                       world_size=args.world_size)
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=False) if args.world_size > 1 else None
    train_dataloader = torch.utils.data.DataLoader(dataset=train_dataset,
                                                    sampler=train_sampler,
                                                    **config['train_dataloader'],
                                                    shuffle=False)

    validation_dataset = OnTheFlyMixDataset(**config['validation_dataset'])
    validation_sampler = torch.utils.data.distributed.DistributedSampler(validation_dataset) if args.world_size > 1 else None
    validation_dataloader = torch.utils.data.DataLoader(dataset=validation_dataset,
                                                        sampler=validation_sampler,
                                                        **config['validation_dataloader'],
                                                        shuffle=False)

    # frozen encoder from stage 1
    encoder = CoReSepEncoder(**config['encoder_config']).to(args.device)
    encoder.load_state_dict(read_state_dict(config['encoder_ckpt']))
    print(f"[Encoder] Loaded {config['encoder_ckpt']} (n_streams={encoder.n_streams})")
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    # frozen teacher (original WavLM), only used for the SS pairing
    teacher = WavLMFeature(**config['teacher_config']).to(args.device)

    vocoder = VocosVocoder.from_pretrained(**config['vocoder_config']).to(args.device)
    model = CFM(**OmegaConf.to_container(config['cfm_config'], resolve=True)).to(args.device)

    # optional warm start
    cfm_ckpt = config.get('cfm_ckpt', None)
    if cfm_ckpt:
        model.load_state_dict(read_state_dict(cfm_ckpt))
        print(f"[CFM] warm-started from {cfm_ckpt}")

    if args.world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=False)

    optimizer = torch.optim.AdamW(params=model.parameters(), lr=config['optimizer']['lr'], betas=(0.8, 0.99), weight_decay=0.01)
    scheduler = WarmupLR(optimizer, **config['scheduler'])

    trainer = Trainer(config=config, model=[encoder, teacher, model, vocoder],
                      optimizer=optimizer, scheduler=scheduler,
                      train_dataloader=train_dataloader, validation_dataloader=validation_dataloader,
                      train_sampler=train_sampler, args=args)

    trainer.train()

    if args.world_size > 1:
        dist.destroy_process_group()


class Trainer:
    def __init__(self, config, model, optimizer, scheduler,
                 train_dataloader, validation_dataloader, train_sampler, args):
        self.config = config
        self.encoder = model[0]
        self.teacher = model[1]
        self.model = model[2]
        self.vocoder = model[3]
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.train_dataloader = train_dataloader
        self.validation_dataloader = validation_dataloader

        self.train_sampler = train_sampler
        self.rank = args.rank
        self.device = args.device
        self.world_size = args.world_size

        self.default_fs = config['samplerate']

        # stream count == encoder n_streams == dataloader k_max
        self.n_streams = int(config['encoder_config']['n_streams'])

        # training configs
        self.sample_settings = config['sample_settings']

        self.trainer_config = config['trainer']
        self.epochs = self.trainer_config['epochs']
        self.save_checkpoint_interval = self.trainer_config['save_checkpoint_interval']
        self.clip_grad_norm_value = self.trainer_config['clip_grad_norm_value']
        self.resume = self.trainer_config['resume']

        # --- SS/TSE mode mixing (same convention as upstream WavLM training) ---
        # p_tse: probability a training batch conditions the CFM on TSE-mode
        # features (else SS-mode). Both modes will be used at inference time,
        # so the CFM should see both conditioning distributions.
        self.p_tse = float(self.trainer_config.get('p_tse', 0.5))

        # p_ss_known_k: probability an SS batch runs the encoder with
        # K = max(n_active) mixture copies instead of k_max. Use the same value
        # as in the encoder training, so the CFM sees the same mix of layouts.
        self.p_ss_known_k = float(self.trainer_config.get('p_ss_known_k', 0.0))

        if not self.resume:
            self.exp_path = self.trainer_config['exp_path'] + '_' + datetime.now().strftime("%Y-%m-%d-%Hh%Mm")
        else:
            self.exp_path = self.trainer_config['exp_path'] + '_' + self.trainer_config['resume_datetime']

        self.log_path = os.path.join(self.exp_path, 'logs')
        self.checkpoint_path = os.path.join(self.exp_path, 'checkpoints')
        self.sample_path = os.path.join(self.exp_path, 'val_samples')
        self.code_path = os.path.join(self.exp_path, 'codes')

        os.makedirs(self.log_path, exist_ok=True)
        os.makedirs(self.checkpoint_path, exist_ok=True)
        os.makedirs(self.sample_path, exist_ok=True)
        os.makedirs(self.code_path, exist_ok=True)

        # save the config
        if self.rank == 0:
            shutil.copy2(__file__, self.exp_path)
            shutil.copy2(args.config, Path(self.exp_path) / 'config.yaml')

            for file in Path(__file__).parent.iterdir():
                if file.is_file():
                    shutil.copy2(file, self.code_path)
            for d in ['configs', 'loaders', 'models', 'utils']:
                shutil.copytree(Path(__file__).parent / d, Path(self.code_path) / d, dirs_exist_ok=True)
            self.writer = SummaryWriter(self.log_path)

        self.start_epoch = 1
        self.best_score = 1e8

        if self.resume:
            self._resume_checkpoint()

    def _set_train_mode(self):
        self.model.train()
        # encoder / teacher stay frozen + eval permanently

    def _set_eval_mode(self):
        self.model.eval()

    def _core(self):
        """The underlying CFM module (unwrap DDP)."""
        return self.model.module if self.world_size > 1 else self.model

    def _save_checkpoint(self, epoch, score):
        model_dict = self.model.module.state_dict() if self.world_size > 1 else self.model.state_dict()
        state_dict = {'epoch': epoch,
                      'optimizer': self.optimizer.state_dict(),
                      'scheduler': self.scheduler.state_dict(),
                      'model': model_dict}

        torch.save(state_dict, os.path.join(self.checkpoint_path, f'model_{str(epoch).zfill(3)}.tar'))
        if score < self.best_score:
            self.state_dict_best = state_dict.copy()
            self.best_score = score

    def _del_checkpoint(self, epoch, score):
        if (epoch - 1) % self.save_checkpoint_interval != 0:
            prev_epoch = epoch - 1
            checkpoint_file = os.path.join(self.checkpoint_path, f'model_{str(prev_epoch).zfill(3)}.tar')

            if os.path.exists(checkpoint_file):
                try:
                    os.remove(checkpoint_file)
                    print(f"Deleted checkpoint: {checkpoint_file}")
                except Exception as e:
                    print(f"Failed to delete checkpoint {checkpoint_file}: {e}")

    def _resume_checkpoint(self):
        latest_checkpoints = sorted(glob(os.path.join(self.checkpoint_path, 'model_*.tar')))[-1]

        map_location = self.device
        checkpoint = torch.load(latest_checkpoints, map_location=map_location)

        self.start_epoch = checkpoint['epoch'] + 1
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.scheduler.load_state_dict(checkpoint['scheduler'])
        if self.rank == 0:
            print(self.scheduler.state_dict())
        if self.world_size > 1:
            self.model.module.load_state_dict(checkpoint['model'])
        else:
            self.model.load_state_dict(checkpoint['model'])

    # ------------------------------------------------------------------ #
    # SS/TSE helpers
    # ------------------------------------------------------------------ #
    def _sample_mode(self, epoch: int, step: int) -> str:
        """Deterministic per-(epoch, step) mode so all DDP ranks agree."""
        r = random.Random(epoch * 1_000_003 + step).random()
        return 'tse' if r < self.p_tse else 'ss'

    def _sample_ss_known_k(self, epoch: int, step: int) -> bool:
        """Deterministic per-(epoch, step); independent of the mode draw
        (second draw of the same stream, the first one is _sample_mode's)."""
        rng = random.Random(epoch * 1_000_003 + step)
        rng.random()
        return rng.random() < self.p_ss_known_k

    def _ss_n_copies(self, n_active, known_k: bool) -> int:
        """K for the SS encoder layout. known_k=False -> k_max.
        known_k=True -> max active count in the batch (== n for every item
        with a batch-level loader; otherwise an upper bound, and items with
        n < K keep K - n silence streams)."""
        if not known_k:
            return self.n_streams
        K = int(n_active.max())
        assert 1 <= K <= self.n_streams, (K, self.n_streams)
        return K

    def _n_active(self, info, B):
        """info['n_active'] -> (B,) long tensor on device. The k_max loader
        always provides it; anything else is a loader mismatch."""
        return torch.as_tensor(info['n_active'], device=self.device).long().view(B)

    @torch.no_grad()
    def _teacher_targets(self, sources):
        """sources: (B, k, 1, L) -> (B, k, T, D) teacher reps of every slot.

        Inactive slots are exact zeros, whose teacher output is the silence
        representation the encoder was trained with. They must stay in the PIT
        cost matrix even though their CFM pairs are dropped later.
        """
        B, k = sources.shape[0], sources.shape[1]
        assert 1 <= k <= self.n_streams, (k, self.n_streams)
        flat = sources.reshape(B * k, *sources.shape[2:])   # (B*k, 1, L)
        reps = self.teacher(flat)                           # (B*k, T, D)
        return reps.reshape(B, k, *reps.shape[1:])

    @staticmethod
    def _invert(perm):
        """(B, m) permutation 'stream i -> target perm[b, i]'
        -> (B, m) inverse 'target j -> stream inv[b, j]'."""
        B, m = perm.shape
        ar = torch.arange(m, device=perm.device).expand(B, m)
        inv = torch.empty_like(perm)
        inv.scatter_(1, perm, ar)
        return inv

    @torch.no_grad()
    def _align_streams(self, streams, tgts):
        """Reorder the K SS streams into SOURCE order (full K-way PIT,
        identical to the encoder training objective).

        Args:
            streams: (B, K, T, D) encoder outputs
            tgts:    (B, K, T', D) teacher reps of sources[:, :K]
        Returns:
            (B, K, T, D) where [:, j] is the stream paired with sources[:, j]
        """
        B = streams.shape[0]
        rows = torch.arange(B, device=streams.device)[:, None]
        idx = self._invert(pit_best_perm(streams, tgts))              # (B, K)
        return streams[rows, idx]

    @torch.no_grad()
    def _build_cfm_batch(self, mixture, sources, enroll, n_active, mode, n_copies=None):
        """Encode the mixture and assemble the flattened CFM batch.

        The CFM loss needs NO PIT: each (mixture, sem_j, source_j) triple is
        an independent conditional-generation example once the pairing is
        fixed. Only the pairing is resolved here.

        Args:
            mixture:  (B, 1, L)   sources: (B, k_max, 1, L)   enroll: (B, 1, L')
            n_active: (B,) long, number of real speakers per mixture
            mode:     'tse' | 'ss'
            n_copies: SS only — K mixture copies (None -> k_max)
        Returns:
            target:   (N, L)     clean waveforms of the kept pairs
            mixture_: (N, L)     mixture repeated per kept pair
            feat:     (N, T, D)  aligned conditioning features
            aux:      dict:
                'feats'  (B, S, T, D) source-ordered streams (for val sampling)
                         S = 1 (TSE) or K (SS)
                'active' (B, S) bool
                'keep'   (B, S) bool
                'K'      int, number of mixture copies (1 for TSE)
            N = keep.sum(); pairs are flattened SOURCE-MAJOR, i.e. the kept
            subset of [ (j=0, b=0..B-1), (j=1, b=0..B-1), ... ].
        """
        B, k_max = sources.shape[0], sources.shape[1]
        assert k_max == self.n_streams, (k_max, self.n_streams)

        if mode == 'tse':
            # the single stream pairs with sources[:, 0]
            streams = self.encoder(mixture, enroll)
            feats = streams[0][:, None]                             # (B, 1, T, D)
            src = sources[:, :1].squeeze(2)                         # (B, 1, L)
            active = torch.ones(B, 1, dtype=torch.bool, device=self.device)
            keep = active
            S, K = 1, 1
        else:
            K = self.n_streams if n_copies is None else int(n_copies)
            # dropped slots must be exact-zero (inactive) for every item
            assert K == k_max or sources[:, K:].abs().amax().item() == 0, \
                f"sources[:, {K}:] contains active speech"
            streams = self.encoder(mixture, n_copies=K)             # K x (B, T, D)
            streams = torch.stack(list(streams), dim=1)             # (B, K, T, D)
            tgts = self._teacher_targets(sources[:, :K])            # (B, K, T', D)
            feats = self._align_streams(streams, tgts)              # (B, K, T, D)
            src = sources[:, :K].squeeze(2)                         # (B, K, L)

            active = torch.arange(K, device=self.device)[None, :] < n_active[:, None]  # (B, K)
            keep = active
            S = K

        # flatten source-major: (B, S, ...) -> (S*B, ...)
        mix = mixture.squeeze(1)                                    # (B, L)
        sel = keep.t().reshape(-1)                                  # (S*B,)
        assert bool(sel.any()), "empty CFM batch (no active source slots)"

        target = src.transpose(0, 1).reshape(S * B, -1)[sel]
        mixture_ = mix[None].expand(S, B, -1).reshape(S * B, -1)[sel]
        feat = feats.transpose(0, 1).reshape(S * B, *feats.shape[2:])[sel]

        aux = {'feats': feats, 'active': active, 'keep': keep, 'K': K}
        return target, mixture_, feat, aux

    # ------------------------------------------------------------------ #
    # train / validation
    # ------------------------------------------------------------------ #
    def _train_epoch(self, epoch):
        total_loss = 0.0
        mode_loss = {'tse': 0.0, 'ss': 0.0, 'ss_known': 0.0}
        mode_cnt = {'tse': 0, 'ss': 0, 'ss_known': 0}

        self.train_dataloader.dataset.sample_data_per_epoch()
        self.train_bar = tqdm(self.train_dataloader, ncols=120)

        for step, (mixture, sources, enroll, info) in enumerate(self.train_bar, 1):
            mixture = mixture.to(self.device)   # (B, 1, L)
            sources = sources.to(self.device)   # (B, k, 1, L)
            enroll = enroll.to(self.device)     # (B, 1, L')
            n_active = self._n_active(info, mixture.shape[0])

            mode = self._sample_mode(epoch, step)
            n_copies = None
            if mode == 'ss':
                n_copies = self._ss_n_copies(n_active, self._sample_ss_known_k(epoch, step))
            target, mixture_, feat, _ = self._build_cfm_batch(
                mixture, sources, enroll, n_active, mode, n_copies)

            loss, cond, pred = self.model(target, mixture_, feat)

            if self.world_size > 1:
                loss = reduce_value(loss)

            log_key = 'ss_known' if (mode == 'ss' and n_copies < self.n_streams) else mode
            total_loss += loss.item()
            mode_loss[log_key] += loss.item()
            mode_cnt[log_key] += 1

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad_norm_value)
            self.optimizer.step()

            self.scheduler.step()

            self.train_bar.desc = '   train[{}/{}][{}]'.format(
                epoch, self.epochs, datetime.now().strftime("%Y-%m-%d-%H:%M"))

            tse_m = mode_loss['tse'] / max(mode_cnt['tse'], 1)
            ss_m = mode_loss['ss'] / max(mode_cnt['ss'], 1)
            ssk_m = mode_loss['ss_known'] / max(mode_cnt['ss_known'], 1)
            self.train_bar.postfix = 'loss={:.2f} tse={:.2f} ss={:.2f} ssk={:.2f}'.format(
                total_loss / step, tse_m, ss_m, ssk_m)

        # wait for all processes
        if self.world_size > 1 and (self.device != torch.device("cpu")):
            torch.cuda.synchronize(self.device)

        if self.rank == 0:
            self.writer.add_scalars('lr', {'lr': self.optimizer.param_groups[0]['lr']}, epoch)
            self.writer.add_scalars('train_loss', {'loss': total_loss / step}, epoch)
            self.writer.add_scalars('train_loss_by_mode', {
                'tse': mode_loss['tse'] / max(mode_cnt['tse'], 1),
                'ss': mode_loss['ss'] / max(mode_cnt['ss'], 1),
                'ss_known': mode_loss['ss_known'] / max(mode_cnt['ss_known'], 1),
            }, epoch)

    @torch.no_grad()
    def _validation_epoch(self, epoch):
        total_loss = 0.0
        total_tse = 0.0
        total_ss = 0.0
        total_ssk = 0.0
        self.validation_bar = tqdm(self.validation_dataloader, ncols=120)

        for step, (mixture, sources, enroll, info) in enumerate(self.validation_bar, 1):
            mixture = mixture.to(self.device)   # (B, 1, L)
            sources = sources.to(self.device)   # (B, k, 1, L)
            enroll = enroll.to(self.device)     # (B, 1, L')
            n_active = self._n_active(info, mixture.shape[0])

            # evaluate BOTH modes on every validation batch (comparable curves)
            tse_t, tse_m, tse_f, tse_aux = self._build_cfm_batch(
                mixture, sources, enroll, n_active, 'tse')
            tse_loss, _, _ = self.model(tse_t, tse_m, tse_f)

            ss_t, ss_m, ss_f, ss_aux = self._build_cfm_batch(
                mixture, sources, enroll, n_active, 'ss')             # K = k_max
            ss_loss, _, _ = self.model(ss_t, ss_m, ss_f)

            # SS with known count (K = max n_active); monitored, not in `loss`
            K_known = self._ss_n_copies(n_active, known_k=True)
            if K_known < self.n_streams:
                ssk_t, ssk_m, ssk_f, _ = self._build_cfm_batch(
                    mixture, sources, enroll, n_active, 'ss', K_known)
                ssk_loss, _, _ = self.model(ssk_t, ssk_m, ssk_f)
            else:
                ssk_loss = ss_loss.clone()  # identical layout; clone: reduce_value may be in-place

            loss = tse_loss + ss_loss

            if self.world_size > 1:
                tse_loss = reduce_value(tse_loss)
                ss_loss = reduce_value(ss_loss)
                ssk_loss = reduce_value(ssk_loss)
                loss = reduce_value(loss)

            total_loss += loss.item()
            total_tse += tse_loss.item()
            total_ss += ss_loss.item()
            total_ssk += ssk_loss.item()

            if self.rank == 0 and (epoch < self.start_epoch + 10 or epoch % 10 == 0) and step <= 10:
                core = self._core()
                k = self.n_streams
                n_act = int(n_active[0])
                mix_1 = mixture[:1].squeeze(1)          # (1, L)
                tag = str(epoch).zfill(3)

                def gen(feat):
                    enhanced, _ = core.sample(
                        cond=mix_1, cond_noisy=mix_1, text=feat,
                        no_ref_audio=True, vocoder=self.vocoder,
                        **self.sample_settings)
                    return enhanced.cpu().squeeze().numpy()

                samples = {
                    'mixture': mix_1.cpu().squeeze().numpy(),
                    'enroll': enroll[0].cpu().squeeze().numpy(),
                    # TSE: the enrolled-target stream (the main deliverable)
                    f'tse_tgt_epoch{tag}': gen(tse_aux['feats'][0:1, 0]),
                }
                # SS: every active source in SOURCE order, plus ONE silence
                # slot (the CFM is not trained on silence; for listening only).
                for j in range(min(n_act + 1, k)):
                    name = f's{j}' if j < n_act else f's{j}_sil'
                    src_j = sources[:1, j].squeeze(1)   # (1, L)
                    samples[f'{name}_gt'] = src_j.cpu().squeeze().numpy()
                    if j < n_act:
                        # vocoder ceiling; skipped for zero slots, whose mel
                        # sits on the front-end floor and is not informative
                        samples[f'{name}_recon'] = \
                            self.vocoder(core.mel_spec(src_j)).cpu().squeeze().numpy()
                    samples[f'ss_{name}_epoch{tag}'] = gen(ss_aux['feats'][0:1, j])

                uid = f"{step}"
                for name, wav in samples.items():
                    if '_recon' in name or name.startswith(('tse_', 'ss_')):
                        wav = wav / (np.max(np.abs(wav)) + 1e-8) * 0.9
                    sf.write(os.path.join(self.sample_path, '{}_{}.wav'.format(uid, name)),
                             wav, self.default_fs)

            self.validation_bar.desc = 'validate[{}/{}][{}]'.format(
                epoch, self.epochs, datetime.now().strftime("%Y-%m-%d-%H:%M"))

            self.validation_bar.postfix = 'loss={:.2f} tse={:.2f} ss={:.2f} ssk={:.2f}'.format(
                total_loss / step, total_tse / step, total_ss / step, total_ssk / step)

        # wait for all processes
        if (self.world_size > 1) and (self.device != torch.device("cpu")):
            torch.cuda.synchronize(self.device)

        if self.rank == 0:
            self.writer.add_scalars('val_loss', {'loss': total_loss / step}, epoch)
            self.writer.add_scalars('val_loss_by_mode', {
                'tse': total_tse / step,
                'ss': total_ss / step,
                'ss_known': total_ssk / step,
            }, epoch)

        return total_loss / step

    def train(self):
        if self.resume:
            self._resume_checkpoint()

        self._set_eval_mode()
        _ = self._validation_epoch(self.start_epoch)

        for epoch in range(self.start_epoch, self.epochs + 1):
            if self.train_sampler is not None:
                self.train_sampler.set_epoch(epoch)

            self._set_train_mode()
            self._train_epoch(epoch)

            self._set_eval_mode()
            valid_loss = self._validation_epoch(epoch)
            torch.cuda.empty_cache()

            if self.rank == 0:
                self._save_checkpoint(epoch, valid_loss)
                self._del_checkpoint(epoch, valid_loss)

        if self.rank == 0:
            torch.save(self.state_dict_best,
                    os.path.join(self.checkpoint_path,
                    'best_model_{}.tar'.format(str(self.state_dict_best['epoch']).zfill(3))))

            print('------------Training for {} epochs has done!------------'.format(self.epochs))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-C', '--config', default='configs/train_cfm.yaml')
    parser.add_argument('-D', '--device', default='0', help='Comma-separated GPU indices, e.g. 0,1,2,3')
    parser.add_argument('-P', '--port', default=12350, type=int, help='Master port for multi-GPU training')

    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    args.world_size = len(args.device.split(','))
    config = OmegaConf.load(args.config)

    if args.world_size > 1:
        torch.multiprocessing.spawn(
            run, args=(config, args,), nprocs=args.world_size, join=True)
    else:
        run(0, config, args)
