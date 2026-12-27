# Copyright 2025 Cisco Systems, Inc. and its affiliates
# Adapted under Apache-2.0
# Source: https://github.com/cisco-open/pase/blob/main/train/train_wavlm.py

"""Stage 1: train the CoReSep encoder on speech separation (SS) and target
speaker extraction (TSE) jointly.

A WavLM student sees the mixture and regresses the layer-24 representations a
frozen WavLM teacher extracts from the clean sources. Every step runs ONE task,
drawn deterministically from (epoch, step) so that all DDP ranks agree:

  - TSE (probability p_tse)
        encoder([enroll | mixture]) -> 1 stream
        loss = MSE(stream, teacher(target))
  - SS
        encoder([mixture | ... | mixture]) -> K streams
        loss = K-way PIT-MSE against teacher(sources[:K])
        K = number of speakers in the batch with probability p_ss_known_k,
        otherwise K = k_max, where surplus streams learn teacher(silence).

The dataloader returns (mixture, sources, enroll, info); sources has shape
(B, k_max, 1, L) with sources[:, 0] = target, sources[:, 1:n] = interferers and
sources[:, n:] = zeros. info['n_active'] holds n.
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
from torch.utils.tensorboard import SummaryWriter
from utils.distributed_utils import reduce_value

from loaders.dataloader import OnTheFlyMixDataset
from models.wavlm.coresep_encoder import CoReSepEncoder, pit_best_perm, pit_loss
from models.wavlm.feature_extractor import WavLMFeature
from models.vocoder.vocos.vocoder import VocosVocoder
from utils.checkpoint import read_state_dict
from utils.scheduler import LinearWarmupCosineAnnealingLR as WarmupLR


seed = 42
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

    # optional, only used to write validation samples
    vocoder = None
    if config['vocoder_config']['model_ckpt']:
        vocoder = VocosVocoder.from_pretrained(**config['vocoder_config']).to(args.device).eval()

    teacher = WavLMFeature(**config['teacher_config']).to(args.device)
    model = CoReSepEncoder(**config['student_config']).to(args.device)

    # optional warm start; checkpoints trained with any k_max are compatible
    student_ckpt = config.get('student_ckpt', None)
    if student_ckpt:
        model.load_state_dict(read_state_dict(student_ckpt))
        print(f"[Encoder] warm-started from {student_ckpt}")

    if args.world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank], find_unused_parameters=True)

    optimizer = torch.optim.AdamW(params=model.parameters(), lr=config['optimizer']['lr'], betas=(0.8, 0.99), weight_decay=0.01)
    scheduler = WarmupLR(optimizer, **config['scheduler'])

    trainer = Trainer(config=config, model=[model, teacher, vocoder],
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
        self.model = model[0]
        self.teacher = model[1]
        self.vocoder = model[2]
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.train_dataloader = train_dataloader
        self.validation_dataloader = validation_dataloader

        self.train_sampler = train_sampler
        self.rank = args.rank
        self.device = args.device
        self.world_size = args.world_size

        self.default_fs = config['samplerate']

        # stream count == dataloader k_max
        self.n_streams = int(config['student_config']['n_streams'])

        # training config
        self.trainer_config = config['trainer']
        self.epochs = self.trainer_config['epochs']
        self.save_checkpoint_interval = self.trainer_config['save_checkpoint_interval']
        self.clip_grad_norm_value = self.trainer_config['clip_grad_norm_value']
        self.resume = self.trainer_config['resume']

        # --- SS/TSE mode mixing ---
        # p_tse: probability a training batch runs in TSE mode (else SS).
        self.p_tse = float(self.trainer_config.get('p_tse', 0.5))
        # p_ss_known_k: probability an SS batch uses K = max(n_active) copies
        # instead of k_max.
        self.p_ss_known_k = float(self.trainer_config.get('p_ss_known_k', 0.5))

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

    def _set_eval_mode(self):
        self.model.eval()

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
    # helpers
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

    def _ss_n_copies(self, info, known_k: bool) -> int:
        """K for the SS input layout. known_k=False -> k_max.
        known_k=True -> max active count in the batch (== n for every item
        when the dataloader draws n per batch; otherwise an upper bound, and
        items with n < K keep K - n silence streams)."""
        if not known_k:
            return self.n_streams
        K = int(info['n_active'].max())
        assert 1 <= K <= self.n_streams, (K, self.n_streams)
        return K

    @staticmethod
    def _mse(x, y):
        """MSE over (B, T, D) that truncates to the common T. Student and
        teacher frame counts can differ by 1 (different pad() conventions);
        nn.MSELoss would raise on that mismatch, so truncate defensively."""
        T = min(x.shape[1], y.shape[1])
        return ((x[:, :T] - y[:, :T]) ** 2).mean()

    def _teacher_targets(self, sources):
        """sources: (B, k, 1, L) -> teacher reps of all k source slots,
        stacked (B, k, T, D).

        Inactive slots are exact zeros, so their teacher output is the silence
        representation the surplus streams are supervised toward.
        """
        B, k = sources.shape[0], sources.shape[1]
        assert 1 <= k <= self.n_streams, (k, self.n_streams)
        with torch.no_grad():
            flat = sources.reshape(B * k, *sources.shape[2:])  # (B*k, 1, L)
            reps = self.teacher(flat)                          # (B*k, T, D)
        return reps.reshape(B, k, *reps.shape[1:])             # (B, k, T, D)

    def _tse_loss(self, streams, tgts):
        """TSE: the single stream is the enrolled speaker, sources[:, 0]."""
        return self._mse(streams[0], tgts[:, 0])

    def _ss_loss(self, streams, tgts):
        """SS: K-way PIT over all streams."""
        return pit_loss(streams, tgts)

    def _compute_loss(self, mixture, sources, enroll, mode, n_copies=None):
        """Run one mode through model + teacher and return its scalar loss.
        n_copies: K for SS (None -> k_max); ignored for TSE."""
        assert sources.shape[1] == self.n_streams, (sources.shape[1], self.n_streams)

        if mode == 'tse':
            tgts = self._teacher_targets(sources[:, :1])  # (B, 1, T, D)
            streams = self.model(mixture, enroll)         # 1-tuple
            loss = self._tse_loss(streams, tgts)
        else:  # ss
            K = self.n_streams if n_copies is None else n_copies
            # dropped slots must be exact-zero (inactive) for every item
            assert K == self.n_streams or sources[:, K:].abs().amax().item() == 0, \
                f"sources[:, {K}:] contains active speech"
            tgts = self._teacher_targets(sources[:, :K])  # (B, K, T, D)
            streams = self.model(mixture, n_copies=K)     # tuple of K
            loss = self._ss_loss(streams, tgts)
        return loss

    def _recon(self, feat_btd):
        """feat (1, T, D) -> waveform (L,) numpy via the vocoder."""
        wav = self.vocoder(feat_btd.transpose(1, 2))  # (1, L)
        return wav.cpu().squeeze().numpy()

    # ------------------------------------------------------------------ #
    # train / validation
    # ------------------------------------------------------------------ #
    def _train_epoch(self, epoch):
        total_loss = 0.0
        # per-mode running stats (for logging)
        mode_loss = {'tse': 0.0, 'ss': 0.0, 'ss_known': 0.0}
        mode_cnt = {'tse': 0, 'ss': 0, 'ss_known': 0}

        self.train_dataloader.dataset.sample_data_per_epoch()
        self.train_bar = tqdm(self.train_dataloader, ncols=120)

        for step, (mixture, sources, enroll, info) in enumerate(self.train_bar, 1):
            mixture = mixture.to(self.device)     # (B, 1, L)
            sources = sources.to(self.device)     # (B, k, 1, L)
            enroll = enroll.to(self.device)       # (B, 1, L')

            mode = self._sample_mode(epoch, step)
            n_copies = None
            if mode == 'ss':
                n_copies = self._ss_n_copies(info, self._sample_ss_known_k(epoch, step))
            loss = self._compute_loss(mixture, sources, enroll, mode, n_copies)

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
            self.train_bar.postfix = 'loss={:.4f} tse={:.4f} ss={:.4f} ssk={:.4f}'.format(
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
            mixture = mixture.to(self.device)     # (B, 1, L)
            sources = sources.to(self.device)     # (B, k, 1, L)
            enroll = enroll.to(self.device)       # (B, 1, L')

            tgts = self._teacher_targets(sources)  # (B, k, T, D)

            # --- TSE ---
            tse_streams = self.model(mixture, enroll)
            tse_loss = self._tse_loss(tse_streams, tgts)

            # --- SS ---
            ss_streams = self.model(mixture)
            ss_loss = self._ss_loss(ss_streams, tgts)

            # --- SS, known count (K = max n_active); monitored, not in `loss` ---
            K_known = self._ss_n_copies(info, known_k=True)
            if K_known < self.n_streams:
                ssk_streams = self.model(mixture, n_copies=K_known)
                ssk_loss = self._ss_loss(ssk_streams, tgts[:, :K_known])
            else:
                ssk_loss = ss_loss.clone()  # identical layout/targets; clone: reduce_value may be in-place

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

            if self.vocoder is not None and self.rank == 0 and (epoch < self.start_epoch + 10 or epoch % 10 == 0) and step <= 10:
                uid = info['id'][0]
                n_active = int(info['n_active'][0])
                k = self.n_streams

                # align SS streams to source order for sample 0 via PIT perm
                perm0 = pit_best_perm(ss_streams, tgts)[0]  # (k,) stream i -> source perm0[i]
                inv = torch.empty_like(perm0)
                inv[perm0] = torch.arange(k, device=perm0.device)  # source j -> stream inv[j]

                samples = {
                    'mixture': mixture[0].cpu().squeeze().numpy(),
                    'enroll': enroll[0].cpu().squeeze().numpy(),
                    # TSE: enrolled-target extraction (the main deliverable)
                    'tse_tgt_epoch{}'.format(str(epoch).zfill(3)): self._recon(tse_streams[0][:1]),
                }
                # per-source: ground truth, teacher-recon ceiling, SS stream (source order)
                for j in range(k):
                    tag = f"s{j}" + ("" if j < n_active else "_sil")
                    samples[f'{tag}_gt'] = sources[0, j].cpu().squeeze().numpy()
                    samples[f'{tag}_recon'] = self._recon(tgts[:1, j])
                    stream_j = ss_streams[int(inv[j])][:1]
                    samples['ss_{}_epoch{}'.format(tag, str(epoch).zfill(3))] = self._recon(stream_j)

                for name, wav in samples.items():
                    sf.write(os.path.join(self.sample_path, '{}_{}.wav'.format(uid, name)),
                             wav, self.default_fs)

            self.validation_bar.desc = 'validate[{}/{}][{}]'.format(
                epoch, self.epochs, datetime.now().strftime("%Y-%m-%d-%H:%M"))

            self.validation_bar.postfix = 'loss={:.4f} tse={:.4f} ss={:.4f} ssk={:.4f}'.format(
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

        if self.start_epoch == 1:
            self._set_eval_mode()
            _ = self._validation_epoch(0)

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
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument('-C', '--config', default='configs/train_encoder_2spk.yaml')
    parser.add_argument('-D', '--device', default='0', help='Comma-separated GPU indices, e.g. 0,1,2,3')
    parser.add_argument('-P', '--port', default=12360, type=int, help='Master port for multi-GPU training')

    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    args.world_size = len(args.device.split(','))
    config = OmegaConf.load(args.config)

    if args.world_size > 1:
        torch.multiprocessing.spawn(
            run, args=(config, args,), nprocs=args.world_size, join=True)
    else:
        run(0, config, args)
