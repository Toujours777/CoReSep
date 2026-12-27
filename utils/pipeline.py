"""CoReSep inference: encoder -> one stream per speaker -> CFM -> vocoder."""
import numpy as np
import torch
from omegaconf import OmegaConf

from models.vocoder.vocos.vocoder import VocosVocoder
from models.wavlm.feature_extractor import WavLMFeature
from utils.checkpoint import load_cfm, load_encoder

SAMPLE_RATE = 16000


class CoReSep:
    def __init__(self, config, device, need_teacher=False):
        ckpt = config.checkpoints
        self.device = torch.device(device)
        self.encoder = load_encoder(ckpt.encoder, self.device)
        self.cfm = load_cfm(ckpt.cfm, self.device)
        self.vocoder = VocosVocoder.from_pretrained(model_ckpt=ckpt.vocoder).to(self.device).eval()
        self.teacher = WavLMFeature(ckpt.teacher).to(self.device) if need_teacher else None
        self.sample_settings = OmegaConf.to_container(config.sample_settings)

    @property
    def k_max(self):
        return self.encoder.n_streams

    def tensor(self, wav: np.ndarray) -> torch.Tensor:
        """(L,) -> (1, L) on the model device"""
        return torch.from_numpy(wav)[None].to(self.device)

    @torch.inference_mode()
    def separate(self, mixture: np.ndarray, n_copies=None):
        """SS: K streams (1, T, D) in arbitrary speaker order."""
        return self.encoder.forward_ss(self.tensor(mixture), n_copies=n_copies)

    @torch.inference_mode()
    def extract(self, mixture: np.ndarray, enroll: np.ndarray):
        """TSE: the stream (1, T, D) of the enrolled speaker."""
        return self.encoder.forward_tse(self.tensor(mixture), self.tensor(enroll))[0]

    @torch.inference_mode()
    def silence_scores(self, streams, length):
        """MSE of every stream to the teacher representation of silence.
        A stream with a score above a small threshold carries a speaker."""
        silence = self.teacher(torch.zeros(1, length, device=self.device))
        T = min(silence.shape[1], streams[0].shape[1])
        return [((s[:, :T] - silence[:, :T]) ** 2).mean().item() for s in streams]

    @torch.inference_mode()
    def generate(self, mixture: np.ndarray, stream: torch.Tensor, seed=None) -> np.ndarray:
        """Waveform (L,) of the speaker carried by `stream`, peak-normalized to 0.5."""
        mix = self.tensor(mixture)
        if seed is not None:
            torch.manual_seed(seed)
        wav, _ = self.cfm.sample(cond=mix, cond_noisy=mix, text=stream, no_ref_audio=True,
                                 vocoder=self.vocoder, **self.sample_settings)
        wav = wav.cpu().numpy().squeeze()
        wav = wav / (np.abs(wav).max() + 1e-8) * 0.5
        L = mixture.shape[-1]
        return wav[:L] if len(wav) >= L else np.pad(wav, (0, L - len(wav)))
