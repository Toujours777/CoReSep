# Copyright 2025 Cisco Systems, Inc. and its affiliates
# Adapted under Apache-2.0
# Source: https://github.com/cisco-open/pase

import torch
import torch.nn as nn

from .WavLM import WavLM, WavLMConfig


class WavLMFeature(nn.Module):
    """Frozen WavLM teacher: waveform -> layer-normalized hidden states.

    Args:
        wavlm_ckpt_path: official WavLM checkpoint ({'cfg', 'model'}).
        output_layer: index of the transformer layer to return.
    """

    def __init__(self, wavlm_ckpt_path: str, output_layer: int = 24):
        super().__init__()
        ckpt = torch.load(wavlm_ckpt_path, map_location="cpu")
        self.cfg = WavLMConfig(ckpt["cfg"])
        self.model = WavLM(self.cfg)
        self.model.load_state_dict(ckpt["model"])
        self.output_layer = output_layer

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def train(self, mode: bool = True):
        """Always stay in eval mode."""
        return super().train(False)

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """(B, 1, L) or (B, L), 16 kHz -> (B, T, D)"""
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        res = self.model.extract_features(wav, output_layer=self.output_layer, mask=False)[0]
        feat = res["layer_reps"][self.output_layer]
        return nn.functional.layer_norm(feat, feat.shape[1:], eps=1e-6)
