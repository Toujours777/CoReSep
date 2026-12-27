import itertools
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import GradMultiply
from .WavLM import WavLM, WavLMConfig


class CoReSepEncoder(nn.Module):
    """Unified speech separation (SS) / target speaker extraction (TSE) encoder.

    A fine-tuned WavLM that reads one representation stream per speaker from
    replicated copies of the mixture embedding. The two tasks share all weights
    and differ only in the input sequence:

        SS  : [ mixture | mixture | ... | mixture ]   K copies -> K streams
        TSE : [ enrollment | mixture ]                1 copy   -> 1 stream

    In SS, the copies attend to each other through full self-attention, and
    stream i is read from copy i. The stream-to-speaker assignment is resolved
    by permutation invariant training (see `pit_loss`).

    The number of copies K can be chosen at run time (1 <= K <= n_streams):
      - speaker count known   : K = number of speakers
      - speaker count unknown : K = n_streams; surplus streams are trained to
        output the teacher representation of silence.

    Args:
        wavlm_ckpt_path: WavLM-format checkpoint ({'cfg', 'model'}). Not needed
            if `wavlm_cfg` is given.
        wavlm_cfg: WavLM config dict; builds the model without `wavlm_ckpt_path`.
        output_layer: transformer layer the streams are read from.
        load_pretrained: load the weights of `wavlm_ckpt_path`.
        frozen: freeze all parameters.
        n_streams: maximum number of speakers.
    """

    def __init__(
        self,
        wavlm_ckpt_path: Optional[str] = None,
        wavlm_cfg: Optional[dict] = None,
        output_layer: int = 24,
        load_pretrained: bool = True,
        frozen: bool = False,
        n_streams: int = 4,
    ):
        super().__init__()
        assert n_streams >= 2, n_streams
        ckpt = None
        if wavlm_cfg is None:
            assert wavlm_ckpt_path is not None, "Give either wavlm_ckpt_path or wavlm_cfg."
            ckpt = torch.load(wavlm_ckpt_path, map_location="cpu")
            wavlm_cfg = ckpt["cfg"]

        self.cfg = WavLMConfig(wavlm_cfg)
        self.model = WavLM(self.cfg)
        if load_pretrained:
            assert ckpt is not None, "load_pretrained=True needs wavlm_ckpt_path."
            self.model.load_state_dict(ckpt["model"])
            print(f"[CoReSepEncoder] Initialized from {wavlm_ckpt_path}")

        self.frozen = frozen
        if frozen:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad = False

        self.output_layer = output_layer
        self.n_streams = n_streams

    # ------------------------------------------------------------------ #
    # forward
    # ------------------------------------------------------------------ #
    def _embed(self, wav: torch.Tensor) -> torch.Tensor:
        """Everything before the transformer: (B, 1, L) or (B, L) -> (B, T, D)."""
        if wav.ndim == 3:
            wav = wav.squeeze(1)

        if self.model.feature_grad_mult > 0:
            features = self.model.feature_extractor(wav)
            if self.model.feature_grad_mult != 1.0:
                features = GradMultiply.apply(features, self.model.feature_grad_mult)
        else:
            with torch.no_grad():
                features = self.model.feature_extractor(wav)

        features = self.model.layer_norm(features.transpose(1, 2))
        if self.model.post_extract_proj is not None:
            features = self.model.post_extract_proj(features)
        return self.model.dropout_input(features)

    def _read_streams(self, x: torch.Tensor, starts, length: int) -> Tuple[torch.Tensor, ...]:
        """Run the transformer on x: (B, T_total, D) and read one stream
        (B, length, D) at every start index."""
        _, layer_results = self.model.encoder(
            x, padding_mask=None, streaming_mask=None, layer=self.output_layer - 1
        )
        rep = layer_results[self.output_layer][0].transpose(0, 1)  # (B, T_total, D)
        streams = []
        for s in starts:
            f = rep[:, s:s + length, :]
            streams.append(F.layer_norm(f, f.shape[1:], eps=1e-6))
        return tuple(streams)

    def forward_ss(self, mixture: torch.Tensor, n_copies: Optional[int] = None) -> Tuple[torch.Tensor, ...]:
        """Blind separation.

        Args:
            mixture: (B, 1, L) or (B, L), 16 kHz
            n_copies: K, the number of mixture copies. None -> n_streams.
        Returns:
            K streams, each (B, T, D), in arbitrary speaker order.
        """
        K = self.n_streams if n_copies is None else int(n_copies)
        assert 1 <= K <= self.n_streams, f"n_copies={K} must be in [1, {self.n_streams}]"
        mix = self._embed(mixture)
        T = mix.shape[1]
        return self._read_streams(torch.cat([mix] * K, dim=1), [i * T for i in range(K)], T)

    def forward_tse(self, mixture: torch.Tensor, enroll: torch.Tensor) -> Tuple[torch.Tensor]:
        """Target speaker extraction.

        Args:
            mixture: (B, 1, L) or (B, L), 16 kHz
            enroll: (B, 1, L') or (B, L'), 16 kHz, enrollment of the target speaker
        Returns:
            1-tuple with the stream (B, T, D) of the enrolled speaker.
        """
        mix = self._embed(mixture)
        enr = self._embed(enroll)
        return self._read_streams(torch.cat([enr, mix], dim=1), [enr.shape[1]], mix.shape[1])

    def forward(self, mixture, enroll=None, n_copies=None):
        """TSE if `enroll` is given, otherwise SS."""
        if enroll is None:
            return self.forward_ss(mixture, n_copies=n_copies)
        assert n_copies is None, "n_copies applies to SS only."
        return self.forward_tse(mixture, enroll)


# ---------------------------------------------------------------------- #
# permutation invariant training over representation streams
# ---------------------------------------------------------------------- #
def _stack(x) -> torch.Tensor:
    """K tensors (B, T, D) -> (B, K, T, D); already stacked input passes through."""
    return torch.stack(list(x), dim=1) if isinstance(x, (list, tuple)) else x


@torch.no_grad()
def pit_best_perm(streams, targets) -> torch.Tensor:
    """Best assignment of K streams to K targets (minimum summed MSE).

    Args:
        streams, targets: K tensors (B, T, D), or stacked (B, K, T, D)
    Returns:
        perm: (B, K) long; stream i of item b matches targets[b, perm[b, i]]
    """
    streams, targets = _stack(streams), _stack(targets)
    B, K = streams.shape[:2]
    T = min(streams.shape[2], targets.shape[2])

    cost = streams.new_empty(B, K, K)  # cost[b, i, j] = MSE(stream_i, target_j)
    for i in range(K):
        for j in range(K):
            cost[:, i, j] = ((streams[:, i, :T] - targets[:, j, :T]) ** 2).mean(dim=(1, 2))

    perms = torch.tensor(list(itertools.permutations(range(K))), dtype=torch.long, device=streams.device)
    perm_cost = cost[:, torch.arange(K, device=streams.device), perms].sum(dim=-1)  # (B, K!)
    return perms[perm_cost.argmin(dim=1)]


def pit_loss(streams, targets) -> torch.Tensor:
    """K-stream PIT-MSE: summed over streams, averaged over the batch.

    The assignment is searched without gradient; the loss is then computed once
    for the chosen assignment.
    """
    streams, targets = _stack(streams), _stack(targets)
    B = streams.shape[0]
    T = min(streams.shape[2], targets.shape[2])
    perm = pit_best_perm(streams, targets)
    aligned = targets[torch.arange(B, device=streams.device)[:, None], perm]
    per_stream = ((streams[:, :, :T] - aligned[:, :, :T]) ** 2).mean(dim=(2, 3))  # (B, K)
    return per_stream.sum(dim=1).mean()
