"""Checkpoint helpers.

Training writes `model_XXX.tar` files that also hold the optimizer state. For
inference, `utils/export_checkpoint.py` turns them into self-contained `.pt`
files with everything needed to build the model:

    encoder : {'cfg': WavLM config, 'n_streams': int, 'output_layer': int, 'model': state_dict}
    CFM     : {'cfg': CFM config, 'model': state_dict}
"""
import torch

from models.flow.cfm import CFM
from models.wavlm.coresep_encoder import CoReSepEncoder


def read_state_dict(path):
    """State dict of a training `.tar` or an exported `.pt`."""
    ckpt = torch.load(path, map_location="cpu")
    state = {k.replace("module.", "", 1) if k.startswith("module.") else k: v
             for k, v in ckpt["model"].items()}
    return state


def load_encoder(path, device):
    """Build the encoder from an exported checkpoint."""
    ckpt = torch.load(path, map_location="cpu")
    assert "cfg" in ckpt, f"{path} is not an exported checkpoint; run utils/export_checkpoint.py first."
    encoder = CoReSepEncoder(wavlm_cfg=ckpt["cfg"], output_layer=ckpt["output_layer"],
                             n_streams=ckpt["n_streams"], load_pretrained=False, frozen=True)
    encoder.load_state_dict(ckpt["model"])
    print(f"[Encoder] {path} (n_streams={encoder.n_streams})")
    return encoder.to(device).eval()


def load_cfm(path, device):
    """Build the CFM from an exported checkpoint."""
    ckpt = torch.load(path, map_location="cpu")
    assert "cfg" in ckpt, f"{path} is not an exported checkpoint; run utils/export_checkpoint.py first."
    model = CFM(**ckpt["cfg"])
    model.load_state_dict(ckpt["model"])
    print(f"[CFM] {path}")
    return model.to(device).eval()
