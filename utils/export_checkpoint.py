"""Turn a training checkpoint (.tar) into a self-contained inference checkpoint (.pt).

    python -m utils.export_checkpoint encoder --config EXP/config.yaml \
        --ckpt EXP/checkpoints/model_XXX.tar --out checkpoints/CoReSep_Encoder.pt
    python -m utils.export_checkpoint cfm --config EXP/config.yaml \
        --ckpt EXP/checkpoints/model_XXX.tar --out checkpoints/CoReSep_CFM.pt
"""
import argparse
import os

import torch
from omegaconf import OmegaConf

from utils.checkpoint import read_state_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["encoder", "cfm"])
    parser.add_argument("--config", required=True, help="Config of the training run")
    parser.add_argument("--ckpt", required=True, help="Training checkpoint (.tar)")
    parser.add_argument("--out", required=True, help="Output path (.pt)")
    args = parser.parse_args()

    config = OmegaConf.load(args.config)
    out = {"model": read_state_dict(args.ckpt)}
    if args.part == "encoder":
        student = config["student_config"]
        out["cfg"] = dict(torch.load(student["wavlm_ckpt_path"], map_location="cpu")["cfg"])
        out["n_streams"] = int(student["n_streams"])
        out["output_layer"] = int(student["output_layer"])
    else:
        out["cfg"] = OmegaConf.to_container(config["cfm_config"], resolve=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(out, args.out)
    print(f"Saved {args.out} ({os.path.getsize(args.out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
