"""Load the two OpenMAP-T2 weight files."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn

from utils.models.network import UNet

# Public layout:  MODEL_FOLDER/{SSNet,PHNet}/*.pth
# Research layout: MODEL_FOLDER/{stripping,parc_hemi}/models/model.pth
# PHNet has 142 outputs: 139 parcellation classes followed by 3 hemisphere classes.
PHASES = (
    ("stripping", "SSNet", "SSNet.pth", 3, 1),
    ("parc_hemi", "PHNet", "PHNet.pth", 4, 142),
)


def _resolve_weight(model_dir: Path, phase: str, folder: str, filename: str) -> Path:
    direct = model_dir / folder / filename
    if direct.is_file():
        return direct

    models = model_dir / phase / "models"
    final = models / "model.pth"
    if final.is_file():
        return final
    checkpoint = models / "checkpoint.pt"
    if checkpoint.is_file():
        return checkpoint
    epochs = sorted(models.glob("epoch_*.pth"))
    if epochs:
        return epochs[-1]
    raise FileNotFoundError(
        f"No weights for {phase}. Expected {direct} or {models / 'model.pth'}."
    )


def _read_state_dict(path: Path, device: torch.device) -> dict:
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        return ckpt["model"]
    return ckpt


def _load_one(model_dir: Path, phase: str, folder: str, filename: str, ch_in: int, ch_out: int, device: torch.device) -> nn.Module:
    path = _resolve_weight(model_dir, phase, folder, filename)
    model = UNet(ch_in, ch_out)
    model.load_state_dict(_read_state_dict(path, device))
    model.to(device)
    model.eval()
    print(f"{phase}: {path}")
    return model


def load_model(opt, device: torch.device) -> tuple[nn.Module, nn.Module]:
    """Return (ssnet, phnet) on `device` in eval mode."""
    model_dir = Path(os.path.abspath(opt.m))
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Model folder does not exist: {model_dir}")
    ssnet, phnet = (
        _load_one(model_dir, phase, folder, filename, ch_in, ch_out, device)
        for phase, folder, filename, ch_in, ch_out in PHASES
    )
    return ssnet, phnet
