"""One network, two heads: 139-class parcellation and left/right hemisphere segmentation."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage

from utils.image import preprocess_intensity
from utils.pipeline.infer import DIRECTION_VALUE, forward_plane

N_PARC = 139
N_HEMI = 3
HEMI_DILATE = 5


def _clean_hemisphere(fused: np.ndarray) -> np.ndarray:
    """Grow the left / right maps into each other so the parcellation never meets background."""
    left = ndimage.binary_dilation(fused == 1, iterations=HEMI_DILATE).astype(np.int16)
    left[fused == 2] = 2
    right = ndimage.binary_dilation(left == 2, iterations=HEMI_DILATE).astype(np.int16) * 2
    right[left == 1] = 1
    return right.astype(np.uint16)


def parcellation_hemisphere(
    voxel: np.ndarray, model: nn.Module, device: torch.device, batch_size: int, use_amp: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Return (139-class parcellation, hemisphere map).

    Each head is softmax-normalised per plane, summed over the coronal, sagittal and axial planes, then argmax'd.
    """
    volume = preprocess_intensity(voxel)
    # One (142, X, Y, Z) accumulator; each plane writes straight into a permuted view of it.
    acc = torch.empty((N_PARC + N_HEMI, *volume.shape), dtype=torch.float32)
    planes = (
        (volume.transpose(1, 2, 0), "coronal", (2, 0, 3, 1)),
        (volume, "sagittal", (1, 0, 2, 3)),
        (volume.transpose(2, 1, 0), "axial", (3, 0, 2, 1)),
    )
    for k, (plane, name, inverse) in enumerate(planes):
        forward_plane(
            plane,
            model=model,
            device=device,
            n_classes=N_PARC + N_HEMI,
            direction=DIRECTION_VALUE[name],
            batch_size=batch_size,
            use_amp=use_amp,
            binary=False,
            out_view=acc.permute(*inverse),
            accumulate=k > 0,
            heads=(N_PARC, N_HEMI),
        )
        if device.type == "cuda":
            torch.cuda.empty_cache()
    parc = torch.argmax(acc[:N_PARC], dim=0).numpy().astype(np.uint16)
    fused = torch.argmax(acc[N_PARC:], dim=0).numpy().astype(np.int16)
    del acc
    return parc, _clean_hemisphere(fused)
