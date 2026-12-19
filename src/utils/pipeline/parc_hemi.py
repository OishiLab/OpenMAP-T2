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

    Each head is softmax-normalised per plane, summed over the axial, coronal and sagittal planes, then argmax'd.
    """
    volume = preprocess_intensity(voxel)
    kwargs = dict(
        model=model,
        device=device,
        n_classes=N_PARC + N_HEMI,
        batch_size=batch_size,
        use_amp=use_amp,
        binary=False,
        heads=(N_PARC, N_HEMI),
    )
    acc = forward_plane(volume.transpose(1, 2, 0), direction=DIRECTION_VALUE["coronal"], **kwargs).permute(1, 3, 0, 2)
    acc = acc + forward_plane(volume, direction=DIRECTION_VALUE["sagittal"], **kwargs).permute(1, 0, 2, 3)
    acc = acc + forward_plane(volume.transpose(2, 1, 0), direction=DIRECTION_VALUE["axial"], **kwargs).permute(1, 3, 2, 0)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    parc = torch.argmax(acc[:N_PARC], dim=0).numpy().astype(np.uint16)
    fused = torch.argmax(acc[N_PARC:], dim=0).numpy().astype(np.int16)
    del acc
    return parc, _clean_hemisphere(fused)
