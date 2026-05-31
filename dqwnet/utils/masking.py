"""
masking.py — k-Space Undersampling Mask Generation.

Generates Cartesian undersampling masks for MRI acceleration:
  • Uniform (equidistant) — deterministic, fixed phase encodes
  • Random (Gaussian-weighted) — variable-density random sampling
  • Equispaced with ACS — with fully-sampled auto-calibration signal lines

References
----------
  [1] DQW-Net paper, Section 5.2 (4x, 8x, 10x Cartesian random masks)
  [2] Zbontar et al., "fastMRI", arXiv 2018
"""

from __future__ import annotations

import torch
import numpy as np
from typing import Optional


def create_mask(
    shape: tuple[int, int],
    acceleration: float,
    mask_type: str = 'random',
    center_fraction: float = 0.08,
    seed: Optional[int] = None,
) -> torch.BoolTensor:
    """
    Create a 2D Cartesian k-space undersampling mask.

    Parameters
    ----------
    shape : (H, W)
        Full k-space dimensions.
    acceleration : float
        Acceleration factor R (e.g., 4 for 4x undersampling).
    mask_type : str
        'random'    — variable-density random Gaussian mask (default)
        'uniform'   — uniformly-spaced lines
        'equispaced' — equidistant with ACS region
    center_fraction : float
        Fraction of k-space centre lines always fully sampled (ACS region).
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    mask : BoolTensor, shape (H, W)
        True where k-space is acquired.
    """
    H, W = shape
    if mask_type == 'random':
        return _random_mask(H, W, acceleration, center_fraction, seed)
    elif mask_type == 'uniform':
        return _uniform_mask(H, W, acceleration, center_fraction)
    elif mask_type == 'equispaced':
        return _equispaced_mask(H, W, acceleration, center_fraction)
    else:
        raise ValueError(f"Unknown mask_type: {mask_type!r}. "
                         f"Choose from: 'random', 'uniform', 'equispaced'.")


def _random_mask(H, W, R, cf, seed):
    """Variable-density random Cartesian mask (1D, along phase-encode dim)."""
    rng = np.random.RandomState(seed)
    num_cols = W
    num_center = max(1, round(num_cols * cf))
    num_sample = max(1, round(num_cols / R))

    # Centre ACS lines
    center_start = (num_cols - num_center) // 2
    center_end   = center_start + num_center

    # Variable-density: higher probability near k-space centre
    prob = np.zeros(num_cols)
    for i in range(num_cols):
        dist = abs(i - num_cols // 2) / (num_cols // 2)
        prob[i] = np.exp(-5.0 * dist ** 2)
    prob[center_start:center_end] = 0.0   # will be set manually

    # Adjust number of random samples
    num_rand = max(0, num_sample - num_center)
    if prob.sum() > 0:
        prob = prob / prob.sum()
        rand_cols = rng.choice(num_cols, size=num_rand, replace=False, p=prob)
    else:
        rand_cols = np.array([], dtype=int)

    mask_cols = np.zeros(num_cols, dtype=bool)
    mask_cols[center_start:center_end] = True
    mask_cols[rand_cols] = True

    # Broadcast to 2D: all rows share the same column mask
    mask = torch.tensor(mask_cols, dtype=torch.bool).unsqueeze(0).expand(H, -1)
    return mask


def _uniform_mask(H, W, R, cf):
    """Uniformly-spaced Cartesian mask with ACS."""
    num_cols = W
    num_center = max(1, round(num_cols * cf))
    center_start = (num_cols - num_center) // 2

    stride = round(R)
    offset = stride // 2
    sampled = np.arange(offset, num_cols, stride)

    mask_cols = np.zeros(num_cols, dtype=bool)
    mask_cols[sampled] = True
    mask_cols[center_start:center_start + num_center] = True

    mask = torch.tensor(mask_cols, dtype=torch.bool).unsqueeze(0).expand(H, -1)
    return mask


def _equispaced_mask(H, W, R, cf):
    """Equispaced mask (alias for uniform)."""
    return _uniform_mask(H, W, R, cf)


def mask_to_kspace(
    kspace_full: torch.Tensor,
    mask: torch.BoolTensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Apply undersampling mask to full k-space data.

    Parameters
    ----------
    kspace_full : complex Tensor, shape (B, N_c, H, W)
        Fully-sampled k-space.
    mask : BoolTensor, shape (H, W) or (1, 1, H, W)
        Undersampling pattern.

    Returns
    -------
    kspace_under : complex Tensor, shape (B, N_c, H, W)
        Zero-filled undersampled k-space.
    mask_4d : BoolTensor, shape (1, 1, H, W)
    """
    if mask.dim() == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)   # (1,1,H,W)
    kspace_under = kspace_full * mask.to(kspace_full.dtype)
    return kspace_under, mask


def compute_actual_acceleration(mask: torch.BoolTensor) -> float:
    """Return the actual acceleration factor from a mask tensor."""
    if mask.dim() > 2:
        mask = mask.squeeze()
    return mask.numel() / mask.sum().item()


def get_mask_for_config(config: dict, seed: Optional[int] = None) -> torch.BoolTensor:
    """
    Build a mask from a config dictionary (YAML config format).

    Expected keys:
        mask_type, acceleration, center_fraction, image_size (H, W)
    """
    H, W = config.get('image_size', (320, 320))
    return create_mask(
        shape=(H, W),
        acceleration=config['acceleration'],
        mask_type=config.get('mask_type', 'random'),
        center_fraction=config.get('center_fraction', 0.08),
        seed=seed,
    )
