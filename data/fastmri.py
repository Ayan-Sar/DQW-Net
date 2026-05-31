"""
fastmri.py — fastMRI Dataset Loader for DQW-Net.

Supports:
  • fastMRI Knee (PD, PDFS) — multi-coil (NC=15)
  • fastMRI Brain (T1, T2, FLAIR) — multi-coil (NC=16)

Download
--------
    https://fastmri.med.nyu.edu/

File Format
-----------
.h5 files containing:
    kspace          : (num_slices, num_coils, H, W), complex64
    reconstruction_rss : (num_slices, H, W), float32
    ismrmrd_header  : ISMRMRD XML header string

References
----------
  [1] Zbontar et al., "fastMRI: An Open Dataset and Benchmarks for
      Accelerated MRI", arXiv:1811.08839, 2018
  [2] DQW-Net paper, Section 5.1
"""

from __future__ import annotations

import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Optional, Callable

from dqwnet.utils.masking import create_mask, mask_to_kspace
from dqwnet.evolution.data_consistency import fft2c


class FastMRIDataset(Dataset):
    """
    fastMRI multi-coil knee/brain dataset.

    Parameters
    ----------
    root : str or Path
        Path to directory containing .h5 files (e.g., multicoil_train/).
    acceleration : float
        Acceleration factor R (4, 8, or 10).
    mask_type : str
        'random' or 'uniform'.
    center_fraction : float
        ACS region fraction (default 0.08).
    split : str
        'train', 'val', or 'test'.
    transform : callable, optional
        Optional augmentation applied to (kspace, mask, target) tuples.
    max_slices_per_volume : int
        Limit on slices per volume (None = use all).
    target_size : (H, W)
        Crop/resize target. Default (320, 320) for knee.
    seed : int
        Random seed for mask generation.
    """

    def __init__(
        self,
        root: str | Path,
        acceleration: float = 4.0,
        mask_type: str = 'random',
        center_fraction: float = 0.08,
        split: str = 'train',
        transform: Optional[Callable] = None,
        max_slices_per_volume: Optional[int] = None,
        target_size: tuple[int, int] = (320, 320),
        seed: int = 42,
    ):
        super().__init__()
        self.root          = Path(root)
        self.acceleration  = acceleration
        self.mask_type     = mask_type
        self.center_fraction = center_fraction
        self.split         = split
        self.transform     = transform
        self.max_slices    = max_slices_per_volume
        self.target_size   = target_size
        self.seed          = seed

        # Build slice index: list of (file_path, slice_idx)
        self._slice_index = self._build_index()

    def _build_index(self) -> list[tuple[Path, int]]:
        """Scan directory and build (filepath, slice_idx) index."""
        h5_files = sorted(self.root.glob('*.h5'))
        if not h5_files:
            raise FileNotFoundError(
                f"No .h5 files found in {self.root}. "
                f"Please download fastMRI from https://fastmri.med.nyu.edu/"
            )

        index = []
        for fpath in h5_files:
            with h5py.File(fpath, 'r') as hf:
                num_slices = hf['kspace'].shape[0]
                if self.max_slices is not None:
                    num_slices = min(num_slices, self.max_slices)
                for s in range(num_slices):
                    index.append((fpath, s))

        return index

    def __len__(self) -> int:
        return len(self._slice_index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        fpath, slice_idx = self._slice_index[idx]

        with h5py.File(fpath, 'r') as hf:
            kspace_np = hf['kspace'][slice_idx]           # (N_c, H, W), complex64
            if 'reconstruction_rss' in hf:
                target_np = hf['reconstruction_rss'][slice_idx]  # (H, W), float32
            else:
                target_np = None

        # Convert to torch
        kspace = torch.from_numpy(kspace_np.astype(np.complex64))  # (N_c, H, W)
        H, W = kspace.shape[-2:]
        N_c  = kspace.shape[0]

        # Centre-crop to target size
        if (H, W) != self.target_size:
            kspace, target_np = self._centre_crop_kspace(kspace, target_np)

        H_crop, W_crop = self.target_size

        # Generate undersampling mask
        rng_seed = self.seed + idx if self.split == 'train' else self.seed
        mask = create_mask(
            shape=(H_crop, W_crop),
            acceleration=self.acceleration,
            mask_type=self.mask_type,
            center_fraction=self.center_fraction,
            seed=rng_seed if self.mask_type == 'random' else None,
        )  # (H, W) bool

        # Apply mask
        kspace_under, mask_4d = mask_to_kspace(
            kspace.unsqueeze(0), mask.unsqueeze(0).unsqueeze(0)
        )
        kspace_under = kspace_under.squeeze(0)    # (N_c, H, W)
        mask_4d = mask_4d.squeeze(0)              # (1, H, W)

        # Ground truth image (RSS from full k-space)
        if target_np is not None:
            target = torch.from_numpy(target_np.astype(np.float32))
        else:
            from dqwnet.utils.coil_ops import rss_from_kspace
            target = rss_from_kspace(kspace.unsqueeze(0)).squeeze(0)

        # Normalise target to [0, 1]
        target = target / (target.max() + 1e-8)

        sample = {
            'kspace_under': kspace_under,      # (N_c, H, W) complex
            'kspace_full':  kspace,            # (N_c, H, W) complex (for k-space loss)
            'mask':         mask_4d,           # (1, H, W) bool
            'target':       target,            # (H, W) float, [0,1]
            'fname':        str(fpath.name),
            'slice_idx':    slice_idx,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample

    def _centre_crop_kspace(
        self,
        kspace: torch.Tensor,
        target_np,
    ) -> tuple[torch.Tensor, Optional[np.ndarray]]:
        """Centre-crop k-space to target_size by zero-padding or cropping."""
        Nc, H, W = kspace.shape
        H_t, W_t = self.target_size

        # Crop in image domain for correct spatial crop
        from dqwnet.evolution.data_consistency import ifft2c, fft2c
        images = ifft2c(kspace.unsqueeze(0)).squeeze(0)   # (N_c, H, W)

        h_start = (H - H_t) // 2
        w_start = (W - W_t) // 2
        images_crop = images[:, h_start:h_start+H_t, w_start:w_start+W_t]

        kspace_crop = fft2c(images_crop.unsqueeze(0)).squeeze(0)

        if target_np is not None:
            target_crop = target_np[h_start:h_start+H_t, w_start:w_start+W_t]
        else:
            target_crop = None

        return kspace_crop, target_crop


# ──────────────────────────────────────────────────────────────────────────────
# Augmentation helpers
# ──────────────────────────────────────────────────────────────────────────────

class FastMRIAugment:
    """
    Standard augmentations for fastMRI training:
      • Random horizontal flip (in image domain)
      • Random rotation (±15°)
    Both applied consistently to k-space and target image.
    """

    def __init__(self, p_flip: float = 0.5, max_rot_deg: float = 15.0):
        self.p_flip = p_flip
        self.max_rot = max_rot_deg

    def __call__(self, sample: dict) -> dict:
        import torch.nn.functional as F

        # (1) Random horizontal flip
        if torch.rand(1).item() < self.p_flip:
            # Flip in k-space = complex conjugate + column reverse
            sample['kspace_under'] = sample['kspace_under'].flip(-1).conj()
            sample['kspace_full']  = sample['kspace_full'].flip(-1).conj()
            sample['target']       = sample['target'].flip(-1)
            sample['mask']         = sample['mask'].flip(-1)

        return sample


def get_fastmri_loaders(
    root: str,
    acceleration: float = 4.0,
    mask_type: str = 'random',
    batch_size: int = 1,
    num_workers: int = 4,
    target_size: tuple[int, int] = (320, 320),
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Convenience function to get train and val DataLoaders for fastMRI.

    Parameters
    ----------
    root : str
        Path to fastMRI multicoil directory containing train/ and val/ subdirs.

    Returns
    -------
    train_loader, val_loader
    """
    from torch.utils.data import DataLoader

    train_ds = FastMRIDataset(
        root=os.path.join(root, 'multicoil_train'),
        acceleration=acceleration,
        mask_type=mask_type,
        split='train',
        transform=FastMRIAugment(),
        target_size=target_size,
    )
    val_ds = FastMRIDataset(
        root=os.path.join(root, 'multicoil_val'),
        acceleration=acceleration,
        mask_type=mask_type,
        split='val',
        target_size=target_size,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader
