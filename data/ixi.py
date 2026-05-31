"""
ixi.py — IXI Brain Dataset Loader with Simulated Multi-Coil k-Space.

The IXI dataset provides single-channel NIfTI brain MRI images.
We simulate multi-coil k-space acquisition by:
  1. Loading the reconstructed NIfTI image
  2. Generating synthetic coil sensitivity maps (8-coil virtual array)
  3. Computing per-coil k-space via F(S_c · x)
  4. Applying the undersampling mask

This is used for cross-domain generalisation testing (Section 5.1).

Download
--------
    https://brain-development.org/ixi-dataset/

File structure:
    root/
      T1/ IXI*.nii.gz
      T2/ IXI*.nii.gz
      PD/ IXI*.nii.gz

References
----------
  [1] DQW-Net paper, Section 5.1
  [2] IXI Dataset, Brain Development Group, Imperial College London
"""

from __future__ import annotations

import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional

from dqwnet.utils.masking import create_mask, mask_to_kspace
from dqwnet.evolution.data_consistency import fft2c


class IXIDataset(Dataset):
    """
    IXI Brain MRI Dataset with simulated multi-coil k-space.

    Parameters
    ----------
    root : str or Path
        Root directory containing T1/, T2/, PD/ subdirectories.
    contrast : str
        'T1', 'T2', or 'PD' (default 'T2').
    num_coils : int
        Number of virtual coils to simulate (default 8).
    acceleration : float
        Acceleration factor.
    slice_range : tuple[int, int] or None
        Slice range within each volume (e.g., (50, 150) for central brain).
    target_size : (H, W)
        Default (256, 256).
    split_ratio : float
        Train/val split ratio (default 0.8 = 80% train).
    split : str
        'train' or 'val'.
    seed : int
    """

    def __init__(
        self,
        root: str | Path,
        contrast: str = 'T2',
        num_coils: int = 8,
        acceleration: float = 4.0,
        slice_range: Optional[tuple[int, int]] = (50, 150),
        target_size: tuple[int, int] = (256, 256),
        split_ratio: float = 0.8,
        split: str = 'train',
        mask_type: str = 'random',
        center_fraction: float = 0.08,
        seed: int = 42,
    ):
        super().__init__()
        self.root           = Path(root)
        self.contrast       = contrast.upper()
        self.num_coils      = num_coils
        self.acceleration   = acceleration
        self.slice_range    = slice_range
        self.target_size    = target_size
        self.mask_type      = mask_type
        self.center_fraction = center_fraction
        self.seed           = seed
        self.split          = split

        self._index = self._build_index(split_ratio, seed)

    def _build_index(self, split_ratio, seed) -> list[tuple[Path, int]]:
        contrast_dir = self.root / self.contrast
        if not contrast_dir.exists():
            contrast_dir = self.root / self.contrast.lower()
        if not contrast_dir.exists():
            raise FileNotFoundError(
                f"IXI directory not found: {contrast_dir}\n"
                f"Download from https://brain-development.org/ixi-dataset/"
            )

        nii_files = sorted(contrast_dir.glob('*.nii.gz'))
        if not nii_files:
            nii_files = sorted(contrast_dir.glob('*.nii'))
        if not nii_files:
            raise FileNotFoundError(f"No NIfTI files in {contrast_dir}")

        # Train/val split
        rng = np.random.RandomState(seed)
        n = len(nii_files)
        idx = rng.permutation(n)
        n_train = int(n * split_ratio)
        if self.split == 'train':
            files = [nii_files[i] for i in idx[:n_train]]
        else:
            files = [nii_files[i] for i in idx[n_train:]]

        index = []
        for fpath in files:
            try:
                vol = self._load_volume(fpath)
                n_slices = vol.shape[2]
                start = self.slice_range[0] if self.slice_range else 0
                end   = self.slice_range[1] if self.slice_range else n_slices
                end   = min(end, n_slices)
                for s in range(start, end):
                    index.append((fpath, s))
            except Exception as e:
                print(f"Warning: skipping {fpath.name}: {e}")

        return index

    @staticmethod
    def _load_volume(fpath: Path) -> np.ndarray:
        """Load NIfTI volume as numpy array (H, W, D)."""
        import nibabel as nib
        nii = nib.load(str(fpath))
        data = nii.get_fdata(dtype=np.float32)   # (H, W, D)
        return data

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        fpath, slice_idx = self._index[idx]

        vol = self._load_volume(fpath)               # (H, W, D)
        img_slice = vol[:, :, slice_idx]             # (H, W), float32

        # Normalise to [0, 1]
        max_val = np.percentile(np.abs(img_slice), 99)
        if max_val > 0:
            img_slice = img_slice / max_val
        img_slice = np.clip(img_slice, 0, 1)

        # Resize to target
        H_t, W_t = self.target_size
        img_tensor = torch.from_numpy(img_slice).unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
        if img_tensor.shape[-2:] != (H_t, W_t):
            import torch.nn.functional as F
            img_tensor = F.interpolate(img_tensor, size=(H_t, W_t),
                                       mode='bilinear', align_corners=False)
        img = img_tensor.squeeze()                   # (H, W)

        # Simulate multi-coil k-space
        smaps = self._simulate_sensitivity_maps(H_t, W_t)  # (N_c, H, W)
        coil_images = smaps * img.unsqueeze(0).to(smaps.dtype)  # (N_c, H, W)
        kspace_full = fft2c(coil_images.unsqueeze(0)).squeeze(0)  # (N_c, H, W)

        # Apply undersampling mask
        rng_seed = (self.seed + idx) if self.split == 'train' else self.seed
        mask = create_mask(
            shape=(H_t, W_t),
            acceleration=self.acceleration,
            mask_type=self.mask_type,
            center_fraction=self.center_fraction,
            seed=rng_seed,
        )
        kspace_under, mask_4d = mask_to_kspace(
            kspace_full.unsqueeze(0), mask.unsqueeze(0).unsqueeze(0)
        )
        kspace_under = kspace_under.squeeze(0)
        mask_4d      = mask_4d.squeeze(0)

        return {
            'kspace_under': kspace_under,
            'kspace_full':  kspace_full,
            'mask':         mask_4d,
            'target':       img,                     # (H, W), float [0,1]
            'smaps':        smaps,                   # (N_c, H, W), complex
            'fname':        fpath.name,
            'slice_idx':    slice_idx,
            'contrast':     self.contrast,
        }

    def _simulate_sensitivity_maps(self, H: int, W: int) -> torch.Tensor:
        """
        Generate synthetic circular receive coil sensitivity profiles.

        Models an N_c-coil array evenly distributed around a circle.
        Each coil sensitivity is a Gaussian centred at the coil position.

        Returns
        -------
        smaps : complex Tensor, shape (N_c, H, W)
        """
        Nc = self.num_coils
        angles = torch.linspace(0, 2 * torch.pi, Nc + 1)[:-1]

        # Coil positions on a circle at radius 0.5 (in [-1,1]²)
        radius = 0.6
        coil_x = radius * torch.cos(angles)   # (N_c,)
        coil_y = radius * torch.sin(angles)

        # Image grid in [-1, 1]
        y_lin = torch.linspace(-1, 1, H)
        x_lin = torch.linspace(-1, 1, W)
        yy, xx = torch.meshgrid(y_lin, x_lin, indexing='ij')  # (H, W)

        smaps = []
        sigma = 0.7
        for c in range(Nc):
            dx = xx - coil_x[c]
            dy = yy - coil_y[c]
            sensitivity = torch.exp(-(dx**2 + dy**2) / (2 * sigma**2))
            # Add phase variation to make it complex
            phase = 0.5 * torch.pi * c / Nc * (xx + yy)
            smap = sensitivity * torch.exp(1j * phase)
            smaps.append(smap)

        smaps = torch.stack(smaps)   # (N_c, H, W), complex
        # Normalise
        norm = smaps.abs().pow(2).sum(0, keepdim=True).sqrt().clamp(min=1e-8)
        return smaps / norm
