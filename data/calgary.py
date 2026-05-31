"""
calgary.py — Calgary-Campinas Public Brain MR Dataset Loader.

Dataset: Multi-coil brain MRI (T1, T2, FLAIR), 3T and 7T scanners.
Download: https://sites.google.com/view/calgary-campinas-dataset

File format: .h5 with 'kspace' key, shape (N_slices, N_coils, H, W).
Tested with acceleration factors 5x and 10x.

References
----------
  [1] Souza et al., "An open, multi-vendor, multi-field-strength brain MR
      dataset and analysis of publicly available skull stripping methods",
      NeuroImage, 2018.
  [2] DQW-Net paper, Section 5.1
"""

from __future__ import annotations

import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, Callable

from dqwnet.utils.masking import create_mask, mask_to_kspace


class CalgaryDataset(Dataset):
    """
    Calgary-Campinas Public Brain MR Dataset.

    Directory structure expected:
        root/
          Train/
            *.h5
          Val/
            *.h5
          Test/
            *.h5

    Parameters
    ----------
    root : str or Path
        Path to the dataset root directory.
    split : str
        'train', 'val', or 'test'.
    acceleration : float
        5 or 10 (paper experiments).
    mask_type : str
        'random' or 'uniform'.
    center_fraction : float
        Default 0.08 for 5x, 0.04 for 10x.
    coil_compression : int or None
        If set, compress to this number of virtual coils via SVD.
    target_size : (H, W)
        Default (218, 170) for 3T Calgary data.
    seed : int
    """

    # Calgary scanner coil counts
    COIL_COUNTS = {
        '3T': 12,
        '7T': 32,
    }

    def __init__(
        self,
        root: str | Path,
        split: str = 'train',
        acceleration: float = 5.0,
        mask_type: str = 'random',
        center_fraction: Optional[float] = None,
        coil_compression: Optional[int] = None,
        target_size: tuple[int, int] = (218, 170),
        seed: int = 42,
        transform: Optional[Callable] = None,
    ):
        super().__init__()
        self.root   = Path(root)
        self.split  = split.capitalize()   # Train / Val / Test
        self.acceleration  = acceleration
        self.mask_type     = mask_type
        self.center_fraction = center_fraction or (0.08 if acceleration <= 5 else 0.04)
        self.coil_compression = coil_compression
        self.target_size   = target_size
        self.seed   = seed
        self.transform = transform

        self._index = self._build_index()

    def _build_index(self) -> list[tuple[Path, int]]:
        split_dir = self.root / self.split
        if not split_dir.exists():
            # Try lowercase
            split_dir = self.root / self.split.lower()
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory not found: {split_dir}\n"
                f"Download from https://sites.google.com/view/calgary-campinas-dataset"
            )

        h5_files = sorted(split_dir.glob('*.h5'))
        index = []
        for fpath in h5_files:
            with h5py.File(fpath, 'r') as hf:
                n_slices = hf['kspace'].shape[0]
                for s in range(n_slices):
                    index.append((fpath, s))
        return index

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        fpath, slice_idx = self._index[idx]

        with h5py.File(fpath, 'r') as hf:
            kspace_np = hf['kspace'][slice_idx]   # (N_c, H, W), complex64

        kspace = torch.from_numpy(kspace_np.astype(np.complex64))   # (N_c, H, W)
        N_c, H, W = kspace.shape

        # Optional coil compression
        if self.coil_compression is not None and N_c > self.coil_compression:
            kspace = self._coil_compress(kspace, self.coil_compression)
            N_c = self.coil_compression

        # Centre-crop to target size
        H_t, W_t = self.target_size
        if H != H_t or W != W_t:
            from dqwnet.evolution.data_consistency import ifft2c, fft2c
            imgs = ifft2c(kspace.unsqueeze(0)).squeeze(0)
            h0 = max(0, (H - H_t) // 2)
            w0 = max(0, (W - W_t) // 2)
            imgs = imgs[:, h0:h0+H_t, w0:w0+W_t]
            kspace = fft2c(imgs.unsqueeze(0)).squeeze(0)

        H, W = self.target_size
        N_c  = kspace.shape[0]

        # Generate mask
        rng_seed = (self.seed + idx) if self.split.lower() == 'train' else self.seed
        mask = create_mask(
            shape=(H, W),
            acceleration=self.acceleration,
            mask_type=self.mask_type,
            center_fraction=self.center_fraction,
            seed=rng_seed,
        )

        kspace_under, mask_4d = mask_to_kspace(
            kspace.unsqueeze(0), mask.unsqueeze(0).unsqueeze(0)
        )
        kspace_under = kspace_under.squeeze(0)
        mask_4d      = mask_4d.squeeze(0)

        # Ground truth via RSS
        from dqwnet.utils.coil_ops import rss_from_kspace
        target = rss_from_kspace(kspace.unsqueeze(0)).squeeze(0)
        target = target / (target.max() + 1e-8)

        sample = {
            'kspace_under': kspace_under,
            'kspace_full':  kspace,
            'mask':         mask_4d,
            'target':       target,
            'fname':        fpath.name,
            'slice_idx':    slice_idx,
        }

        if self.transform:
            sample = self.transform(sample)
        return sample

    @staticmethod
    def _coil_compress(kspace: torch.Tensor, n_virt: int) -> torch.Tensor:
        """
        Virtual coil compression via truncated SVD.
        Projects N_c coils → n_virt virtual coils.
        """
        Nc, H, W = kspace.shape
        mat = kspace.reshape(Nc, H * W)               # (Nc, H*W)
        U, S, Vh = torch.linalg.svd(mat, full_matrices=False)
        # U: (Nc, Nc), S: (Nc,), Vh: (Nc, H*W)
        compressed = U[:, :n_virt].conj().T @ mat     # (n_virt, H*W)
        return compressed.reshape(n_virt, H, W)


def get_calgary_loaders(
    root: str,
    acceleration: float = 5.0,
    batch_size: int = 1,
    num_workers: int = 4,
    coil_compression: int = 12,
) -> tuple[DataLoader, DataLoader]:
    """Return train/val DataLoaders for Calgary-Campinas."""
    train_ds = CalgaryDataset(root, split='train', acceleration=acceleration,
                              coil_compression=coil_compression)
    val_ds   = CalgaryDataset(root, split='val',   acceleration=acceleration,
                              coil_compression=coil_compression)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    return train_loader, val_loader
