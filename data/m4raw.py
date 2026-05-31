"""
m4raw.py — M4Raw Multi-Contrast Multi-Coil Dataset Loader.

M4Raw: Multi-contrast, multi-repetition, and multi-channel MRI dataset
for joint analysis. Contains both knee and brain acquisitions.

Download
--------
    https://github.com/chunmeifeng/M4Raw (Zenodo link)

File Format
-----------
.h5 files with keys: 'kspace', 'reconstruction_rss', and contrast metadata.

References
----------
  [1] Feng et al., "M4Raw: A Multi-contrast, Multi-repetition, Multi-channel
      MRI k-space Dataset for Low-field MRI Research", arXiv 2023
  [2] DQW-Net paper, Section 5.1
"""

from __future__ import annotations

import os
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional

from dqwnet.utils.masking import create_mask, mask_to_kspace


class M4RawDataset(Dataset):
    """
    M4Raw multi-contrast, multi-coil MRI dataset.

    Parameters
    ----------
    root : str or Path
        Root directory of M4Raw dataset.
    anatomy : str
        'knee' or 'brain'.
    contrasts : list[str]
        List of contrasts to include. E.g., ['T1', 'T2', 'PD'] for brain.
        Defaults to all available.
    acceleration : float
        Undersampling acceleration factor.
    mask_type : str
        'random' (default) or 'uniform'.
    center_fraction : float
        ACS fraction.
    split : str
        'train', 'val', or 'test'.
    split_ratio : tuple[float, float]
        (train_frac, val_frac). Test = 1 - train - val.
    target_size : (H, W)
        Crop size.
    seed : int
    """

    # Known contrasts in M4Raw
    BRAIN_CONTRASTS  = ['T1', 'T2', 'FLAIR', 'PD']
    KNEE_CONTRASTS   = ['PD', 'PDFS', 'T1', 'T2']

    def __init__(
        self,
        root: str | Path,
        anatomy: str = 'brain',
        contrasts: Optional[list[str]] = None,
        acceleration: float = 4.0,
        mask_type: str = 'random',
        center_fraction: float = 0.08,
        split: str = 'train',
        split_ratio: tuple[float, float] = (0.7, 0.15),
        target_size: tuple[int, int] = (320, 320),
        seed: int = 42,
        transform=None,
    ):
        super().__init__()
        self.root          = Path(root)
        self.anatomy       = anatomy.lower()
        self.acceleration  = acceleration
        self.mask_type     = mask_type
        self.center_fraction = center_fraction
        self.split         = split
        self.target_size   = target_size
        self.seed          = seed
        self.transform     = transform

        default_contrasts = (
            self.BRAIN_CONTRASTS if anatomy == 'brain' else self.KNEE_CONTRASTS
        )
        self.contrasts = contrasts or default_contrasts

        self._index = self._build_index(split_ratio)

    def _build_index(self, split_ratio) -> list[tuple[Path, int, str]]:
        """Build index of (filepath, slice_idx, contrast) tuples."""
        anat_dir = self.root / self.anatomy
        if not anat_dir.exists():
            anat_dir = self.root   # try root directly

        h5_files = sorted(anat_dir.glob('**/*.h5'))
        if not h5_files:
            raise FileNotFoundError(
                f"No .h5 files found in {anat_dir}\n"
                f"Download M4Raw from https://github.com/chunmeifeng/M4Raw"
            )

        # Split files into train/val/test
        rng = np.random.RandomState(self.seed)
        n = len(h5_files)
        idx = rng.permutation(n)
        n_train = int(n * split_ratio[0])
        n_val   = int(n * split_ratio[1])

        if self.split == 'train':
            files = [h5_files[i] for i in idx[:n_train]]
        elif self.split == 'val':
            files = [h5_files[i] for i in idx[n_train:n_train+n_val]]
        else:
            files = [h5_files[i] for i in idx[n_train+n_val:]]

        index = []
        for fpath in files:
            try:
                with h5py.File(fpath, 'r') as hf:
                    # Determine contrast from filename or metadata
                    contrast = self._infer_contrast(fpath, hf)
                    if contrast not in self.contrasts:
                        continue
                    n_slices = hf['kspace'].shape[0]
                    for s in range(n_slices):
                        index.append((fpath, s, contrast))
            except Exception as e:
                print(f"Warning: skipping {fpath.name}: {e}")

        return index

    @staticmethod
    def _infer_contrast(fpath: Path, hf: h5py.File) -> str:
        """Infer MRI contrast from filename or HDF5 attributes."""
        name = fpath.stem.upper()
        for c in ['FLAIR', 'PDFS', 'T1', 'T2', 'PD']:
            if c in name:
                return c
        # Try attributes
        if 'contrast' in hf.attrs:
            return hf.attrs['contrast'].decode() if isinstance(
                hf.attrs['contrast'], bytes) else hf.attrs['contrast']
        return 'UNKNOWN'

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        fpath, slice_idx, contrast = self._index[idx]

        with h5py.File(fpath, 'r') as hf:
            kspace_np = hf['kspace'][slice_idx]          # (N_c, H, W), complex64
            if 'reconstruction_rss' in hf:
                target_np = hf['reconstruction_rss'][slice_idx]
            else:
                target_np = None

        kspace = torch.from_numpy(kspace_np.astype(np.complex64))  # (N_c, H, W)
        N_c, H, W = kspace.shape

        # Centre-crop
        H_t, W_t = self.target_size
        if H != H_t or W != W_t:
            from dqwnet.evolution.data_consistency import ifft2c, fft2c
            imgs = ifft2c(kspace.unsqueeze(0)).squeeze(0)
            h0   = max(0, (H - H_t) // 2)
            w0   = max(0, (W - W_t) // 2)
            imgs = imgs[:, h0:h0+H_t, w0:w0+W_t]
            kspace = fft2c(imgs.unsqueeze(0)).squeeze(0)
            if target_np is not None:
                target_np = target_np[h0:h0+H_t, w0:w0+W_t]

        H, W = self.target_size

        # Generate mask
        rng_seed = (self.seed + idx) if self.split == 'train' else self.seed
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

        # Target image
        if target_np is not None:
            target = torch.from_numpy(target_np.astype(np.float32))
        else:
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
            'contrast':     contrast,
            'anatomy':      self.anatomy,
        }

        if self.transform:
            sample = self.transform(sample)
        return sample


def get_m4raw_loaders(
    root: str,
    anatomy: str = 'brain',
    acceleration: float = 4.0,
    batch_size: int = 1,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader]:
    train_ds = M4RawDataset(root, anatomy=anatomy, acceleration=acceleration, split='train')
    val_ds   = M4RawDataset(root, anatomy=anatomy, acceleration=acceleration, split='val')
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                   num_workers=num_workers, pin_memory=True),
        DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                   num_workers=num_workers, pin_memory=True),
    )
