"""
coil_ops.py — Multi-Coil MRI Operations.

Implements coil sensitivity estimation and image combination for multi-coil
parallel MRI acquisition as used in DQW-Net.

Operations
----------
  • RSS (Root Sum of Squares) — simple coil combination
  • SENSE-style combination using coil sensitivity maps
  • ESPIRiT-based sensitivity map estimation (from CalibrationRegion)
  • Zero-filled reconstruction from undersampled k-space

References
----------
  [1] Pruessmann et al., "SENSE: Sensitivity Encoding", Magn. Res. Med. 1999
  [2] Uecker et al., "ESPIRiT — An Eigenvalue Approach", Magn. Res. Med. 2014
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from dqwnet.evolution.data_consistency import fft2c, ifft2c


# ──────────────────────────────────────────────────────────────────────────────
# Root Sum of Squares (RSS) Reconstruction
# ──────────────────────────────────────────────────────────────────────────────

def rss_reconstruction(images: torch.Tensor) -> torch.Tensor:
    """
    Root Sum of Squares multi-coil combination.

    x_rss = sqrt( Σ_c |x_c|² )

    Parameters
    ----------
    images : complex Tensor, shape (B, N_c, H, W)
        Per-coil complex images.

    Returns
    -------
    rss_image : float Tensor, shape (B, H, W)
    """
    return images.abs().pow(2).sum(dim=1).sqrt()   # (B, H, W)


def rss_from_kspace(kspace: torch.Tensor) -> torch.Tensor:
    """
    Directly compute RSS image from (zero-filled) multi-coil k-space.

    Parameters
    ----------
    kspace : complex Tensor, shape (B, N_c, H, W)

    Returns
    -------
    rss : float Tensor, shape (B, H, W)
    """
    images = ifft2c(kspace)    # (B, N_c, H, W)
    return rss_reconstruction(images)


# ──────────────────────────────────────────────────────────────────────────────
# Coil Sensitivity Estimation
# ──────────────────────────────────────────────────────────────────────────────

def estimate_sensitivity_maps_acs(
    kspace: torch.Tensor,
    acs_size: int = 24,
    method: str = 'rss',
) -> torch.Tensor:
    """
    Estimate coil sensitivity maps from the ACS (auto-calibration signal) region.

    Parameters
    ----------
    kspace : complex Tensor, shape (B, N_c, H, W)
        Under-sampled or fully-sampled k-space.
    acs_size : int
        Number of ACS lines (centre of k-space).
    method : str
        'rss' — simple RSS normalisation
        'espirit' — ESPIRiT (requires sigpy, falls back to RSS if unavailable)

    Returns
    -------
    smaps : complex Tensor, shape (B, N_c, H, W)
        Normalised coil sensitivity maps (∑|smap|² = 1 at each pixel).
    """
    B, Nc, H, W = kspace.shape

    # Extract ACS region (centre of k-space)
    acs_start = (W - acs_size) // 2
    acs_end   = acs_start + acs_size
    kspace_acs = kspace.clone()
    kspace_acs[..., :acs_start]  = 0
    kspace_acs[..., acs_end:]    = 0

    # Low-resolution per-coil images from ACS
    coil_images_lr = ifft2c(kspace_acs)   # (B, N_c, H, W)

    if method == 'espirit':
        try:
            return _espirit_sensitivity(coil_images_lr)
        except ImportError:
            pass  # Fall back to RSS

    # RSS normalisation
    rss_img = rss_reconstruction(coil_images_lr).unsqueeze(1)   # (B, 1, H, W)
    smaps = coil_images_lr / (rss_img + 1e-8)    # (B, N_c, H, W)
    return smaps


def _espirit_sensitivity(coil_images: torch.Tensor) -> torch.Tensor:
    """
    ESPIRiT-based sensitivity map estimation via eigenvector analysis.
    Falls back gracefully to RSS normalisation if sigpy is unavailable.
    """
    try:
        import sigpy as sp
        import sigpy.mri as mri
        B, Nc, H, W = coil_images.shape
        smaps = []
        for b in range(B):
            imgs_np = coil_images[b].cpu().numpy()   # (Nc, H, W)
            ksp_np  = torch.fft.fftshift(
                torch.fft.fft2(coil_images[b], norm='ortho'), dim=(-2, -1)
            ).cpu().numpy()
            smap = mri.app.EspiritCalib(ksp_np).run()   # (Nc, H, W)
            smaps.append(torch.tensor(smap))
        return torch.stack(smaps).to(coil_images.device)
    except (ImportError, Exception):
        rss = coil_images.abs().pow(2).sum(1, keepdim=True).sqrt()
        return coil_images / (rss + 1e-8)


# ──────────────────────────────────────────────────────────────────────────────
# SENSE Combination
# ──────────────────────────────────────────────────────────────────────────────

def sense_combine(
    coil_images: torch.Tensor,
    smaps: torch.Tensor,
) -> torch.Tensor:
    """
    SENSE coil combination (maximum likelihood for independent Gaussian noise).

    x_SENSE = Σ_c S_c* · x_c / Σ_c |S_c|²

    Parameters
    ----------
    coil_images : complex Tensor, shape (B, N_c, H, W)
    smaps       : complex Tensor, shape (B, N_c, H, W)

    Returns
    -------
    combined : complex Tensor, shape (B, H, W)
    """
    numerator   = (smaps.conj() * coil_images).sum(dim=1)     # (B, H, W)
    denominator = smaps.abs().pow(2).sum(dim=1) + 1e-8        # (B, H, W)
    return numerator / denominator


# ──────────────────────────────────────────────────────────────────────────────
# Normalisation Utilities
# ──────────────────────────────────────────────────────────────────────────────

def normalise_image(
    img: torch.Tensor,
    percentile: float = 99.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Normalise image magnitude to [0, 1] using a percentile of the target.

    Returns (normalised_image, scale_factor) so the normalisation is invertible.
    """
    img_abs = img.abs() if img.is_complex() else img
    B = img_abs.shape[0]
    flat = img_abs.reshape(B, -1)
    scale = torch.quantile(flat, percentile / 100.0, dim=1)  # (B,)
    scale = scale.view(B, *([1] * (img.dim() - 1))).clamp(min=1e-8)
    return img_abs / scale, scale


def reconstruct_from_spinor(
    psi: torch.Tensor,
    smaps: torch.Tensor,
    image_shape: tuple[int, int],
) -> torch.Tensor:
    """
    Reconstruct the final MRI image from the DQW-Net output spinor Ψ(T).

    Pipeline: Ψ(T) → complex k-space → IFFT → coil images → SENSE combine

    Parameters
    ----------
    psi : complex Tensor, shape (B, N, N_c, 4)
        Final spinor field from DQW evolution.
    smaps : complex Tensor, shape (B, N_c, H, W)
        Coil sensitivity maps.
    image_shape : (H, W)

    Returns
    -------
    image : complex Tensor, shape (B, H, W)
        Reconstructed complex image.
    """
    B, N, Nc, S = psi.shape
    H, W = image_shape

    # Extract k-space from spinor (first two components = real/imag)
    z = psi[..., 0] + 1j * psi[..., 1]   # (B, N, N_c)
    kspace_pred = z.view(B, H, W, Nc).permute(0, 3, 1, 2)  # (B, N_c, H, W)

    # IFFT to image domain
    coil_images = ifft2c(kspace_pred)   # (B, N_c, H, W)

    # SENSE combination
    if smaps is not None:
        image = sense_combine(coil_images, smaps)   # (B, H, W)
    else:
        image = rss_reconstruction(coil_images)     # (B, H, W), real

    return image
