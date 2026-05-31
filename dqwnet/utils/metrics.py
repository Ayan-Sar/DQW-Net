"""
metrics.py — Evaluation Metrics for Accelerated MRI Reconstruction.

Implements the three metrics used in DQW-Net evaluation:
    • PSNR  — Peak Signal-to-Noise Ratio (dB)
    • SSIM  — Structural Similarity Index
    • HFEN  — High-Frequency Error Norm

HFEN is the primary metric for evaluating the topological edge-preservation
advantage of DQW-Net over baselines (Section 5.3). It is computed as:

    HFEN(x̂, x) = ‖LoG(x̂) − LoG(x)‖_F / ‖LoG(x)‖_F

where LoG is the Laplacian-of-Gaussian filter (σ=1.5, kernel=15×15).
A lower HFEN means better preservation of high-frequency structures (edges,
fine texture) — the exact property DQW-Net's topological invariance targets.

References
----------
  [1] DQW-Net paper, Section 5.3
  [2] Ravishankar & Bresler, "MR Image Reconstruction From Highly Undersampled
      k-Space Data by Dictionary Learning", IEEE TMI 2011 (HFEN definition)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# PSNR
# ──────────────────────────────────────────────────────────────────────────────

def compute_psnr(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: Optional[float] = None,
    reduction: str = 'mean',
) -> torch.Tensor:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) in dB.

    PSNR = 20 · log₁₀(max_val / RMSE)

    Parameters
    ----------
    pred, target : Tensor, shape (B, H, W) or (B, C, H, W), float
        Predicted and ground truth images (magnitude images, normalised to [0,1]).
    data_range : float, optional
        Maximum data value. If None, uses target.max() per sample.
    reduction : str
        'mean' (default), 'none', or 'sum' over batch.

    Returns
    -------
    psnr : Tensor, scalar or (B,)
    """
    if pred.is_complex():
        pred   = pred.abs()
        target = target.abs()

    mse_per_sample = (pred - target).pow(2).mean(dim=list(range(1, pred.dim())))

    if data_range is None:
        max_val = target.flatten(1).max(dim=1).values   # (B,)
    else:
        max_val = torch.full((pred.shape[0],), data_range,
                             device=pred.device, dtype=pred.dtype)

    psnr = 20.0 * torch.log10(max_val / (mse_per_sample.sqrt() + 1e-12))

    if reduction == 'mean':
        return psnr.mean()
    elif reduction == 'sum':
        return psnr.sum()
    else:
        return psnr


# ──────────────────────────────────────────────────────────────────────────────
# SSIM
# ──────────────────────────────────────────────────────────────────────────────

def _gaussian_kernel_2d(kernel_size: int = 11, sigma: float = 1.5,
                         device=None, dtype=None) -> torch.Tensor:
    """Create a 2D Gaussian kernel for SSIM computation."""
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - kernel_size // 2
    g1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d)   # (K, K)
    return g2d.view(1, 1, kernel_size, kernel_size)


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    kernel_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
    K1: float = 0.01,
    K2: float = 0.03,
    reduction: str = 'mean',
) -> torch.Tensor:
    """
    Compute Structural Similarity Index (SSIM).

    Parameters
    ----------
    pred, target : Tensor, shape (B, H, W) or (B, 1, H, W), float32
    data_range : float
        Dynamic range of images (default 1.0 for normalised images).
    reduction : str
        'mean' or 'none'.

    Returns
    -------
    ssim : Tensor, scalar or (B,)
    """
    if pred.is_complex():
        pred   = pred.abs()
        target = target.abs()

    # Ensure (B, 1, H, W)
    if pred.dim() == 3:
        pred   = pred.unsqueeze(1)
        target = target.unsqueeze(1)

    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    kernel = _gaussian_kernel_2d(kernel_size, sigma,
                                  device=pred.device, dtype=pred.dtype)
    pad = kernel_size // 2

    mu1 = F.conv2d(pred,   kernel, padding=pad, groups=1)
    mu2 = F.conv2d(target, kernel, padding=pad, groups=1)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred   * pred,   kernel, padding=pad) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=pad) - mu2_sq
    sigma12   = F.conv2d(pred   * target, kernel, padding=pad) - mu1_mu2

    ssim_map = (
        (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    )   # (B, 1, H, W)

    ssim_per = ssim_map.mean(dim=(-3, -2, -1))   # (B,)

    if reduction == 'mean':
        return ssim_per.mean()
    return ssim_per


# ──────────────────────────────────────────────────────────────────────────────
# HFEN (High-Frequency Error Norm)
# ──────────────────────────────────────────────────────────────────────────────

def _log_kernel_2d(kernel_size: int = 15, sigma: float = 1.5,
                   device=None, dtype=None) -> torch.Tensor:
    """
    Laplacian-of-Gaussian (LoG) kernel for HFEN computation.

    LoG(x,y) = −(1/πσ⁴) [1 − (x²+y²)/2σ²] exp(−(x²+y²)/2σ²)
    """
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - kernel_size // 2
    xx, yy = torch.meshgrid(coords, coords, indexing='ij')
    rr = xx ** 2 + yy ** 2
    sigma2 = sigma ** 2
    log_kern = -(1 / (torch.pi * sigma2 ** 2)) * (1 - rr / (2 * sigma2)) * \
               torch.exp(-rr / (2 * sigma2))
    # Normalise so ∑kernel = 0
    log_kern = log_kern - log_kern.mean()
    return log_kern.view(1, 1, kernel_size, kernel_size)


def compute_hfen(
    pred: torch.Tensor,
    target: torch.Tensor,
    kernel_size: int = 15,
    sigma: float = 1.5,
    reduction: str = 'mean',
) -> torch.Tensor:
    """
    Compute High-Frequency Error Norm (HFEN).

    HFEN = ‖LoG(pred) − LoG(target)‖_F / ‖LoG(target)‖_F

    Lower is better. DQW-Net's topological spinor dynamics are specifically
    designed to preserve high-frequency anatomical edge structure, leading to
    significantly lower HFEN than Euclidean baselines.

    Parameters
    ----------
    pred, target : Tensor, shape (B, H, W) or (B, 1, H, W)
    reduction : str
        'mean' or 'none'.

    Returns
    -------
    hfen : Tensor, scalar or (B,)
    """
    if pred.is_complex():
        pred   = pred.abs()
        target = target.abs()

    if pred.dim() == 3:
        pred   = pred.unsqueeze(1)
        target = target.unsqueeze(1)

    kernel = _log_kernel_2d(kernel_size, sigma,
                             device=pred.device, dtype=pred.dtype)
    pad = kernel_size // 2

    log_pred   = F.conv2d(pred,   kernel, padding=pad)
    log_target = F.conv2d(target, kernel, padding=pad)

    diff_norm   = (log_pred - log_target).pow(2).sum(dim=(-3, -2, -1)).sqrt()
    target_norm = log_target.pow(2).sum(dim=(-3, -2, -1)).sqrt().clamp(min=1e-8)

    hfen_per = diff_norm / target_norm   # (B,)

    if reduction == 'mean':
        return hfen_per.mean()
    return hfen_per


# ──────────────────────────────────────────────────────────────────────────────
# Combined metric computation
# ──────────────────────────────────────────────────────────────────────────────

class ReconstructionMetrics(nn.Module):
    """
    All-in-one metric module computing PSNR, SSIM, HFEN simultaneously.

    Usage
    -----
    metrics = ReconstructionMetrics()
    result  = metrics(pred_image, target_image)
    # result: {'psnr': Tensor, 'ssim': Tensor, 'hfen': Tensor}
    """

    def __init__(self, data_range: float = 1.0):
        super().__init__()
        self.data_range = data_range

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        reduction: str = 'mean',
    ) -> dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        pred, target : Tensor, shape (B, H, W), float, normalised to [0, 1]
        """
        with torch.no_grad():
            psnr = compute_psnr(pred, target, data_range=self.data_range,
                                reduction=reduction)
            ssim = compute_ssim(pred, target, data_range=self.data_range,
                                reduction=reduction)
            hfen = compute_hfen(pred, target, reduction=reduction)

        return {'psnr': psnr, 'ssim': ssim, 'hfen': hfen}

    def format_results(self, results: dict[str, torch.Tensor]) -> str:
        """Pretty-print metric results."""
        lines = ["┌─────────────────────────────────┐"]
        lines.append("│  DQW-Net Reconstruction Metrics  │")
        lines.append("├─────────────────────────────────┤")
        for key, val in results.items():
            lines.append(f"│  {key.upper():5s}: {val.item():>10.4f}              │")
        lines.append("└─────────────────────────────────┘")
        return "\n".join(lines)
