"""
model.py — DQW-Net: Main nn.Module.

DQW-Net Architecture Summary
==============================
Input:  Under-sampled k-space Y ∈ ℂ^{B × N_c × H × W}
Output: Reconstructed image x̂ ∈ ℝ^{B × H × W} (magnitude)

Pipeline
--------
  1. [SpinorInit]    Project zero-filled k-space Y_zf → spinor Ψ(0) ∈ ℂ^{B×N×N_c×4}
  2. [GraphBuild]    Construct k-NN graph G on k-space sampling pattern
  3. [DiracOperator] Assemble learnable Discrete Dirac Operator D(θ)
  4. [DQWEvolution]  Run S Strang-splitting steps: Ψ(0) → Ψ(T)
  5. [Readout]       Project Ψ(T) → complex k-space → IFFT → SENSE → |·|

Learnable Parameters
--------------------
  θ_ij  : edge coupling constants (DiracOperator.theta_edge, .log_theta_base)
  σ     : Gaussian kernel bandwidth (DiracOperator.log_sigma)
  m₁…m₄ : mass terms (MassEvolution.mass)
  T     : total evolution time (DQWEvolution.log_T)
  W_proj: spinor projection matrix (SpinorProjection.W_real, .W_imag)

The parameter count is dramatically smaller than CNN/Transformer baselines,
as the core physics is encoded in the quantum walk dynamics rather than
millions of weight matrix entries.

References
----------
  [1] DQW-Net paper (IEEE SPL), Sections 4.1–4.3
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from dqwnet.operators.clifford import SpinorProjection
from dqwnet.operators.graph import build_kspace_graph, GraphData
from dqwnet.operators.dirac import DiracOperator
from dqwnet.evolution.mass_evolution import MassEvolution
from dqwnet.evolution.strang_splitting import DQWEvolution
from dqwnet.evolution.data_consistency import fft2c, ifft2c
from dqwnet.utils.coil_ops import (
    estimate_sensitivity_maps_acs,
    sense_combine,
    rss_reconstruction,
    reconstruct_from_spinor,
    normalise_image,
)


class DQWNet(nn.Module):
    """
    Dirac-Operator Driven Quantum Walk Network for Accelerated MRI Reconstruction.

    Parameters
    ----------
    image_shape : (H, W)
        Full k-space / image dimensions (e.g., (320, 320)).
    num_coils : int
        Number of receiver coils N_c (e.g., 16).
    acceleration : float
        Target acceleration factor R (e.g., 4, 8, 10).
    k_neighbors : int
        k-NN graph connectivity (default 8, from paper Section 5.2).
    num_steps : int
        Number of Strang splitting steps S (default 10).
    mask_type : str
        'random' or 'uniform' undersampling pattern.
    center_fraction : float
        ACS region fraction (default 0.08).
    lambda_dc : float
        Data consistency strength (default 1.0 = hard).
    use_sensitivity_maps : bool
        If True, use learned SENSE combination; else use RSS.
    dtype : torch.dtype
        Complex dtype (torch.complex64 recommended for GPU training).
    """

    def __init__(
        self,
        image_shape: tuple[int, int] = (320, 320),
        num_coils: int = 16,
        acceleration: float = 4.0,
        k_neighbors: int = 8,
        num_steps: int = 10,
        mask_type: str = 'random',
        center_fraction: float = 0.08,
        lambda_dc: float = 1.0,
        use_sensitivity_maps: bool = True,
        dtype: torch.dtype = torch.complex64,
    ):
        super().__init__()

        self.image_shape = image_shape
        self.num_coils   = num_coils
        self.acceleration = acceleration
        self.num_steps   = num_steps
        self.dtype       = dtype
        self.use_sensitivity_maps = use_sensitivity_maps

        H, W = image_shape

        # ── Spinor initialisation (learnable projection) ────────────────────
        self.spinor_proj = SpinorProjection(dtype=dtype)

        # ── Mass evolution (learnable mass terms m₁…m₄) ────────────────────
        self.mass_evol = MassEvolution(init_mass=0.1, dtype=dtype)

        # ── Graph and Dirac Operator ───────────────────────────────────────
        # The graph is built dynamically from the input mask.
        # We pre-build a default graph for parameter initialisation.
        self.k_neighbors  = k_neighbors

        # Default graph (placeholder — rebuilt per-batch from input mask)
        from dqwnet.utils.masking import create_mask
        default_mask = create_mask(
            shape=image_shape,
            acceleration=acceleration,
            mask_type=mask_type,
            center_fraction=center_fraction,
            seed=42,
        )
        self._default_graph = build_kspace_graph(
            kspace_mask=default_mask,
            num_coils=num_coils,
            k_neighbors=k_neighbors,
        )
        self.dirac = DiracOperator(self._default_graph, dtype=dtype)

        # ── Strang splitting evolution (learnable time T) ──────────────────
        self.evolution = DQWEvolution(
            dirac=self.dirac,
            mass_evol=self.mass_evol,
            num_steps=num_steps,
            image_shape=image_shape,
            lambda_dc=lambda_dc,
        )

        # ── Sensitivity map refinement (lightweight CNN) ───────────────────
        if use_sensitivity_maps:
            self.smap_refine = SensitivityMapRefiner(num_coils=num_coils)

        # ── Readout: k-space → image ───────────────────────────────────────
        self.readout = Readout(image_shape=image_shape, num_coils=num_coils)

    def forward(
        self,
        kspace_under: torch.Tensor,
        mask: torch.Tensor,
        sensitivity_maps: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Full DQW-Net forward pass.

        Parameters
        ----------
        kspace_under : complex Tensor, shape (B, N_c, H, W)
            Zero-filled undersampled k-space (unacquired lines = 0).
        mask : BoolTensor, shape (1, 1, H, W) or (B, 1, H, W)
            Undersampling mask (True = acquired).
        sensitivity_maps : complex Tensor, optional, shape (B, N_c, H, W)
            Pre-computed coil sensitivity maps. If None, estimated from ACS.

        Returns
        -------
        dict with keys:
            'reconstruction'  : (B, H, W) float  — final RSS/SENSE magnitude image
            'kspace_pred'     : (B, N_c, H, W) complex — predicted full k-space
            'psi_T'           : (B, N, N_c, 4) complex — final spinor state Ψ(T)
            'evolution_time'  : scalar float — learned total time T
        """
        B, Nc, H, W = kspace_under.shape
        N = H * W   # number of graph nodes (full k-space grid)

        # ── Step 0: Sensitivity maps ───────────────────────────────────────
        if sensitivity_maps is None:
            smaps = estimate_sensitivity_maps_acs(kspace_under, acs_size=24)
        else:
            smaps = sensitivity_maps

        if self.use_sensitivity_maps and hasattr(self, 'smap_refine'):
            smaps = self.smap_refine(smaps)

        # ── Step 1: Zero-filled reconstruction & spinor initialisation ─────
        # Flatten H×W to N for spinor processing
        kspace_flat = kspace_under.permute(0, 2, 3, 1)  # (B, H, W, N_c)
        kspace_flat = kspace_flat.reshape(B, N, Nc)      # (B, N, N_c), complex

        # Project to 4-spinor: Ψ(0) ∈ ℂ^{B × N × N_c × 4}
        psi0 = self.spinor_proj(kspace_flat)  # (B, N, N_c, 4)

        # Ensure mask is (1,1,H,W) or (B,1,H,W)
        if mask.dim() == 2:
            mask_4d = mask.unsqueeze(0).unsqueeze(0)
        elif mask.dim() == 3:
            mask_4d = mask.unsqueeze(1)
        else:
            mask_4d = mask

        # ── Step 2: Quantum Walk Evolution (S Strang splitting steps) ──────
        psi_T = self.evolution(psi0, kspace_under, mask_4d)   # (B, N, N_c, 4)

        # ── Step 3: Readout — spinor → image ──────────────────────────────
        reconstruction, kspace_pred = self.readout(psi_T, smaps, image_shape=(H, W))

        return {
            'reconstruction': reconstruction,  # (B, H, W)
            'kspace_pred':    kspace_pred,      # (B, N_c, H, W)
            'psi_T':          psi_T,            # (B, N, N_c, 4)
            'evolution_time': self.evolution.T, # scalar
        }

    def count_parameters(self) -> int:
        """Count all trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def print_parameter_summary(self):
        """Print a structured summary of all learnable parameters."""
        print("\n" + "="*60)
        print("  DQW-Net Learnable Parameters")
        print("="*60)
        groups = [
            ("Spinor Projection (W_proj)", self.spinor_proj),
            ("Dirac Operator (θ, σ)", self.dirac),
            ("Mass Terms (m₁…m₄)", self.mass_evol),
            ("Evolution Time (T)", self.evolution),
        ]
        total = 0
        for name, module in groups:
            n = sum(p.numel() for p in module.parameters() if p.requires_grad)
            print(f"  {name:40s}: {n:,}")
            total += n
        if self.use_sensitivity_maps and hasattr(self, 'smap_refine'):
            n = sum(p.numel() for p in self.smap_refine.parameters()
                    if p.requires_grad)
            print(f"  {'Sensitivity Refinement CNN':40s}: {n:,}")
            total += n
        print("-"*60)
        print(f"  {'TOTAL':40s}: {total:,}")
        print("="*60 + "\n")


# ──────────────────────────────────────────────────────────────────────────────
# Sub-modules
# ──────────────────────────────────────────────────────────────────────────────

class SensitivityMapRefiner(nn.Module):
    """
    Lightweight CNN to refine ACS-estimated coil sensitivity maps.

    Architecture: 3-layer real-valued U-Net residual block applied to the
    real and imaginary parts of the sensitivity maps separately.
    """

    def __init__(self, num_coils: int = 16, hidden: int = 8):
        super().__init__()
        in_ch  = num_coils * 2   # real + imag per coil
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1, bias=False),
            nn.InstanceNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, bias=False),
            nn.InstanceNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, in_ch, 3, padding=1, bias=False),
        )

    def forward(self, smaps: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        smaps : complex Tensor, shape (B, N_c, H, W)

        Returns
        -------
        smaps_refined : complex Tensor, shape (B, N_c, H, W)
        """
        B, Nc, H, W = smaps.shape
        # Concatenate real and imaginary as channels
        x = torch.cat([smaps.real, smaps.imag], dim=1)   # (B, 2*Nc, H, W)
        dx = self.net(x)   # residual refinement
        x_refined = x + dx
        real_part = x_refined[:, :Nc]
        imag_part = x_refined[:, Nc:]
        smaps_refined = torch.complex(real_part, imag_part)

        # Re-normalise: Σ_c |s_c|² = 1 per pixel
        norm = smaps_refined.abs().pow(2).sum(dim=1, keepdim=True).sqrt().clamp(min=1e-8)
        return smaps_refined / norm


class Readout(nn.Module):
    """
    Project the final spinor Ψ(T) to the reconstructed MRI image.

    Pipeline: Ψ(T) → k-space prediction → IFFT → SENSE/RSS → magnitude
    """

    def __init__(self, image_shape: tuple[int, int], num_coils: int):
        super().__init__()
        self.image_shape = image_shape
        self.num_coils   = num_coils

    def forward(
        self,
        psi_T: torch.Tensor,
        smaps: Optional[torch.Tensor],
        image_shape: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        psi_T : complex Tensor, shape (B, N, N_c, 4)
        smaps : complex Tensor or None, shape (B, N_c, H, W)
        image_shape : (H, W)

        Returns
        -------
        image : float Tensor, shape (B, H, W)
        kspace_pred : complex Tensor, shape (B, N_c, H, W)
        """
        H, W = image_shape
        B, N, Nc, S = psi_T.shape

        # Extract complex signal from first two spinor components
        z = psi_T[..., 0] + 1j * psi_T[..., 1]   # (B, N, N_c)
        kspace_pred = z.view(B, H, W, Nc).permute(0, 3, 1, 2)  # (B, N_c, H, W)

        # IFFT to image domain
        coil_images = ifft2c(kspace_pred)   # (B, N_c, H, W)

        # Coil combination
        if smaps is not None:
            combined = sense_combine(coil_images, smaps)  # (B, H, W), complex
            image = combined.abs()
        else:
            image = rss_reconstruction(coil_images)       # (B, H, W), float

        return image, kspace_pred


# ──────────────────────────────────────────────────────────────────────────────
# Loss Functions
# ──────────────────────────────────────────────────────────────────────────────

class DQWLoss(nn.Module):
    """
    Composite loss for DQW-Net training.

    J(θ,m,T) = w_l2 · L₂(image) + w_ksp · L₂(kspace) + w_ssim · (1 − SSIM)

    The image-domain L₂ loss is the primary term described in the paper (Eq. 7):
        J = ½ ‖x(T) − x_gt‖²

    k-Space supervision provides additional gradient signal during early training.
    SSIM term encourages perceptual quality.
    """

    def __init__(
        self,
        w_l2:   float = 1.0,
        w_ksp:  float = 0.5,
        w_ssim: float = 0.1,
    ):
        super().__init__()
        self.w_l2   = w_l2
        self.w_ksp  = w_ksp
        self.w_ssim = w_ssim

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        target_image: torch.Tensor,
        target_kspace: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Parameters
        ----------
        outputs : dict from DQWNet.forward()
        target_image  : float Tensor, shape (B, H, W)
        target_kspace : complex Tensor, shape (B, N_c, H, W)

        Returns
        -------
        losses : dict with 'total', 'l2_image', 'l2_kspace', 'ssim_loss'
        """
        from dqwnet.utils.metrics import compute_ssim

        pred_image  = outputs['reconstruction']   # (B, H, W)
        pred_kspace = outputs['kspace_pred']       # (B, N_c, H, W)

        # Image-domain L₂ (primary loss — paper Eq. 7)
        l2_image = 0.5 * F.mse_loss(pred_image, target_image)

        # k-Space L₂ (auxiliary)
        l2_kspace = 0.5 * (
            F.mse_loss(pred_kspace.real, target_kspace.real)
            + F.mse_loss(pred_kspace.imag, target_kspace.imag)
        )

        # SSIM loss
        ssim_val = compute_ssim(
            pred_image.unsqueeze(1),
            target_image.unsqueeze(1),
            data_range=target_image.max().item(),
        )
        ssim_loss = 1.0 - ssim_val

        total = (
            self.w_l2   * l2_image
            + self.w_ksp  * l2_kspace
            + self.w_ssim * ssim_loss
        )

        return {
            'total':      total,
            'l2_image':   l2_image,
            'l2_kspace':  l2_kspace,
            'ssim_loss':  ssim_loss,
        }
