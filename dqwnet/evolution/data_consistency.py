"""
data_consistency.py — k-Space Data Consistency Layer.

Mathematical Description
------------------------
After each Dirac evolution step, the signal is brought back to the k-space
domain (via FFT) and the *measured* k-space lines are reinstated:

    DC(Ỹ)[k] = { Y[k]     if k ∈ Ω    (acquired lines)
                { Ỹ[k]    if k ∉ Ω    (unacquired lines, model prediction)

where Ω is the undersampling mask, Y is the measured k-space data, and
Ỹ = F(x) is the k-space of the current reconstruction estimate.

In the Strang splitting step (Eq. 5 of the paper), this appears as:

    Ψ̃_{s+½} = F⁻¹ ( DC ( F ( e^{−iDΔt} Ψ_{s+½} ) ) )

Implementation Note
-------------------
The spinor field Ψ ∈ ℂ^{B × N × N_c × 4} is projected to a complex
image/k-space (using only the first two spinor components as real/imaginary)
for the FFT-based data consistency, then the 4-spinor is reconstructed.

References
----------
  [1] DQW-Net paper, Eq. (5)
  [2] Sriram et al., "End-to-End Variational Networks", MICCAI 2020
"""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange


class DataConsistency(nn.Module):
    """
    Strict k-space data consistency projection.

    For acquired k-space lines (mask=True), the measured data Y is restored.
    For unacquired lines (mask=False), the network's prediction is kept.

    This is a *non-parametric* layer (no learnable parameters). However,
    it plays a critical role in constraining the quantum walk to be
    physically consistent with the MRI acquisition model.

    Parameters
    ----------
    lambda_dc : float
        Data consistency strength:
          - 1.0 = hard DC (exactly replace acquired lines with Y)
          - ∈ (0,1) = soft DC (weighted combination for noisy k-space)
    """

    def __init__(self, lambda_dc: float = 1.0):
        super().__init__()
        self.lambda_dc = lambda_dc

    def forward(
        self,
        psi: torch.Tensor,
        kspace_meas: torch.Tensor,
        mask: torch.Tensor,
        image_shape: tuple[int, int],
    ) -> torch.Tensor:
        """
        Apply data consistency to the spinor field.

        Parameters
        ----------
        psi : complex Tensor, shape (B, N, N_c, 4)
            Current spinor state. N = N_k (k-space nodes) when working in
            k-space domain.
        kspace_meas : complex Tensor, shape (B, N_c, H, W)
            Measured (under-sampled) k-space data.
        mask : BoolTensor, shape (1, 1, H, W) or (B, 1, H, W)
            True where k-space is acquired.
        image_shape : (H, W)
            Full k-space / image grid dimensions.

        Returns
        -------
        psi_dc : complex Tensor, shape (B, N, N_c, 4)
            Spinor with data-consistent k-space.
        """
        H, W = image_shape
        B, N, Nc, S = psi.shape

        # ── Project spinor → complex signal ──────────────────────────────
        # Use first two spinor components as real/imaginary of k-space signal
        signal = spinor_to_kspace_grid(psi, H, W)  # (B, N_c, H, W)

        # ── Data consistency replacement ──────────────────────────────────
        mask_f = mask.float()                         # (1,1,H,W)
        signal_dc = (
            mask_f * (self.lambda_dc * kspace_meas
                      + (1 - self.lambda_dc) * signal)
            + (1 - mask_f) * signal
        )  # (B, N_c, H, W)

        # ── Project back to spinor ─────────────────────────────────────────
        psi_dc = kspace_grid_to_spinor(signal_dc, psi)  # (B, N, N_c, 4)

        return psi_dc


class SoftDataConsistency(nn.Module):
    """
    Learnable soft data consistency with a trainable λ parameter.

    λ_dc is initialised to 1.0 and optimised during training, allowing the
    network to learn the optimal trade-off between data fidelity and smoothness
    in the presence of noise.
    """

    def __init__(self, init_lambda: float = 1.0):
        super().__init__()
        # Parameterise via sigmoid to keep λ ∈ (0, 1)
        init_logit = torch.tensor(init_lambda).logit().item() if init_lambda < 1.0 else 10.0
        self.lambda_logit = nn.Parameter(torch.tensor(init_logit))

    @property
    def lambda_dc(self) -> torch.Tensor:
        return torch.sigmoid(self.lambda_logit)

    def forward(self, psi, kspace_meas, mask, image_shape):
        lam = self.lambda_dc
        H, W = image_shape
        signal = spinor_to_kspace_grid(psi, H, W)
        mask_f = mask.float()
        signal_dc = mask_f * (lam * kspace_meas + (1 - lam) * signal) + (1 - mask_f) * signal
        return kspace_grid_to_spinor(signal_dc, psi)


# ──────────────────────────────────────────────────────────────────────────────
# Helper: spinor ↔ k-space grid conversions
# ──────────────────────────────────────────────────────────────────────────────

def spinor_to_kspace_grid(
    psi: torch.Tensor,
    H: int,
    W: int,
) -> torch.Tensor:
    """
    Project a k-space spinor field Ψ ∈ ℂ^{B×N×N_c×4} to a 2D k-space grid
    ℂ^{B×N_c×H×W} by mapping the first two spinor components (real/imag).

    For nodes that correspond to *sampled* k-space positions, their first two
    spinor components carry the signal. Unsampled positions remain zero.

    Parameters
    ----------
    psi : complex Tensor, shape (B, N, N_c, 4)
    H, W : int — full k-space grid size

    Returns
    -------
    kspace_grid : complex Tensor, shape (B, N_c, H, W)
    """
    B, N, Nc, S = psi.shape
    # The complex value encoded in first two spinor components
    z = psi[..., 0] + 1j * psi[..., 1]    # (B, N, N_c)

    # For a k-space graph with N = H*W/R sampled points, we scatter back
    # Here we assume psi stores a flattened k-space image of size H*W
    # (padded with zeros for unsampled positions)
    if N == H * W:
        # Full k-space (zero-padded)
        kspace_grid = z.view(B, H, W, Nc).permute(0, 3, 1, 2)  # (B,Nc,H,W)
    else:
        # Sparse k-space: scatter back to full grid (positions tracked externally)
        # For now: reshape to H×W with zero-padding handled by initialisation
        kspace_grid = z.view(B, H, W, Nc).permute(0, 3, 1, 2)  # fallback

    return kspace_grid


def kspace_grid_to_spinor(
    kspace_grid: torch.Tensor,
    psi_ref: torch.Tensor,
) -> torch.Tensor:
    """
    Convert k-space grid ℂ^{B×N_c×H×W} back to spinor field ℂ^{B×N×N_c×4}.

    Updates only the first two spinor components (real/imag) from the k-space;
    the remaining two spinor components (magnitude/phase) are left unchanged.

    Parameters
    ----------
    kspace_grid : complex Tensor, shape (B, N_c, H, W)
    psi_ref : complex Tensor, shape (B, N, N_c, 4)
        Reference spinor whose shape and non-signal components are preserved.

    Returns
    -------
    psi_new : complex Tensor, shape (B, N, N_c, 4)
    """
    B, Nc, H, W = kspace_grid.shape
    N = psi_ref.shape[1]

    # Flatten H,W → N
    z = kspace_grid.permute(0, 2, 3, 1).reshape(B, H * W, Nc)  # (B,N,Nc)

    if N < H * W:
        # Sparse case: take only the sampled positions
        z = z[:, :N, :]

    # Reconstruct spinor: update real/imag from k-space
    psi_new = psi_ref.clone()
    psi_new[..., 0] = z.real.to(psi_ref.dtype)    # real part → spinor component 0
    psi_new[..., 1] = z.imag.to(psi_ref.dtype)    # imag part → spinor component 1
    return psi_new


def fft2c(x: torch.Tensor) -> torch.Tensor:
    """Centred 2D FFT along last two spatial dimensions."""
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    x = torch.fft.fft2(x, norm='ortho')
    x = torch.fft.fftshift(x, dim=(-2, -1))
    return x


def ifft2c(x: torch.Tensor) -> torch.Tensor:
    """Centred 2D inverse FFT along last two spatial dimensions."""
    x = torch.fft.ifftshift(x, dim=(-2, -1))
    x = torch.fft.ifft2(x, norm='ortho')
    x = torch.fft.fftshift(x, dim=(-2, -1))
    return x
