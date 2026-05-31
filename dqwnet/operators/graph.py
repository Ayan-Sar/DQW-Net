"""
graph.py — k-NN Graph Construction from k-space Sampling Patterns.

Mathematical Background
-----------------------
Given multi-coil k-space measurements Y ∈ ℂ^{N_c × N_k}, we construct a
weighted undirected graph G = (V, E, W) where:

    V  : each vertex v_i corresponds to a (coil, k-space position) pair
    E  : edges encode spatial proximity and coil-sensitivity coupling
    W  : edge weights W_ij(θ) = softplus(θ_base) · exp(−‖p_i − p_j‖² / 2σ²)

The graph is built via k-Nearest Neighbours (k-NN) on the 3D position space
(k_x, k_y, coil_index/N_c), as described in Section 5.2 of the paper.

For each edge (i,j) we also store the unit-direction vector
    n_ij = (p_j − p_i) / ‖p_j − p_i‖ ∈ ℝ³
which defines the Clifford connection Γ_ij = n_x γ₁ + n_y γ₂ + n_z γ₃
used in the Discrete Dirac Operator.

References
----------
  [1] DQW-Net paper (IEEE SPL), Sections 3.1 and 5.2
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from sklearn.neighbors import NearestNeighbors
from typing import NamedTuple


# ──────────────────────────────────────────────────────────────────────────────
# Data structure returned by graph builder
# ──────────────────────────────────────────────────────────────────────────────

class GraphData(NamedTuple):
    """
    Lightweight container for the k-NN graph used by the Dirac operator.

    Fields
    ------
    num_nodes     : int  — total number of graph nodes N
    edge_index    : LongTensor (2, E) — COO edge list (src, dst)
    edge_weights  : FloatTensor (E,)  — initial (un-learnable) edge weights
    edge_dirs     : FloatTensor (E,3) — unit direction vectors n_ij
    node_positions: FloatTensor (N,3) — (k_x, k_y, coil_idx) positions
    """
    num_nodes: int
    edge_index: torch.Tensor
    edge_weights: torch.Tensor
    edge_dirs: torch.Tensor
    node_positions: torch.Tensor


# ──────────────────────────────────────────────────────────────────────────────
# Core graph builder
# ──────────────────────────────────────────────────────────────────────────────

def build_kspace_graph(
    kspace_mask: torch.Tensor,
    num_coils: int,
    k_neighbors: int = 8,
    coil_scale: float = 0.5,
) -> GraphData:
    """
    Build a k-NN graph from the under-sampled k-space acquisition pattern.

    The graph nodes are all (coil, k-space line) pairs. Node positions live in
    a 3D space (k_x_normalised, k_y_normalised, coil_idx_normalised), enabling
    the Dirac operator to couple both spatial frequency proximity and coil
    sensitivity structure.

    Parameters
    ----------
    kspace_mask : BoolTensor, shape (H, W) or (N_k,)
        True for sampled k-space positions. If 2D, sampled (ky, kx) lines.
    num_coils : int
        Number of receive coils N_c.
    k_neighbors : int
        Number of nearest neighbours (default 8, from paper Section 5.2).
    coil_scale : float
        Relative weight of the coil dimension vs. spatial frequency dimensions.
        0.5 means coil index contributes half as much as spatial position.

    Returns
    -------
    GraphData
        Complete graph specification for the Dirac operator.
    """
    device = kspace_mask.device

    # ── Extract sampled k-space positions ──────────────────────────────────
    if kspace_mask.dim() == 2:
        H, W = kspace_mask.shape
        ky_idx, kx_idx = torch.where(kspace_mask)
        # Normalise to [−1, 1]
        kx_norm = kx_idx.float() / (W - 1) * 2 - 1
        ky_norm = ky_idx.float() / (H - 1) * 2 - 1
    else:
        # 1D mask: assume columns are k-space lines along ky
        ky_idx = torch.where(kspace_mask)[0]
        kx_norm = torch.zeros_like(ky_idx, dtype=torch.float32)
        ky_norm = ky_idx.float() / (len(kspace_mask) - 1) * 2 - 1

    N_k = len(ky_idx)  # number of sampled k-space lines / points

    # ── Replicate positions for each coil ─────────────────────────────────
    # Node layout: [coil_0_line_0, coil_0_line_1, ..., coil_1_line_0, ...]
    # Total nodes N = N_c × N_k
    coil_indices = torch.arange(num_coils, device=device).float()
    coil_norm = coil_scale * (coil_indices / max(num_coils - 1, 1) * 2 - 1)  # [N_c]

    # Expand: (N_k,) → (N_c, N_k) → (N,)
    kx_all = kx_norm.unsqueeze(0).expand(num_coils, -1).reshape(-1)   # (N,)
    ky_all = ky_norm.unsqueeze(0).expand(num_coils, -1).reshape(-1)   # (N,)
    cz_all = coil_norm.unsqueeze(1).expand(-1, N_k).reshape(-1)       # (N,)

    # (N, 3) position matrix
    positions = torch.stack([kx_all, ky_all, cz_all], dim=-1)        # (N, 3)
    N = positions.shape[0]

    # ── Build k-NN graph ───────────────────────────────────────────────────
    pos_np = positions.cpu().numpy()
    nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1, algorithm='kd_tree',
                                metric='euclidean')
    nn_model.fit(pos_np)
    distances, indices = nn_model.kneighbors(pos_np)

    # Drop self-loops (first neighbour is always self with d=0)
    distances = distances[:, 1:]   # (N, k)
    indices   = indices[:, 1:]     # (N, k)

    # Build COO edge list (bidirectional)
    src = torch.arange(N, device=device).unsqueeze(1).expand(-1, k_neighbors).reshape(-1)
    dst = torch.tensor(indices, device=device).reshape(-1)

    # Direction vectors n_{i→j} = (pos_j − pos_i) / ‖…‖
    pos_src = positions[src]   # (E, 3)
    pos_dst = positions[dst]   # (E, 3)
    diff = pos_dst - pos_src   # (E, 3)
    dist = diff.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    edge_dirs = diff / dist    # (E, 3)  — unit direction vectors

    # Gaussian edge weights (un-learnable initialisation; learnable via DiracOperator)
    raw_dists = torch.tensor(distances.reshape(-1), device=device, dtype=torch.float32)
    sigma = raw_dists.median().clamp(min=1e-6)
    edge_weights = torch.exp(-raw_dists ** 2 / (2 * sigma ** 2))   # (E,)

    edge_index = torch.stack([src, dst], dim=0)   # (2, E)

    return GraphData(
        num_nodes=N,
        edge_index=edge_index,
        edge_weights=edge_weights,
        edge_dirs=edge_dirs.float(),
        node_positions=positions.float(),
    )


def build_image_grid_graph(
    height: int,
    width: int,
    k_neighbors: int = 8,
) -> GraphData:
    """
    Build a k-NN graph on a spatial image grid for spatial-domain processing.

    Alternative to k-space graph; useful for spatial-domain validation.
    Each pixel (y,x) becomes a graph node with position (x/W, y/H, 0).

    Parameters
    ----------
    height, width : int
        Image dimensions.
    k_neighbors : int
        Number of neighbours (typically 4 or 8).

    Returns
    -------
    GraphData
    """
    y_idx, x_idx = torch.meshgrid(
        torch.arange(height), torch.arange(width), indexing='ij'
    )
    kx_norm = x_idx.float().reshape(-1) / (width - 1) * 2 - 1
    ky_norm = y_idx.float().reshape(-1) / (height - 1) * 2 - 1
    kz_norm = torch.zeros_like(kx_norm)

    positions = torch.stack([kx_norm, ky_norm, kz_norm], dim=-1)  # (N, 3)
    N = positions.shape[0]

    pos_np = positions.numpy()
    nn_model = NearestNeighbors(n_neighbors=k_neighbors + 1, algorithm='kd_tree')
    nn_model.fit(pos_np)
    distances, indices = nn_model.kneighbors(pos_np)

    distances = distances[:, 1:]
    indices   = indices[:, 1:]

    src = torch.arange(N).unsqueeze(1).expand(-1, k_neighbors).reshape(-1)
    dst = torch.tensor(indices).reshape(-1)

    pos_src = positions[src]
    pos_dst = positions[dst]
    diff = pos_dst - pos_src
    dist = diff.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    edge_dirs = diff / dist

    raw_dists = torch.tensor(distances.reshape(-1), dtype=torch.float32)
    sigma = raw_dists.median().clamp(min=1e-6)
    edge_weights = torch.exp(-raw_dists ** 2 / (2 * sigma ** 2))

    return GraphData(
        num_nodes=N,
        edge_index=torch.stack([src, dst], dim=0),
        edge_weights=edge_weights,
        edge_dirs=edge_dirs.float(),
        node_positions=positions.float(),
    )
