
# DQW-Net: Dirac-Operator Driven Quantum Walk Reconstruction for Accelerated MRI

<p align="center">
  <img src="assets/architecture_diagram.png" alt="DQW-Net Architecture" width="800"/>
</p>

<p align="center">
  <a href="https://ieeexplore.ieee.org">
    <img src="https://img.shields.io/badge/IEEE-Signal%20Processing%20Letters-blue?style=flat-square&logo=ieee" alt="IEEE SPL"/>
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python" alt="Python"/>
  </a>
  <a href="https://pytorch.org">
    <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch" alt="PyTorch"/>
  </a>
  <img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="MIT License"/>
</p>

> **DQW-Net: Dirac-Operator Driven Quantum Walk Reconstruction for Accelerated MRI**  
> *IEEE Signal Processing Letters*, 2025.

---

## Overview

**DQW-Net** is a radically novel architecture for accelerated MRI reconstruction that departs entirely from the CNN/Transformer paradigm. Rather than learning heuristic feature mappings on a Euclidean pixel grid, DQW-Net:

1. **Models under-sampled k-space as a graph** — coil acquisition locations become nodes; spatial proximity and coil coupling define edges.
2. **Propagates 4-component spinor fields** — using the **Discrete Dirac Operator** constructed from Clifford Algebra $\mathcal{C}\ell_{3,0}(\mathbb{R})$, which acts on multi-spinors rather than scalar features.
3. **Evolves via Continuous-Time Quantum Walk (CTQW)** — governed by the Schrödinger equation with a Strang-splitting discretisation that is provably unitary.
4. **Optimises via the exact adjoint-state method** — continuous adjoint ODEs (Pontryagin) instead of heuristic backpropagation, guaranteeing convergence to a fixed point.

This is not an iterative unrolling. DQW-Net has a fundamentally different inductive bias: *topological invariants of anatomical structures are preserved as spinor phase information*, not learned as statistical correlations.

---

## Mathematical Foundation

### 3.1 Graph Formulation of k-Space

Let $\mathbf{Y} \in \mathbb{C}^{N_c \times N_k}$ denote the under-sampled multi-coil k-space. We map this to a graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{W})$ where each vertex $v_i$ corresponds to a coil acquisition location, and edge weights encode spatial proximity and coil coupling.

### 3.2 The Discrete Dirac Operator

The **Discrete Dirac Operator** $\mathcal{D}$ is constructed from Clifford Algebra $\mathcal{C}\ell_{3,0}(\mathbb{R})$ with generators $\gamma_1, \gamma_2, \gamma_3 \in \mathbb{C}^{4\times 4}$ satisfying:

$$\gamma_i^2 = -\mathbf{I}_4, \qquad \gamma_i\gamma_j = -\gamma_j\gamma_i \text{ for } i\neq j$$

The operator acts on spinor fields $\Psi \in \mathbb{C}^{N \times 4}$ via:

$$(\mathcal{D}\Psi)_i = \sum_{j \in \mathcal{N}(i)} \sqrt{W_{ij}} \, \Gamma_{ij} \, (\Psi_j - \Psi_i)$$

where $\Gamma_{ij} = n_x^{ij}\gamma_1 + n_y^{ij}\gamma_2 + n_z^{ij}\gamma_3$ is the **Clifford connection** for edge $(i \to j)$.

### 3.3 Dirac Quantum Walk (Strang Splitting)

The signal evolves via the Schrödinger equation:

$$i\frac{\partial \Psi}{\partial t} = (\mathcal{D} + \mathbf{M})\Psi$$

Discretised via the Strang symmetric splitting (per step of size $\Delta t = T/S$):

$$\Psi_{s+\frac{1}{2}} = e^{-i\mathbf{M}\Delta t/2}\Psi_s$$

$$\tilde{\Psi}_{s+\frac{1}{2}} = \mathcal{F}^{-1}\!\left(\mathrm{DC}\!\left(\mathcal{F}\!\left(e^{-i\mathcal{D}\Delta t}\Psi_{s+\frac{1}{2}}\right)\right)\right)$$

$$\Psi_{s+1} = e^{-i\mathbf{M}\Delta t/2}\tilde{\Psi}_{s+\frac{1}{2}}$$

The Dirac exponential $e^{-i\mathcal{D}\Delta t}$ is computed via the **exactly unitary Cayley (Crank-Nicolson) transform**:

$$e^{-i\mathcal{D}\Delta t} \approx \left(\mathbf{I} + \tfrac{i\mathcal{D}\Delta t}{2}\right)^{-1}\!\left(\mathbf{I} - \tfrac{i\mathcal{D}\Delta t}{2}\right)$$

### 3.4 Adjoint-State Optimization

Gradients are computed via the exact continuous adjoint equations (not backpropagation through discrete steps):

$$-i\frac{\partial\Lambda}{\partial t} = \mathcal{D}^\dagger\Lambda + \mathbf{M}^\dagger\Lambda, \qquad \Lambda(T) = \frac{\partial\mathcal{J}}{\partial\Psi(T)}$$

$$\nabla_m\mathcal{J} = \mathrm{Re}\!\left\{\int_0^T \Lambda(t)^\dagger\, i\frac{\partial\mathbf{M}}{\partial m}\,\Psi(t)\,dt\right\}$$

$$\nabla_\theta\mathcal{J} = \mathrm{Re}\!\left\{\int_0^T \Lambda(t)^\dagger\, i\frac{\partial\mathcal{D}}{\partial\theta}\,\Psi(t)\,dt\right\}$$

The adjoint ODE is solved backwards (T→0) using the **Dormand-Prince RK45** integrator.

---

## Installation

```bash
git clone https://github.com/your-username/DQW-Net.git
cd DQW-Net
pip install -e ".[notebook,logging]"
```

### Requirements
- Python ≥ 3.9
- PyTorch ≥ 2.0 (CUDA 11.8+ recommended)
- GPU with ≥ 16 GB VRAM for full-resolution (320×320) training

See [`requirements.txt`](requirements.txt) for the complete dependency list.

---

## Dataset Setup

### fastMRI (Knee / Brain)
Download from the [official fastMRI portal](https://fastmri.med.nyu.edu/) and set `data_root` in the config to your download path. Expected structure:
```
fastmri/
  multicoil_train/  *.h5
  multicoil_val/    *.h5
  multicoil_test/   *.h5
```

### Calgary-Campinas
Download from the [Calgary-Campinas website](https://sites.google.com/view/calgary-campinas-dataset). Set `data_root` in `configs/calgary_5x.yaml`.

### IXI Dataset
Download T1/T2/PD volumes from [brain-development.org](https://brain-development.org/ixi-dataset/). Multi-coil k-space is *simulated* from the single-channel images using synthetic Gaussian coil profiles.

### M4Raw
Download from [Zenodo (M4Raw)](https://github.com/chunmeifeng/M4Raw).

---

## Training

```bash
# fastMRI Knee — 4× acceleration
python scripts/train.py --config configs/fastmri_4x.yaml

# fastMRI Knee — 8× acceleration
python scripts/train.py --config configs/fastmri_8x.yaml

# Calgary-Campinas — 5× acceleration
python scripts/train.py --config configs/calgary_5x.yaml

# Calgary-Campinas — 10× acceleration
python scripts/train.py --config configs/calgary_10x.yaml

# Resume from checkpoint
python scripts/train.py --config configs/fastmri_4x.yaml \
    --resume checkpoints/fastmri_4x/checkpoint_latest.pth

# Enable WandB logging
python scripts/train.py --config configs/fastmri_4x.yaml --use_wandb
```

### Monitor Training
```bash
tensorboard --logdir checkpoints/
```

---

## Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/fastmri_4x/checkpoint_best.pth \
    --save_images
```

---

## Single-Image Reconstruction

```bash
python scripts/reconstruct.py \
    --checkpoint checkpoints/fastmri_4x/checkpoint_best.pth \
    --h5_file /data/fastmri/multicoil_val/file1000006.h5 \
    --slice_idx 15 \
    --output reconstruction.png
```

---

## Interactive Notebooks

| Notebook | Description |
|:---|:---|
| [`01_dirac_operator_demo.ipynb`](notebooks/01_dirac_operator_demo.ipynb) | Interactive exploration of the Clifford algebra $\mathcal{C}\ell_{3,0}(\mathbb{R})$ and Discrete Dirac Operator |
| [`02_quantum_walk_demo.ipynb`](notebooks/02_quantum_walk_demo.ipynb) | Animated Continuous-Time Quantum Walk evolution on a toy graph |
| [`03_reconstruction_demo.ipynb`](notebooks/03_reconstruction_demo.ipynb) | End-to-end reconstruction on a fastMRI slice with metric comparison |

---

## Repository Structure

```
DQW-Net/
├── dqwnet/
│   ├── operators/
│   │   ├── clifford.py          # Clifford algebra γ₁,γ₂,γ₃ matrices & spinor utils
│   │   ├── graph.py             # k-NN graph from k-space sampling pattern
│   │   └── dirac.py             # Discrete Dirac Operator (Cayley transform)
│   ├── evolution/
│   │   ├── mass_evolution.py    # Closed-form e^{-iMΔt/2} mass step
│   │   ├── data_consistency.py  # k-space DC projection layer
│   │   └── strang_splitting.py  # Full Strang splitting evolution engine
│   ├── adjoint/
│   │   └── adjoint_state.py     # RK45 adjoint ODE backward + gradient verification
│   ├── utils/
│   │   ├── metrics.py           # PSNR / SSIM / HFEN
│   │   ├── masking.py           # Cartesian undersampling masks
│   │   └── coil_ops.py          # RSS / SENSE / sensitivity map estimation
│   └── model.py                 # DQWNet nn.Module + DQWLoss
├── data/
│   ├── fastmri.py               # fastMRI multi-coil loader
│   ├── calgary.py               # Calgary-Campinas loader
│   ├── ixi.py                   # IXI (simulated multi-coil) loader
│   └── m4raw.py                 # M4Raw multi-contrast loader
├── scripts/
│   ├── train.py                 # Full training script (CLI)
│   ├── evaluate.py              # Evaluation with metric tables
│   └── reconstruct.py           # Single-slice reconstruction figure
├── configs/
│   ├── default.yaml
│   ├── fastmri_4x.yaml
│   ├── fastmri_8x.yaml
│   ├── calgary_5x.yaml
│   └── calgary_10x.yaml
└── notebooks/
    ├── 01_dirac_operator_demo.ipynb
    ├── 02_quantum_walk_demo.ipynb
    └── 03_reconstruction_demo.ipynb
```

---

## Learnable Parameters

DQW-Net has a **dramatically smaller parameter count** than CNN/Transformer baselines, because the network architecture encodes physics rather than weights:

| Module | Parameters | Description |
|:---|:---:|:---|
| SpinorProjection | 32 | $\mathbf{W}_\mathrm{proj} \in \mathbb{C}^{4\times 4}$ — spinor initialisation |
| DiracOperator $\theta_{ij}$ | $E + 2$ | Per-edge coupling + global base + bandwidth |
| MassEvolution $m_k$ | 4 | Mass terms $m_1, m_2, m_3, m_4 \in \mathbb{R}$ |
| Evolution Time $T$ | 1 | Learnable total evolution time |
| SensitivityRefiner (CNN) | ~5K | Optional lightweight sensitivity map refiner |

**Total: ~5,000–10,000 parameters** (vs. ~37M for VarNet, ~2M for Mustache).

---

## Sanity Checks

Run the built-in verification suite:

```python
from dqwnet.operators.clifford import get_gamma_matrices, verify_clifford_relations
from dqwnet.operators.graph import build_kspace_graph
from dqwnet.operators.dirac import DiracOperator
from dqwnet.utils.masking import create_mask

# 1. Verify Clifford relations γᵢ² = -I, {γᵢ,γⱼ} = 0
g1, g2, g3 = get_gamma_matrices()
assert verify_clifford_relations(g1, g2, g3), "Clifford relations violated!"

# 2. Build toy graph and verify D is anti-Hermitian (D† = -D)
mask  = create_mask((64, 64), acceleration=4.0)
graph = build_kspace_graph(mask, num_coils=4, k_neighbors=4)
dirac = DiracOperator(graph)
assert dirac.verify_anti_hermitian(), "Dirac operator is not anti-Hermitian!"

# 3. Verify unitarity of mass evolution
from dqwnet.evolution.mass_evolution import MassEvolution
mass = MassEvolution()
assert mass.verify_unitarity(dt=0.1), "Mass evolution is not unitary!"

print("All sanity checks passed ✓")
```

---

## License

This project is released under the [MIT License](LICENSE).

---

## Acknowledgements

We thank the fastMRI team at NYU, the Calgary-Campinas contributors, the Brain Development Group (IXI), and the M4Raw authors for making their datasets publicly available. This work builds on the mathematical foundation of algebraic topology in signal processing.
