"""
reconstruct.py — Single-Image DQW-Net Reconstruction & Visualisation.

Runs DQW-Net on a single MRI slice and produces a high-quality comparison
figure suitable for the IEEE SPL paper.

Usage
-----
    python scripts/reconstruct.py \
        --checkpoint checkpoints/fastmri_4x/checkpoint_best.pth \
        --h5_file /data/fastmri/multicoil_val/file1000006.h5 \
        --slice_idx 15 \
        --acceleration 4 \
        --output figure.png
"""

from __future__ import annotations

import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))


def get_args():
    p = argparse.ArgumentParser(description='DQW-Net Reconstruction')
    p.add_argument('--checkpoint',   type=str, required=True)
    p.add_argument('--h5_file',      type=str, required=True,
                   help='fastMRI .h5 file path.')
    p.add_argument('--slice_idx',    type=int, default=15,
                   help='Slice index within the volume.')
    p.add_argument('--acceleration', type=float, default=4.0)
    p.add_argument('--mask_type',    type=str, default='random')
    p.add_argument('--center_frac',  type=float, default=0.08)
    p.add_argument('--output',       type=str, default='reconstruction.png',
                   help='Output figure path.')
    p.add_argument('--gpu',          type=int, default=0)
    p.add_argument('--show_spinor',  action='store_true',
                   help='Also visualise spinor component evolution.')
    return p.parse_args()


def load_sample(h5_path: str, slice_idx: int, acceleration: float,
                mask_type: str, center_frac: float, target_size=(320, 320)):
    """Load one MRI slice and generate undersampled k-space."""
    import h5py
    from dqwnet.utils.masking import create_mask, mask_to_kspace
    from dqwnet.utils.coil_ops import rss_from_kspace
    from dqwnet.evolution.data_consistency import ifft2c, fft2c

    with h5py.File(h5_path, 'r') as hf:
        kspace_np = hf['kspace'][slice_idx]   # (N_c, H, W)
        if 'reconstruction_rss' in hf:
            target_np = hf['reconstruction_rss'][slice_idx]
        else:
            target_np = None

    kspace = torch.from_numpy(kspace_np.astype(np.complex64))  # (N_c, H, W)
    N_c, H, W = kspace.shape

    # Centre crop
    H_t, W_t = target_size
    if H != H_t or W != W_t:
        imgs = ifft2c(kspace.unsqueeze(0)).squeeze(0)
        h0 = (H - H_t) // 2
        w0 = (W - W_t) // 2
        imgs = imgs[:, h0:h0+H_t, w0:w0+W_t]
        kspace = fft2c(imgs.unsqueeze(0)).squeeze(0)

    # Generate mask
    mask = create_mask(
        shape=(H_t, W_t),
        acceleration=acceleration,
        mask_type=mask_type,
        center_fraction=center_frac,
        seed=1234,
    )
    kspace_under, mask_4d = mask_to_kspace(
        kspace.unsqueeze(0), mask.unsqueeze(0).unsqueeze(0)
    )
    kspace_under = kspace_under.squeeze(0)

    # Zero-filled RSS
    zf_image = rss_from_kspace(kspace_under.unsqueeze(0)).squeeze(0)

    # Ground truth
    if target_np is not None:
        target = torch.from_numpy(target_np.astype(np.float32))
        target = target[
            (H-H_t)//2:(H-H_t)//2+H_t,
            (W-W_t)//2:(W-W_t)//2+W_t
        ]
    else:
        target = rss_from_kspace(kspace.unsqueeze(0)).squeeze(0)

    target = target / (target.max() + 1e-8)
    zf_image = zf_image / (zf_image.max() + 1e-8)

    return kspace_under, mask_4d.squeeze(0), target, zf_image, mask


def make_figure(
    zf_image, pred_image, target, mask,
    psnr_zf, psnr_pred, ssim_zf, ssim_pred, hfen_zf, hfen_pred,
    output_path: str,
):
    """Generate IEEE-quality 4-panel comparison figure."""
    fig = plt.figure(figsize=(16, 5), facecolor='#080808')
    gs  = gridspec.GridSpec(1, 5, figure=fig, wspace=0.03,
                            width_ratios=[1, 1, 1, 1, 0.8])

    panels = [
        ('Sampling Mask', None, 'binary_r'),
        ('Zero-Filled', zf_image, 'gray'),
        ('DQW-Net (Ours)', pred_image, 'gray'),
        ('Ground Truth (RSS)', target, 'gray'),
    ]

    for idx, (title, img, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[idx])
        ax.set_facecolor('#080808')

        if img is None:
            # Show mask
            ax.imshow(mask.float().numpy().squeeze()[:, :], cmap='binary_r',
                      vmin=0, vmax=1, aspect='auto')
        else:
            ax.imshow(img.numpy(), cmap=cmap, vmin=0, vmax=1, aspect='auto')

        ax.set_title(title, color='#e0e0e0', fontsize=11, fontweight='bold', pad=8)
        ax.axis('off')

        # Add metric annotations
        if idx == 1:
            ax.text(0.05, 0.05, f'PSNR: {psnr_zf:.2f}dB\nSSIM: {ssim_zf:.4f}\nHFEN: {hfen_zf:.4f}',
                    transform=ax.transAxes, color='#ffcc44', fontsize=8,
                    verticalalignment='bottom',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#000000aa'))
        elif idx == 2:
            ax.text(0.05, 0.05, f'PSNR: {psnr_pred:.2f}dB\nSSIM: {ssim_pred:.4f}\nHFEN: {hfen_pred:.4f}',
                    transform=ax.transAxes, color='#44ff88', fontsize=8,
                    verticalalignment='bottom',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='#000000aa'))

    # Error map panel
    ax_err = fig.add_subplot(gs[4])
    ax_err.set_facecolor('#080808')
    err = (pred_image - target).abs()
    im = ax_err.imshow(err.numpy(), cmap='hot', vmin=0, vmax=0.2, aspect='auto')
    ax_err.set_title('DQW Error × 5', color='#e0e0e0', fontsize=11,
                      fontweight='bold', pad=8)
    ax_err.axis('off')
    plt.colorbar(im, ax=ax_err, fraction=0.046, pad=0.04, shrink=0.85,
                  format='%.2f').ax.yaxis.label.set_color('#e0e0e0')

    fig.suptitle(
        'DQW-Net: Dirac Quantum Walk Reconstruction for Accelerated MRI',
        color='white', fontsize=13, fontweight='bold', y=1.02
    )
    plt.savefig(output_path, dpi=200, bbox_inches='tight',
                facecolor='#080808', edgecolor='none')
    plt.close()
    print(f"Figure saved → {output_path}")


def main():
    args   = get_args()
    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0
                          and torch.cuda.is_available() else 'cpu')

    # ── Load model ────────────────────────────────────────────────────────────
    from dqwnet.model import DQWNet
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg  = ckpt['config']
    model = DQWNet(
        image_shape=tuple(cfg.get('image_size', [320, 320])),
        num_coils=cfg.get('num_coils', 16),
        acceleration=args.acceleration,
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    print(f"Model loaded | T = {model.evolution.T.item():.4f} | "
          f"m = {[round(m,4) for m in model.mass_evol.mass.tolist()]}")

    # ── Load data ─────────────────────────────────────────────────────────────
    kspace_under, mask, target, zf_image, mask_2d = load_sample(
        args.h5_file, args.slice_idx, args.acceleration,
        args.mask_type, args.center_frac,
        target_size=tuple(cfg.get('image_size', [320, 320])),
    )

    # ── Reconstruct ───────────────────────────────────────────────────────────
    with torch.no_grad():
        outputs = model(
            kspace_under.unsqueeze(0).to(device),
            mask.unsqueeze(0).to(device),
        )

    pred = outputs['reconstruction'].squeeze(0).cpu()
    pred = pred / (pred.max() + 1e-8)

    # ── Compute metrics ───────────────────────────────────────────────────────
    from dqwnet.utils.metrics import compute_psnr, compute_ssim, compute_hfen

    def _m(p, t):
        p, t = p.unsqueeze(0), t.unsqueeze(0)
        return (
            compute_psnr(p, t, data_range=1.0).item(),
            compute_ssim(p, t, data_range=1.0).item(),
            compute_hfen(p, t).item(),
        )

    psnr_zf,   ssim_zf,   hfen_zf   = _m(zf_image, target)
    psnr_pred, ssim_pred, hfen_pred = _m(pred, target)

    print(f"\nResults:")
    print(f"  Zero-Filled: PSNR={psnr_zf:.2f}dB | SSIM={ssim_zf:.4f} | HFEN={hfen_zf:.4f}")
    print(f"  DQW-Net:     PSNR={psnr_pred:.2f}dB | SSIM={ssim_pred:.4f} | HFEN={hfen_pred:.4f}")
    print(f"  ΔΔ PSNR: +{psnr_pred-psnr_zf:.2f}dB | ΔSSIM: +{ssim_pred-ssim_zf:.4f}")

    # ── Generate figure ────────────────────────────────────────────────────────
    make_figure(
        zf_image, pred, target, mask_2d,
        psnr_zf, psnr_pred, ssim_zf, ssim_pred, hfen_zf, hfen_pred,
        output_path=args.output,
    )

    if args.show_spinor:
        print("\nNote: spinor evolution visualization available in notebooks/02_quantum_walk_demo.ipynb")


if __name__ == '__main__':
    main()
