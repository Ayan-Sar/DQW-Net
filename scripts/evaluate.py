"""
evaluate.py — DQW-Net Evaluation Script.

Generates the full results table (PSNR / SSIM / HFEN) for all datasets
and acceleration factors, formatted for inclusion in the IEEE SPL paper.

Usage
-----
    python scripts/evaluate.py --checkpoint checkpoints/fastmri_4x/checkpoint_best.pth
    python scripts/evaluate.py --checkpoint checkpoints/fastmri_4x/checkpoint_best.pth \
        --dataset fastmri --acceleration 4 --save_images
"""

from __future__ import annotations

import sys
import argparse
import logging
from pathlib import Path

import torch
import numpy as np
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).parent.parent))

from dqwnet.model import DQWNet
from dqwnet.utils.metrics import compute_psnr, compute_ssim, compute_hfen

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger('dqwnet.evaluate')


def get_args():
    p = argparse.ArgumentParser(description='DQW-Net Evaluation')
    p.add_argument('--checkpoint', type=str, required=True,
                   help='Path to trained model checkpoint.')
    p.add_argument('--dataset',      type=str, default=None)
    p.add_argument('--data_root',    type=str, default=None)
    p.add_argument('--acceleration', type=float, default=None)
    p.add_argument('--batch_size',   type=int, default=1)
    p.add_argument('--gpu',          type=int, default=0)
    p.add_argument('--save_images',  action='store_true',
                   help='Save reconstructed images to disk.')
    p.add_argument('--output_dir',   type=str, default='results')
    p.add_argument('--num_examples', type=int, default=None,
                   help='Limit number of evaluation slices (None = all).')
    return p.parse_args()


@torch.no_grad()
def evaluate(model: DQWNet, loader, device: torch.device,
             save_images: bool = False, output_dir: Path = None,
             num_examples: int = None) -> dict[str, float]:
    """Run full evaluation and return mean metrics."""
    model.eval()
    psnr_list, ssim_list, hfen_list = [], [], []

    if save_images and output_dir is not None:
        img_dir = output_dir / 'reconstructions'
        img_dir.mkdir(parents=True, exist_ok=True)

    for i, batch in enumerate(loader):
        if num_examples and i >= num_examples:
            break

        kspace_under = batch['kspace_under'].to(device)
        mask         = batch['mask'].to(device)
        target       = batch['target'].to(device)

        outputs = model(kspace_under, mask)
        pred    = outputs['reconstruction']   # (B, H, W)

        # Normalise to [0,1]
        pred_norm = pred / (pred.amax(dim=(-2,-1), keepdim=True) + 1e-8)

        psnr = compute_psnr(pred_norm, target, data_range=1.0, reduction='none')
        ssim = compute_ssim(pred_norm, target, data_range=1.0, reduction='none')
        hfen = compute_hfen(pred_norm, target, reduction='none')

        psnr_list.extend(psnr.cpu().tolist())
        ssim_list.extend(ssim.cpu().tolist())
        hfen_list.extend(hfen.cpu().tolist())

        if save_images and output_dir is not None:
            _save_comparison(
                pred_norm[0].cpu(), target[0].cpu(),
                fname=batch.get('fname', [f'sample_{i}'])[0],
                slice_idx=batch.get('slice_idx', [i])[0],
                save_dir=img_dir,
                psnr=psnr[0].item(),
                ssim=ssim[0].item(),
            )

        if (i + 1) % 50 == 0:
            log.info(f"  Evaluated {i+1} batches | "
                     f"PSNR={np.mean(psnr_list):.2f}dB "
                     f"SSIM={np.mean(ssim_list):.4f} "
                     f"HFEN={np.mean(hfen_list):.4f}")

    return {
        'psnr': float(np.mean(psnr_list)),
        'ssim': float(np.mean(ssim_list)),
        'hfen': float(np.mean(hfen_list)),
        'psnr_std': float(np.std(psnr_list)),
        'ssim_std': float(np.std(ssim_list)),
        'hfen_std': float(np.std(hfen_list)),
        'n': len(psnr_list),
    }


def _save_comparison(pred, target, fname, slice_idx, save_dir, psnr, ssim):
    """Save side-by-side comparison image."""
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    fig, axes = plt.subplots(1, 3, figsize=(15, 5),
                              facecolor='#0a0a0a')
    fig.suptitle(f'{fname} | Slice {slice_idx} | '
                 f'PSNR: {psnr:.2f}dB | SSIM: {ssim:.4f}',
                 color='white', fontsize=12)

    imgs = [target, pred, (target - pred).abs() * 5]
    titles = ['Ground Truth (RSS)', 'DQW-Net', 'Error × 5']
    cmaps  = ['gray', 'gray', 'hot']

    for ax, img, title, cmap in zip(axes, imgs, titles, cmaps):
        ax.imshow(img.numpy(), cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title, color='white', fontsize=10)
        ax.axis('off')

    plt.tight_layout()
    save_path = save_dir / f"{Path(fname).stem}_s{slice_idx}.png"
    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                facecolor='#0a0a0a')
    plt.close()


def print_results_table(results_by_config: dict[str, dict]):
    """Print a formatted results table for the paper."""
    headers = ['Dataset / Acc', 'PSNR (dB)↑', 'SSIM↑', 'HFEN↓', 'N']
    rows = []
    for config_name, res in results_by_config.items():
        rows.append([
            config_name,
            f"{res['psnr']:.2f} ± {res['psnr_std']:.2f}",
            f"{res['ssim']:.4f} ± {res['ssim_std']:.4f}",
            f"{res['hfen']:.4f} ± {res['hfen_std']:.4f}",
            res['n'],
        ])
    print('\n' + '=' * 80)
    print('  DQW-Net Evaluation Results')
    print('=' * 80)
    print(tabulate(rows, headers=headers, tablefmt='fancy_grid'))
    print('=' * 80 + '\n')


def main():
    args   = get_args()
    device = torch.device(f'cuda:{args.gpu}' if args.gpu >= 0
                          and torch.cuda.is_available() else 'cpu')

    log.info(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device)
    cfg  = ckpt['config']

    # Override with CLI args
    if args.dataset:      cfg['dataset']      = args.dataset
    if args.data_root:    cfg['data_root']    = args.data_root
    if args.acceleration: cfg['acceleration'] = args.acceleration

    # Build model
    model = DQWNet(
        image_shape=tuple(cfg.get('image_size', [320, 320])),
        num_coils=cfg.get('num_coils', 16),
        acceleration=cfg['acceleration'],
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    log.info(f"Model loaded. Parameters: {model.count_parameters():,}")
    log.info(f"Learned evolution time T: {model.evolution.T.item():.4f}")
    log.info(f"Learned mass terms: {model.mass_evol.mass.tolist()}")

    # Dataloader
    from torch.utils.data import DataLoader
    if cfg['dataset'].lower() == 'fastmri':
        from data.fastmri import FastMRIDataset
        val_ds = FastMRIDataset(
            root=Path(cfg['data_root']) / 'multicoil_val',
            acceleration=cfg['acceleration'],
            split='val',
        )
    elif cfg['dataset'].lower() == 'calgary':
        from data.calgary import CalgaryDataset
        val_ds = CalgaryDataset(root=cfg['data_root'],
                                acceleration=cfg['acceleration'], split='val')
    elif cfg['dataset'].lower() == 'ixi':
        from data.ixi import IXIDataset
        val_ds = IXIDataset(root=cfg['data_root'],
                            acceleration=cfg['acceleration'], split='val')
    else:
        from data.m4raw import M4RawDataset
        val_ds = M4RawDataset(root=cfg['data_root'],
                              acceleration=cfg['acceleration'], split='val')

    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=4, pin_memory=True)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info(f"Evaluating on {len(val_ds)} slices...")
    results = evaluate(
        model, val_loader, device,
        save_images=args.save_images,
        output_dir=output_dir,
        num_examples=args.num_examples,
    )

    config_name = f"{cfg['dataset']} {cfg['acceleration']}x"
    print_results_table({config_name: results})

    # Save results to file
    import json
    results_path = output_dir / 'results.json'
    with open(results_path, 'w') as f:
        json.dump({config_name: results}, f, indent=2)
    log.info(f"Results saved to {results_path}")


if __name__ == '__main__':
    main()
