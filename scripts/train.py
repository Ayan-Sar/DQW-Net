"""
train.py — DQW-Net Training Script.

Usage
-----
    python scripts/train.py --config configs/fastmri_4x.yaml
    python scripts/train.py --config configs/fastmri_8x.yaml --resume checkpoints/latest.pth
    python scripts/train.py --dataset calgary --acceleration 10 --batch_size 2

Features
--------
  • AdamW optimiser with cosine LR schedule + warmup
  • Gradient clipping (important for adjoint-state stability)
  • TensorBoard + optional WandB logging
  • Periodic metric evaluation (PSNR / SSIM / HFEN)
  • Checkpoint saving (best + latest)
  • Mixed precision training (torch.cuda.amp)
"""

from __future__ import annotations

import os
import sys
import time
import yaml
import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dqwnet.model import DQWNet, DQWLoss
from dqwnet.utils.metrics import ReconstructionMetrics

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
log = logging.getLogger('dqwnet.train')


# ──────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ──────────────────────────────────────────────────────────────────────────────

def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DQW-Net Training — IEEE Signal Processing Letters"
    )
    p.add_argument('--config',       type=str, default='configs/fastmri_4x.yaml',
                   help='YAML config file path.')
    p.add_argument('--dataset',      type=str, default=None,
                   help='Override dataset name (fastmri/calgary/ixi/m4raw).')
    p.add_argument('--data_root',    type=str, default=None,
                   help='Override dataset root directory.')
    p.add_argument('--acceleration', type=float, default=None,
                   help='Override acceleration factor.')
    p.add_argument('--batch_size',   type=int, default=None,
                   help='Override batch size.')
    p.add_argument('--epochs',       type=int, default=None,
                   help='Override number of training epochs.')
    p.add_argument('--lr',           type=float, default=None,
                   help='Override learning rate.')
    p.add_argument('--resume',       type=str, default=None,
                   help='Path to checkpoint to resume from.')
    p.add_argument('--output_dir',   type=str, default='checkpoints',
                   help='Directory to save checkpoints and logs.')
    p.add_argument('--use_wandb',    action='store_true',
                   help='Enable Weights & Biases logging.')
    p.add_argument('--gpu',          type=int, default=0,
                   help='GPU device index (or -1 for CPU).')
    p.add_argument('--seed',         type=int, default=42,
                   help='Random seed.')
    return p.parse_args()


def load_config(args: argparse.Namespace) -> dict:
    """Load YAML config and apply command-line overrides."""
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Command-line overrides
    if args.dataset:      cfg['dataset']      = args.dataset
    if args.data_root:    cfg['data_root']    = args.data_root
    if args.acceleration: cfg['acceleration'] = args.acceleration
    if args.batch_size:   cfg['batch_size']   = args.batch_size
    if args.epochs:       cfg['epochs']       = args.epochs
    if args.lr:           cfg['lr']           = args.lr

    return cfg


# ──────────────────────────────────────────────────────────────────────────────
# Dataset factory
# ──────────────────────────────────────────────────────────────────────────────

def get_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader]:
    """Build train and val dataloaders from config."""
    dataset_name = cfg['dataset'].lower()
    root         = cfg['data_root']
    acc          = cfg['acceleration']
    batch_size   = cfg.get('batch_size', 1)
    num_workers  = cfg.get('num_workers', 4)
    mask_type    = cfg.get('mask_type', 'random')
    center_frac  = cfg.get('center_fraction', 0.08)
    target_size  = tuple(cfg.get('image_size', [320, 320]))

    if dataset_name == 'fastmri':
        from data.fastmri import get_fastmri_loaders
        return get_fastmri_loaders(
            root, acceleration=acc, mask_type=mask_type,
            batch_size=batch_size, num_workers=num_workers,
            target_size=target_size,
        )
    elif dataset_name == 'calgary':
        from data.calgary import get_calgary_loaders
        return get_calgary_loaders(
            root, acceleration=acc, batch_size=batch_size,
            num_workers=num_workers,
        )
    elif dataset_name == 'ixi':
        from data.ixi import IXIDataset
        from torch.utils.data import DataLoader
        train_ds = IXIDataset(root, split='train', acceleration=acc,
                              mask_type=mask_type, center_fraction=center_frac)
        val_ds   = IXIDataset(root, split='val',   acceleration=acc,
                              mask_type=mask_type, center_fraction=center_frac)
        return (
            DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                       num_workers=num_workers, pin_memory=True),
            DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                       num_workers=num_workers, pin_memory=True),
        )
    elif dataset_name == 'm4raw':
        from data.m4raw import get_m4raw_loaders
        return get_m4raw_loaders(
            root, anatomy=cfg.get('anatomy', 'brain'),
            acceleration=acc, batch_size=batch_size, num_workers=num_workers,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────

class Trainer:
    def __init__(self, cfg: dict, args: argparse.Namespace):
        self.cfg   = cfg
        self.args  = args

        # ── Device ──────────────────────────────────────────────────────────
        if args.gpu >= 0 and torch.cuda.is_available():
            self.device = torch.device(f'cuda:{args.gpu}')
        else:
            self.device = torch.device('cpu')
        log.info(f"Using device: {self.device}")

        # ── Reproducibility ─────────────────────────────────────────────────
        torch.manual_seed(args.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed(args.seed)

        # ── Model ────────────────────────────────────────────────────────────
        image_size  = tuple(cfg.get('image_size', [320, 320]))
        num_coils   = cfg.get('num_coils', 16)
        acc         = cfg['acceleration']

        self.model = DQWNet(
            image_shape=image_size,
            num_coils=num_coils,
            acceleration=acc,
            k_neighbors=cfg.get('k_neighbors', 8),
            num_steps=cfg.get('num_steps', 10),
            mask_type=cfg.get('mask_type', 'random'),
            center_fraction=cfg.get('center_fraction', 0.08),
            lambda_dc=cfg.get('lambda_dc', 1.0),
            use_sensitivity_maps=cfg.get('use_sensitivity_maps', True),
        ).to(self.device)

        self.model.print_parameter_summary()
        log.info(f"Total parameters: {self.model.count_parameters():,}")

        # ── Loss ─────────────────────────────────────────────────────────────
        self.criterion = DQWLoss(
            w_l2=cfg.get('w_l2', 1.0),
            w_ksp=cfg.get('w_ksp', 0.5),
            w_ssim=cfg.get('w_ssim', 0.1),
        )

        # ── Optimiser & Scheduler ────────────────────────────────────────────
        lr    = cfg.get('lr', 1e-3)
        wd    = cfg.get('weight_decay', 1e-4)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=wd
        )

        n_epochs = cfg.get('epochs', 50)
        warmup_e = cfg.get('warmup_epochs', 5)
        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    self.optimizer, start_factor=0.1, end_factor=1.0,
                    total_iters=warmup_e),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer, T_max=n_epochs - warmup_e, eta_min=1e-6),
            ],
            milestones=[warmup_e],
        )

        # ── Mixed precision ───────────────────────────────────────────────────
        self.scaler = GradScaler(enabled=(self.device.type == 'cuda'))

        # ── Metrics ───────────────────────────────────────────────────────────
        self.metrics_fn = ReconstructionMetrics(data_range=1.0)

        # ── Logging ───────────────────────────────────────────────────────────
        self.output_dir = Path(args.output_dir) / f"{cfg['dataset']}_{acc}x"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        from torch.utils.tensorboard import SummaryWriter
        self.writer = SummaryWriter(log_dir=self.output_dir / 'tb_logs')

        if args.use_wandb:
            import wandb
            wandb.init(project='DQW-Net', name=f"{cfg['dataset']}_{acc}x",
                       config=cfg)

        # ── Resume ────────────────────────────────────────────────────────────
        self.start_epoch  = 0
        self.best_psnr    = 0.0
        if args.resume:
            self._load_checkpoint(args.resume)

        # ── Data ──────────────────────────────────────────────────────────────
        self.train_loader, self.val_loader = get_dataloaders(cfg)
        log.info(f"Train: {len(self.train_loader.dataset)} slices | "
                 f"Val: {len(self.val_loader.dataset)} slices")

    # ── Training epoch ────────────────────────────────────────────────────────

    def train_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        total_losses = {'total': 0, 'l2_image': 0, 'l2_kspace': 0, 'ssim_loss': 0}
        n_batches = len(self.train_loader)

        for i, batch in enumerate(self.train_loader):
            kspace_under = batch['kspace_under'].to(self.device)  # (B,Nc,H,W)
            kspace_full  = batch['kspace_full'].to(self.device)
            mask         = batch['mask'].to(self.device)
            target       = batch['target'].to(self.device)

            # Forward
            with autocast(enabled=(self.device.type == 'cuda')):
                outputs = self.model(kspace_under, mask)
                losses  = self.criterion(outputs, target, kspace_full)

            # Backward (through adjoint-state / autograd)
            self.optimizer.zero_grad()
            self.scaler.scale(losses['total']).backward()

            # Gradient clipping (critical for symplectic stability)
            self.scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.model.parameters(),
                                     max_norm=self.cfg.get('grad_clip', 1.0))

            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Accumulate losses
            for k, v in losses.items():
                total_losses[k] += v.item()

            if (i + 1) % 10 == 0:
                T_current = self.model.evolution.T.item()
                log.info(
                    f"Epoch {epoch} [{i+1}/{n_batches}] "
                    f"loss={losses['total'].item():.4f} "
                    f"T={T_current:.3f} "
                    f"lr={self.optimizer.param_groups[0]['lr']:.2e}"
                )

        return {k: v / n_batches for k, v in total_losses.items()}

    # ── Validation ────────────────────────────────────────────────────────────

    @torch.no_grad()
    def validate(self, epoch: int) -> dict[str, float]:
        self.model.eval()
        all_psnr, all_ssim, all_hfen = [], [], []

        for batch in self.val_loader:
            kspace_under = batch['kspace_under'].to(self.device)
            mask         = batch['mask'].to(self.device)
            target       = batch['target'].to(self.device)

            outputs = self.model(kspace_under, mask)
            pred    = outputs['reconstruction']    # (B, H, W)

            # Normalise pred to [0,1] for metric computation
            pred_norm = pred / (pred.amax(dim=(-2,-1), keepdim=True) + 1e-8)

            m = self.metrics_fn(pred_norm, target)
            all_psnr.append(m['psnr'].item())
            all_ssim.append(m['ssim'].item())
            all_hfen.append(m['hfen'].item())

        return {
            'psnr': sum(all_psnr) / len(all_psnr),
            'ssim': sum(all_ssim) / len(all_ssim),
            'hfen': sum(all_hfen) / len(all_hfen),
        }

    # ── Main training loop ────────────────────────────────────────────────────

    def train(self):
        n_epochs = self.cfg.get('epochs', 50)
        log.info(f"Starting training for {n_epochs} epochs...")

        for epoch in range(self.start_epoch, n_epochs):
            t0 = time.time()
            train_losses = self.train_epoch(epoch)
            val_metrics  = self.validate(epoch)
            self.scheduler.step()
            elapsed = time.time() - t0

            # Log
            log.info(
                f"Epoch {epoch:03d}/{n_epochs} | "
                f"Loss: {train_losses['total']:.4f} | "
                f"PSNR: {val_metrics['psnr']:.2f}dB | "
                f"SSIM: {val_metrics['ssim']:.4f} | "
                f"HFEN: {val_metrics['hfen']:.4f} | "
                f"T: {self.model.evolution.T.item():.3f} | "
                f"m: {self.model.mass_evol.mass.tolist()} | "
                f"Time: {elapsed:.1f}s"
            )

            # TensorBoard
            for k, v in train_losses.items():
                self.writer.add_scalar(f'train/{k}', v, epoch)
            for k, v in val_metrics.items():
                self.writer.add_scalar(f'val/{k}', v, epoch)

            # WandB
            if self.args.use_wandb:
                import wandb
                wandb.log({'epoch': epoch, **train_losses, **val_metrics,
                           'evolution_time': self.model.evolution.T.item()})

            # Save best checkpoint
            if val_metrics['psnr'] > self.best_psnr:
                self.best_psnr = val_metrics['psnr']
                self._save_checkpoint(epoch, val_metrics, tag='best')
                log.info(f"  ★ New best PSNR: {self.best_psnr:.2f}dB")

            # Save latest
            if (epoch + 1) % self.cfg.get('save_every', 5) == 0:
                self._save_checkpoint(epoch, val_metrics, tag='latest')

        log.info(f"Training complete. Best PSNR: {self.best_psnr:.2f}dB")
        self.writer.close()

    # ── Checkpoint utilities ──────────────────────────────────────────────────

    def _save_checkpoint(self, epoch: int, metrics: dict, tag: str = 'latest'):
        ckpt = {
            'epoch':        epoch,
            'model_state':  self.model.state_dict(),
            'optim_state':  self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'metrics':      metrics,
            'best_psnr':    self.best_psnr,
            'config':       self.cfg,
        }
        path = self.output_dir / f'checkpoint_{tag}.pth'
        torch.save(ckpt, path)
        log.info(f"Saved checkpoint → {path}")

    def _load_checkpoint(self, path: str):
        log.info(f"Loading checkpoint from {path}...")
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state'])
        self.optimizer.load_state_dict(ckpt['optim_state'])
        if 'scheduler_state' in ckpt:
            self.scheduler.load_state_dict(ckpt['scheduler_state'])
        self.start_epoch = ckpt['epoch'] + 1
        self.best_psnr   = ckpt.get('best_psnr', 0.0)
        log.info(f"Resumed from epoch {ckpt['epoch']} (PSNR: {self.best_psnr:.2f}dB)")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    args = get_args()
    cfg  = load_config(args)

    log.info("=" * 70)
    log.info("  DQW-Net: Dirac Quantum Walk MRI Reconstruction")
    log.info("  IEEE Signal Processing Letters")
    log.info("=" * 70)
    log.info(f"Config: {args.config}")
    log.info(f"Dataset: {cfg['dataset']}, Acceleration: {cfg['acceleration']}x")

    trainer = Trainer(cfg, args)
    trainer.train()


if __name__ == '__main__':
    main()
