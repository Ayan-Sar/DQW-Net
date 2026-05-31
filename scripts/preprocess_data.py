"""
preprocess_data.py — Data Preprocessing & Graph Caching.

Pre-processes datasets and caches k-NN graphs to disk for faster training.

Usage
-----
    python scripts/preprocess_data.py --dataset fastmri --root /data/fastmri
    python scripts/preprocess_data.py --dataset calgary --root /data/calgary
"""
from __future__ import annotations

import sys
import argparse
import logging
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s [%(levelname)s] %(message)s')
log = logging.getLogger('dqwnet.preprocess')


def get_args():
    p = argparse.ArgumentParser(description='DQW-Net Data Preprocessing')
    p.add_argument('--dataset',      required=True, choices=['fastmri','calgary','ixi','m4raw'])
    p.add_argument('--root',         required=True, help='Dataset root directory.')
    p.add_argument('--output',       default=None,  help='Output directory (default: root/preprocessed).')
    p.add_argument('--acceleration', type=float, default=4.0)
    p.add_argument('--image_size',   type=int, nargs=2, default=[320, 320])
    p.add_argument('--num_coils',    type=int, default=16)
    p.add_argument('--k_neighbors',  type=int, default=8)
    p.add_argument('--cache_graphs', action='store_true',
                   help='Pre-compute and cache k-NN graphs.')
    return p.parse_args()


def cache_default_graphs(args, output_dir: Path):
    """Pre-compute the default k-NN graph for each mask type and save to disk."""
    from dqwnet.utils.masking import create_mask
    from dqwnet.operators.graph import build_kspace_graph

    log.info('Caching k-NN graphs...')
    for mask_type in ['random', 'uniform']:
        for seed in range(5):   # cache 5 different masks
            mask = create_mask(
                shape=tuple(args.image_size),
                acceleration=args.acceleration,
                mask_type=mask_type,
                seed=seed,
            )
            graph = build_kspace_graph(
                kspace_mask=mask,
                num_coils=args.num_coils,
                k_neighbors=args.k_neighbors,
            )
            fname = output_dir / f'graph_{mask_type}_acc{args.acceleration}_seed{seed}.pt'
            torch.save(graph, fname)
            log.info(f'  Saved: {fname.name}  ({graph.num_nodes:,} nodes, {graph.edge_index.shape[1]:,} edges)')


def verify_dataset(args):
    """Verify dataset directory structure and report statistics."""
    root = Path(args.root)
    log.info(f'Verifying {args.dataset} dataset at {root}...')

    if args.dataset == 'fastmri':
        for split in ['multicoil_train', 'multicoil_val']:
            d = root / split
            if d.exists():
                h5s = list(d.glob('*.h5'))
                log.info(f'  {split}: {len(h5s)} files found')
            else:
                log.warning(f'  {split}: NOT FOUND at {d}')

    elif args.dataset == 'calgary':
        for split in ['Train', 'Val', 'Test']:
            d = root / split
            if d.exists():
                h5s = list(d.glob('*.h5'))
                log.info(f'  {split}: {len(h5s)} files')
            else:
                log.warning(f'  {split}: NOT FOUND')

    elif args.dataset == 'ixi':
        for contrast in ['T1', 'T2', 'PD']:
            d = root / contrast
            if d.exists():
                niis = list(d.glob('*.nii.gz'))
                log.info(f'  {contrast}: {len(niis)} files')

    elif args.dataset == 'm4raw':
        h5s = list(root.glob('**/*.h5'))
        log.info(f'  M4Raw: {len(h5s)} .h5 files found')


def main():
    args = get_args()
    output_dir = Path(args.output) if args.output else Path(args.root) / 'preprocessed'
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info('=' * 60)
    log.info(f'  DQW-Net Data Preprocessing — {args.dataset}')
    log.info('=' * 60)

    verify_dataset(args)

    if args.cache_graphs:
        cache_default_graphs(args, output_dir)

    log.info(f'Preprocessing complete. Output: {output_dir}')


if __name__ == '__main__':
    main()
