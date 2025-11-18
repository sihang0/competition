#!/usr/bin/env python3
"""Rebuild the unified 36-class dataset with consistent class indices.

This script merges the following Roboflow exports into a single YOLO dataset:
  - detect.v1i.yolov11
  - data2.v2i.yolov11
  - 666.v2i.yolov11

It remaps each source dataset's class indices to the canonical 36-class order
used in ``merged_new_dataset/data.yaml`` and copies images/labels into a new
output directory.

Usage:
    python rebuild_merged_dataset.py [--out merged_dataset_aligned]
"""

from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import yaml

# Canonical 36-class ordering (index -> class name)
CANONICAL_CLASSES = [
    'Adjustable_Wrench',
    'Baseball',
    'Bowl',
    'Cheez-it',
    'Chips',
    'Clamp',
    'Coca_Cola_Full',
    'Coca_Cola_Half',
    'Dice',
    'E27_Adapter',
    'Eggs_Plush',
    'Elmers_Glue',
    'Flat_screwdriver',
    'Foam_Brick',
    'Frenches_Mustard',
    'GU24_Adapter',
    'Glove',
    'Haribo_Golden_Bear',
    'ICRA_Duck',
    'chips',
    'Kong_Duck_ Dog_Toy',
    'Meat-Can',
    'Mug',
    'Nail',
    'Padlock',
    'Paper_Towels',
    'Plastic_Banana',
    'Plastic_Strawberry',
    'Plastic_White_Cup',
    'Scissors',
    'Scotch_Tape',
    'Spoon',
    'Stabilo_OHPen',
    'Starkist_Tuna',
    'Tomato_Soup',
    'Wine_Glass',
]

CANONICAL_INDEX = {name: idx for idx, name in enumerate(CANONICAL_CLASSES)}


@dataclass
class SourceDataset:
    name: str
    prefix: str
    root: Path
    class_names: List[str]

    @classmethod
    def from_directory(cls, path: Path, prefix: str | None = None) -> 'SourceDataset':
        data_yaml = path / 'data.yaml'
        if not data_yaml.exists():
            raise FileNotFoundError(f"Missing data.yaml in {path}")
        with data_yaml.open('r') as f:
            data_cfg = yaml.safe_load(f)
        names = data_cfg['names']
        if isinstance(names, dict):
            # roboflow sometimes exports dict
            names = [names[str(i)] for i in range(len(names))]
        dataset_name = path.name
        return cls(name=dataset_name, prefix=prefix or dataset_name.replace('.', '_'), root=path, class_names=names)

    @property
    def class_map(self) -> Dict[int, int]:
        mapping: Dict[int, int] = {}
        for idx, class_name in enumerate(self.class_names):
            if class_name not in CANONICAL_INDEX:
                raise KeyError(f"Class '{class_name}' from {self.name} is not in canonical list")
            mapping[idx] = CANONICAL_INDEX[class_name]
        return mapping


def copy_and_remap_labels(src_ds: SourceDataset, split: str, out_root: Path) -> int:
    src_img_dir = src_ds.root / split / 'images'
    src_lbl_dir = src_ds.root / split / 'labels'
    if not src_img_dir.exists():
        return 0

    dest_img_dir = out_root / split / 'images'
    dest_lbl_dir = out_root / split / 'labels'
    dest_img_dir.mkdir(parents=True, exist_ok=True)
    dest_lbl_dir.mkdir(parents=True, exist_ok=True)

    remapped_count = 0
    class_map = src_ds.class_map

    for label_path in sorted(src_lbl_dir.glob('*.txt')):
        base = label_path.stem
        img_candidates = list(src_img_dir.glob(base + '.*'))
        if not img_candidates:
            raise FileNotFoundError(f"Image for label {label_path} not found")
        img_path = img_candidates[0]

        new_base = f"{src_ds.prefix}__{base}"
        dest_img_path = dest_img_dir / img_path.name
        dest_img_path = dest_img_dir / f"{src_ds.prefix}__{img_path.name}"
        dest_lbl_path = dest_lbl_dir / f"{new_base}.txt"

        # Copy image (avoid double copy if same file already copied)
        if not dest_img_path.exists():
            shutil.copy2(img_path, dest_img_path)

        # Remap labels
        with label_path.open('r') as f:
            lines = [ln.strip() for ln in f if ln.strip()]

        remapped_lines: List[str] = []
        for line in lines:
            parts = line.split()
            cls_idx = int(parts[0])
            if cls_idx not in class_map:
                raise KeyError(f"Class index {cls_idx} missing from mapping for {src_ds.name}")
            parts[0] = str(class_map[cls_idx])
            remapped_lines.append(' '.join(parts))

        with dest_lbl_path.open('w') as f:
            f.write('\n'.join(remapped_lines) + ('\n' if remapped_lines else ''))

        remapped_count += 1

    return remapped_count


def generate_data_yaml(out_root: Path) -> None:
    cfg = {
        'train': '../train/images',
        'val': '../valid/images',
        'test': '../test/images',
        'nc': len(CANONICAL_CLASSES),
        'names': CANONICAL_CLASSES,
    }
    with (out_root / 'data.yaml').open('w') as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def main() -> None:
    parser = argparse.ArgumentParser(description='Rebuild unified YOLO dataset with aligned class indices.')
    parser.add_argument('--out', default='merged_dataset_aligned', help='Output directory name (created inside ~/competition/data/datasets)')
    args = parser.parse_args()

    base_dir = Path.home() / 'competition' / 'data' / 'datasets'
    out_root = base_dir / args.out

    sources = [
        SourceDataset.from_directory(base_dir / 'detect.v1i.yolov11', prefix='detect'),
        SourceDataset.from_directory(base_dir / 'data2.v2i.yolov11', prefix='data2'),
        SourceDataset.from_directory(base_dir / '666.v2i.yolov11', prefix='ds666'),
    ]

    if out_root.exists():
        print(f"Removing existing output directory: {out_root}")
        shutil.rmtree(out_root)
    for split in ('train', 'valid', 'test'):
        (out_root / split / 'images').mkdir(parents=True, exist_ok=True)
        (out_root / split / 'labels').mkdir(parents=True, exist_ok=True)

    total = 0
    for src_ds in sources:
        print(f"Processing {src_ds.name} (prefix={src_ds.prefix})")
        for split in ('train', 'valid', 'test'):
            count = copy_and_remap_labels(src_ds, split, out_root)
            if count:
                print(f"  {split}: {count} labels remapped")
            total += count

    generate_data_yaml(out_root)
    print(f"\nDone! Total label files processed: {total}")
    print(f"Canonical class count: {len(CANONICAL_CLASSES)}")
    print(f"Output dataset written to: {out_root}")


if __name__ == '__main__':
    main()
