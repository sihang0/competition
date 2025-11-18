#!/usr/bin/env python3
import argparse
import shutil
from pathlib import Path

SPLITS = ("train", "valid", "test")

def copy_tree(src: Path, dst: Path):
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if item.is_file():
            shutil.copy2(item, dst / item.name)

def merge_dataset(src_root: Path, dst_root: Path):
    for split in SPLITS:
        copy_tree(src_root / "images" / split, dst_root / "images" / split)
        copy_tree(src_root / "labels" / split, dst_root / "labels" / split)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="合并多个 YOLO 数据集")
    parser.add_argument("datasets", nargs="+", help="数据集根目录（含 images/labels）")
    parser.add_argument("--out", required=True, help="输出目录")
    args = parser.parse_args()

    out_dir = Path(args.out).expanduser()
    if out_dir.exists():
        shutil.rmtree(out_dir)

    for sub in ("images", "labels"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    for dataset in args.datasets:
        merge_dataset(Path(dataset).expanduser(), out_dir)
