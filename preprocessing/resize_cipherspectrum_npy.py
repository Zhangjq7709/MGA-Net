"""Offline resize CipherSpectrum histogram matrices for faster training.

The source files are expected at:
  <input_root>/<train|test>/class*/matrices_*.npy

The output keeps the same class/batch layout and creates a link to the original
gray_images directory, because data_process.get_data uses the PNG names to
align sample indices with matrices_*.npy.
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def link_gray_images(src: Path, dst: Path):
    """Link gray_images into the resized tree so the existing loader works."""
    if dst.exists() or dst.is_symlink():
        return
    try:
        # Works on the Linux server and avoids duplicating PNG files.
        dst.symlink_to(src, target_is_directory=True)
    except OSError:
        # Fallback for systems where symlinks are unavailable.
        shutil.copytree(src, dst)


def resize_one(src: Path, dst: Path, size: int, chunk_size: int,
               dtype: str, device: torch.device):
    if dst.exists():
        try:
            old = np.load(dst, mmap_mode="r")
            if old.ndim == 4 and old.shape[1:] == (2, size, size):
                return old.shape[0]
        except Exception:
            pass
        dst.unlink()

    src_arr = np.load(src, mmap_mode="r")
    if src_arr.ndim != 4 or src_arr.shape[1] != 2:
        raise ValueError(f"Expected [N,2,H,W], got {src_arr.shape} in {src}")

    n = src_arr.shape[0]
    out = np.lib.format.open_memmap(
        dst, mode="w+", dtype=np.dtype(dtype), shape=(n, 2, size, size)
    )

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        # Copy only one chunk into RAM; the complete source remains mmap-backed.
        batch = torch.from_numpy(np.asarray(src_arr[start:end])).float()
        if device.type == "cuda":
            batch = batch.pin_memory().to(device, non_blocking=True)
        else:
            batch = batch.to(device)
        with torch.inference_mode():
            # Area interpolation is appropriate for histogram-like features.
            resized = F.interpolate(batch, size=(size, size), mode="area")
        if device.type == "cuda":
            resized = resized.cpu()
        if dtype == "float16":
            out[start:end] = resized.numpy().astype(np.float16, copy=False)
        elif dtype == "float32":
            out[start:end] = resized.numpy().astype(np.float32, copy=False)
        else:
            out[start:end] = resized.numpy().round().clip(0, 65535).astype(np.uint16)
    out.flush()
    del out
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_root", required=True)
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--num_classes", type=int, default=20)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--chunk_size", type=int, default=64)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--dtype", choices=["float16", "float32", "uint16"], default="float16")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"[resize] device={device}, torch_threads={args.threads}, chunk={args.chunk_size}, dtype={args.dtype}")

    inp, out = Path(args.input_root), Path(args.output_root)
    total = 0
    files = []
    for split in ("train", "test"):
        for cid in range(args.num_classes):
            src_class = inp / split / f"class{cid}"
            if not src_class.exists():
                print(f"[skip] missing {src_class}")
                continue
            dst_class = out / split / f"class{cid}"
            dst_class.mkdir(parents=True, exist_ok=True)
            gray = src_class / "gray_images"
            if gray.exists():
                link_gray_images(gray, dst_class / "gray_images")
            for src in sorted(src_class.glob("matrices_*.npy")):
                files.append((split, cid, src, dst_class / src.name))

    for split, cid, src, dst in tqdm(files, desc="resizing NPY files"):
        count = resize_one(src, dst, args.size, args.chunk_size, args.dtype, device)
        total += count
        print(f"[done] {split}/class{cid}/{src.name}: {count} samples -> {dst}")
    print(f"[complete] files={len(files)}, samples={total}, output={out}")


if __name__ == "__main__":
    main()
