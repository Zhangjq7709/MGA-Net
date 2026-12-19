"""CipherSpectrum ViT training using the same logic as the previous 6-layer script."""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from data_process import get_data
from vit_model import VisionTransformer


class GrayscaleRAMDataset(Dataset):
    def __init__(self, data_dict, augment=False, cache_ram=True):
        self.items = list(zip(data_dict["image_path"], data_dict["label"]))
        self.augment = augment
        self.images = None
        self.erase = transforms.RandomErasing(p=0.4, scale=(0.02, 0.15), value=0)
        if cache_ram:
            self.images = np.empty((len(self.items), 80, 80), dtype=np.uint8)
            for i, (path, _) in enumerate(tqdm(self.items, desc="Caching grayscale images", unit="img")):
                with Image.open(path) as im:
                    arr = np.asarray(im.convert("L"), dtype=np.uint8)
                if arr.shape != (80, 80):
                    raise ValueError(f"Expected 80x80 image, got {arr.shape}: {path}")
                self.images[i] = arr

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        if self.images is not None:
            x = torch.from_numpy(self.images[idx].copy()).unsqueeze(0).float().div_(255.0)
        else:
            with Image.open(path) as im:
                x = torch.from_numpy(np.asarray(im.convert("L"), dtype=np.float32)).unsqueeze(0).div_(255.0)
        if self.augment:
            x = self.erase(x)
            x = (x + 0.03 * torch.randn_like(x)).clamp_(0.0, 1.0)
        return x, torch.tensor(int(label), dtype=torch.long)


def load_compatible_weights(model, path):
    if not path or not os.path.exists(path):
        print("[weights] no checkpoint; training from initialization")
        return
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    current = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in current and current[k].shape == v.shape}
    missing, _ = model.load_state_dict(compatible, strict=False)
    print(f"[weights] loaded {len(compatible)} compatible tensors; missing={len(missing)}")


def train_epoch(model, loader, optimizer, criterion, scaler, device, clip, epoch, epochs):
    model.train()
    total_loss = correct = total = 0
    # Do not render a per-batch tqdm bar: some remote terminals print every
    # carriage-return refresh as a new line. Only the epoch summary is shown.
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(enabled=device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return total_loss / total, correct / total


def main(args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    train_dict, _ = get_data("train", args.data_root, args.num_classes)
    test_dict, _ = get_data("test", args.data_root, args.num_classes)
    train_ds = GrayscaleRAMDataset(train_dict, augment=True, cache_ram=args.cache_ram)
    test_ds = GrayscaleRAMDataset(test_dict, augment=False, cache_ram=args.cache_ram)
    kwargs = {"num_workers": args.workers, "pin_memory": False}
    if args.workers > 0:
        kwargs.update({"persistent_workers": True, "prefetch_factor": 1})
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **kwargs)
    print(f"[data] train={len(train_ds)}, test={len(test_ds)}, classes={args.num_classes}")

    model = VisionTransformer(
        img_size=80, patch_size=8, in_c=1, num_classes=args.num_classes,
        embed_dim=384, depth=6, num_heads=12, mlp_ratio=4.0,
        drop_ratio=0.35, attn_drop_ratio=0.35, drop_path_ratio=0.4,
    ).to(device)
    load_compatible_weights(model, args.checkpoint)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=device.type == "cuda")

    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        progress = (epoch - args.warmup_epochs) / max(args.epochs - args.warmup_epochs, 1)
        return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    os.makedirs(args.output_dir, exist_ok=True)
    best_acc = 0.0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, scaler, device, args.grad_clip, epoch, args.epochs)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        lr = optimizer.param_groups[0]["lr"]
        print(f"[Epoch {epoch}] Train Acc={train_acc:.4f} | Test Acc={test_acc:.4f} | "
              f"Train Loss={train_loss:.4f} | Test Loss={test_loss:.4f} | LR={lr:.2e}", flush=True)
        if test_acc > best_acc:
            best_acc = test_acc; no_improve = 0
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "test_acc": test_acc}, Path(args.output_dir) / "best_vit.pth")
            print(f"[save] best test_acc={best_acc:.4f}", flush=True)
        else:
            no_improve += 1
            print(f"EarlyStopping counter: {no_improve} out of {args.patience}")
            if no_improve >= args.patience:
                print("[early-stop] validation accuracy did not improve")
                break


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--checkpoint", default="/mnt/proj/new_project/merger/vit_best.pth")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_classes", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.3)
    p.add_argument("--label_smoothing", type=float, default=0.2)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--warmup_epochs", type=int, default=10)
    p.add_argument("--min_lr_ratio", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--cache_ram", action="store_true", default=True)
    p.add_argument("--no_cache_ram", action="store_false", dest="cache_ram")
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
