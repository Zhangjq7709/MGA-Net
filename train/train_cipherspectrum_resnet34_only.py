"""Fast single-branch ResNet-34 fine-tuning for CipherSpectrum.

Expected data layout:
  <data_root>/train/class0/gray_images/batch_1/*.png
  <data_root>/train/class0/matrices_1.npy
  <data_root>/test/class0/...

The PNG files are used only for index alignment; the ResNet branch consumes
the corresponding two-channel matrices stored in matrices_*.npy.
"""

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from tqdm import tqdm

from data_process import get_data
from resnet import ResNet34_2C


class MatrixDataset(Dataset):
    def __init__(self, data_dict, image_size=224):
        self.items = list(zip(data_dict["npy_info"], data_dict["label"]))
        self.image_size = image_size
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        (npy_path, sample_index), label = self.items[index]
        if npy_path not in self._cache:
            self._cache[npy_path] = np.load(npy_path, mmap_mode="r")
        x = np.asarray(self._cache[npy_path][sample_index], dtype=np.float32)
        x = torch.from_numpy(x)
        if x.ndim != 3 or x.shape[0] != 2:
            raise ValueError(f"Expected [2,H,W], got {tuple(x.shape)} from {npy_path}")
        # Per-sample normalization prevents large histogram counts from
        # dominating optimization while preserving the two traffic channels.
        x = x / max(float(x.max()), 1.0)
        x = TF.resize(x, [self.image_size, self.image_size], antialias=True)
        return x, torch.tensor(int(label), dtype=torch.long)


def load_encoder_weights(model, path):
    if not path:
        print("[weights] training ResNet-34 from ImageNet initialization")
        return
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    current = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in current and current[k].shape == v.shape}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(f"[weights] loaded {len(compatible)} compatible tensors; missing={len(missing)}")


def set_trainable(model, full_finetune=False):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.channel_adapter.parameters():
        p.requires_grad = True
    for p in model.backbone.fc.parameters():
        p.requires_grad = True
    if full_finetune:
        for p in model.backbone.layer4.parameters():
            p.requires_grad = True


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(enabled=device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        loss_sum += loss.item() * y.numel()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return loss_sum / max(total, 1), correct / max(total, 1)


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    train_dict, _ = get_data("train", args.data_root, args.num_classes)
    test_dict, _ = get_data("test", args.data_root, args.num_classes)
    train_set = MatrixDataset(train_dict, args.image_size)
    test_set = MatrixDataset(test_dict, args.image_size)
    print(f"[data] train={len(train_set)}, test={len(test_set)}, classes={args.num_classes}")

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == "cuda")

    model = ResNet34_2C(num_classes=args.num_classes).to(device)
    load_encoder_weights(model, args.checkpoint)
    set_trainable(model, full_finetune=args.unfreeze_layer4)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = GradScaler(enabled=device.type == "cuda")
    os.makedirs(args.output_dir, exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = correct = total = 0
        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d}/{args.epochs} [train]",
            leave=True,
            dynamic_ncols=True,
        )
        for x, y in progress:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * y.numel()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
            progress.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{correct / max(total, 1):.4f}",
            )
        scheduler.step()
        test_loss, test_acc = evaluate(model, test_loader, device)
        train_acc = correct / max(total, 1)
        print(f"epoch {epoch:03d}: train_loss={loss_sum/max(total,1):.4f} "
              f"train_acc={train_acc:.4f} test_loss={test_loss:.4f} test_acc={test_acc:.4f}",
              flush=True)
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "test_acc": test_acc, "num_classes": args.num_classes},
                       os.path.join(args.output_dir, "best_resnet34_cipherspectrum.pth"))
            print(f"[save] best test_acc={best_acc:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", default="/mnt/proj/new_project/data/cipherspectrum/representations_final_npy/p10_b1280/")
    p.add_argument("--checkpoint", default="/mnt/proj/new_project/merger/checkpoints_resnet_next/best_resnet34_2C_encoder.pth")
    p.add_argument("--output_dir", default="/mnt/proj/new_project/data/log/cipherspectrum_resnet34_only")
    p.add_argument("--num_classes", type=int, default=39)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--image_size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--label_smoothing", type=float, default=0.1)
    p.add_argument("--unfreeze_layer4", action="store_true")
    p.add_argument("--seed", type=int, default=43)
    main(p.parse_args())
