"""Train the gated fusion head using pretrained ResNet-34 and ViT encoders."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from data_process import get_data
from resnet import ResNet34_2C
from vit_model import VisionTransformer


class FusionDataset(Dataset):
    def __init__(self, data_dict, cache_gray=True):
        self.items = list(zip(data_dict["npy_info"], data_dict["image_path"], data_dict["label"]))
        self.npy_cache = {}
        self.gray = None
        if cache_gray:
            self.gray = np.empty((len(self.items), 80, 80), dtype=np.uint8)
            for i, (_, path, _) in enumerate(tqdm(self.items, desc="Caching gray images", unit="img")):
                with Image.open(path) as im:
                    self.gray[i] = np.asarray(im.convert("L"), dtype=np.uint8)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        (npy_path, npy_idx), path, label = self.items[i]
        if npy_path not in self.npy_cache:
            self.npy_cache[npy_path] = np.load(npy_path, mmap_mode="r")
        matrix = torch.from_numpy(np.asarray(self.npy_cache[npy_path][npy_idx], dtype=np.float32))
        matrix = matrix / max(float(matrix.max()), 1.0)
        if self.gray is not None:
            gray = torch.from_numpy(self.gray[i].copy()).unsqueeze(0).float().div_(255.0)
        else:
            with Image.open(path) as im:
                gray = torch.from_numpy(np.asarray(im.convert("L"), dtype=np.float32)).unsqueeze(0).div_(255.0)
        return matrix, gray, torch.tensor(int(label), dtype=torch.long)


def load_ckpt(model, path, name):
    ckpt = torch.load(path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
    cur = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in cur and cur[k].shape == v.shape}
    missing, _ = model.load_state_dict(compatible, strict=False)
    print(f"[{name}] loaded={len(compatible)}, missing={len(missing)}")


class GatedFusion(nn.Module):
    def __init__(self, num_classes, dim=256, heads=8):
        super().__init__()
        self.res_proj = nn.Sequential(nn.Linear(512, dim), nn.LayerNorm(dim), nn.GELU())
        self.vit_proj = nn.Sequential(nn.Linear(384, dim), nn.LayerNorm(dim), nn.GELU())
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=0.1)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.Sigmoid())
        self.classifier = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Dropout(0.2), nn.Linear(dim, num_classes))

    def forward(self, res_feat, vit_feat):
        r, v = self.res_proj(res_feat), self.vit_proj(vit_feat)
        tokens = torch.stack([r, v], dim=1)
        attended, _ = self.attn(tokens, tokens, tokens)
        attended = self.norm(tokens + attended)
        r2, v2 = attended[:, 0], attended[:, 1]
        g = self.gate(torch.cat([r2, v2], dim=1))
        fused = g * r2 + (1.0 - g) * v2
        return self.classifier(fused)


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    tr, _ = get_data("train", args.data_root, args.num_classes)
    te, _ = get_data("test", args.data_root, args.num_classes)
    train_loader = DataLoader(FusionDataset(tr), batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=False)
    test_loader = DataLoader(FusionDataset(te), batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=False)

    resnet = ResNet34_2C(num_classes=args.num_classes).to(device)
    vit = VisionTransformer(img_size=80, patch_size=8, in_c=1, num_classes=args.num_classes,
                            embed_dim=384, depth=6, num_heads=12, drop_ratio=0.35,
                            attn_drop_ratio=0.35, drop_path_ratio=0.4).to(device)
    load_ckpt(resnet, args.resnet_checkpoint, "ResNet34")
    load_ckpt(vit, args.vit_checkpoint, "ViT")
    resnet.eval(); vit.eval()
    for p in resnet.parameters(): p.requires_grad = False
    for p in vit.parameters(): p.requires_grad = False

    fusion = GatedFusion(args.num_classes).to(device)
    optimizer = torch.optim.AdamW(fusion.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = GradScaler(enabled=device.type == "cuda")
    os.makedirs(args.output_dir, exist_ok=True)
    best = 0.0

    for epoch in range(1, args.epochs + 1):
        fusion.train(); total = correct = loss_sum = 0
        for matrix, gray, y in train_loader:
            matrix, gray, y = matrix.to(device), gray.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                rf = resnet(matrix, return_feat=True)
                vf = vit.forward_features(gray)
            with autocast(enabled=device.type == "cuda"):
                logits = fusion(rf.float(), vf.float())
                loss = criterion(logits, y)
            scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
            loss_sum += loss.item() * y.size(0); correct += (logits.argmax(1) == y).sum().item(); total += y.size(0)
        fusion.eval(); ttotal = tcorrect = tloss = 0
        with torch.no_grad():
            for matrix, gray, y in test_loader:
                matrix, gray, y = matrix.to(device), gray.to(device), y.to(device)
                with autocast(enabled=device.type == "cuda"):
                    logits = fusion(resnet(matrix, return_feat=True).float(), vit.forward_features(gray).float())
                    loss = criterion(logits, y)
                tloss += loss.item() * y.size(0); tcorrect += (logits.argmax(1) == y).sum().item(); ttotal += y.size(0)
        ta = tcorrect / ttotal
        print(f"[Epoch {epoch}] train_acc={correct/total:.4f} test_acc={ta:.4f} test_loss={tloss/ttotal:.4f}", flush=True)
        if ta > best:
            best = ta
            torch.save({"model_state_dict": fusion.state_dict(), "test_acc": ta}, Path(args.output_dir) / "best_fusion.pth")
            print(f"[save] best fusion test_acc={best:.4f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_root", required=True)
    p.add_argument("--resnet_checkpoint", required=True)
    p.add_argument("--vit_checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_classes", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=0)
    main(p.parse_args())
