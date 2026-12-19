# -*- coding: utf-8 -*-
"""
融合模型训练脚本（lot 数据集入口，与 fusion_model_tor 逻辑一致）
将 ResNet 和 ViT 模型融合进行训练
"""
import matplotlib.pyplot as plt
from datetime import date, datetime
import os
import random
import math

import sys
import importlib.util
from PIL import Image
from adabelief_pytorch import AdaBelief
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import RandomSampler, SequentialSampler, Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms

from transformers import get_linear_schedule_with_warmup
from tabulate import tabulate
from tqdm import tqdm

# 添加路径以便导入本地模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'utils'))

# 导入本地模块
import data_process as dpro
from resnet import ResNet34_2C
from vit_model import vit_base_patch8_80

# 使用 importlib 导入带连字符的文件名 co-matt.py
co_matt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'co_matt.py')
spec = importlib.util.spec_from_file_location("co_matt", co_matt_path)
co_matt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(co_matt)
MultiHeadAttentionWithElementwiseGate = co_matt.MultiHeadAttentionWithElementwiseGate
PositionalWiseFeedForward = co_matt.PositionalWiseFeedForwardSwiGLU

from transformer import TransformerEncoder
from early_stopping import EarlyStopping


# ==============================
# EMA (Exponential Moving Average)
# ==============================
class ModelEMA:
    """
    EMA utility for PyTorch models.
    - Train with normal weights
    - Validate with EMA weights (swap-in/swap-back)
    - Supports save/load/resume
    - Works with single-card and (D)DP by passing the wrapped model
    """

    def __init__(self, model, decay=0.9999, device=None):
        self.decay = float(decay)
        self.device = device  # if not None, keep EMA weights on this device (e.g. 'cpu' to save VRAM)
        self._shadow = {}
        self._backup = {}
        self._register(model)

    @staticmethod
    def _unwrap(model):
        return model.module if hasattr(model, "module") else model

    def _register(self, model):
        m = self._unwrap(model)
        for name, p in m.named_parameters():
            if not p.requires_grad:
                continue
            v = p.detach().clone()
            if self.device is not None:
                v = v.to(self.device)
            self._shadow[name] = v

    @torch.no_grad()
    def update(self, model):
        """Call after each optimizer step."""
        m = self._unwrap(model)
        for name, p in m.named_parameters():
            if name not in self._shadow:
                continue
            new = p.detach()
            if self.device is not None:
                new = new.to(self.device)
            self._shadow[name].mul_(self.decay).add_(new, alpha=1.0 - self.decay)

    def apply_shadow(self, model):
        """Swap model params to EMA weights (for validation)."""
        m = self._unwrap(model)
        self._backup = {}
        for name, p in m.named_parameters():
            if name not in self._shadow:
                continue
            self._backup[name] = p.detach().clone()
            p.data.copy_(self._shadow[name].to(p.device))

    def restore(self, model):
        """Restore original params after validation."""
        if not self._backup:
            return
        m = self._unwrap(model)
        for name, p in m.named_parameters():
            if name in self._backup:
                p.data.copy_(self._backup[name])
        self._backup = {}

    def state_dict(self):
        return {
            "decay": self.decay,
            "device": str(self.device) if self.device is not None else None,
            "shadow": self._shadow,
        }

    def load_state_dict(self, state):
        self.decay = float(state.get("decay", self.decay))
        # device is runtime choice; keep current self.device
        shadow = state.get("shadow", {})
        # move to configured device if needed
        if self.device is not None:
            shadow = {k: v.to(self.device) for k, v in shadow.items()}
        self._shadow = shadow


# ---------- helper: load state dict with reporting ----------
def load_state_with_report(model, state_dict, model_name="model", strict=False):
    """
    Load a state_dict into model and report missing/unexpected keys.
    If strict=True and mismatch exists, raise an error; otherwise only warn.
    """
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if missing or unexpected:
        print(f"[{model_name}] missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            print(f"[{model_name}] missing keys: {missing}")
        if unexpected:
            print(f"[{model_name}] unexpected keys: {unexpected}")
    else:
        print(f"[{model_name}] state_dict fully matched.")
    if strict and (missing or unexpected):
        raise RuntimeError(f"{model_name} state_dict mismatch: missing={missing}, unexpected={unexpected}")
    return missing, unexpected


def load_state_dict_skip_shape_mismatch(model, state_dict, model_name="model", strict=False):
    """
    仅加载与当前模型同名的、形状一致的参数；跳过 checkpoint 中形状不匹配的键
    （例如五分类 backbone.fc 加载到六分类 ResNet）。
    """
    model_sd = model.state_dict()
    filtered = {}
    skipped = []
    for k, v in state_dict.items():
        if k not in model_sd:
            continue
        if model_sd[k].shape != v.shape:
            skipped.append(k)
            continue
        filtered[k] = v
    if skipped:
        print(f"[{model_name}] skipped {len(skipped)} key(s) (shape mismatch): {skipped}")
    return load_state_with_report(model, filtered, model_name=model_name, strict=strict)


# os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
# torch.autograd.set_detect_anomaly(True)

# 设置随机种子
random.seed(42)
os.environ['PYTHONHASHSEED'] = str(42)
np.random.seed(42)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True


# -------- helper: load checkpoint safely --------

# -------- Helper: load checkpoint safely --------

def _load_state_dict(model, ckpt_path, device='cpu', state_keys=("model_state_dict", "state_dict", "net")):
    """Load checkpoint if path exists; tolerate missing/unexpected keys."""
    if ckpt_path is None or not os.path.exists(ckpt_path):
        print(f"[load_state] skip: {ckpt_path} not found")
        return
    ckpt = torch.load(ckpt_path, map_location=device)
    sd = None
    if isinstance(ckpt, dict):
        for k in state_keys:
            if k in ckpt:
                sd = ckpt[k]
                break
    if sd is None:
        sd = ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print(f"[load_state] loaded {ckpt_path}, missing={len(missing)}, unexpected={len(unexpected)}")


class MyDataset(Dataset):

    def __init__(self, data_dict, transform_img=None):
        """
        data_dict:
            output of get_data()
        """
        self.samples = []
        self.transform_img = transform_img

        self.npy_cache = {}

        for i in range(len(data_dict['label'])):
            npy_path, npy_idx = data_dict['npy_info'][i]
            img_path = data_dict['image_path'][i]
            label = data_dict['label'][i]

            self.samples.append({
                "post_id": i,
                "npy_path": npy_path,
                "npy_idx": npy_idx,
                "img_path": img_path,
                "label": label
            })

    def __len__(self):

        return len(self.samples)

    def _load_npy(self, npy_path):
        if npy_path not in self.npy_cache:
            self.npy_cache[npy_path] = np.load(npy_path, mmap_mode="r")
        return self.npy_cache[npy_path]

    def __getitem__(self, idx):

        sample = self.samples[idx]

        # 1️⃣ matrix → ResNet
        npy_data = self._load_npy(sample["npy_path"])[sample["npy_idx"]]
        matrix = torch.from_numpy(npy_data.astype(np.float32))

        # 2️⃣ gray image → ViT
        img = Image.open(sample["img_path"]).convert("L")
        if self.transform_img:
            img = self.transform_img(img)

        # 3️⃣ label
        label = torch.tensor(sample["label"], dtype=torch.long)

        return {
            "post_id": sample["post_id"],
            "gray_img": img,  # ViT
            "rgb_img": matrix,  # ResNet
            "label": label
        }


import torch

from resnet import ResNet2C


class ResNet34_2CFeatureExtractor(ResNet34_2C):
    """
    基于 ResNet34_2C 的特征提取器
    输出特征维度: (B, 512)
    """

    def __init__(self, checkpoint_path=None, device="cpu", num_classes=6):
        super().__init__(num_classes=num_classes)

        # 加载预训练权重
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location=device)

            # 兼容多种 checkpoint 格式
            if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
                state_dict = ckpt["model_state_dict"]
            elif isinstance(ckpt, dict):
                state_dict = ckpt
            else:
                raise ValueError("Unknown checkpoint format")

            load_state_dict_skip_shape_mismatch(
                self, state_dict, model_name="ResNet34_2C", strict=False
            )

        # ===== 冻结参数（只做特征提取）=====
        for p in self.parameters():
            p.requires_grad = False

        self.eval()

    def forward(self, x):
        """

        x: (B, 2, H, W) - 2通道输入
        返回: (B, 2048) - 特征向量
        """
        # print("resnetx.shape:", x.shape)  # 已注释，避免干扰进度条显示
        with torch.no_grad():
            # ResNet2C 的 forward 方法会处理 channel_adapter 和特征提取
            feat = super().forward(x, return_feat=True)  # (B, 2048)
        return feat


import torch
from vit_model import vit_base_patch8_80  # 使用 vit_base_patch8_384


class ViTFeatureExtractor(torch.nn.Module):
    def __init__(self, vit_ckpt_path=None, device='cuda'):
        """
        vit_ckpt_path: ViT 权重路径
        device: 'cuda' 或 'cpu'
        """
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

        # 初始化 ViT 模型 (使用 vit_base_patch8_384)
        self.vit = vit_base_patch8_80()

        # 加载权重
        if vit_ckpt_path is not None:
            state_dict = torch.load(vit_ckpt_path, map_location=self.device)
            if 'model_state_dict' in state_dict:
                state_dict = state_dict['model_state_dict']
            # 忽略 head 权重不匹配
            load_state_with_report(self.vit, state_dict, model_name="ViTFeatureExtractor", strict=False)
            print(f"[ViTFeatureExtractor] Loaded pretrained weights from {vit_ckpt_path}")

        self.vit.to(self.device)
        self.vit.eval()  # 推理模式

    @torch.no_grad()
    def forward(self, x):
        """
        x: tensor, 输入 ViT
        返回: CLS token 特征 (batch_size, feature_dim)
        """
        # 使用 forward_features 方法获取特征
        if hasattr(self.vit, 'forward_features'):
            cls_features = self.vit.forward_features(x)  # (B, embed_dim)
        else:
            # 如果没有 forward_features，直接调用 forward 并获取特征
            vit_outputs = self.vit(x)
            # 如果输出是 (B, num_classes) 等小维度 logits（非 CLS 特征），需走 forward_features
            if len(vit_outputs.shape) == 2 and vit_outputs.shape[1] <= 32:
                # 这种情况下，我们需要修改 ViT 模型来支持特征提取
                raise ValueError("ViT model does not support feature extraction. Please use forward_features method.")
            elif len(vit_outputs.shape) == 3:
                cls_features = vit_outputs[:, 0, :]  # 取 CLS token
            else:
                cls_features = vit_outputs
        return cls_features


# co_matt 已在文件开头通过 importlib 导入

class multimodal_fusion_layer(nn.Module):
    """
    Cross-modal fusion layer with gated attention + SwiGLU FFN
    """

    def __init__(self, model_dim=256, num_heads=8, ffn_dim=2048, dropout=0.5,
                 use_attention_gate=True, ffn_type='swiglu', gate_type='none'):
        super().__init__()

        # ===== Cross-modal gated attention =====
        self.attention_img = MultiHeadAttentionWithElementwiseGate(
            model_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        self.attention_txt = MultiHeadAttentionWithElementwiseGate(
            model_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        # ===== FFN (SwiGLU) =====

        self.ffn_img = PositionalWiseFeedForward(
            model_dim=model_dim,
            ffn_dim=ffn_dim,
            dropout=dropout
        )

        self.ffn_txt = PositionalWiseFeedForward(
            model_dim=model_dim,
            ffn_dim=ffn_dim,
            dropout=dropout
        )

        # ===== Fusion =====
        self.fusion_linear = nn.Linear(model_dim * 2, model_dim)

    def forward(self, image_output, text_output, attn_mask=None):
        """
        image_output: [B, model_dim]
        text_output:  [B, model_dim]
        """

        # image attends text
        img_attn = self.attention_img(
            query=image_output,
            key=text_output,
            value=text_output,
            attn_mask=attn_mask
        )

        # text attends image
        txt_attn = self.attention_txt(
            query=text_output,
            key=image_output,
            value=image_output,
            attn_mask=attn_mask
        )

        img_out = image_output + img_attn
        txt_out = text_output + txt_attn
        # FFN
        img_ffn = self.ffn_img(img_attn)
        txt_ffn = self.ffn_txt(txt_attn)

        # print(img_out.shape,txt_out.shape)
        return img_out, txt_out


import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalAttentionLayer(nn.Module):

    def __init__(self, model_dim=256):
        super().__init__()
        self.model_dim = model_dim

        # y 自注意力
        self.audio_attention = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=model_dim, nhead=8, dim_feedforward=1024),
            num_layers=2
        )

        # 映射层
        self.y_affine = nn.Linear(model_dim, model_dim)
        self.y_gate = nn.Parameter(torch.ones(model_dim))

    def forward(self, x, y):
        """

        x: (B, model_dim)
        y: (B, T, model_dim)
        """
        original_y = y

        # y 自注意力
        h_vs = self.audio_attention(y.permute(1, 0, 2))  # (T, B, model_dim)
        last_vs = h_vs[-1]  # (B, model_dim)

        # elementwise gate
        gate = torch.sigmoid(self.y_gate).unsqueeze(0)
        last_vs = last_vs * gate

        # 映射
        y_k = self.y_affine(last_vs)

        # 向量融合
        fused_x = x + y_k  # (B, model_dim)

        return [fused_x, original_y]


class ResNetViTFusion(nn.Module):
    def __init__(self, model_dim=256, num_layers=2, num_heads=8, ffn_dim=1024,
                 dropout=0.5, drop_and_BN='drop-BN', num_labels=6,
                 use_attention_gate=True, ffn_type='swiglu', gate_type='none',
                 resnet_ckpt_path=None, vit_ckpt_path=None, device='cpu'):
        super().__init__()
        self.model_dim = model_dim
        self.drop_and_BN = drop_and_BN
        self.dropout = nn.Dropout(dropout)
        self.use_attention_gate = use_attention_gate
        self.ffn_type = ffn_type
        self.gate_type = gate_type
        self.device = device
        # Backbones (load user checkpoints if provided)
        self.resnet = ResNet34_2CFeatureExtractor(
            checkpoint_path=resnet_ckpt_path,
            device=device,
            num_classes=num_labels,
        ).to(device)
        # print("resnet:",self.resnet)

        self.vit = ViTFeatureExtractor(vit_ckpt_path=vit_ckpt_path,
                                       device=device).to(device)  # 特征提取
        # print("vit:",self.vit)
        # Projection
        for p in self.resnet.parameters():
            p.requires_grad = False
        for p in self.vit.parameters():
            p.requires_grad = False

        self.resnet.eval();
        self.vit.eval()
        # ResNet34 输出 512 维
        self.linear_resnet = nn.Linear(512, model_dim)
        self.linear_vit = nn.Linear(384, model_dim)  # vit_base_patch8_384 的 embed_dim 是 384
        self.bn_resnet = nn.BatchNorm1d(model_dim)
        self.bn_vit = nn.BatchNorm1d(model_dim)

        # Fusion
        self.fusion_layers = nn.ModuleList([
            nn.ModuleList([
                multimodal_fusion_layer(model_dim, num_heads, ffn_dim, dropout,
                                        use_attention_gate=use_attention_gate,
                                        ffn_type=ffn_type,
                                        gate_type=gate_type, ),
                CrossModalAttentionLayer(model_dim)
            ])
            for _ in range(num_layers)
        ])

        # Classifier with additional dropout for regularization
        self.classifier_dropout = nn.Dropout(dropout * 0.5)  # 分类器使用更强的dropout
        self.linear1 = nn.Linear(model_dim, 35)
        self.linear2 = nn.Linear(35, num_labels)
        self.softmax = nn.Softmax(dim=1)

    def drop_BN_layer(self, x, bn):
        if self.drop_and_BN == 'drop-BN':
            x = self.dropout(x)
            x = bn(x)
        elif self.drop_and_BN == 'BN-drop':
            x = bn(x)
            x = self.dropout(x)
        elif self.drop_and_BN == 'drop-only':
            x = self.dropout(x)
        elif self.drop_and_BN == 'BN-only':
            x = bn(x)
        return x

    def forward(self, rgb_img, gray_img, attn_mask=None):
        # Backbone
        # feat_resnet = self.resnet(rgb_img)   # (B, 2048)
        # feat_vit = self.vit(gray_img)        # (B, 256)
        # print("resnet shape:",feat_resnet.shape)
        # print("vit shape:",feat_vit.shape)

        with torch.no_grad():
            feat_resnet = self.resnet(rgb_img)
            feat_vit = self.vit(gray_img)
        # Projection + BN
        feat_resnet = F.relu(self.linear_resnet(feat_resnet))
        feat_resnet = self.drop_BN_layer(feat_resnet, self.bn_resnet)
        feat_vit = F.relu(self.linear_vit(feat_vit))
        feat_vit = self.drop_BN_layer(feat_vit, self.bn_vit)
        # print("resnet shape after projection + bn:",feat_resnet.shape)
        # print("vit shape after projection + bn:",feat_vit.shape)
        # Fusion
        fused = None
        for multihead_layer, cross_layer in self.fusion_layers:
            img_out, txt_out = multihead_layer(feat_resnet, feat_vit)
            # print("img_out.shape;txt_out.shape:",img_out.shape,txt_out.shape)
            # unsqueeze 序列维度
            img_out_seq = img_out  # (B, model_dim)
            txt_out_seq = txt_out.unsqueeze(1)  # (B, 1, model_dim)
            fused_list = cross_layer(img_out_seq, txt_out_seq)
            # print("fused.shape:", fused_list[0].shape)
            # print("original_y.shape:", fused_list[1].shape)
            fused = fused_list[0]

            feat_resnet = img_out
            feat_vit = txt_out.squeeze(1)

        # Classifier with regularization
        fused = F.relu(self.linear1(fused))
        # print("Classifier_li1_re:",fused.shape)
        fused = self.classifier_dropout(fused)  # 使用分类器专用dropout
        logits = self.linear2(fused)
        # print("Classifier_li2_re:",logits)
        prob = self.softmax(logits)
        # print("Classifier_softmax:",fused)
        return logits, prob


class TrainALL:

    def print_dataset_info(self, data_dict, split_name):
        """打印数据集信息"""
        labels = data_dict['label']
        num_samples = len(labels)

        # 统计每个类别的样本数
        class_counts = {}
        for label in labels:
            class_counts[label] = class_counts.get(label, 0) + 1

        print(f"\n{'=' * 60}")
        print(f"{split_name} 数据集信息")
        print(f"{'=' * 60}")
        print(f"总样本数: {num_samples}")
        print(f"\n类别分布:")
        print(f"{'类别':<10} {'样本数':<15} {'比例':<15} {'权重':<15}")
        print("-" * 60)

        # 计算权重（用于平衡采样）
        max_count = max(class_counts.values())
        class_weights = {}

        for class_id in range(self.num_classes):
            count = class_counts.get(class_id, 0)
            ratio = count / num_samples if num_samples > 0 else 0
            # 权重 = 最大类别样本数 / 当前类别样本数
            weight = max_count / count if count > 0 else 0
            class_weights[class_id] = weight

            print(f"Class {class_id:<7} {count:<15} {ratio:<15.4f} {weight:<15.4f}")

        print(f"{'=' * 60}\n")

        return class_weights, class_counts

    def get_dataloader(self):
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed(self.seed)

        # -------- data --------
        train_data, train_data_len = dpro.get_data(split='train', root_dir=self.data_root, num_classes=self.num_classes)
        test_data, test_data_len = dpro.get_data(split='test', root_dir=self.data_root, num_classes=self.num_classes)

        # -------- 打印数据集信息 --------
        print(f"\n[数据加载] 训练集总样本数: {train_data_len}")
        print(f"[数据加载] 测试集总样本数: {test_data_len}")
        train_class_weights, train_class_counts = self.print_dataset_info(train_data, "训练")
        test_class_weights, test_class_counts = self.print_dataset_info(test_data, "测试")

        # -------- 详细统计每个类别每个batch的样本数 --------
        print(f"\n[详细统计] 训练集每个类别每个batch的样本数:")
        npy_info_dict = {}
        for i, (npy_path, npy_idx) in enumerate(train_data['npy_info']):
            if npy_path not in npy_info_dict:
                npy_info_dict[npy_path] = []
            npy_info_dict[npy_path].append((i, train_data['label'][i]))

        for npy_path, samples in sorted(npy_info_dict.items()):
            class_counts_per_npy = {}
            for _, label in samples:
                class_counts_per_npy[label] = class_counts_per_npy.get(label, 0) + 1
            # 从路径中提取类别和batch信息
            path_parts = npy_path.replace('\\', '/').split('/')
            class_part = [p for p in path_parts if p.startswith('class')][0] if any(
                p.startswith('class') for p in path_parts) else 'unknown'
            batch_part = [p for p in path_parts if 'matrices_' in p][0].replace('matrices_', 'batch_') if any(
                'matrices_' in p for p in path_parts) else 'unknown'
            print(
                f"  {class_part}/{batch_part}: {len(samples)} 个样本, 类别分布: {dict(sorted(class_counts_per_npy.items()))}")

        # -------- transform --------
        # 训练时使用数据增强，测试时不使用
        if hasattr(self, 'use_data_augmentation') and self.use_data_augmentation:
            transform_img_train = transforms.Compose([
                transforms.Resize((80, 80)),
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.1), value=0),
                transforms.Lambda(lambda x: x + 0.01 * torch.randn_like(x)),  # 小高斯噪声
            ])
        else:
            transform_img_train = transforms.Compose([
                transforms.Resize((80, 80)),
                transforms.ToTensor()
            ])

        # 测试时不使用数据增强
        transform_img_test = transforms.Compose([
            transforms.Resize((80, 80)),
            transforms.ToTensor()
        ])

        # -------- dataset --------
        train_dataset = MyDataset(train_data, transform_img_train)
        test_dataset = MyDataset(test_data, transform_img_test)

        # -------- 平衡训练集采样 --------
        use_balanced_sampling = getattr(self, 'use_balanced_sampling', True)

        # 打印数据集实际大小
        dataset_size = len(train_dataset)
        print(f"\n[DataLoader] 数据集大小: {dataset_size} 个样本")
        print(f"[DataLoader] Batch size: {self.train_bs}")

        if use_balanced_sampling:
            # 为每个样本分配权重
            sample_weights = []
            for sample in train_dataset.samples:
                label = sample['label']
                weight = train_class_weights.get(label, 1.0)
                # 针对 class2：提高其被抽到的概率，从而提升 recall
                if label == 2 and self.class2_oversample_factor != 1.0:
                    weight *= self.class2_oversample_factor
                sample_weights.append(weight)

            # 创建加权随机采样器
            # 注意: num_samples 决定了每个epoch采样多少个样本
            # 如果想让每个epoch看到所有数据，应该设置为数据集大小
            num_samples_per_epoch = len(sample_weights)
            weighted_sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=num_samples_per_epoch,  # 每个epoch采样 num_samples 个样本
                replacement=True  # 允许重复采样以平衡类别
            )
            print(f"[数据平衡] 使用加权随机采样器平衡训练集")
            print(f"[数据平衡] 每个epoch采样 {num_samples_per_epoch} 个样本 (可能包含重复)")
            print(
                f"[数据平衡] 预计每个epoch的batch数: {num_samples_per_epoch // self.train_bs} (实际可能因drop_last而不同)")
        else:
            weighted_sampler = RandomSampler(train_dataset)
            print(f"[数据平衡] 使用普通随机采样")

        train_loader = DataLoader(
            train_dataset,
            sampler=weighted_sampler,
            batch_size=self.train_bs,
            num_workers=0,
            pin_memory=True,
            drop_last=False  # 保留最后一个不完整的batch，以便看到所有数据
        )

        # 打印实际的batch数量
        actual_batch_count = len(train_loader)
        print(f"[DataLoader] 实际每个epoch的batch数: {actual_batch_count}")
        print(
            f"[DataLoader] 实际每个epoch处理的样本数: {actual_batch_count * self.train_bs} (如果drop_last=False，最后一批可能不完整)")

        test_loader = DataLoader(
            test_dataset,
            sampler=SequentialSampler(test_dataset),
            batch_size=self.test_bs,
            num_workers=0,
            pin_memory=True
        )

        return train_loader, test_loader, train_data

    def get_optimizer(self):
        """
        为 ResNetViTFusion 构建优化器，支持不同模块不同学习率与权重衰减
        """
        # 禁止对 bias / norm 做 weight decay
        no_decay = [
            "bias",
            "gamma",
            "beta",
            "LayerNorm.weight",
            "LayerNorm.bias",
            "bn_resnet.weight",
            "bn_resnet.bias",
            "bn_vit.weight",
            "bn_vit.bias",
            "norm.weight",
            "norm.bias",
            ".bn",
            ".ln",
        ]

        # 参数分组
        # NOTE: backbones may be frozen; only include requires_grad params
        resnet_params = [(f"resnet.{n}", p) for n, p in self.model.resnet.named_parameters() if p.requires_grad]
        vit_params = [(f"vit.{n}", p) for n, p in self.model.vit.named_parameters() if p.requires_grad]
        fusion_params = [(f"fusion_layers.{n}", p) for n, p in self.model.fusion_layers.named_parameters() if
                         p.requires_grad]
        classifier_params = []
        for n, p in list(self.model.linear1.named_parameters()) + list(self.model.linear2.named_parameters()):
            if p.requires_grad:
                classifier_params.append((f"classifier.{n}", p))

        optimizer_grouped_parameters = [
            # ResNet
            {"params": [p for n, p in resnet_params if not any(nd in n for nd in no_decay)],
             "weight_decay": self.weight_decay_backbone,
             "lr": self.resnet_learning_rate},
            {"params": [p for n, p in resnet_params if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0,
             "lr": self.resnet_learning_rate},

            # ViT
            {"params": [p for n, p in vit_params if not any(nd in n for nd in no_decay)],
             "weight_decay": self.weight_decay_backbone,
             "lr": self.vit_learning_rate},
            {"params": [p for n, p in vit_params if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0,
             "lr": self.vit_learning_rate},

            # Fusion layers
            {"params": [p for n, p in fusion_params if not any(nd in n for nd in no_decay)],
             "weight_decay": self.weight_decay_fusion,
             "lr": self.fusion_learning_rate},
            {"params": [p for n, p in fusion_params if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0,
             "lr": self.fusion_learning_rate},

            # Classifier
            {"params": [p for n, p in classifier_params if not any(nd in n for nd in no_decay)],
             "weight_decay": self.weight_decay_classifier,
             "lr": self.classifier_learning_rate},
            {"params": [p for n, p in classifier_params if any(nd in n for nd in no_decay)],
             "weight_decay": 0.0,
             "lr": self.classifier_learning_rate},
        ]

        # ------------------- 创建优化器 -------------------
        if self.optimizer_name == "SGD":
            optimizer = torch.optim.SGD(
                optimizer_grouped_parameters,
                lr=self.learning_rate,
                momentum=self.momentum,
                weight_decay=self.weight_decay,
            )
        elif self.optimizer_name == "Adam":
            optimizer = torch.optim.Adam(
                optimizer_grouped_parameters,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        elif self.optimizer_name == "AdamW":
            optimizer = torch.optim.AdamW(
                optimizer_grouped_parameters,
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
            )
        elif self.optimizer_name == "AdaBelief":
            from adabelief_pytorch import AdaBelief
            optimizer = AdaBelief(
                optimizer_grouped_parameters,
                lr=self.learning_rate,
                eps=1e-10,
                betas=(0.9, 0.999),
                weight_decouple=True,
                rectify=False
            )
        else:
            raise ValueError('optimizer WRONG')

        return optimizer

    def get_scheduler(self):  # 学习率调度器
        # 支持多种学习率调度策略
        scheduler_type = getattr(self, 'scheduler_type', 'linear_warmup')

        if scheduler_type == 'warmup_cosine':
            # warmup + cosine decay（按 step）
            total_steps = max(1, len(self.train_loader) * self.epochs)
            warmup_steps = max(1, round(total_steps * self.warm_up_percentage))

            def lr_lambda(current_step: int):
                if current_step < warmup_steps:
                    return float(current_step) / float(max(1, warmup_steps))
                progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

            scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)
        elif scheduler_type == 'linear_warmup':
            # 线性warmup + 线性衰减
            total_steps = len(self.train_loader) * self.epochs
            scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=round(total_steps * self.warm_up_percentage),
                num_training_steps=total_steps
            )
        elif scheduler_type == 'reduce_on_plateau':
            # 基于验证损失的自适应衰减（推荐用于减少过拟合）
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='max',  # 监控验证准确率
                factor=0.5,  # 学习率衰减因子
                patience=3,  # 3个epoch没有改善就衰减
                # verbose=True,
                min_lr=1e-7  # 最小学习率
            )
        elif scheduler_type == 'cosine':
            # Cosine退火
            total_steps = len(self.train_loader) * self.epochs
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps,
                eta_min=1e-7
            )
        else:
            # 默认使用线性warmup
            total_steps = len(self.train_loader) * self.epochs
            scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=round(total_steps * self.warm_up_percentage),
                num_training_steps=total_steps
            )
        return scheduler

    def init_network(self):
        if self.init_method == 'default':
            return

        for name, w in self.model.named_parameters():

            # 1. 跳过 ResNet backbone
            if name.startswith('backbone'):
                continue

            # 2. 跳过 ViT 整体
            if any(k in name.lower() for k in ['patch_embed', 'block', 'cls_token', 'pos_embed', 'norm']):
                continue

            # 3. 跳过 BN / LN / embedding
            if any(k in name.lower() for k in ['bn', 'norm', 'embedding']):
                continue

            # 4. 只初始化你自己新加的 head / fusion
            if 'weight' in name:
                # Xavier init requires tensor dim >= 2; keep 1D params unchanged.
                if w.dim() >= 2:
                    try:
                        nn.init.xavier_normal_(w)
                    except ValueError:
                        # Some 1D/odd-shaped params can still reach here; skip safely.
                        pass
            elif 'bias' in name:
                nn.init.zeros_(w)

    def get_model(self):
        """
        构建融合网络 ResNetViTFusion，并可选择冻结 ResNet / ViT backbone
        """
        # ----------------------------
        # 1️⃣ 构建融合网络
        # ----------------------------
        model = ResNetViTFusion(
            model_dim=getattr(self, 'model_dim', 256),
            num_layers=getattr(self, 'num_layers', 2),
            num_heads=getattr(self, 'num_heads', 8),
            ffn_dim=getattr(self, 'ffn_dim', 2048),
            dropout=getattr(self, 'dropout', 0.5),
            drop_and_BN=getattr(self, 'drop_and_BN', 'drop-BN'),
            num_labels=getattr(self, 'num_labels', 6)
        )

        # ----------------------------
        # 2️⃣ 冻结 backbone（如果需要）
        # ----------------------------
        # 冻结 ResNet
        if getattr(self, 'FREEZE_RESNET', False):
            for name, param in model.resnet.named_parameters():
                # backbone 部分
                if 'backbone' in name:
                    param.requires_grad = False

        # 冻结 ViT
        if getattr(self, 'FREEZE_VIT', False):
            for name, param in model.vit.named_parameters():
                # PatchEmbed / Block / cls_token / pos_embed / norm 都属于 backbone
                if any(k in name for k in ['patch_embed', 'block', 'cls_token', 'pos_embed', 'norm']):
                    param.requires_grad = False

        # ----------------------------
        # 3️⃣ 返回模型
        # ----------------------------
        return model

    def flat_accuracy(self, preds, labels):
        pred_flat = np.argmax(preds, axis=1)
        labels_flat = labels
        return np.sum(pred_flat == labels_flat) / len(labels)

        # def config_check(self):
        #     if self.dataset_name == 'weibo' and 'multilingual' in self.CASED:
        #         raise('Using weibo dataset with multilingual model!')
        #     if self.dataset_name == 'twitter' and 'chinese' in self.CASED:
        #         raise('Using twitter dataset with chinese model!')

    def freeze_backbone(self):
        for name, param in self.model.named_parameters():
            if "resnet" in name or "vit" in name:
                param.requires_grad = False

    def unfreeze_backbone(self):
        for name, param in self.model.named_parameters():
            if "resnet" in name or "vit" in name:
                param.requires_grad = True

    def setup(self, config):
        """
        初始化训练环境，包括模型、优化器、数据加载器和训练参数
        适配 ResNet + ViT 混合模型
        """
        self.config = config
        self.data_root = config["data_root"]
        self.num_classes = config.get("num_classes", 6)
        # ------------------- 模型路径 & 环境 -------------------
        self.save_root = config.get("save_root", "../data/log/lot/")
        # 你可以在这里加载预训练的 resnet/vit 权重路径，如果需要
        self.resnet_pthfile = 'E:\代码\FLowpic\FlowPic-main\train\best_resnet34_2C_encoder.pth'  # 可选
        self.vit_pthfile = 'E:\代码\FLowpic\FlowPic-main\train\vit_best9308.pth'  # 如果有 ViT 预训练权重，可以放这里

        # ------------------- 初始化 & 训练超参数 -------------------
        self.init_method = config.get("init_method")
        self.max_grad_norm = 1.0
        self.warm_up_percentage = 0.1
        self.scheduler_type = config.get("scheduler_type", "reduce_on_plateau")  # 学习率调度策略
        self.early_stopping_patience = config.get("early_stopping_patience", 10)
        self.early_stopping = EarlyStopping(patience=self.early_stopping_patience, verbose=True)

        # ------------------- EMA -------------------
        self.use_ema = config.get("use_ema", True)
        self.ema_decay = config.get("ema_decay", 0.9995)
        # keep EMA weights on CPU by default to save VRAM; set to None to keep on GPU
        ema_device = config.get("ema_device", "cpu")
        self.ema_device = None if ema_device in (None, "cuda", "gpu") else ema_device
        self.ema = None

        # ------------------- Resume / Continue Training -------------------
        # 默认：只用 checkpoint 的模型权重（net）来初始化当前模型，然后用当前 config 重建 optimizer/scheduler。
        # 如需严格“接着上次训练步数/学习率继续”，可以再进一步扩展加载 optimizer/scheduler 状态。
        self.auto_resume_last = bool(config.get("auto_resume_last", False))
        self.resume_load_optimizer = bool(config.get("resume_load_optimizer", False))
        self.resume_path = config.get("resume_path", None)
        # 兼容别名：如果你配置了 fusion_resume_from，则优先使用它
        if config.get("fusion_resume_from", None):
            self.resume_path = config["fusion_resume_from"]

        # ------------------- 各模块学习率 -------------------
        self.resnet_learning_rate = config.get("resnet_learning_rate", 1e-4)
        self.vit_learning_rate = config.get("vit_learning_rate", 1e-4)
        self.fusion_learning_rate = config.get("fusion_learning_rate", 1e-4)
        self.classifier_learning_rate = config.get("classifier_learning_rate", 1e-4)
        # per-module weight decay (param-group)
        self.weight_decay_backbone = config.get("weight_decay_backbone", 0.01)
        self.weight_decay_fusion = config.get("weight_decay_fusion",
                                              self.weight_decay if hasattr(self, "weight_decay") else 0.05)
        self.weight_decay_classifier = config.get("weight_decay_classifier", 0.0)

        # ------------------- 冻结策略 & 随机种子 -------------------
        self.FREEZE_RESNET = config.get("FREEZE_RESNET", False)
        self.FREEZE_VIT = config.get("FREEZE_VIT", False)
        self.seed = config.get("seed", 42)
        self.freeze_backbone_epochs = config.get("freeze_backbone_epochs", None)
        # ------------------- 模型结构参数 -------------------
        self.model_dim = config.get("model_dim", 256)
        self.num_layers = config.get("num_layers", 1)
        self.num_heads = config.get("num_heads", 8)
        self.ffn_dim = config.get("ffn_dim", 2048)
        self.dropout = config.get("dropout", 0.5)
        self.drop_and_BN = config.get("drop_and_BN", 'drop-BN')
        self.num_labels = config.get("num_labels", self.num_classes)
        # 预训练权重路径（用户的 resnet/vit）
        self.resnet_ckpt_path = config.get("resnet_ckpt_path", None)
        self.vit_ckpt_path = config.get("vit_ckpt_path", None)

        # ------------------- 数据 & 训练参数 -------------------
        self.accumulation_steps = config.get("accumulation_steps", 4)  # 每累积 2 个 batch 再更新梯度
        self.train_bs = config.get("train_bs", 32)
        self.test_bs = config.get("test_bs", 32)
        self.epochs = config.get("epochs", 50)
        self.ablation_modal = config.get("ablation_modal", "resnet+vit+fusion")
        self.fusion_type = config.get("fusion_type", "none")

        # ------------------- 正则化参数 -------------------
        self.use_data_augmentation = config.get("use_data_augmentation", True)
        self.use_mixup = config.get("use_mixup", False)
        self.mixup_alpha = config.get("mixup_alpha", 0.2)
        self.cutmix_alpha = config.get("cutmix_alpha", 1.0)
        self.use_cutmix = config.get("use_cutmix", False)

        # ------------------- 数据平衡参数 -------------------
        self.use_balanced_sampling = config.get("use_balanced_sampling", True)

        # ------------------- class2 定向加权（用于提升 class2 recall）-------------------
        # 因为你当前各类样本数接近均衡，单纯依赖类别计数的权重往往对 class2 无明显提升。
        # 这里提供两种定向机制：采样端对 class2 oversample，以及 loss 端对 class2 提升权重。
        self.class2_oversample_factor = float(config.get("class2_oversample_factor", 1.0))
        # 默认把 class2 的 loss 权重放大一些，用于提升 class2 recall（可在 config 中覆盖）
        self.class2_loss_factor = float(config.get("class2_loss_factor", 3.0))

        self.use_attention_gate = config.get("use_attention_gate", "False")
        self.ffn_type = config.get("ffn_type", "ffn")
        self.ffn_gate_type = config.get("ffn_gate_type", "none")

        self.optimizer_name = config.get("optimizer_name", "Adam")
        self.learning_rate = config.get("learning_rate", 1e-3)
        self.weight_decay = config.get("weight_decay", 0)
        self.momentum = config.get("momentum", 0.9)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # # ------------------- 配置检查 -------------------
        # self.config_check()

        # ------------------- 构建混合模型 -------------------
        self.model = ResNetViTFusion(
            model_dim=self.model_dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            ffn_dim=self.ffn_dim,
            dropout=self.dropout,
            # fusion_type=self.fusion_type,
            # ffn_type=self.ffn_type,
            # # gate_type=self.gate_type,
            # attention_gate=self.attention_gate,
            # ffn_gate_type=self.ffn_gate_type,
            use_attention_gate=self.use_attention_gate,
            ffn_type=self.ffn_type,
            gate_type=self.ffn_gate_type,
            num_labels=self.num_labels,
            drop_and_BN=self.drop_and_BN,
            # num_labels=self.num_labels
            resnet_ckpt_path=self.resnet_ckpt_path,
            vit_ckpt_path=self.vit_ckpt_path,
            device=self.device
        ).to(self.device)
        # for name, param in self.model.named_parameters():
        #     print(name, param.shape, param.requires_grad)

        # ------------------- 权重初始化 -------------------
        self.init_network()

        # ------------------- Resume (optional) -------------------
        # 如果 resume_path 没给，但开启了 auto_resume_last，则自动抓取保存目录下最新 checkpoint
        if (not self.resume_path) and self.auto_resume_last:
            ckpt_dir = os.path.join(self.save_root, "model_save")
            if os.path.isdir(ckpt_dir):
                candidates = [
                    os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir)
                    if f.lower().endswith(".pth")
                ]
                if candidates:
                    candidates.sort(key=lambda p: os.path.getmtime(p))
                    self.resume_path = candidates[-1]
                    print(f"[AutoResume] Picked latest checkpoint: {self.resume_path}")
                else:
                    print(f"[AutoResume] No .pth checkpoint found in: {ckpt_dir}")
            else:
                print(f"[AutoResume] Checkpoint dir not found: {ckpt_dir}")

        if self.resume_path and os.path.exists(self.resume_path):
            print(f"[Resume] Loading fusion checkpoint (model weights only): {self.resume_path}")
            ckpt = torch.load(self.resume_path, map_location="cpu")
            sd = ckpt.get("net", ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)))
            missing, unexpected = self.model.load_state_dict(sd, strict=False)
            print(f"[Resume] loaded model, missing={len(missing)}, unexpected={len(unexpected)}")
            # 允许选择性加载 optimizer/scheduler（默认 False：使用当前设置继续训练）
            if self.resume_load_optimizer:
                # optimizer/scheduler 需要在 get_optimizer/get_scheduler 后才能加载，这里只提前记录
                self._resume_ckpt = ckpt
            else:
                self._resume_ckpt = None
        elif self.resume_path:
            print(f"[Resume] skip: {self.resume_path} not found")

        # ------------------- 数据加载器 -------------------
        self.train_loader, self.test_loader, train_data = self.get_dataloader()

        # 验证数据加载器（打印一个batch的信息）
        print("\n验证数据加载器...")
        for i, train_batch in enumerate(self.train_loader):
            parameters = self.handle_batch_input(train_batch)
            print(f"Batch {i + 1}:")
            print(f"  RGB shape: {parameters['rgb_img'].shape}")
            print(f"  Gray shape: {parameters['gray_img'].shape}")
            print(f"  Label shape: {parameters['label'].shape}")
            print(f"  Label distribution: {torch.bincount(parameters['label']).tolist()}")
            break
        print()

        # ------------------- 损失函数 & 优化器 & Scheduler -------------------
        # 支持 Label Smoothing 和类别权重的损失函数
        label_smoothing = config.get("label_smoothing", 0.0)
        # keep for staged regularization reporting
        self.label_smoothing = float(label_smoothing)
        use_class_weights = config.get("use_class_weights", False)

        # 计算类别权重（用于损失函数）
        if use_class_weights or self.class2_loss_factor != 1.0:
            # 从训练数据计算类别权重
            train_labels = train_data['label']
            class_counts = {}
            for label in train_labels:
                class_counts[label] = class_counts.get(label, 0) + 1

            # 计算权重：总样本数 / (类别数 * 每个类别的样本数)
            total_samples = len(train_labels)
            num_classes = self.num_classes
            class_weights = torch.zeros(num_classes).to(self.device)

            for class_id in range(num_classes):
                count = class_counts.get(class_id, 1)  # 避免除零
                class_weights[class_id] = total_samples / (num_classes * count)

            # 针对 class2：提升其损失权重，通常可提升 recall（可能会牺牲部分 precision）
            if self.class2_loss_factor != 1.0:
                class_weights[2] *= self.class2_loss_factor

            self.criterion = nn.CrossEntropyLoss(
                weight=class_weights,
                label_smoothing=label_smoothing
            )
            if use_class_weights:
                print(f"[损失函数] 使用类别权重: {class_weights.cpu().numpy()}")
            else:
                print(
                    "[损失函数] 未开启 use_class_weights，但因 class2_loss_factor != 1.0 对 class2 定向加权: "
                    f"{class_weights.cpu().numpy()}"
                )
        else:
            self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

        if label_smoothing > 0:
            print(f"[正则化] 使用 Label Smoothing: {label_smoothing}")

        self.optimizer = self.get_optimizer()  # 这里需要在 get_optimizer 中处理 ResNet/VIT/Fusion 分类器不同学习率
        self.scheduler = self.get_scheduler()  # 可使用线性 warmup 或其他策略

        # 若启用了 resume_load_optimizer，则在 optimizer/scheduler 构建完成后加载状态
        if getattr(self, "_resume_ckpt", None) is not None:
            try:
                if "optimizer" in self._resume_ckpt:
                    self.optimizer.load_state_dict(self._resume_ckpt["optimizer"])
                    print("[Resume] optimizer state loaded")
                if "scheduler" in self._resume_ckpt:
                    self.scheduler.load_state_dict(self._resume_ckpt["scheduler"])
                    print("[Resume] scheduler state loaded")
            except Exception as e:
                print(f"[Resume] optimizer/scheduler load failed: {e}")

        # ------------------- EMA init/load (after model ready) -------------------
        if self.use_ema:
            self.ema = ModelEMA(self.model, decay=self.ema_decay, device=self.ema_device)
            if self.resume_path and os.path.exists(self.resume_path):
                ckpt = torch.load(self.resume_path, map_location="cpu")
                if isinstance(ckpt, dict) and "ema" in ckpt:
                    try:
                        self.ema.load_state_dict(ckpt["ema"])
                        print("[EMA] resumed EMA state")
                    except Exception as e:
                        print(f"[EMA] resume failed: {e}")

        # 打印正则化配置信息
        print("\n" + "=" * 50)
        print("正则化配置:")
        print(f"  数据增强: {self.use_data_augmentation}")
        print(f"  Label Smoothing: {label_smoothing}")
        print(f"  Mixup: {self.use_mixup} (alpha={self.mixup_alpha})")
        print(f"  CutMix: {self.use_cutmix} (alpha={self.cutmix_alpha})")
        print(f"  Dropout: {self.dropout}")
        print(f"  权重衰减: {self.weight_decay}")
        print(f"  EMA: {self.use_ema} (decay={self.ema_decay}, device={self.ema_device})")
        print(
            f"  WD(backbone/fusion/classifier): {self.weight_decay_backbone}/{self.weight_decay_fusion}/{self.weight_decay_classifier}")
        print(f"  平衡采样: {self.use_balanced_sampling}")
        print(f"  类别权重损失: {use_class_weights}")
        print("=" * 50 + "\n")

    def mixup_data(self, x, y, alpha=1.0):
        """Mixup数据增强"""
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1

        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)

        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam

    def mixup_criterion(self, criterion, pred, y_a, y_b, lam):
        """Mixup损失函数"""
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

    def cutmix_data(self, x, y, alpha=1.0):
        """CutMix数据增强"""
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1

        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)

        # 生成随机边界框
        bbx1, bby1, bbx2, bby2 = self.rand_bbox(x.size(), lam)

        # 创建副本以避免修改原始张量
        x_new = x.clone()
        x_new[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]

        # 调整lambda以匹配实际混合区域
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
        y_a, y_b = y, y[index]
        return x_new, y_a, y_b, lam

    def rand_bbox(self, size, lam):
        """生成随机边界框"""
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = np.int(W * cut_rat)
        cut_h = np.int(H * cut_rat)

        # 随机位置
        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2

    def handle_batch_input(self, train_data, apply_augmentation=False):
        """
        处理每个 batch 的数据，并将其放到对应的设备上
        apply_augmentation: 是否应用Mixup/CutMix（仅训练时）
        """
        # 模型输入参数
        resnet_paras = ["rgb_img"]  # RGB 图片输入给 ResNet
        vit_paras = ["gray_img"]  # 灰度图片输入给 ViT
        share_paras = ["label", "post_id"]  # 公共参数

        parameters = {}
        involve = resnet_paras + vit_paras + share_paras

        for para in involve:
            if para in train_data:
                parameters[para] = train_data[para].to(self.device, non_blocking=True)
            else:
                raise KeyError(f"Batch data missing required key: {para}")

        # 应用Mixup或CutMix（仅在训练时且启用时）
        # 仅限图像分支（这里我们只对 ViT 的 gray_img 做 MixUp/CutMix；ResNet 的 matrix 不做）
        if apply_augmentation:
            if self.use_cutmix and np.random.rand() < 0.5:
                # CutMix
                parameters['gray_img'], y_a, y_b, lam = self.cutmix_data(
                    parameters['gray_img'], parameters['label'], self.cutmix_alpha
                )
                parameters['label_a'] = y_a
                parameters['label_b'] = y_b
                parameters['lam'] = lam
                parameters['use_mixup'] = True
            elif self.use_mixup and np.random.rand() < 0.5:
                # Mixup
                parameters['gray_img'], y_a, y_b, lam = self.mixup_data(
                    parameters['gray_img'], parameters['label'], self.mixup_alpha
                )
                parameters['label_a'] = y_a
                parameters['label_b'] = y_b
                parameters['lam'] = lam
                parameters['use_mixup'] = True

        return parameters

    def handle_model_input(self, parameters):
        """
        处理模型输入，喂入 ResNet + ViT 混合模型
        """
        outputs = self.model(
            rgb_img=parameters['rgb_img'],
            gray_img=parameters['gray_img'],
            attn_mask=None  # 如果你后续 fusion 层需要 attention mask 可以传入
        )

        return outputs

    def train_one_time(self):
        # training
        loss_values, test_loss_values = [], []
        acc_values, test_acc_values = [], []
        test_precision_values, test_recall_values, test_f1_values = [], [], []

        best_test_acc = 0  # 保存最佳模型
        best_epoch_index = -1
        best_report_label = None
        best_report_predict = None

        # base regularization knobs (for staged schedule)
        base_dropout = float(getattr(self, "dropout", 0.5))
        base_label_smoothing = float(getattr(self, "label_smoothing", 0.0)) if hasattr(self, "label_smoothing") else 0.0

        def _set_dropout(p: float):
            # only keep dropout in higher layers (fusion/classifier), do not touch backbones
            try:
                self.model.dropout.p = float(p)
            except Exception:
                pass
            try:
                self.model.classifier_dropout.p = float(p * 0.5)
            except Exception:
                pass

        def _apply_stage(epoch_i: int):
            """Stage-wise regularization: learn first, then control generalization."""
            t = float(epoch_i + 1) / float(max(1, self.epochs))
            if t <= 0.3:  # early: weaker regularization, let it learn
                _set_dropout(base_dropout * 0.6)
            elif t <= 0.7:  # mid: default
                _set_dropout(base_dropout)
            else:  # late: slightly stronger (but not extreme)
                _set_dropout(min(0.8, base_dropout * 1.15))

        for epoch_index in range(self.epochs):
            print(f'\nEpoch {epoch_index + 1}/{self.epochs}')
            print('-' * 50)
            _apply_stage(epoch_index)
            self.model.train()
            train_batch_loss, train_batch_acc = [], []
            self.model.zero_grad()

            # 训练进度条
            train_pbar = tqdm(enumerate(self.train_loader), total=len(self.train_loader),
                              desc=f'训练 [Epoch {epoch_index + 1}]', ncols=100)
            for i, train_data in train_pbar:
                # 应用Mixup/CutMix数据增强
                parameters = self.handle_batch_input(train_data, apply_augmentation=True)

                # 检查是否使用了Mixup/CutMix
                use_mixup_loss = parameters.get('use_mixup', False)

                # Forward + Backward
                logits, prob = self.handle_model_input(parameters)

                # 计算损失（支持Mixup/CutMix）
                if use_mixup_loss:
                    loss = self.mixup_criterion(
                        self.criterion, logits,
                        parameters['label_a'],
                        parameters['label_b'],
                        parameters['lam']
                    ) / self.accumulation_steps
                else:
                    train_label = parameters['label']
                    loss = self.criterion(logits, train_label) / self.accumulation_steps

                loss.backward()

                # Gradient clipping
                if (i + 1) % self.accumulation_steps == 0 or (i + 1) == len(self.train_loader):
                    # Gradient clipping
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)
                    self.optimizer.step()
                    # EMA update (after optimizer step)
                    if self.ema is not None:
                        self.ema.update(self.model)
                    # 对于非ReduceLROnPlateau的scheduler，在每个step更新
                    if self.scheduler_type != 'reduce_on_plateau':
                        self.scheduler.step()
                    self.optimizer.zero_grad()  # 清空梯度
                # Accuracy（Mixup时使用原始标签计算）
                if use_mixup_loss:
                    train_label_np = parameters['label_a'].cpu().numpy()
                else:
                    train_label_np = parameters['label'].cpu().numpy()
                pred_np = torch.argmax(prob, dim=1).cpu().numpy()
                acc = np.sum(pred_np == train_label_np) / len(train_label_np)
                batch_loss = loss.item() * self.accumulation_steps
                train_batch_loss.append(batch_loss)  # 乘回来记录原 loss
                train_batch_acc.append(acc)

                # 更新进度条信息
                try:
                    current_lr = self.scheduler.get_last_lr()[0]
                except (AttributeError, IndexError):
                    current_lr = self.optimizer.param_groups[0]['lr']
                train_pbar.set_postfix({
                    'loss': f'{batch_loss:.4f}',
                    'acc': f'{acc:.4f}',
                    'lr': f'{current_lr:.2e}'
                })

            # Epoch metrics
            train_epoch_loss = sum(train_batch_loss) / len(self.train_loader)
            train_epoch_acc = sum(train_batch_acc) / len(self.train_loader)
            loss_values.append(train_epoch_loss)
            acc_values.append(train_epoch_acc)

            # Evaluation
            self.model.eval()
            test_batch_loss, test_batch_acc = [], []
            report_label, report_predict = [], []

            # validation uses EMA weights automatically (if enabled)
            if self.ema is not None:
                self.ema.apply_shadow(self.model)

            # 测试进度条
            test_pbar = tqdm(enumerate(self.test_loader), total=len(self.test_loader),
                             desc=f'验证 [Epoch {epoch_index + 1}]', ncols=100)
            for i, test_data in test_pbar:
                parameters = self.handle_batch_input(test_data)
                test_label = parameters['label']

                with torch.no_grad():
                    logits, prob = self.handle_model_input(parameters)
                    test_loss = self.criterion(logits, test_label)

                predict = torch.argmax(prob, dim=1).cpu().numpy()
                test_label_np = test_label.cpu().numpy()
                test_acc = np.sum(predict == test_label_np) / len(test_label_np)

                test_batch_loss.append(test_loss.item())
                test_batch_acc.append(test_acc)

                report_label.extend(test_label_np.tolist())
                report_predict.extend(predict.tolist())

                # 更新进度条信息
                test_pbar.set_postfix({
                    'loss': f'{test_loss.item():.4f}',
                    'acc': f'{test_acc:.4f}'
                })

            if self.ema is not None:
                self.ema.restore(self.model)

            test_epoch_loss = sum(test_batch_loss) / len(self.test_loader)
            test_epoch_acc = sum(test_batch_acc) / len(self.test_loader)
            test_loss_values.append(test_epoch_loss)
            test_acc_values.append(test_epoch_acc)

            # report = classification_report(report_label, report_predict, output_dict=True)
            # 指定所有类别标签并处理无样本类别，避免某些类别（如测试集中没有 Class 0 样本）不出现在 report 里
            report = classification_report(
                report_label,
                report_predict,
                labels=list(range(self.num_classes)) if hasattr(self, "num_classes") else None,
                output_dict=True,
                zero_division=0,
            )
            test_precision_values.append(float(report["macro avg"]["precision"]))
            test_recall_values.append(float(report["macro avg"]["recall"]))
            test_f1_values.append(float(report["macro avg"]["f1-score"]))

            # 保存最佳模型
            if test_epoch_acc > best_test_acc:
                best_test_acc = test_epoch_acc
                best_epoch_index = epoch_index
                # 保存最佳 epoch 的预测/标签，训练结束后可直接打印 confusion matrix
                best_report_label = report_label.copy()
                best_report_predict = report_predict.copy()
                self.condition_save(epoch_index, test_epoch_acc, report)

            self.print_result_table_handler(
                loss_values, acc_values,
                test_loss_values, test_acc_values,
                test_precision_values, test_recall_values,
                test_f1_values, report, print_type='tabel', table_type='pretty'
            )

            # Train/Val gap monitor
            gap = float(train_epoch_acc - test_epoch_acc)
            print(f"[Gap Monitor] train_acc={train_epoch_acc:.4f}, val_acc={test_epoch_acc:.4f}, gap={gap:+.4f}")

            # 对于ReduceLROnPlateau，在每个epoch后基于验证准确率更新学习率
            if hasattr(self, 'scheduler_type') and self.scheduler_type == 'reduce_on_plateau':
                self.scheduler.step(test_epoch_acc)

            # Early stopping
            self.early_stopping(test_epoch_acc, test_recall_values)
            if self.early_stopping.early_stop:
                break

        # 训练结束后打印“最佳测试准确率”对应的 confusion matrix
        if best_report_label is not None and best_report_predict is not None:
            labels = list(range(self.num_classes))
            cm = confusion_matrix(best_report_label, best_report_predict, labels=labels)
            cm_sum = cm.sum(axis=1, keepdims=True)
            cm_sum = np.where(cm_sum == 0, 1, cm_sum)
            cm_norm = cm / cm_sum

            print("\n" + "=" * 50)
            print("Best Confusion Matrix")
            print(f"Best epoch: {best_epoch_index + 1}, Best test acc: {best_test_acc:.6f}")
            print("Rows=true, Cols=pred")
            print("Confusion matrix (counts):")
            print(cm)
            print("Confusion matrix (row-normalized):")
            print(np.round(cm_norm, 4))
            print("=" * 50 + "\n")

        # 训练结束后绘制训练loss和acc曲线
        self.plot_train_curves(loss_values, acc_values)

        return np.max(test_acc_values)

    def plot_train_curves(self, loss_values, acc_values, save_path=None):
        """
        绘制训练集上的Loss和Accuracy曲线，风格类似示例图片
        """
        if not loss_values or not acc_values:
            print("[Plot] 无训练曲线数据，跳过绘图。")
            return

        epochs = range(1, len(loss_values) + 1)

        plt.figure(figsize=(8, 4))

        # 左轴：Accuracy
        ax1 = plt.gca()
        color_acc = 'm'
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy [%]', color=color_acc)
        ax1.plot(epochs, [a * 100 for a in acc_values], color=color_acc, label='Training Acc.')
        ax1.tick_params(axis='y', labelcolor=color_acc)
        ax1.set_ylim(0, 100)
        ax1.grid(True, linestyle='--', alpha=0.4)

        # 右轴：Loss
        ax2 = ax1.twinx()
        color_loss = 'c'
        ax2.set_ylabel('Loss', color=color_loss)
        ax2.plot(epochs, loss_values, color=color_loss, label='Training Loss')
        ax2.tick_params(axis='y', labelcolor=color_loss)

        # 合并图例
        lines, labels = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines + lines2, labels + labels2, loc='center')

        plt.tight_layout()

        if save_path is None:
            os.makedirs(self.save_root, exist_ok=True)
            save_path = os.path.join(self.save_root, 'training_curve.png')

        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"[Plot] 训练loss/acc曲线已保存到: {save_path}")

    def print_result_table_handler(self, loss_values, acc_values,
                                   test_loss_values, test_acc_values,
                                   test_precision_values, test_recall_values,
                                   test_f1_values, report, print_type='tabel',
                                   table_type='pretty'):

        def trend(values_list):
            if len(values_list) == 1:
                diff_value = values_list[-1]
                return '↑ ({:+.6f})'.format(diff_value)
            else:
                diff_value = values_list[-1] - values_list[-2]
                if values_list[-1] > values_list[-2]:
                    return '↑ ({:+.6f})'.format(diff_value)
                elif values_list[-1] == values_list[-2]:
                    return '~'
                else:
                    return '↓ ({:+.6f})'.format(diff_value)

        if print_type == 'tabel':
            # 平均指标表
            avg_table = [
                ["train loss", loss_values[-1], trend(loss_values)],
                ["train acc", acc_values[-1], trend(acc_values)],
                ["test loss", test_loss_values[-1], trend(test_loss_values)],
                ["test acc", test_acc_values[-1], trend(test_acc_values)],
                ["test pre", test_precision_values[-1], trend(test_precision_values)],
                ['test rec', test_recall_values[-1], trend(test_recall_values)],
                ['test F1', test_f1_values[-1], trend(test_f1_values)]
            ]
            avg_header = ['metric', 'value', 'trend']
            print(tabulate(avg_table, avg_header, floatfmt=".6f", tablefmt=table_type))

            # 各类别指标表（自动适配 num_classes 类）
            class_table = []
            for cls in range(self.num_classes):
                class_table.append([
                    str(cls),
                    report[str(cls)]["precision"],
                    report[str(cls)]["recall"],
                    report[str(cls)]["f1-score"],
                    '{}/{}'.format(report[str(cls)]["support"], report['macro avg']["support"])
                ])
            class_header = ['class', 'precision', 'recall', 'f1', 'support']
            print(tabulate(class_table, class_header, floatfmt=".6f", tablefmt=table_type))

        else:
            # 简单打印
            print("Average train loss: {}".format(loss_values[-1]))
            print("Average train acc: {}".format(acc_values[-1]))
            print("Average test loss: {}".format(test_loss_values[-1]))
            print("Average test acc: {}".format(test_acc_values[-1]))
            print(report)

    def save_model(self, folder_path, epoch_index, test_acc, report):
        root = self.save_root
        now = datetime.now()
        dt_string = now.strftime("%Y_%m_%d_%H_%M_%S")

        path = os.path.join(root, folder_path)

        if not os.path.exists(path):
            os.makedirs(path)

        save_name = "task_{}-epoch_{}-model_{}-date-{}-acc_{}-precision_{}-recall_{}-f1_{}.pth".format(
            getattr(self, 'dataset_name', 'fusion'), epoch_index,
            getattr(self, 'ablation', 'fusion'), dt_string, test_acc,
            report["macro avg"]["precision"],
            report["macro avg"]["recall"], report["macro avg"]["f1-score"])
        print("Saving model to {}, as {}".format(path, save_name))

        state = {
            "net": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "config": self.config,
            "ema": self.ema.state_dict() if getattr(self, "ema", None) is not None else None,
        }
        torch.save(
            state,
            os.path.join(
                path,
                save_name,
            ),
        )

    def condition_save(self, epoch_index, test_epoch_acc, report):
        twitter_threshold = 0.8
        weibo_threshold = 0.89

        if test_epoch_acc >= twitter_threshold:
            folder_path = 'model_save'
            self.save_model(folder_path, epoch_index, test_epoch_acc, report)


# ========== Main Execution ==========

if __name__ == "__main__":
    # ===== 配置参数 =====
    config = {
        "save_root": r"../data/log/lot/",
        "data_root": r"/mnt/proj/new_project/data/lot/dataset2/",  # 修改为 lot 数据集根目录
        "num_classes": 6,
        # ===== 预训练权重路径（填写你训练好的模型路径）=====
        # 五分类 ResNet 权重可照常填写：backbone.fc 会因形状不一致被自动跳过，fc 随机初始化
        "resnet_ckpt_path": r"/mnt/proj/new_project/merger/checkpoints_resnet_tor/best_resnet34_2C_encoder.pth",
        "vit_ckpt_path": r"vit_best_tor9573.pth",

        # 网络结构
        "ablation_model": "resnet+vit+fusion",  # 固定使用混合模型
        "ffn_type": 'swiglu',
        "gate_type": 'gate',
        "use_attention_gate": True,
        "model_dim": 256,
        "num_layers": 1,
        "num_heads": 8,
        "ffn_dim": 2048,
        "dropout": 0.15,  # 增加dropout从0.6到0.7以减少过拟合
        "drop_and_BN": 'drop-BN',
        "FREEZE_RESNET": False,
        "FREEZE_VIT": False,
        "init_method": 'default',

        # ===== 正则化参数 =====
        "use_data_augmentation": True,  # 使用数据增强（随机翻转、旋转、颜色抖动）
        # 针对 class2 recall 偏低：先把 mixup 关掉，并把 smoothing 稍微降一点，让边界更清晰
        "label_smoothing": 0.02,
        "use_mixup": False,
        "mixup_alpha": 0.2,  # Mixup的alpha参数
        "use_cutmix": False,  # 使用CutMix数据增强（会增加训练时间）
        "cutmix_alpha": 1.0,  # CutMix的alpha参数

        # class2 定向加权（建议小步试：1.2~2.5）
        "use_class_weights": True,
        "class2_oversample_factor": 1.5,
        "class2_loss_factor": 2.0,

        # 优化器 - 降低学习率以减少过拟合
        "optimizer_name": "AdaBelief",
        "learning_rate": 3e-4,  # 降低主学习率从5e-5到2e-5
        "resnet_learning_rate": 1e-4,  # 降低ResNet学习率从5e-5到2e-5
        "vit_learning_rate": 1e-4,  # 降低ViT学习率从3e-5到1e-5
        "fusion_learning_rate": 5e-4,  # 降低融合层学习率从3e-4到1e-4
        "linear_learning_rate": 5e-5,  # 降低线性层学习率从1e-4到5e-5
        "classifier_learning_rate": 1e-3,  # 大幅降低分类器学习率从1e-3到2e-4（之前太高导致过拟合）
        "freeze_backbone_epochs": 10,

        "momentum": 0.9,
        "weight_decay": 1e-4,  # 增加权重衰减从0.01到0.05以增强正则化
        "seed": 43,
        "accumulation_steps": 4,
        "early_stopping_patience": 15,
        "scheduler_type": "reduce_on_plateau",  # 学习率调度策略: "linear_warmup", "reduce_on_plateau", "cosine"

        # 训练参数
        "epochs": 100,
        "train_bs": 64,
        "test_bs": 64,

        # ===== Continue Training =====
        # 可选：给出上一轮训练保存的 fusion checkpoint 路径（加载模型权重后继续训练）
        # "resume_path": r"../data/log/tor/model_save/task_fusion-epoch_99-model_...pth",
        # 或开启自动加载：自动读取 model_save 目录下最新的 .pth
        "resume_path": None,
        "fusion_resume_from": None,
        "auto_resume_last": True,
        # 默认 False：只加载模型权重，用当前设置重建 optimizer/scheduler（更符合“当前设置继续训练”）
        "resume_load_optimizer": False,
    }

    # ===== 创建训练实例并运行 =====
    print("=" * 50)
    print("开始训练融合模型")
    print("=" * 50)

    trainer = TrainALL()
    trainer.setup(config)

    # 运行训练
    best_test_acc = trainer.train_one_time()

    print("=" * 50)
    print(f"训练完成！最佳测试准确率: {best_test_acc:.4f}")
    print("=" * 50)
