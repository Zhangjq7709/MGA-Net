# resnet_encoder.py
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights, resnet34, ResNet34_Weights

class ResNet2C(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # 2 → 3 通道适配
        self.channel_adapter = nn.Conv2d(
            2, 3, kernel_size=1, stride=1, padding=0, bias=False
        )

        # ImageNet 预训练 ResNet50
        self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x, return_feat=False):
        x = self.channel_adapter(x)

        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        feat = self.backbone.avgpool(x)
        feat = torch.flatten(feat, 1)  # (B, 2048) for ResNet50

        if return_feat:
            return feat

        out = self.backbone.fc(feat)
        return out

class ResNet34_2C(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        # 2 → 3 通道适配
        self.channel_adapter = nn.Conv2d(
            2, 3, kernel_size=1, stride=1, padding=0, bias=False
        )

        # ImageNet 预训练 ResNet34
        self.backbone = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x, return_feat=False):
        x = self.channel_adapter(x)

        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)

        feat = self.backbone.avgpool(x)
        feat = torch.flatten(feat, 1)  # (B, 512) for ResNet34

        if return_feat:
            return feat

        out = self.backbone.fc(feat)
        return out
def freeze_backbone(model):
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.channel_adapter.parameters():
        p.requires_grad = True
    for p in model.backbone.fc.parameters():
        p.requires_grad = True


def unfreeze_layer4(model):
    for name, p in model.backbone.named_parameters():
        if name.startswith("layer4"):
            p.requires_grad = True
