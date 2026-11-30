"""Clean PyTorch reference implementations matching the study notes.

Requires `torch` (optional; the pure-NumPy lab in `numpy_cnn_lab/` runs without PyTorch).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LeNet5Like(nn.Module):
    """32x32x3 -> CONV1(8) -> POOL1 -> CONV2(16) -> POOL2 -> FC(120) -> FC(84) -> Linear(10)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=5, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(8, 16, kernel_size=5, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(5 * 5 * 16, 120),
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes),  # Softmax is applied inside nn.CrossEntropyLoss
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class ResidualBlock(nn.Module):
    """ResNet block: y = ReLU(F(x) + shortcut(x))."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fx = F.relu(self.bn1(self.conv1(x)), inplace=True)
        fx = self.bn2(self.conv2(fx))
        return F.relu(fx + self.shortcut(x), inplace=True)


class InceptionModule(nn.Module):
    """GoogLeNet 4-branch multi-scale module with 1x1 bottlenecks and channel concat."""

    def __init__(
        self,
        in_ch: int,
        c1x1: int = 64,
        c3x3_reduce: int = 96,
        c3x3: int = 128,
        c5x5_reduce: int = 16,
        c5x5: int = 32,
        pool_proj: int = 32,
    ) -> None:
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(in_ch, c1x1, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
        )
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, c3x3_reduce, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3x3_reduce, c3x3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, c5x5_reduce, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(c5x5_reduce, c5x5, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
        )
        self.b4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_ch, pool_proj, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)


class MultiTaskCNN(nn.Module):
    """Hard-parameter-sharing Multi-Task Learning example (Classification + Auxiliary Regression)."""

    def __init__(self, in_ch: int = 3, num_classes: int = 2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            ResidualBlock(in_ch, 32, stride=2),
            ResidualBlock(32, 64, stride=2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.cls_head = nn.Linear(64, num_classes)
        self.reg_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        return self.cls_head(feat), self.reg_head(feat)


def freeze_backbone_for_transfer(model: nn.Module, backbone_attr: str = "features") -> None:
    """Example helper illustrating Feature Extraction mode in Transfer Learning."""
    backbone = getattr(model, backbone_attr)
    for param in backbone.parameters():
        param.requires_grad = False
