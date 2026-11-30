"""Pure-NumPy educational CNN laboratory matching core deep learning concepts."""

from .layers import (
    Conv2D,
    Flatten,
    GlobalAvgPool2D,
    Linear,
    MaxPool2D,
    ReLU,
    SoftmaxCrossEntropy,
)
from .blocks import InceptionModule, PlainBlock, ResidualBlock
from .models import DeepCNN, LeNet5Like, MiniGoogLeNet, MiniVGG
from .optim import Adam, SGD

__all__ = [
    "Conv2D",
    "MaxPool2D",
    "GlobalAvgPool2D",
    "ReLU",
    "Flatten",
    "Linear",
    "SoftmaxCrossEntropy",
    "ResidualBlock",
    "PlainBlock",
    "InceptionModule",
    "LeNet5Like",
    "MiniVGG",
    "DeepCNN",
    "MiniGoogLeNet",
    "SGD",
    "Adam",
]
