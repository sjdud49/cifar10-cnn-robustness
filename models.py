"""Two small image classifiers, both returning raw logits."""
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(3 * 32 * 32, 256), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for out_channels in (32, 64, 128):
            layers.extend([
                nn.Conv2d(channels, out_channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels), nn.ReLU(), nn.MaxPool2d(2),
            ])
            channels = out_channels
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 4 * 4, 128), nn.ReLU(),
            nn.Dropout(0.2), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def make_model(name):
    if name == "mlp":
        return MLP()
    if name in ("cnn", "cnn_aug"):
        return CNN()
    raise ValueError(f"Unknown model: {name}")
