"""U-Net with a pretrained ResNet-34 encoder for grayscale Navcam frames."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet34_Weights, resnet34


def block(inputs, outputs):
    """Build a decoder block that fuses upsampled features with a skip connection."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Segment grayscale Navcam frames using a ResNet-34 feature pyramid.

    Inputs have shape (N, H, W) with intensities in [0, 255]. The network
    returns unnormalized class scores of shape (N, 4, H, W).
    """

    def __init__(self, pretrained=True):
        super().__init__()
        base = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        self.encoder = nn.ModuleList(
            [
                nn.Sequential(base.conv1, base.bn1, base.relu),
                nn.Sequential(base.maxpool, base.layer1),
                base.layer2,
                base.layer3,
                base.layer4,
            ]
        )
        self.decoder = nn.ModuleList(
            [
                block(512 + 256, 128),
                block(128 + 128, 64),
                block(64 + 64, 48),
                block(48 + 64, 32),
            ]
        )
        self.out = nn.Conv2d(32, 4, 1)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, gray):
        x = (gray[:, None].float() / 255 - self.mean) / self.std
        x = x.contiguous(memory_format=torch.channels_last)
        skips = []
        for layer in self.encoder:
            x = layer(x)
            skips.append(x)
        for layer, skip in zip(self.decoder, reversed(skips[:-1])):
            x = F.interpolate(x, skip.shape[-2:], mode="bilinear", align_corners=False)
            x = layer(torch.cat([x, skip], dim=1))
        return F.interpolate(self.out(x), gray.shape[-2:], mode="bilinear", align_corners=False)


def objective(logits, y, weights):
    """Weighted cross-entropy plus multiclass Dice over valid pixels only."""
    logits = logits.float()
    valid = y != 255
    ce = F.cross_entropy(logits, y, weight=weights, ignore_index=255, reduction="sum")
    target = (y[:, None] == torch.arange(4, device=y.device)[None, :, None, None]).float()
    axes = (0, 2, 3)
    mass = target.sum(axes)
    ce = ce / (mass * weights).sum().clamp_min(1)
    probs = logits.softmax(1) * valid[:, None]
    dice = (2 * (probs * target).sum(axes) + 1) / (probs.sum(axes) + mass + 1)
    present = mass > 0
    return ce + 0.5 * ((1 - dice) * present).sum() / present.sum().clamp_min(1)
