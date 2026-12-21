"""PyTorch U-Net baseline architecture for 5-class building damage semantic segmentation.

Designed with reusable Encoder/Decoder building blocks so Siamese U-Net (Phase 5)
can share the exact same convolutional primitives without code duplication.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks."""

    def __init__(self, in_channels: int, out_channels: int, mid_channels: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        mid = mid_channels or out_channels
        layers: list[nn.Module] = [
            nn.Conv2d(in_channels, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.extend(
            [
                nn.Conv2d(mid, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownBlock(nn.Module):
    """Downsampling encoder stage: 2x2 MaxPool followed by DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class UpBlock(nn.Module):
    """Upsampling decoder stage with skip-connection concatenation and DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        bilinear: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if bilinear:
            self.up: nn.Module = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            self.conv = DoubleConv(in_channels + skip_channels, out_channels, dropout=dropout)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv((in_channels // 2) + skip_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad symmetrically if odd spatial dimensions cause 1px mismatch
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_y != 0 or diff_x != 0:
            x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNetEncoder(nn.Module):
    """5-scale contracting path returning multi-scale feature maps [f1, f2, f3, f4, f5]."""

    def __init__(self, in_channels: int = 3, base_channels: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        c = base_channels
        self.channels = (c, c * 2, c * 4, c * 8, c * 16)
        self.inc = DoubleConv(in_channels, c)
        self.down1 = DownBlock(c, c * 2)
        self.down2 = DownBlock(c * 2, c * 4)
        self.down3 = DownBlock(c * 4, c * 8)
        self.down4 = DownBlock(c * 8, c * 16, dropout=dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.inc(x)       # H,   W
        f2 = self.down1(f1)    # H/2, W/2
        f3 = self.down2(f2)    # H/4, W/4
        f4 = self.down3(f3)    # H/8, W/8
        f5 = self.down4(f4)    # H/16, W/16 (bottleneck)
        return f1, f2, f3, f4, f5


class UNet(nn.Module):
    """Single-image U-Net baseline for post-disaster building damage segmentation.

    Outputs raw logits of shape (B, num_classes, H, W).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        base_channels: int = 64,
        bilinear: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.bilinear = bilinear

        self.encoder = UNetEncoder(in_channels=in_channels, base_channels=base_channels, dropout=dropout)
        c1, c2, c3, c4, c5 = self.encoder.channels

        self.up1 = UpBlock(c5, c4, c4, bilinear=bilinear, dropout=dropout)
        self.up2 = UpBlock(c4, c3, c3, bilinear=bilinear)
        self.up3 = UpBlock(c3, c2, c2, bilinear=bilinear)
        self.up4 = UpBlock(c2, c1, c1, bilinear=bilinear)
        self.out_conv = nn.Conv2d(c1, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1, f2, f3, f4, f5 = self.encoder(x)
        x = self.up1(f5, f4)
        x = self.up2(x, f3)
        x = self.up3(x, f2)
        x = self.up4(x, f1)
        return self.out_conv(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax class probabilities of shape (B, num_classes, H, W)."""
        logits = self.forward(x)
        return torch.softmax(logits, dim=1)
