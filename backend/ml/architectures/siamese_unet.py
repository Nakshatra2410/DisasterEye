"""Siamese U-Net architecture for paired pre/post disaster building damage segmentation.

Uses a genuine single shared-weight UNetEncoder for both pre-disaster and post-disaster
inputs, followed by multi-scale feature comparison/fusion and a U-Net decoder.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn

from backend.ml.architectures.unet import UNetEncoder, UpBlock

FusionMode = Literal["diff_cat", "diff", "concat"]


class FeatureFusionBlock(nn.Module):
    """Fuse aligned pre- and post-disaster feature maps at a single encoder scale."""

    def __init__(self, channels: int, mode: FusionMode = "diff_cat") -> None:
        super().__init__()
        self.mode = mode
        if mode == "diff_cat":
            in_ch = channels * 3  # [f_pre, f_post, |f_post - f_pre|]
        elif mode == "concat":
            in_ch = channels * 2  # [f_pre, f_post]
        elif mode == "diff":
            in_ch = channels      # |f_post - f_pre|
        else:
            raise ValueError(f"Unsupported fusion mode: {mode}")

        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, f_pre: torch.Tensor, f_post: torch.Tensor) -> torch.Tensor:
        if self.mode == "diff_cat":
            fused = torch.cat([f_pre, f_post, torch.abs(f_post - f_pre)], dim=1)
        elif self.mode == "concat":
            fused = torch.cat([f_pre, f_post], dim=1)
        else:
            fused = torch.abs(f_post - f_pre)
        return self.proj(fused)


class SiameseUNet(nn.Module):
    """Dual-branch shared-weight Siamese U-Net for multi-temporal damage segmentation.

    Both pre_image and post_image pass through the exact same `self.encoder` weights,
    projecting both timestamps into a unified feature space before multi-scale fusion.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 5,
        base_channels: int = 64,
        bilinear: bool = True,
        dropout: float = 0.1,
        fusion_mode: FusionMode = "diff_cat",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.base_channels = base_channels
        self.bilinear = bilinear
        self.fusion_mode = fusion_mode

        # Single shared-weight encoder used for both pre and post branches
        self.encoder = UNetEncoder(in_channels=in_channels, base_channels=base_channels, dropout=dropout)
        c1, c2, c3, c4, c5 = self.encoder.channels

        self.fuse1 = FeatureFusionBlock(c1, mode=fusion_mode)
        self.fuse2 = FeatureFusionBlock(c2, mode=fusion_mode)
        self.fuse3 = FeatureFusionBlock(c3, mode=fusion_mode)
        self.fuse4 = FeatureFusionBlock(c4, mode=fusion_mode)
        self.fuse5 = FeatureFusionBlock(c5, mode=fusion_mode)

        self.up1 = UpBlock(c5, c4, c4, bilinear=bilinear, dropout=dropout)
        self.up2 = UpBlock(c4, c3, c3, bilinear=bilinear)
        self.up3 = UpBlock(c3, c2, c2, bilinear=bilinear)
        self.up4 = UpBlock(c2, c1, c1, bilinear=bilinear)
        self.out_conv = nn.Conv2d(c1, num_classes, kernel_size=1)

    def encode_shared(
        self, pre_image: torch.Tensor, post_image: torch.Tensor
    ) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
        """Extract multi-scale features for both images using identical encoder weights."""
        return self.encoder(pre_image), self.encoder(post_image)

    def forward(self, pre_image: torch.Tensor, post_image: torch.Tensor) -> torch.Tensor:
        pre_feats, post_feats = self.encode_shared(pre_image, post_image)
        f1_pre, f2_pre, f3_pre, f4_pre, f5_pre = pre_feats
        f1_post, f2_post, f3_post, f4_post, f5_post = post_feats

        z1 = self.fuse1(f1_pre, f1_post)
        z2 = self.fuse2(f2_pre, f2_post)
        z3 = self.fuse3(f3_pre, f3_post)
        z4 = self.fuse4(f4_pre, f4_post)
        z5 = self.fuse5(f5_pre, f5_post)

        x = self.up1(z5, z4)
        x = self.up2(x, z3)
        x = self.up3(x, z2)
        x = self.up4(x, z1)
        return self.out_conv(x)

    @torch.no_grad()
    def predict_proba(self, pre_image: torch.Tensor, post_image: torch.Tensor) -> torch.Tensor:
        """Return softmax class probabilities of shape (B, num_classes, H, W)."""
        logits = self.forward(pre_image, post_image)
        return torch.softmax(logits, dim=1)
