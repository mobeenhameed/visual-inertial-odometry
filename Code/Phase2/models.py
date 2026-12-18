"""Vision encoder (ResNet18 6-ch), IMU GRU encoder, and three pose heads."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class PoseModel(nn.Module):
    """Base class that attaches learnable homoscedastic uncertainty parameters.

    Subclasses automatically expose ``log_sigma_sq_t`` and ``log_sigma_sq_r``
    as registered ``nn.Parameter``s (included in ``model.parameters()`` and
    saved/loaded with ``state_dict``).  The training loss uses them via the
    Kendall & Gal (CVPR 2018) formulation:

        L = 0.5 * exp(-s_t) * L_t + 0.5 * s_t
          + 0.5 * exp(-s_r) * L_r + 0.5 * s_r

    where s_t = log(sigma_t^2), s_r = log(sigma_r^2).

    Initialised at 0 (sigma = 1) so the first step is equivalent to the plain
    unweighted sum; the optimiser quickly finds the right balance without any
    manual beta tuning.
    """

    def __init__(self) -> None:
        super().__init__()
        self.log_sigma_sq_t = nn.Parameter(torch.zeros(1))
        self.log_sigma_sq_r = nn.Parameter(torch.zeros(1))


def _make_resnet18_backbone_six_channel(pretrained: bool) -> nn.Module:
    """ResNet18 with 6 input channels (two RGB frames concatenated)."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=weights)
    old = m.conv1
    new_conv = nn.Conv2d(
        6,
        old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        bias=old.bias is not None,
    )
    with torch.no_grad():
        if pretrained and old.weight.shape[1] == 3:
            w = old.weight
            new_conv.weight.copy_(torch.cat([w, w], dim=1) * 0.5)
        else:
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
        if old.bias is not None:
            new_conv.bias.copy_(old.bias)
    m.conv1 = new_conv
    m.fc = nn.Identity()
    return m


class VisionEncoder(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = _make_resnet18_backbone_six_channel(pretrained)
        self._out_dim = 512

    def forward(self, img0: torch.Tensor, img1: torch.Tensor) -> torch.Tensor:
        x = torch.cat([img0, img1], dim=1)
        return self.backbone(x)

    @property
    def out_dim(self) -> int:
        return self._out_dim


class IMUEncoder(nn.Module):
    def __init__(self, input_dim: int = 6, hidden: int = 128, num_layers: int = 2) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_dim,
            hidden,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden, hidden)

    def forward(self, imu: torch.Tensor) -> torch.Tensor:
        # imu: (B, T, 6)
        _, h = self.gru(imu)
        last = h[-1]
        return F.relu(self.fc(last))


class VisionOnlyModel(PoseModel):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        self.encoder = VisionEncoder(pretrained=pretrained)
        d = self.encoder.out_dim
        self.head = nn.Sequential(
            nn.Linear(d, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 6),
        )

    def forward(self, img0: torch.Tensor, img1: torch.Tensor, imu: torch.Tensor | None = None) -> torch.Tensor:
        _ = imu
        z = self.encoder(img0, img1)
        return self.head(z)


class IMUOnlyModel(PoseModel):
    def __init__(self, hidden: int = 128, num_layers: int = 2) -> None:
        super().__init__()
        self.encoder = IMUEncoder(6, hidden, num_layers)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 6),
        )

    def forward(self, img0: torch.Tensor | None, img1: torch.Tensor | None, imu: torch.Tensor) -> torch.Tensor:
        _ = img0, img1
        z = self.encoder(imu)
        return self.head(z)


class FusionModel(PoseModel):
    """Vision + IMU fusion via bidirectional cross-attention.

    Both modalities are projected to a shared ``embed_dim`` with LayerNorm so
    neither dominates by feature scale.  They are stacked into a 2-token
    sequence ``[vis_token, imu_token]`` and passed through one multi-head
    self-attention layer, which in a single forward call lets every token
    attend to the other — equivalent to two directed cross-attention passes.
    A post-norm residual connection stabilises training.  The flattened
    attended tokens (``2 * embed_dim``) drive the pose head.
    """

    def __init__(
        self,
        pretrained: bool = True,
        hidden: int = 128,
        num_layers: int = 2,
        embed_dim: int = 256,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.vision = VisionEncoder(pretrained=pretrained)
        self.imu_enc = IMUEncoder(6, hidden, num_layers)

        # Project both modalities to the same embedding space before attention.
        # LayerNorm equalises feature magnitudes so neither modality wins by scale.
        self.vis_proj = nn.Sequential(
            nn.Linear(self.vision.out_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.imu_proj = nn.Sequential(
            nn.Linear(hidden, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
        )

        # embed_dim must be divisible by num_heads (checked at init time).
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.1,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(embed_dim)

        self.head = nn.Sequential(
            nn.Linear(2 * embed_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, 6),
        )

    def forward(self, img0: torch.Tensor, img1: torch.Tensor, imu: torch.Tensor) -> torch.Tensor:
        zv = self.vis_proj(self.vision(img0, img1))   # (B, embed_dim)
        zi = self.imu_proj(self.imu_enc(imu))          # (B, embed_dim)

        # 2-token sequence: vision attends to IMU and IMU attends to vision in
        # one self-attention pass (bidirectional cross-attention for free).
        tokens = torch.stack([zv, zi], dim=1)          # (B, 2, embed_dim)
        attended, _ = self.cross_attn(tokens, tokens, tokens)  # (B, 2, embed_dim)
        attended = self.attn_norm(tokens + attended)            # residual + post-norm

        z = attended.flatten(start_dim=1)              # (B, 2 * embed_dim)
        return self.head(z)


def build_model(kind: str, cfg) -> nn.Module:
    """kind: vision | imu | fusion"""
    k = kind.lower()
    if k == "vision":
        return VisionOnlyModel(pretrained=cfg.vision_pretrained)
    if k == "imu":
        return IMUOnlyModel(hidden=cfg.gru_hidden, num_layers=cfg.gru_layers)
    if k == "fusion":
        return FusionModel(
            pretrained=cfg.vision_pretrained,
            hidden=cfg.gru_hidden,
            num_layers=cfg.gru_layers,
            embed_dim=cfg.fusion_embed_dim,
            num_heads=cfg.fusion_num_heads,
        )
    raise ValueError(f"Unknown model kind: {kind}")
