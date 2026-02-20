from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

try:
    from torchvision.models import resnet18, ResNet18_Weights
except Exception:  # pragma: no cover - optional dependency
    resnet18 = None
    ResNet18_Weights = None


@dataclass
class BBoxOutput:
    xyxy: torch.Tensor
    cxcywh: torch.Tensor


def cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return torch.stack((x1, y1, x2, y2), dim=-1)


def xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    return torch.stack((cx, cy, w, h), dim=-1)


class ResNetBBoxModel(nn.Module):
    def __init__(
        self,
        num_labels: int = 6,
        backbone: str = "resnet18",
        pretrained: bool = False,
        hidden_dim: int | None = None,
        output_normalized: bool = True,
    ) -> None:
        super().__init__()
        if backbone != "resnet18":
            raise ValueError(f"Unsupported backbone: {backbone}")
        if resnet18 is None:
            raise RuntimeError("torchvision is required for ResNetBBoxModel")

        weights = None
        if pretrained and ResNet18_Weights is not None:
            weights = ResNet18_Weights.DEFAULT

        self.backbone = resnet18(weights=weights)
        feat_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()

        if hidden_dim is None:
            hidden_dim = max(128, feat_dim // 2)

        self.head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, num_labels * 4),
        )

        self.num_labels = num_labels
        self.output_normalized = output_normalized
        self._out_act = nn.Sigmoid() if output_normalized else nn.Identity()

    def forward(self, x: torch.Tensor, image_size: tuple[int, int] | None = None) -> BBoxOutput:
        """
        Returns boxes for all labels.

        - Training target is cxcywh (option 2) in normalized [0,1] if output_normalized=True.
        - Output exposed as xyxy as requested.
        - If a label is absent, target should be [0,0,0,0].
        """
        feats = self.backbone(x)
        raw = self.head(feats)
        cxcywh = raw.view(-1, self.num_labels, 4)
        cxcywh = self._out_act(cxcywh)

        xyxy = cxcywh_to_xyxy(cxcywh)

        if image_size is not None:
            h, w = image_size
            scale = torch.tensor([w, h, w, h], device=xyxy.device, dtype=xyxy.dtype)
            xyxy = xyxy * scale
            cxcywh = cxcywh * scale

        return BBoxOutput(xyxy=xyxy, cxcywh=cxcywh)
