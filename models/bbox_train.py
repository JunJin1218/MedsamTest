from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import nrrd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models.bbox import ResNetBBoxModel, xyxy_to_cxcywh
from models.medsam2 import load_dicom_volume


@dataclass
class CaseInfo:
    case_id: str
    image_dir: Path
    mask_path: Path
    num_slices: int


def _to_rgb_uint8(image: np.ndarray, clip_percentiles: Tuple[float, float] = (1.0, 99.0)) -> np.ndarray:
    if image.ndim == 3 and image.shape[-1] == 3:
        return image.astype(np.uint8)
    img = image.astype(np.float32)
    if clip_percentiles is not None:
        lo, hi = np.percentile(img, clip_percentiles)
        img = np.clip(img, lo, hi)
    img_min = float(img.min())
    img_max = float(img.max())
    if img_max > img_min:
        img = (img - img_min) / (img_max - img_min)
    else:
        img = img * 0.0
    img = (img * 255.0).clip(0, 255).astype(np.uint8)
    return np.stack([img, img, img], axis=-1)


def _compute_bbox_xyxy(mask2d: np.ndarray, label: int) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask2d == label)
    if xs.size == 0 or ys.size == 0:
        return 0, 0, 0, 0
    x1 = int(xs.min()) - 5 # 패딩
    y1 = int(ys.min()) - 5
    x2 = int(xs.max()) + 5
    y2 = int(ys.max()) + 5
    return x1, y1, x2, y2


class NRRDBBoxDataset(Dataset):
    def __init__(
        self,
        images_root: Path,
        masks_root: Path,
        labels: Iterable[int],
        resize: int | None = None,
        imagenet_norm: bool = False,
        transpose_xy: bool = True,
    ) -> None:
        self.images_root = images_root
        self.masks_root = masks_root
        self.labels = list(labels)
        self.resize = resize
        self.imagenet_norm = imagenet_norm
        self.transpose_xy = transpose_xy
        self.cases = self._discover_cases()
        self.index = self._build_index()

        self._cache_case_id: str | None = None
        self._cache_volume: np.ndarray | None = None
        self._cache_mask: np.ndarray | None = None

    def _discover_cases(self) -> List[CaseInfo]:
        cases: List[CaseInfo] = []
        mask_paths = sorted(self.masks_root.glob("*.nrrd"))
        for mask_path in mask_paths:
            if mask_path.name.startswith("pred_"):
                continue
            case_id = mask_path.stem
            image_dir = self.images_root / case_id
            if not image_dir.exists():
                continue
            volume, _ = load_dicom_volume(str(image_dir))
            cases.append(
                CaseInfo(
                    case_id=case_id,
                    image_dir=image_dir,
                    mask_path=mask_path,
                    num_slices=volume.shape[0],
                )
            )
        if not cases:
            raise RuntimeError("No valid cases found. Check images_root/masks_root.")
        return cases

    def _build_index(self) -> List[Tuple[int, int]]:
        index: List[Tuple[int, int]] = []
        for case_idx, case in enumerate(self.cases):
            for slice_idx in range(case.num_slices):
                index.append((case_idx, slice_idx))
        return index

    def __len__(self) -> int:
        return len(self.index)

    def _load_case(self, case: CaseInfo) -> Tuple[np.ndarray, np.ndarray]:
        if self._cache_case_id == case.case_id:
            assert self._cache_volume is not None
            assert self._cache_mask is not None
            return self._cache_volume, self._cache_mask

        volume, _ = load_dicom_volume(str(case.image_dir))
        mask, _ = nrrd.read(str(case.mask_path))

        if mask.shape != volume.shape:
            if mask.shape == (volume.shape[1], volume.shape[2], volume.shape[0]):
                mask = np.transpose(mask, (2, 0, 1))
            else:
                raise ValueError(
                    f"Mask shape {mask.shape} does not match volume shape {volume.shape}"
                )

        self._cache_case_id = case.case_id
        self._cache_volume = volume
        self._cache_mask = mask
        return volume, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        case_idx, slice_idx = self.index[idx]
        case = self.cases[case_idx]
        volume, mask = self._load_case(case)

        image2d = volume[slice_idx]
        mask2d = mask[slice_idx]
        if self.transpose_xy:
            mask2d = mask2d.T

        rgb = _to_rgb_uint8(image2d)
        img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

        if self.imagenet_norm:
            mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
            std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
            img = (img - mean) / std

        if self.resize is not None:
            img = F.interpolate(img.unsqueeze(0), size=(self.resize, self.resize), mode="bilinear", align_corners=False).squeeze(0)

        h, w = mask2d.shape
        if self.resize is not None:
            scale_x = self.resize / max(1, w)
            scale_y = self.resize / max(1, h)
            denom_w = max(1, self.resize - 1)
            denom_h = max(1, self.resize - 1)
        else:
            scale_x = 1.0
            scale_y = 1.0
            denom_w = max(1, w - 1)
            denom_h = max(1, h - 1)

        boxes_xyxy = []
        for label in self.labels:
            x1, y1, x2, y2 = _compute_bbox_xyxy(mask2d, label)
            x1r = x1 * scale_x
            y1r = y1 * scale_y
            x2r = x2 * scale_x
            y2r = y2 * scale_y
            x1n = x1r / denom_w
            y1n = y1r / denom_h
            x2n = x2r / denom_w
            y2n = y2r / denom_h
            boxes_xyxy.append([x1n, y1n, x2n, y2n])

        boxes_xyxy = torch.tensor(boxes_xyxy, dtype=torch.float32)
        boxes_cxcywh = xyxy_to_cxcywh(boxes_xyxy)
        return img, boxes_cxcywh


def _smooth_l1_loss(pred: torch.Tensor, target: torch.Tensor, empty_weight: float) -> torch.Tensor:
    loss = F.smooth_l1_loss(pred, target, reduction="none")
    # weight empty labels (w==0 or h==0)
    present = (target[..., 2] > 0) & (target[..., 3] > 0)
    weights = torch.where(present, torch.ones_like(present, dtype=loss.dtype), torch.full_like(present, empty_weight, dtype=loss.dtype))
    weights = weights.unsqueeze(-1)
    return (loss * weights).mean()


def train_one_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device, empty_weight: float) -> float:
    model.train()
    running = 0.0
    count = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        outputs = model(images)
        loss = _smooth_l1_loss(outputs.cxcywh, targets, empty_weight=empty_weight)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        running += float(loss.item())
        count += 1
    return running / max(1, count)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ResNet bbox model on NRRD masks.")
    parser.add_argument("--images-root", default="images", type=str)
    parser.add_argument("--masks-root", default="gt_data", type=str)
    parser.add_argument("--labels", default="1,2,3,4,5,6", type=str)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--num-workers", default=2, type=int)
    parser.add_argument("--resize", default=None, type=int)
    parser.add_argument("--imagenet-norm", action="store_true")
    parser.add_argument("--empty-weight", default=0.2, type=float)
    parser.add_argument("--no-transpose-xy", action="store_true", help="Disable transposing mask XY axes")
    parser.add_argument("--device", default=None, type=str)
    parser.add_argument("--save", default="bbox_model.pt", type=str)
    parser.add_argument("--pretrained", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    labels = [int(v) for v in args.labels.split(",") if v.strip()]
    dataset = NRRDBBoxDataset(
        images_root=Path(args.images_root),
        masks_root=Path(args.masks_root),
        labels=labels,
        resize=args.resize,
        imagenet_norm=args.imagenet_norm,
        transpose_xy=not args.no_transpose_xy,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    model = ResNetBBoxModel(num_labels=len(labels), pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, loader, optimizer, device, empty_weight=args.empty_weight)
        print(f"epoch {epoch}/{args.epochs} loss={loss:.6f}")

    save_path = Path(args.save)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "labels": labels,
            "args": vars(args),
        },
        str(save_path),
    )
    print(f"saved: {save_path}")


if __name__ == "__main__":
    main()
