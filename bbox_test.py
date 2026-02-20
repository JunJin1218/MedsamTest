from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import nrrd
import torch
import torch.nn.functional as F

from models.bbox import ResNetBBoxModel
from models.medsam2 import load_dicom_volume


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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test bbox model and visualize boxes.")
    parser.add_argument("--model", default="bbox_model.pt")
    parser.add_argument("--dcm-path", required=True)
    parser.add_argument("--gt-nrrd", default=None, help="Optional GT labelmap .nrrd for overlay")
    parser.add_argument("--no-transpose-xy", action="store_true", help="Disable transposing GT mask XY axes before overlay/boxes")
    parser.add_argument("--slice", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None, help="Optional path to save visualization")
    parser.add_argument("--show", action="store_true", help="Show matplotlib window")
    parser.add_argument(
        "--label-names",
        default=None,
        help="Comma-separated label names (e.g., prostate_p,prostate_c,...)",
    )
    return parser.parse_args()


def _load_checkpoint(model_path: str) -> tuple[ResNetBBoxModel, dict]:
    checkpoint = torch.load(model_path, map_location="cpu")
    labels = checkpoint.get("labels")
    if labels is None:
        raise ValueError("Checkpoint missing 'labels'.")
    num_labels = len(labels)
    model = ResNetBBoxModel(num_labels=num_labels, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, checkpoint


def _prepare_image(
    image2d: np.ndarray,
    resize: int | None,
    imagenet_norm: bool,
) -> torch.Tensor:
    rgb = _to_rgb_uint8(image2d)
    img = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0

    if imagenet_norm:
        mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        img = (img - mean) / std

    if resize is not None:
        img = F.interpolate(
            img.unsqueeze(0), size=(resize, resize), mode="bilinear", align_corners=False
        ).squeeze(0)

    return img


def _xyxy_to_pixels(
    boxes_xyxy: np.ndarray,
    image_shape: Tuple[int, int],
) -> np.ndarray:
    h, w = image_shape
    scale = np.array([w - 1, h - 1, w - 1, h - 1], dtype=np.float32)
    boxes = boxes_xyxy * scale
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, w - 1)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, h - 1)
    return boxes


def _compute_bbox_xyxy(mask2d: np.ndarray, label: int) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask2d == label)
    if xs.size == 0 or ys.size == 0:
        return 0, 0, 0, 0
    x1 = int(xs.min())
    y1 = int(ys.min())
    x2 = int(xs.max())
    y2 = int(ys.max())
    return x1, y1, x2, y2


def _visualize(
    image2d: np.ndarray,
    boxes: np.ndarray,
    label_names: List[str],
    out_path: str | None,
    show: bool,
    gt_boxes: np.ndarray | None = None,
    gt_mask2d: np.ndarray | None = None,
) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image2d, cmap="gray")

    colors = [
        "tab:red",
        "tab:orange",
        "tab:green",
        "tab:blue",
        "tab:purple",
        "tab:brown",
    ]

    for i, (x1, y1, x2, y2) in enumerate(boxes):
        if x2 <= x1 or y2 <= y1:
            continue
        color = colors[i % len(colors)]
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=2,
            edgecolor=color,
            facecolor="none",
        )
        ax.add_patch(rect)
        label = label_names[i] if i < len(label_names) else f"label_{i+1}"
        ax.text(x1, y1, label, color=color, fontsize=9, bbox=dict(facecolor="black", alpha=0.4, pad=2))

    if gt_mask2d is not None:
        mask_overlay = np.zeros((gt_mask2d.shape[0], gt_mask2d.shape[1], 4), dtype=np.float32)
        for i, label in enumerate(range(1, len(colors) + 1)):
            mask = gt_mask2d == label
            if not mask.any():
                continue
            color = plt.get_cmap("tab10")(i % 10)
            mask_overlay[mask] = [color[0], color[1], color[2], 0.25]
        ax.imshow(mask_overlay)

    if gt_boxes is not None:
        for i, (x1, y1, x2, y2) in enumerate(gt_boxes):
            if x2 <= x1 or y2 <= y1:
                continue
            color = colors[i % len(colors)]
            rect = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                linewidth=2,
                edgecolor=color,
                facecolor="none",
                linestyle="--",
                alpha=0.9,
            )
            ax.add_patch(rect)

    ax.axis("off")
    fig.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        print(out_path)
    if show:
        plt.show()
    plt.close(fig)


def main() -> None:
    args = _parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, checkpoint = _load_checkpoint(args.model)
    model.to(device)
    model.eval()

    volume, _ = load_dicom_volume(args.dcm_path)
    if args.slice is None:
        slice_idx = volume.shape[0] // 2
    else:
        slice_idx = max(0, min(args.slice, volume.shape[0] - 1))

    image2d = volume[slice_idx]

    ckpt_args = checkpoint.get("args", {})
    resize = ckpt_args.get("resize")
    imagenet_norm = bool(ckpt_args.get("imagenet_norm", False))

    img_tensor = _prepare_image(image2d, resize=resize, imagenet_norm=imagenet_norm)

    with torch.no_grad():
        outputs = model(img_tensor.unsqueeze(0).to(device))

    boxes_xyxy = outputs.xyxy.squeeze(0).cpu().numpy()
    boxes_px = _xyxy_to_pixels(boxes_xyxy, image2d.shape)

    label_names = []
    if args.label_names:
        label_names = [v.strip() for v in args.label_names.split(",") if v.strip()]

    gt_boxes = None
    gt_mask2d = None
    if args.gt_nrrd:
        labels = checkpoint.get("labels")
        mask, _ = nrrd.read(args.gt_nrrd)
        if mask.shape != volume.shape:
            if mask.shape == (volume.shape[1], volume.shape[2], volume.shape[0]):
                mask = np.transpose(mask, (2, 0, 1))
            else:
                raise ValueError(
                    f"GT mask shape {mask.shape} does not match volume shape {volume.shape}"
                )
        mask2d = mask[slice_idx]
        if not args.no_transpose_xy:
            mask2d = mask2d.T
        gt_boxes_list = []
        for label in labels:
            gt_boxes_list.append(_compute_bbox_xyxy(mask2d, int(label)))
        gt_boxes = np.array(gt_boxes_list, dtype=np.float32)
        gt_mask2d = mask2d

    _visualize(
        image2d,
        boxes_px,
        label_names,
        out_path=args.out,
        show=args.show,
        gt_boxes=gt_boxes,
        gt_mask2d=gt_mask2d,
    )


if __name__ == "__main__":
    main()
