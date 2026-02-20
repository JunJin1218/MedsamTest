import argparse
import os

from models.medsam2 import (
    infer_medsam2_box,
    load_dicom_volume,
    load_medsam2_model,
    visualize_overlay,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run MedSAM2 box inference on DICOM.")
    parser.add_argument("--dcm-path", required=True)
    parser.add_argument(
        "--box",
        nargs=4,
        type=int,
        default=None,
        metavar=("X1", "Y1", "X2", "Y2"),
    )
    parser.add_argument(
        "--pick-box",
        action="store_true",
        help="Interactively draw a box on a slice using matplotlib.",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--key-slice-idx", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--token", default=os.getenv("HF_TOKEN", None))
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--sam2-cfg", default=os.getenv("MEDSAM2_SAM2_CONFIG", None))
    parser.add_argument("--viz-out", default=None)
    return parser.parse_args()

def _save_image(path: str, image) -> None:
    try:
        import imageio.v2 as imageio

        imageio.imwrite(path, image)
        return
    except ImportError:
        pass

    try:
        from PIL import Image

        Image.fromarray(image).save(path)
        return
    except ImportError as exc:
        raise ImportError(
            "Save visualization requires imageio or pillow. "
            "Install one of them to use --viz-out."
        ) from exc

def _pick_box_interactive(image) -> tuple[int, int, int, int]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.widgets import RectangleSelector
    except ImportError as exc:
        raise ImportError(
            "Interactive boxing requires matplotlib. Install it to use --pick-box."
        ) from exc

    coords = {"box": None}

    fig, ax = plt.subplots()
    # RGB면 cmap 지정하지 말고, grayscale이면 cmap="gray"가 적절
    if getattr(image, "ndim", None) == 2:
        ax.imshow(image, cmap="gray")
    else:
        ax.imshow(image)
    ax.set_title("Drag to draw box, then close window to confirm")

    def _on_select(eclick, erelease):
        if (eclick.xdata is None or eclick.ydata is None or
            erelease.xdata is None or erelease.ydata is None):
            return
        x1, y1 = int(round(eclick.xdata)), int(round(eclick.ydata))
        x2, y2 = int(round(erelease.xdata)), int(round(erelease.ydata))
        coords["box"] = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    # 중요: selector 참조를 유지해야 이벤트가 안정적으로 작동
    selector = RectangleSelector(
        ax,
        _on_select,
        useblit=False,          # backend 호환 문제 줄이려면 False가 더 안전한 경우 많음
        button=[1],
        interactive=True,
        drag_from_anywhere=True
    )

    plt.show(block=True)

    if coords["box"] is None:
        raise RuntimeError("No box was selected (did you drag and release inside the axes?).")
    return coords["box"]

def main() -> None:
    args = _parse_args()
    if not args.box and not args.pick_box:
        raise SystemExit("Either --box or --pick-box is required.")

    if args.pick_box:
        volume, _ = load_dicom_volume(args.dcm_path)
        if args.key_slice_idx is None:
            args.key_slice_idx = volume.shape[0] // 2
        image = volume[args.key_slice_idx]
        args.box = _pick_box_interactive(image)

    model = load_medsam2_model(
        device=args.device,
        revision=args.revision,
        token=args.token,
        cache_dir=args.cache_dir,
        sam2_cfg=args.sam2_cfg,
        #checkpoint_path="models/medsam2_checkpoints/11FebMedSAM2FinetuningCheckpoint.pt"
        checkpoint_path="models/medsam2_checkpoints/MidtermDeliverable.pt"
    )
    mask = infer_medsam2_box(
        model=model,
        dcm_path=args.dcm_path,
        box=tuple(args.box),
        out_path=args.out,
        key_slice_idx=args.key_slice_idx,
    )
    if args.viz_out:
        volume, _ = load_dicom_volume(args.dcm_path)
        overlay = visualize_overlay(volume, mask)
        _save_image(args.viz_out, overlay)
    print(args.out)


if __name__ == "__main__":
    main()


