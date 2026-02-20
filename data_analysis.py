import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nrrd
import numpy as np


def summarize_nrrd(nrrd_path: Path) -> None:
    data, header = nrrd.read(str(nrrd_path))

    print(f"File: {nrrd_path}")
    print(f"Data shape: {data.shape}")
    print(f"Data dtype: {data.dtype}")

    header_keys = sorted(header.keys())
    print(f"Header keys ({len(header_keys)}): {header_keys}")

    # Common NRRD fields (print if present)
    for key in [
        "dimension",
        "type",
        "encoding",
        "endian",
        "space",
        "space directions",
        "space origin",
        "sizes",
        "kinds",
    ]:
        if key in header:
            print(f"{key}: {header[key]}")

    # Basic stats (skip if not numeric)
    if np.issubdtype(data.dtype, np.number):
        print(f"min/max: {data.min()} / {data.max()}")
        unique_vals = np.unique(data)
        if unique_vals.size <= 20:
            print(f"unique values ({unique_vals.size}): {unique_vals}")
        else:
            print(
                f"unique values: {unique_vals.size} (showing first 10): {unique_vals[:10]}"
            )

        # Value counts (useful for masks)
        vals, counts = np.unique(data, return_counts=True)
        pairs = ", ".join(f"{v}:{c}" for v, c in zip(vals.tolist(), counts.tolist()))
        print(f"value counts: {pairs}")


def _select_slice(
    data: np.ndarray, slice_index: int | None, axis: int = 0
) -> np.ndarray:
    if data.ndim == 2:
        return data
    if data.ndim == 3:
        if axis not in (0, 1, 2):
            raise ValueError(f"axis must be 0, 1, or 2 (got {axis})")
        size = data.shape[axis]
        idx = size // 2 if slice_index is None else slice_index
        idx = max(0, min(idx, size - 1))
        return np.take(data, idx, axis=axis)
    raise ValueError(f"Unsupported data ndim: {data.ndim}")


def visualize_mask(
    mask_path: Path,
    image_path: Path | None,
    slice_index: int | None,
    axis: int,
) -> None:
    mask, _ = nrrd.read(str(mask_path))
    mask_slice = _select_slice(mask, slice_index, axis=axis)

    plt.figure(figsize=(6, 6))
    if image_path is not None:
        image, _ = nrrd.read(str(image_path))
        image_slice = _select_slice(image, slice_index, axis=axis)
        plt.imshow(image_slice, cmap="gray")
        plt.imshow(mask_slice, cmap="autumn", alpha=0.4)
        plt.title(f"Overlay: {mask_path.name}")
    else:
        plt.imshow(mask_slice, cmap="autumn")
        plt.title(f"Mask: {mask_path.name}")

    plt.axis("off")
    plt.tight_layout()
    plt.show()


def dump_slice_to_stdout(data: np.ndarray, slice_index: int | None, axis: int) -> None:
    slice_2d = _select_slice(data, slice_index, axis=axis)
    if slice_2d.ndim != 2:
        raise ValueError(f"Expected 2D slice, got {slice_2d.ndim}D")

    # Print full array without truncation.
    array_str = np.array2string(slice_2d, threshold=np.inf, max_line_width=200)
    print("Slice data (2D):")
    print(array_str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect NRRD file structure.")
    parser.add_argument(
        "path",
        nargs="?",
        default="gt_data/Prostate3T-01-0002.nrrd",
        help="Path to a .nrrd file",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Optional image .nrrd to overlay the mask on",
    )
    parser.add_argument(
        "--slice",
        type=int,
        default=None,
        help="Slice index for 3D volumes (default: mid-slice)",
    )
    parser.add_argument(
        "--axis",
        type=int,
        default=0,
        help="Slice axis for 3D volumes: 0, 1, or 2 (default: 0)",
    )
    parser.add_argument(
        "--dump-slice",
        action="store_true",
        help="Print the selected 2D slice values to stdout",
    )
    args = parser.parse_args()

    nrrd_path = Path(args.path)
    if not nrrd_path.exists():
        raise FileNotFoundError(f"NRRD file not found: {nrrd_path}")

    summarize_nrrd(nrrd_path)
    image_path = Path(args.image) if args.image else None
    if image_path is not None and not image_path.exists():
        raise FileNotFoundError(f"Image NRRD not found: {image_path}")

    if args.dump_slice:
        data, _ = nrrd.read(str(nrrd_path))
        dump_slice_to_stdout(data, args.slice, axis=args.axis)

    visualize_mask(nrrd_path, image_path, args.slice, axis=args.axis)


if __name__ == "__main__":
    main()
