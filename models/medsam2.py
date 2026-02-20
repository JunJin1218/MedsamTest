import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


# model_path = hf_hub_download(repo_id="wanglab/MedSAM2", filename="MedSAM2_latest.pt") << 이렇게 쓰면 된대


def download_medsam2(
    revision: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> str:
    """
    Download a MedSAM2 checkpoint from Hugging Face and return the local path.
    """
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        repo_id="wanglab/MedSAM2",
        filename="MedSAM2_latest.pt",
        revision=revision,
        token=token,
        cache_dir=cache_dir,
    )


def load_medsam2_model(
    device: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[str] = None,
    sam2_cfg: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
):
    import torch

    model_path = checkpoint_path or os.getenv("MEDSAM2_CHECKPOINT", None)
    if model_path is None:
        model_path = download_medsam2(revision=revision, token=token, cache_dir=cache_dir)
    print(f"Currently using {model_path} model.")
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("Currently using", resolved_device)
    checkpoint = torch.load(model_path, map_location="cpu")

    if hasattr(checkpoint, "eval"):
        model = checkpoint.to(resolved_device)
        model.eval()
        return model

    state_dict = None
    if isinstance(checkpoint, dict):
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

    try:
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
    except ImportError as exc:
        raise ImportError(
            "SAM2 package is required to build the model from MedSAM2 weights. "
            "Install `sam2` and provide a SAM2 config via MEDSAM2_SAM2_CONFIG."
        ) from exc

    model_cfg = sam2_cfg or os.getenv(
        "MEDSAM2_SAM2_CONFIG", "configs/sam2.1/sam2.1_hiera_t.yaml"
    )

    try:
        sam2_model = build_sam2(model_cfg, model_path)
    except Exception:
        sam2_model = build_sam2(model_cfg, None)
        if state_dict is None:
            raise ValueError("Checkpoint did not contain a loadable state_dict.")
        sam2_model.load_state_dict(state_dict, strict=False)

    sam2_model.to(resolved_device)
    sam2_model.eval()
    return SAM2ImagePredictor(sam2_model)


def load_dicom_volume(dcm_path: str) -> Tuple["np.ndarray", dict]:
    import numpy as np
    import pydicom

    path = Path(dcm_path)
    meta = {}

    if path.is_dir():
        files = sorted([p for p in path.iterdir() if p.is_file()])
        datasets = [pydicom.dcmread(str(p)) for p in files]
        datasets.sort(key=_dicom_sort_key)
        volume = np.stack([ds.pixel_array for ds in datasets], axis=0)
        meta.update(_extract_dicom_meta(datasets[0], len(datasets)))
        return volume, meta

    ds = pydicom.dcmread(str(path))
    volume = np.expand_dims(ds.pixel_array, axis=0)
    meta.update(_extract_dicom_meta(ds, 1))
    return volume, meta


def save_nrrd(mask: "np.ndarray", out_path: str, meta: Optional[dict] = None) -> None:
    try:
        import SimpleITK as sitk

        img = sitk.GetImageFromArray(mask)
        if meta:
            spacing = meta.get("spacing")
            origin = meta.get("origin")
            if spacing:
                img.SetSpacing((spacing[2], spacing[1], spacing[0]))
            if origin:
                img.SetOrigin(origin)
        sitk.WriteImage(img, out_path)
        return
    except ImportError:
        pass

    import nrrd

    header = {}
    if meta:
        if meta.get("spacing"):
            header["spacings"] = meta["spacing"]
        if meta.get("origin"):
            header["space origin"] = meta["origin"]
    nrrd.write(out_path, mask, header=header)


def infer_medsam2_box(
    model,
    dcm_path: str,
    box: Tuple[int, int, int, int],
    out_path: str,
    key_slice_idx: Optional[int] = None,
) -> "np.ndarray":
    volume, meta = load_dicom_volume(dcm_path)
    if key_slice_idx is None:
        key_slice_idx = volume.shape[0] // 2 # 중간값이구나

    mask = _run_medsam2(model, volume, box, key_slice_idx)
    save_nrrd(mask, out_path, meta)
    return mask


def _run_medsam2(model, volume, box, key_slice_idx):
    if hasattr(model, "set_image") and hasattr(model, "predict"):
        image = volume[key_slice_idx]
        image = _to_rgb_uint8(image)
        model.set_image(image)
        box_arr = np.array(box, dtype=np.float32)
        masks, _, _ = model.predict(
            point_coords=None,
            point_labels=None,
            box=box_arr,
            multimask_output=False,
        )
        mask2d = masks[0].astype(np.uint8)
        mask3d = np.zeros(volume.shape, dtype=np.uint8)
        mask3d[key_slice_idx] = mask2d
        return mask3d
    if hasattr(model, "predict"):
        return model.predict(volume=volume, box=box, key_slice_idx=key_slice_idx)
    if callable(model):
        return model(volume, box, key_slice_idx)
    raise TypeError("Loaded model is not callable and has no predict() method.")


def _dicom_sort_key(ds) -> float:
    if hasattr(ds, "InstanceNumber"):
        return float(ds.InstanceNumber)
    if hasattr(ds, "ImagePositionPatient"):
        return float(ds.ImagePositionPatient[2])
    return 0.0


def _extract_dicom_meta(ds, num_slices: int) -> dict:
    spacing = None
    origin = None
    if hasattr(ds, "PixelSpacing"):
        row, col = [float(v) for v in ds.PixelSpacing]
        slice_spacing = float(getattr(ds, "SpacingBetweenSlices", 1.0))
        spacing = (slice_spacing, row, col)
    if hasattr(ds, "ImagePositionPatient"):
        origin = tuple(float(v) for v in ds.ImagePositionPatient)
    return {"spacing": spacing, "origin": origin, "num_slices": num_slices}


def _to_rgb_uint8(
    image: np.ndarray,
    clip_percentiles: Tuple[float, float] = (10.0, 90.0),
) -> np.ndarray:
    # Percentile clip + minmax normalize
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



def visualize_overlay(
    image: np.ndarray,
    mask: np.ndarray,
    alpha: float = 0.35,
    color: Tuple[int, int, int] = (255, 0, 0),
) -> np.ndarray:
    if mask.ndim == 3:
        sums = mask.reshape(mask.shape[0], -1).sum(axis=1)
        idx = int(sums.argmax())
        mask2d = mask[idx]
        if image.ndim == 3 and image.shape[-1] != 3 and image.shape[0] == mask.shape[0]:
            image2d = image[idx]
        elif image.ndim == 4 and image.shape[0] == mask.shape[0]:
            image2d = image[idx]
        else:
            image2d = image
    else:
        mask2d = mask
        image2d = image

    img_rgb = _to_rgb_uint8(image2d)
    out = img_rgb.copy()
    mask_bool = mask2d > 0
    if mask_bool.any():
        inv_alpha = 1.0 - float(alpha)
        color_arr = np.array(color, dtype=np.float32)
        blended = img_rgb.astype(np.float32) * inv_alpha + color_arr * float(alpha)
        out[mask_bool] = blended[mask_bool].astype(np.uint8)
    return out

if __name__ == "__main__":
    # 테스트코드
    model = load_medsam2_model()
    print(type(model))
