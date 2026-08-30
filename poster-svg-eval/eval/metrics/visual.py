from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _load_pair_images(gt_png: str | Path, pred_png: str | Path) -> tuple[Image.Image, Image.Image]:
    gt = Image.open(gt_png).convert("RGB")
    pred = Image.open(pred_png).convert("RGB")
    if gt.size != pred.size:
        pred = pred.resize(gt.size, Image.Resampling.BICUBIC)
    return gt, pred


def _load_pair(gt_png: str | Path, pred_png: str | Path) -> tuple[np.ndarray, np.ndarray]:
    gt_img, pred_img = _load_pair_images(gt_png, pred_png)
    return np.asarray(gt_img, dtype=np.float32), np.asarray(pred_img, dtype=np.float32)


def _torch_image_for_lpips(image: Image.Image, device) -> "torch.Tensor":
    import torch

    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor * 2.0 - 1.0


def _ensure_pil_rgb(image_or_array) -> Image.Image:
    if isinstance(image_or_array, Image.Image):
        return image_or_array.convert("RGB")
    if isinstance(image_or_array, np.ndarray):
        array = image_or_array
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        return Image.fromarray(array).convert("RGB")
    raise TypeError(f"Unsupported image input type: {type(image_or_array)!r}")


def _resolve_dino_ckpt() -> str:
    local_ckpt = Path("/data1/fangsc/liuzq/hf_cache/dinov2-base-local")
    if local_ckpt.exists():
        return str(local_ckpt)
    return "facebook/dinov2-base"


@lru_cache(maxsize=1)
def _get_lpips_bundle() -> Dict[str, object]:
    import lpips
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    return {
        "device": device,
        "lpips_model": lpips_model,
    }


@lru_cache(maxsize=1)
def _get_dino_bundle() -> Dict[str, object]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoImageProcessor, AutoModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dino_ckpt = _resolve_dino_ckpt()
    dino_model = AutoModel.from_pretrained(dino_ckpt).to(device).eval()
    dino_proc = AutoImageProcessor.from_pretrained(dino_ckpt)
    return {
        "device": device,
        "dino_model": dino_model,
        "dino_proc": dino_proc,
        "torch_F": F,
    }


def _compute_lpips_only(gt_img: Image.Image, pred_img: Image.Image) -> Dict[str, Optional[float]]:
    try:
        import torch
    except Exception as exc:
        return {"lpips": None, "perceptual_error": f"torch unavailable: {exc}"}

    try:
        bundle = _get_lpips_bundle()
        device = bundle["device"]
        lpips_model = bundle["lpips_model"]
        with torch.no_grad():
            t_gt = _torch_image_for_lpips(gt_img, device)
            t_pred = _torch_image_for_lpips(pred_img, device)
            lpips_value = float(lpips_model(t_gt, t_pred).item())
        return {"lpips": lpips_value, "perceptual_error": None}
    except Exception as exc:
        return {"lpips": None, "perceptual_error": str(exc)}


def _compute_dino_only(gt_img: Image.Image, pred_img: Image.Image) -> Dict[str, Optional[float]]:
    try:
        import torch
    except Exception as exc:
        return {"dino_cos": None, "perceptual_error": f"torch unavailable: {exc}"}

    try:
        bundle = _get_dino_bundle()
        device = bundle["device"]
        dino_model = bundle["dino_model"]
        dino_proc = bundle["dino_proc"]
        F = bundle["torch_F"]
        with torch.no_grad():
            gt_inputs = dino_proc(images=[gt_img], return_tensors="pt").to(device)
            pred_inputs = dino_proc(images=[pred_img], return_tensors="pt").to(device)
            gt_out = dino_model(**gt_inputs)
            pred_out = dino_model(**pred_inputs)
            if hasattr(gt_out, "pooler_output") and gt_out.pooler_output is not None:
                gt_feat = gt_out.pooler_output
                pred_feat = pred_out.pooler_output
            else:
                gt_hidden = gt_out.last_hidden_state
                pred_hidden = pred_out.last_hidden_state
                gt_feat = gt_hidden[:, 1:, :].mean(dim=1) if gt_hidden.shape[1] > 1 else gt_hidden.mean(dim=1)
                pred_feat = pred_hidden[:, 1:, :].mean(dim=1) if pred_hidden.shape[1] > 1 else pred_hidden.mean(dim=1)
            gt_feat = F.normalize(gt_feat, p=2, dim=-1)
            pred_feat = F.normalize(pred_feat, p=2, dim=-1)
            dino_cos = float(F.cosine_similarity(gt_feat, pred_feat, dim=-1).item())
        return {"dino_cos": dino_cos, "perceptual_error": None}
    except Exception as exc:
        return {"dino_cos": None, "perceptual_error": str(exc)}


def _compute_lpips_and_dino(gt_img: Image.Image, pred_img: Image.Image) -> Dict[str, Optional[float]]:
    lpips_result = _compute_lpips_only(gt_img, pred_img)
    dino_result = _compute_dino_only(gt_img, pred_img)
    errors = []
    if lpips_result.get("perceptual_error"):
        errors.append(f"lpips: {lpips_result['perceptual_error']}")
    if dino_result.get("perceptual_error"):
        errors.append(f"dino: {dino_result['perceptual_error']}")
    return {
        "lpips": lpips_result.get("lpips"),
        "dino_cos": dino_result.get("dino_cos"),
        "perceptual_error": "; ".join(errors) if errors else None,
    }


def compute_lpips_from_images(gt_image, pred_image) -> Dict[str, Optional[float]]:
    gt_img = _ensure_pil_rgb(gt_image)
    pred_img = _ensure_pil_rgb(pred_image)
    if gt_img.size != pred_img.size:
        pred_img = pred_img.resize(gt_img.size, Image.Resampling.BICUBIC)
    return _compute_lpips_only(gt_img, pred_img)


def compute_visual_metrics(gt_png: str | Path, pred_png: str | Path) -> Dict[str, object]:
    gt_img, pred_img = _load_pair_images(gt_png, pred_png)
    gt, pred = _load_pair(gt_png, pred_png)
    mse = float(np.mean((gt - pred) ** 2))
    psnr = 100.0 if mse <= 1e-12 else float(20.0 * np.log10(255.0 / np.sqrt(mse)))
    mae = float(np.mean(np.abs(gt - pred)) / 255.0)
    result: Dict[str, object] = {
        "mse": mse,
        "mae": mae,
        "psnr": psnr,
        "pixel_similarity": max(0.0, 1.0 - mae),
    }
    try:
        from skimage.metrics import structural_similarity

        result["ssim"] = float(
            structural_similarity(
                gt.astype(np.uint8),
                pred.astype(np.uint8),
                channel_axis=-1,
                data_range=255,
            )
        )
    except Exception as exc:
        result["ssim"] = None
        result["ssim_error"] = str(exc)

    perceptual = _compute_lpips_and_dino(gt_img, pred_img)
    result["lpips"] = perceptual["lpips"]
    result["dino_cos"] = perceptual["dino_cos"]
    if perceptual.get("perceptual_error"):
        result["perceptual_error"] = perceptual["perceptual_error"]

    lpips_score = _clamp01(1.0 - float(result["lpips"])) if result["lpips"] is not None else None
    ssim_score = _clamp01(float(result["ssim"])) if result["ssim"] is not None else None
    dino_score = _clamp01(float(result["dino_cos"])) if result["dino_cos"] is not None else None
    result["lpips_score"] = lpips_score
    result["ssim_score"] = ssim_score
    result["dino_score"] = dino_score

    if lpips_score is not None and ssim_score is not None and dino_score is not None:
        result["vis_score"] = (lpips_score + ssim_score + dino_score) / 3.0
    else:
        result["vis_score"] = None
    result["vfs_g"] = result["vis_score"]
    return result


def invalid_visual_metrics(reason: str) -> Dict[str, object]:
    return {
        "valid": False,
        "reason": reason,
        "mse": None,
        "mae": None,
        "psnr": None,
        "pixel_similarity": None,
        "ssim": None,
        "lpips": None,
        "lpips_score": None,
        "ssim_score": None,
        "dino_cos": None,
        "dino_score": None,
        "vis_score": None,
        "vfs_g": None,
    }
