from __future__ import annotations

import argparse
import io
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from lxml import etree
from PIL import Image, ImageFilter


DEFAULT_CASE_ROOT = Path("/clzs_test004/lyl/tietie/autodl-tmp/big/d/out")
DEFAULT_SEG_CACHE_ROOT = Path("/clzs_test004/lyl/tietie/autodl-tmp/sft_workspace/seg_cache")
DEFAULT_SAM_MODEL_DIR = Path("/data1/fangsc/liuzq/sam2-hiera-small")
DEFAULT_SAM_IMAGE_SIZE = 1024
DEFAULT_SAM_MASK_SIZE = 256
DEFAULT_OCCLUDER_DILATION_PX = 4


@dataclass
class LayerMaskRecord:
    layer_id: str
    source_png: str
    alpha_png: str
    mask_png: str
    size: list[int]
    has_alpha: bool
    alpha_nonzero: int
    alpha_bbox_xyxy: list[int] | None
    coverage_ratio: float
    sam_feat_pt: str = ""
    sam_feat_status: str = ""


@dataclass
class StepCropRecord:
    step_id: str
    step_dir: str
    role: str
    layer_id: str
    crop_png: str
    crop_mask_png: str
    crop_sam_feat_pt: str
    crop_size: list[int]
    mask_status: str
    sam_feat_status: str
    reason: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build PosterSVG SAM2 crop-mask caches for SEG_MASK supervision. "
            "The open-source main path uses SAM2 and step crop caches."
        )
    )
    parser.add_argument(
        "cases",
        nargs="*",
        help="Case ids or absolute case directories. If omitted, all valid case dirs under --case-root are processed.",
    )
    parser.add_argument("--case-root", type=Path, default=DEFAULT_CASE_ROOT, help="Root used to resolve case ids.")
    parser.add_argument("--seg-cache-root", type=Path, default=DEFAULT_SEG_CACHE_ROOT, help="Output root for segmentation caches.")
    parser.add_argument("--sam-model-dir", type=Path, default=DEFAULT_SAM_MODEL_DIR, help="Local SAM2 model directory.")
    parser.add_argument("--steps-root", type=Path, required=True, help="Root containing step.py outputs with crop.png files.")
    parser.add_argument("--device", type=str, default="auto", help="Device for SAM2 feature extraction: auto/cuda/cpu.")
    parser.add_argument("--dtype", type=str, default="auto", choices=("auto", "float32", "float16", "bfloat16"), help="Torch dtype for SAM2.")
    parser.add_argument("--skip-sam-feat", action="store_true", help="Only generate masks/manifest; skip crop.sam_feat.pt.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output files.")
    return parser.parse_args()

def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_case_dir(case_arg: str, case_root: Path) -> Path:
    candidate = Path(case_arg)
    if candidate.exists():
        return candidate.resolve()
    resolved = (case_root / case_arg).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Case not found: {case_arg}")
    return resolved


def discover_case_dirs(case_root: Path) -> list[Path]:
    if not case_root.exists():
        raise FileNotFoundError(f"case root not found: {case_root}")
    if case_root.is_file():
        raise ValueError(f"case root must be a directory: {case_root}")

    case_dirs = []
    for child in sorted(case_root.iterdir()):
        if not child.is_dir():
            continue
        if (child / "input.png").exists():
            case_dirs.append(child.resolve())
    if not case_dirs:
        raise FileNotFoundError(f"no valid case directories found under: {case_root}")
    return case_dirs


def infer_steps_root(case_root: Path, explicit_steps_root: Path | None) -> Path | None:
    if explicit_steps_root is not None:
        if explicit_steps_root.exists():
            return explicit_steps_root.resolve()
        raise FileNotFoundError(f"steps root not found: {explicit_steps_root}")

    candidates = [
        case_root.parent / "step",
        case_root.parent / "steps_all",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def list_layer_pngs(case_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in case_dir.glob("img*.png")
        if path.is_file()
    )


def ensure_case_inputs(case_dir: Path) -> None:
    required = [
        case_dir / "input.png",
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required case files: {missing}")


def compute_nonzero_bbox(mask: np.ndarray) -> list[int] | None:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def _parse_float_attr(value: str | None) -> float:
    text = str(value or "").replace("px", "").strip()
    if not text:
        raise ValueError("empty numeric attribute")
    return float(text)


def _parse_svg_canvas_size(root: etree._Element) -> tuple[int, int]:
    width_attr = str(root.get("width") or "").strip()
    height_attr = str(root.get("height") or "").strip()
    if width_attr and height_attr:
        width = max(1, int(round(_parse_float_attr(width_attr))))
        height = max(1, int(round(_parse_float_attr(height_attr))))
        return width, height

    view_box = str(root.get("viewBox") or "").strip()
    parts = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", view_box)]
    if len(parts) == 4:
        return max(1, int(round(parts[2]))), max(1, int(round(parts[3])))

    raise ValueError("cannot determine SVG canvas size")


def _parse_translate(transform_text: str | None) -> tuple[float, float]:
    text = str(transform_text or "").strip()
    if not text:
        return 0.0, 0.0

    total_x = 0.0
    total_y = 0.0
    for match in re.finditer(r"translate\(([^)]*)\)", text):
        nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", match.group(1))]
        if len(nums) >= 1:
            total_x += float(nums[0])
        if len(nums) >= 2:
            total_y += float(nums[1])
    return total_x, total_y


def _resolve_local_gt_image_placement(local_svg_path: Path) -> dict[str, Any]:
    root = etree.fromstring(local_svg_path.read_bytes())
    canvas_w, canvas_h = _parse_svg_canvas_size(root)

    image_nodes = [node for node in root.iter() if etree.QName(node.tag).localname.lower() == "image"]
    if len(image_nodes) != 1:
        raise ValueError(f"expected exactly one image node in {local_svg_path}, got {len(image_nodes)}")

    image_node = image_nodes[0]
    translate_x = 0.0
    translate_y = 0.0
    for node in [image_node, *image_node.iterancestors()]:
        dx, dy = _parse_translate(node.get("transform"))
        translate_x += dx
        translate_y += dy

    x = _parse_float_attr(image_node.get("x")) + translate_x
    y = _parse_float_attr(image_node.get("y")) + translate_y
    width = _parse_float_attr(image_node.get("width"))
    height = _parse_float_attr(image_node.get("height"))
    preserve = str(image_node.get("preserveAspectRatio") or "xMidYMid meet").strip() or "xMidYMid meet"

    return {
        "canvas_size": (canvas_w, canvas_h),
        "x": float(x),
        "y": float(y),
        "width": float(width),
        "height": float(height),
        "preserve_aspect_ratio": preserve,
    }


def _fit_alpha_to_rect(
    alpha: Image.Image, target_w: int, target_h: int, preserve_aspect_ratio: str
) -> tuple[Image.Image, tuple[int, int]]:
    target_w = max(int(target_w), 1)
    target_h = max(int(target_h), 1)
    preserve = str(preserve_aspect_ratio or "xMidYMid meet").strip()
    parts = preserve.split()
    if parts and parts[0].lower() == "defer":
        parts = parts[1:]

    if not parts:
        parts = ["xMidYMid", "meet"]

    if parts[0].lower() == "none":
        return alpha.resize((target_w, target_h), resample=Image.LANCZOS), (0, 0)

    align = parts[0]
    meet_or_slice = parts[1].lower() if len(parts) > 1 and parts[1].lower() in {"meet", "slice"} else "meet"
    src_w, src_h = alpha.size
    if src_w <= 0 or src_h <= 0:
        return Image.new("L", (target_w, target_h), 0), (0, 0)

    scale = min(target_w / float(src_w), target_h / float(src_h))
    if meet_or_slice == "slice":
        scale = max(target_w / float(src_w), target_h / float(src_h))

    resized_w = max(1, int(round(src_w * scale)))
    resized_h = max(1, int(round(src_h * scale)))
    resized = alpha.resize((resized_w, resized_h), resample=Image.LANCZOS)

    if "xMin" in align:
        offset_x = 0
    elif "xMax" in align:
        offset_x = target_w - resized_w
    else:
        offset_x = int(round((target_w - resized_w) / 2.0))

    if "YMin" in align:
        offset_y = 0
    elif "YMax" in align:
        offset_y = target_h - resized_h
    else:
        offset_y = int(round((target_h - resized_h) / 2.0))

    viewport = Image.new("L", (target_w, target_h), 0)
    viewport.paste(resized, (int(offset_x), int(offset_y)), resized)
    return viewport, (int(offset_x), int(offset_y))


def _build_crop_mask_from_local_svg(local_svg_path: Path, source_png: Path) -> Image.Image:
    placement = _resolve_local_gt_image_placement(local_svg_path)
    canvas_w, canvas_h = placement["canvas_size"]

    source_rgba = Image.open(source_png).convert("RGBA")
    source_alpha = source_rgba.getchannel("A")
    fitted_alpha, _ = _fit_alpha_to_rect(
        source_alpha,
        target_w=max(1, int(round(placement["width"]))),
        target_h=max(1, int(round(placement["height"]))),
        preserve_aspect_ratio=placement["preserve_aspect_ratio"],
    )

    canvas = Image.new("L", (canvas_w, canvas_h), 0)
    canvas.paste(fitted_alpha, (int(round(placement["x"])), int(round(placement["y"]))), fitted_alpha)
    mask = np.where(np.array(canvas, dtype=np.uint8) > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(mask, mode="L")


def _build_binary_mask_from_svg(local_svg_path: Path) -> Image.Image:
    try:
        import cairosvg
    except ImportError as exc:
        raise RuntimeError("cairosvg_unavailable") from exc

    root = etree.fromstring(local_svg_path.read_bytes())
    canvas_w, canvas_h = _parse_svg_canvas_size(root)
    png_bytes = cairosvg.svg2png(
        bytestring=etree.tostring(root),
        url=local_svg_path.resolve().as_uri(),
        output_width=max(1, int(canvas_w)),
        output_height=max(1, int(canvas_h)),
    )
    rendered = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    alpha = np.array(rendered.getchannel("A"), dtype=np.uint8)
    if int(alpha.max()) == 0:
        rgb = np.array(rendered.convert("RGB"), dtype=np.uint8)
        alpha = np.where(rgb.max(axis=2) > 0, 255, 0).astype(np.uint8)
    mask = np.where(alpha > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(mask, mode="L")


def _round_box_xyxy(box_xyxy: list[float]) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    return [
        int(math.floor(x1)),
        int(math.floor(y1)),
        int(math.ceil(x2)),
        int(math.ceil(y2)),
    ]


def _build_rect_mask(size_hw: tuple[int, int], box_xyxy: list[float]) -> Image.Image:
    height, width = [max(1, int(v)) for v in size_hw]
    x1, y1, x2, y2 = _round_box_xyxy(box_xyxy)
    x1 = max(0, min(width, x1))
    y1 = max(0, min(height, y1))
    x2 = max(x1, min(width, x2))
    y2 = max(y1, min(height, y2))
    mask = np.zeros((height, width), dtype=np.uint8)
    if x2 > x1 and y2 > y1:
        mask[y1:y2, x1:x2] = 255
    return Image.fromarray(mask, mode="L")


def _paste_mask_into_canvas(
    canvas_mask: np.ndarray,
    local_mask_image: Image.Image,
    *,
    offset_x: int,
    offset_y: int,
) -> None:
    local_mask = np.array(local_mask_image.convert("L"), dtype=np.uint8)
    if local_mask.size == 0:
        return

    src_h, src_w = local_mask.shape
    dst_h, dst_w = canvas_mask.shape
    dst_x1 = max(0, int(offset_x))
    dst_y1 = max(0, int(offset_y))
    dst_x2 = min(dst_w, int(offset_x) + src_w)
    dst_y2 = min(dst_h, int(offset_y) + src_h)
    if dst_x2 <= dst_x1 or dst_y2 <= dst_y1:
        return

    src_x1 = dst_x1 - int(offset_x)
    src_y1 = dst_y1 - int(offset_y)
    src_x2 = src_x1 + (dst_x2 - dst_x1)
    src_y2 = src_y1 + (dst_y2 - dst_y1)
    canvas_mask[dst_y1:dst_y2, dst_x1:dst_x2] = np.maximum(
        canvas_mask[dst_y1:dst_y2, dst_x1:dst_x2],
        local_mask[src_y1:src_y2, src_x1:src_x2],
    )


def _dilate_binary_mask(mask_image: Image.Image, radius_px: int) -> Image.Image:
    radius = max(0, int(radius_px))
    if radius == 0:
        return mask_image.convert("L")
    size = radius * 2 + 1
    dilated = mask_image.convert("L").filter(ImageFilter.MaxFilter(size=size))
    mask = np.where(np.array(dilated, dtype=np.uint8) > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(mask, mode="L")


def _slot_step_dir(case_steps_dir: Path, slot: dict[str, Any]) -> Path:
    step_index = int(slot.get("step_index", -1))
    candidates = [
        case_steps_dir / f"{step_index:03d}",
        case_steps_dir / str(step_index),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _resolve_slot_local_svg_path(step_dir: Path, slot: dict[str, Any]) -> Path:
    local_svg_name = str(slot.get("gt_local_svg") or "gt_local.svg").strip() or "gt_local.svg"
    return step_dir / local_svg_name


def _resolve_slot_crop_rect(slot: dict[str, Any], crop_size: list[int]) -> list[int]:
    crop_rect = slot.get("crop_rect")
    if isinstance(crop_rect, list) and len(crop_rect) >= 4:
        return [int(round(float(v))) for v in crop_rect[:4]]

    if len(crop_size) >= 2:
        width = int(crop_size[0])
        height = int(crop_size[1])
    else:
        width = 1
        height = 1

    for key in ("crop_bbox", "bbox", "gt_bbox"):
        box = slot.get(key)
        if isinstance(box, list) and len(box) >= 4:
            x1, y1, x2, y2 = _round_box_xyxy([float(v) for v in box[:4]])
            x2 = max(x1 + width, x2)
            y2 = max(y1 + height, y2)
            return [x1, y1, x2, y2]

    return [0, 0, width, height]


def _build_slot_visible_mask(
    *,
    slot: dict[str, Any],
    step_dir: Path,
    case_dir: Path,
) -> tuple[Image.Image, str]:
    local_svg_path = _resolve_slot_local_svg_path(step_dir, slot)
    crop_size = [int(v) for v in slot.get("crop_size", [])[:2]]
    crop_w = max(1, int(crop_size[0])) if len(crop_size) >= 2 else 1
    crop_h = max(1, int(crop_size[1])) if len(crop_size) >= 2 else 1
    role = str(slot.get("role", "")).strip().lower()

    if role == "image" and local_svg_path.exists():
        layer_id, _ = _resolve_step_layer_id(slot)
        if not layer_id:
            layer_id, _ = _resolve_layer_id_from_gt_local_svg(local_svg_path)
        source_png = case_dir / f"{layer_id}.png" if layer_id else None
        if source_png is not None and source_png.exists():
            return _build_crop_mask_from_local_svg(local_svg_path, source_png), "local_svg_alpha"

    if local_svg_path.exists():
        try:
            return _build_binary_mask_from_svg(local_svg_path), "svg_rasterized"
        except Exception:
            pass

    for key in ("bbox_local_visible", "bbox_local"):
        bbox = slot.get(key)
        if isinstance(bbox, list) and len(bbox) >= 4:
            return _build_rect_mask((crop_h, crop_w), [float(v) for v in bbox[:4]]), f"{key}_bbox"

    return _build_rect_mask((crop_h, crop_w), [0.0, 0.0, float(crop_w), float(crop_h)]), "crop_rect_fallback"


def _mask_foreground_count(mask_image: Image.Image) -> int:
    mask = np.array(mask_image.convert("L"), dtype=np.uint8)
    return int((mask > 0).sum())


def _resolve_crop_prompt_box(slot: dict[str, Any], crop_size: list[int]) -> list[float]:
    target_w = max(1, int(crop_size[0])) if len(crop_size) >= 2 else 1
    target_h = max(1, int(crop_size[1])) if len(crop_size) >= 2 else 1

    for key in ("bbox_local_visible", "bbox_local"):
        bbox = slot.get(key)
        if isinstance(bbox, list) and len(bbox) >= 4:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
            x1 = max(0.0, min(float(target_w - 1), x1))
            y1 = max(0.0, min(float(target_h - 1), y1))
            x2 = max(x1 + 1.0, min(float(target_w), x2))
            y2 = max(y1 + 1.0, min(float(target_h), y2))
            return [x1, y1, x2, y2]

    return [0.0, 0.0, float(target_w), float(target_h)]


def _resolve_square_size(size_like: Any, default_size: int) -> int:
    if isinstance(size_like, dict):
        for key in ("height", "width", "longest_edge", "shortest_edge"):
            value = size_like.get(key)
            if value is not None:
                return max(1, int(value))
    if isinstance(size_like, (list, tuple)) and len(size_like) > 0:
        return max(1, int(size_like[0]))
    if size_like is not None:
        try:
            return max(1, int(size_like))
        except Exception:
            pass
    return int(default_size)


def build_letterbox_metadata(width: int, height: int, target_size: int) -> dict[str, Any]:
    src_w = max(1, int(width))
    src_h = max(1, int(height))
    dst = max(1, int(target_size))
    scale = min(float(dst) / float(src_w), float(dst) / float(src_h))
    resized_w = max(1, min(dst, int(round(src_w * scale))))
    resized_h = max(1, min(dst, int(round(src_h * scale))))
    pad_x = max(0, dst - resized_w)
    pad_y = max(0, dst - resized_h)
    pad_left = pad_x // 2
    pad_right = pad_x - pad_left
    pad_top = pad_y // 2
    pad_bottom = pad_y - pad_top
    return {
        "mode": "fit_pad_center",
        "source_size_hw": [int(src_h), int(src_w)],
        "target_size_hw": [int(dst), int(dst)],
        "scale": float(scale),
        "resized_size_hw": [int(resized_h), int(resized_w)],
        "pad_top": int(pad_top),
        "pad_left": int(pad_left),
        "pad_bottom": int(pad_bottom),
        "pad_right": int(pad_right),
    }


def apply_letterbox_to_image(
    image: Image.Image,
    *,
    target_size: int,
    fill: tuple[int, int, int] = (0, 0, 0),
    resample: int = Image.BILINEAR,
) -> tuple[Image.Image, dict[str, Any]]:
    meta = build_letterbox_metadata(image.width, image.height, target_size)
    resized_h, resized_w = meta["resized_size_hw"]
    pad_top = meta["pad_top"]
    pad_left = meta["pad_left"]
    canvas = Image.new("RGB", (target_size, target_size), fill)
    resized = image.resize((int(resized_w), int(resized_h)), resample=resample)
    canvas.paste(resized, (int(pad_left), int(pad_top)))
    return canvas, meta


def build_letterboxed_mask_and_valid(
    mask_image: Image.Image,
    *,
    target_size: int,
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    mask = np.where(np.array(mask_image.convert("L"), dtype=np.uint8) > 0, 255, 0).astype(np.uint8)
    src_h, src_w = mask.shape
    meta = build_letterbox_metadata(width=src_w, height=src_h, target_size=target_size)
    resized_h, resized_w = meta["resized_size_hw"]
    pad_top = int(meta["pad_top"])
    pad_left = int(meta["pad_left"])

    resized_mask = Image.fromarray(mask).resize((int(resized_w), int(resized_h)), resample=Image.NEAREST)
    output_mask = Image.new("L", (int(target_size), int(target_size)), 0)
    valid_region = Image.new("L", (int(target_size), int(target_size)), 0)
    output_mask.paste(resized_mask, (pad_left, pad_top))
    valid_region.paste(255, (pad_left, pad_top, pad_left + int(resized_w), pad_top + int(resized_h)))
    output_mask = Image.fromarray(
        np.where(np.array(output_mask, dtype=np.uint8) > 0, 255, 0).astype(np.uint8)
    )
    return output_mask, valid_region, meta


def export_step_seg_debug_visuals(
    *,
    step_dir: Path,
    crop_png_path: Path,
    crop_mask_image: Image.Image,
    image_size: int,
    mask_size: int,
    overwrite: bool,
) -> None:
    letterbox_path = step_dir / f"crop.letterbox_{int(image_size)}.png"
    gt_mask_path = step_dir / f"crop.gt_mask_{int(mask_size)}.png"
    valid_region_path = step_dir / f"crop.valid_region_{int(mask_size)}.png"

    if overwrite or not letterbox_path.exists():
        with Image.open(crop_png_path) as crop_source:
            crop_rgb = crop_source.convert("RGB")
            letterboxed_crop, _ = apply_letterbox_to_image(crop_rgb, target_size=int(image_size))
            letterboxed_crop.save(letterbox_path)

    debug_gt_mask, debug_valid_region, _ = build_letterboxed_mask_and_valid(
        crop_mask_image,
        target_size=int(mask_size),
    )
    if overwrite or not gt_mask_path.exists():
        debug_gt_mask.save(gt_mask_path)
    if overwrite or not valid_region_path.exists():
        debug_valid_region.save(valid_region_path)


def transform_box_with_letterbox(box_xyxy: list[float], meta: dict[str, Any]) -> list[float]:
    scale = float(meta["scale"])
    pad_left = float(meta["pad_left"])
    pad_top = float(meta["pad_top"])
    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    return [
        x1 * scale + pad_left,
        y1 * scale + pad_top,
        x2 * scale + pad_left,
        y2 * scale + pad_top,
    ]


def inverse_letterbox_mask_to_size(
    square_mask: torch.Tensor,
    *,
    meta: dict[str, Any],
    output_hw: tuple[int, int],
) -> torch.Tensor:
    target_h, target_w = [int(v) for v in meta["target_size_hw"]]
    resized_h, resized_w = [int(v) for v in meta["resized_size_hw"]]
    pad_top = int(meta["pad_top"])
    pad_left = int(meta["pad_left"])
    output_h, output_w = [max(1, int(v)) for v in output_hw]

    mask = square_mask.to(dtype=torch.float32).view(1, 1, target_h, target_w)
    cropped = mask[:, :, pad_top : pad_top + resized_h, pad_left : pad_left + resized_w]
    restored = F.interpolate(cropped, size=(output_h, output_w), mode="nearest")
    return restored[0, 0]


def _build_crop_mask_with_sam(crop_png_path: Path, slot: dict[str, Any], sam_bundle: dict[str, Any]) -> Image.Image:
    processor = sam_bundle["processor"]
    model = sam_bundle["model"]
    device = sam_bundle["device"]
    image_size = int(sam_bundle.get("image_size", DEFAULT_SAM_IMAGE_SIZE))

    with Image.open(crop_png_path) as crop_source:
        crop_image = crop_source.convert("RGB")
        crop_size = [int(crop_image.width), int(crop_image.height)]

    prompt_box = _resolve_crop_prompt_box(slot, crop_size)
    letterboxed_crop, letterbox_meta = apply_letterbox_to_image(crop_image, target_size=image_size)
    transformed_prompt_box = transform_box_with_letterbox(prompt_box, letterbox_meta)
    inputs = processor(
        images=letterboxed_crop,
        input_boxes=[[[transformed_prompt_box[0], transformed_prompt_box[1], transformed_prompt_box[2], transformed_prompt_box[3]]]],
        return_tensors="pt",
    )
    inputs = move_to_device(inputs, device)

    with torch.no_grad():
        outputs = model(**inputs, multimask_output=False)

    pred_masks = outputs.pred_masks.detach().to(dtype=torch.float32).cpu()
    while pred_masks.dim() > 4:
        pred_masks = pred_masks[:, 0]
    if pred_masks.dim() == 3:
        pred_masks = pred_masks.unsqueeze(1)
    square_logits = F.interpolate(
        pred_masks[:, :1],
        size=(image_size, image_size),
        mode="bilinear",
        align_corners=False,
    )
    restored = inverse_letterbox_mask_to_size(
        square_logits[0, 0],
        meta=letterbox_meta,
        output_hw=(crop_size[1], crop_size[0]),
    )
    mask_tensor = (restored > 0.0).to(dtype=torch.uint8) * 255
    mask_array = mask_tensor.cpu().numpy().astype(np.uint8)
    return Image.fromarray(mask_array, mode="L")


def _is_background_image_slot(slot: dict[str, Any], crop_size: list[int]) -> bool:
    role = str(slot.get("role", "")).strip().lower()
    canonical_tag = str(slot.get("canonical_tag", "")).strip().lower()
    canonical_token_id = str(slot.get("canonical_token_id", "")).strip().lower()
    if role != "image":
        return False
    if canonical_tag and canonical_tag != "image":
        return False
    if canonical_token_id.startswith("bg_"):
        return True

    bbox = list(slot.get("bbox") or [])[:4]
    if len(bbox) < 4 or len(crop_size) < 2:
        return False
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except Exception:
        return False

    crop_w = int(crop_size[0])
    crop_h = int(crop_size[1])
    tol = 1.0
    full_canvas = (
        abs(x0) <= tol
        and abs(y0) <= tol + 1.0
        and abs(x1 - float(crop_w)) <= tol
        and abs(y1 - float(crop_h)) <= tol
    )
    if not full_canvas:
        return False

    try:
        step_index = int(slot.get("step_index", -1))
    except Exception:
        step_index = -1
    try:
        total_steps = int(slot.get("total_steps", 0))
    except Exception:
        total_steps = 0
    return step_index == 0 and total_steps > 1



def _load_case_ann_token_lookup(case_dir: Path) -> dict[str, dict[str, Any]]:
    ann_path = case_dir / "ann.json"
    if not ann_path.exists():
        return {}
    try:
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    lookup: dict[str, dict[str, Any]] = {}
    for item in ann.get("flow_tokens", []) or []:
        if not isinstance(item, dict):
            continue
        for key in (item.get("id"), item.get("token_id")):
            key = str(key or "").strip()
            if key:
                lookup[key] = item
    return lookup


def _resolve_ann_image_payload(
    slot: dict[str, Any],
    ann_lookup: dict[str, dict[str, Any]],
) -> tuple[str, list[float] | None, str]:
    candidate_ids: list[str] = []

    canonical_token_id = str(slot.get("canonical_token_id", "")).strip()
    if canonical_token_id:
        candidate_ids.append(canonical_token_id)

    members = slot.get("members")
    if isinstance(members, list):
        for member in members:
            member_text = str(member or "").strip()
            if member_text and member_text not in candidate_ids:
                candidate_ids.append(member_text)

    for candidate_id in candidate_ids:
        item = ann_lookup.get(candidate_id)
        if not isinstance(item, dict):
            continue
        asset_path = str(item.get("asset_path") or "").strip()
        bbox = item.get("bbox")
        if not asset_path or not isinstance(bbox, list) or len(bbox) < 4:
            continue
        try:
            bbox_xyxy = [float(v) for v in bbox[:4]]
        except Exception:
            continue
        return asset_path, bbox_xyxy, f"ann_json:{candidate_id}"

    return "", None, "ann_json_no_matching_image_payload"


def _build_crop_mask_from_slot_payload(
    slot: dict[str, Any],
    source_png: Path,
    bbox_xyxy: list[float],
    crop_size: list[int],
    preserve_aspect_ratio: str = "xMidYMid meet",
) -> Image.Image:
    crop_rect = _resolve_slot_crop_rect(slot, crop_size)
    crop_w = max(1, int(crop_size[0])) if len(crop_size) >= 2 else max(1, int(crop_rect[2] - crop_rect[0]))
    crop_h = max(1, int(crop_size[1])) if len(crop_size) >= 2 else max(1, int(crop_rect[3] - crop_rect[1]))

    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    target_w = max(1, int(round(x2 - x1)))
    target_h = max(1, int(round(y2 - y1)))
    offset_x = int(round(x1 - float(crop_rect[0])))
    offset_y = int(round(y1 - float(crop_rect[1])))

    source_rgba = Image.open(source_png).convert("RGBA")
    source_alpha = source_rgba.getchannel("A")
    fitted_alpha, _ = _fit_alpha_to_rect(
        source_alpha,
        target_w=target_w,
        target_h=target_h,
        preserve_aspect_ratio=preserve_aspect_ratio,
    )

    canvas = Image.new("L", (crop_w, crop_h), 0)
    canvas.paste(fitted_alpha, (offset_x, offset_y), fitted_alpha)
    mask = np.where(np.array(canvas, dtype=np.uint8) > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(mask, mode="L")




def _build_crop_mask_from_slot_local_alpha(
    slot: dict[str, Any],
    source_png: Path | None,
    crop_size: list[int],
    preserve_aspect_ratio: str = "xMidYMid meet",
) -> Image.Image | None:
    if source_png is None or not source_png.exists():
        return None

    crop_w = max(1, int(crop_size[0])) if len(crop_size) >= 2 else 1
    crop_h = max(1, int(crop_size[1])) if len(crop_size) >= 2 else 1

    bbox_xyxy: list[float] | None = None
    for key in ("bbox_local_visible", "bbox_local"):
        bbox = slot.get(key)
        if not isinstance(bbox, list) or len(bbox) < 4:
            continue
        try:
            bbox_xyxy = [float(v) for v in bbox[:4]]
            break
        except Exception:
            continue
    if bbox_xyxy is None:
        return None

    x1, y1, x2, y2 = bbox_xyxy
    target_w = max(1, int(round(x2 - x1)))
    target_h = max(1, int(round(y2 - y1)))
    offset_x = int(round(x1))
    offset_y = int(round(y1))

    source_rgba = Image.open(source_png).convert("RGBA")
    source_alpha = source_rgba.getchannel("A")
    fitted_alpha, _ = _fit_alpha_to_rect(
        source_alpha,
        target_w=target_w,
        target_h=target_h,
        preserve_aspect_ratio=preserve_aspect_ratio,
    )

    canvas = Image.new("L", (crop_w, crop_h), 0)
    canvas.paste(fitted_alpha, (offset_x, offset_y), fitted_alpha)
    mask = np.where(np.array(canvas, dtype=np.uint8) > 0, 255, 0).astype(np.uint8)
    return Image.fromarray(mask, mode="L")




def _resolve_step_layer_id(slot: dict[str, Any]) -> tuple[str, str]:
    canonical_token_id = str(slot.get("canonical_token_id", "")).strip()
    if canonical_token_id.startswith("img"):
        return canonical_token_id, "canonical_token_id"

    members = slot.get("members")
    img_members: list[str] = []
    if isinstance(members, list):
        img_members = [str(member).strip() for member in members if str(member).strip().startswith("img")]

    if len(img_members) == 1:
        return img_members[0], "slot_members"
    if len(img_members) > 1:
        return "", "slot_members_ambiguous"
    return "", "slot_no_img_member"


def _resolve_layer_id_from_gt_local_svg(local_svg_path: Path) -> tuple[str, str]:
    try:
        root = etree.fromstring(local_svg_path.read_bytes())
    except Exception:
        return "", "gt_local_svg_parse_error"

    image_nodes = [node for node in root.iter() if etree.QName(node.tag).localname.lower() == "image"]
    if len(image_nodes) != 1:
        return "", f"gt_local_svg_image_count_{len(image_nodes)}"

    href = str(image_nodes[0].get("href") or image_nodes[0].get("{http://www.w3.org/1999/xlink}href") or "").strip()
    if not href:
        return "", "gt_local_svg_href_missing"

    href_stem = Path(href).stem.strip()
    if href_stem.startswith("img"):
        return href_stem, "gt_local_svg_href"

    return "", "gt_local_svg_href_not_img"


def save_alpha_and_mask(layer_png: Path, out_dir: Path, overwrite: bool) -> LayerMaskRecord:
    image = Image.open(layer_png)
    rgba = image.convert("RGBA")
    alpha = np.array(rgba.getchannel("A"), dtype=np.uint8)
    mask = np.where(alpha > 0, 255, 0).astype(np.uint8)

    alpha_img = Image.fromarray(alpha)
    mask_img = Image.fromarray(mask)

    alpha_path = out_dir / f"{layer_png.stem}.alpha.png"
    mask_path = out_dir / f"{layer_png.stem}.mask.png"
    if overwrite or not alpha_path.exists():
        alpha_img.save(alpha_path)
    if overwrite or not mask_path.exists():
        mask_img.save(mask_path)

    alpha_nonzero = int((alpha > 0).sum())
    width, height = rgba.size
    bbox = compute_nonzero_bbox(alpha)
    coverage = float(alpha_nonzero) / float(width * height) if width > 0 and height > 0 else 0.0

    return LayerMaskRecord(
        layer_id=layer_png.stem,
        source_png=layer_png.resolve().as_posix(),
        alpha_png=alpha_path.resolve().as_posix(),
        mask_png=mask_path.resolve().as_posix(),
        size=[int(width), int(height)],
        has_alpha="A" in image.getbands(),
        alpha_nonzero=alpha_nonzero,
        alpha_bbox_xyxy=bbox,
        coverage_ratio=coverage,
    )


def select_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    return "cuda" if torch.cuda.is_available() else "cpu"


def select_dtype(dtype_arg: str, device: str) -> torch.dtype:
    if dtype_arg == "float32":
        return torch.float32
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if device.startswith("cuda"):
        return torch.bfloat16
    return torch.float32


def move_to_device(batch: dict[str, Any], device: str) -> dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def cpuify(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {key: cpuify(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        values = [cpuify(value) for value in obj]
        return type(obj)(values) if isinstance(obj, tuple) else values
    if hasattr(obj, "to_tuple") and hasattr(obj, "keys"):
        return {key: cpuify(getattr(obj, key)) for key in obj.keys()}
    return obj


def infer_sam_backend(sam_backend_arg: str, sam_model_dir: Path) -> str:
    if sam_backend_arg != "auto":
        return sam_backend_arg

    config_path = sam_model_dir / "config.json"
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            model_type = str(config.get("model_type") or "").strip().lower()
            if "sam3" in model_type:
                return "sam3"
            if "sam2" in model_type:
                return "sam2"
        except Exception:
            pass

    model_dir_name = sam_model_dir.name.lower()
    if "sam3" in model_dir_name:
        return "sam3"
    if "sam2" in model_dir_name:
        return "sam2"
    raise ValueError(f"Unable to infer SAM backend from model dir: {sam_model_dir}. Please pass --sam-backend.")


def load_sam_bundle(
    sam_model_dir: Path,
    device_arg: str,
    dtype_arg: str,
    sam_backend: str,
) -> dict[str, Any]:
    device = select_device(device_arg)
    dtype = select_dtype(dtype_arg, device)

    if sam_backend == "sam2":
        from transformers import Sam2Model, Sam2Processor

        processor = Sam2Processor.from_pretrained(sam_model_dir)
        model = Sam2Model.from_pretrained(
            sam_model_dir,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
    elif sam_backend == "sam3":
        from transformers import Sam3Model, Sam3Processor

        processor = Sam3Processor.from_pretrained(sam_model_dir, trust_remote_code=True)
        model = Sam3Model.from_pretrained(
            sam_model_dir,
            trust_remote_code=True,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(device)
    else:
        raise ValueError(f"Unsupported sam backend: {sam_backend}")

    model.eval()
    image_processor = getattr(processor, "image_processor", processor)
    image_size = _resolve_square_size(getattr(image_processor, "size", None), DEFAULT_SAM_IMAGE_SIZE)
    mask_size = _resolve_square_size(getattr(image_processor, "mask_size", None), DEFAULT_SAM_MASK_SIZE)
    return {
        "processor": processor,
        "model": model,
        "device": device,
        "dtype": dtype,
        "sam_backend": sam_backend,
        "image_size": int(image_size),
        "mask_size": int(mask_size),
    }


def run_sam3_vision_encoder(model: Any, pixel_values: torch.Tensor) -> Any:
    if not hasattr(model, "vision_encoder"):
        raise RuntimeError("Sam3Model does not expose vision_encoder in this environment.")

    vision_encoder = model.vision_encoder
    try:
        return vision_encoder(pixel_values=pixel_values)
    except TypeError:
        return vision_encoder(pixel_values)


def run_sam2_image_encoder(model: Any, pixel_values: torch.Tensor) -> list[torch.Tensor]:
    if not hasattr(model, "get_image_embeddings"):
        raise RuntimeError("Sam2Model does not expose get_image_embeddings() in this environment.")
    return model.get_image_embeddings(pixel_values)


def summarize_embedding_shapes(embeddings: Any) -> Any:
    if isinstance(embeddings, torch.Tensor):
        return list(embeddings.shape)
    if isinstance(embeddings, dict):
        return {key: summarize_embedding_shapes(value) for key, value in embeddings.items()}
    if isinstance(embeddings, (list, tuple)):
        return [summarize_embedding_shapes(value) for value in embeddings]
    if hasattr(embeddings, "to_tuple") and hasattr(embeddings, "keys"):
        return {key: summarize_embedding_shapes(getattr(embeddings, key)) for key in embeddings.keys()}
    return type(embeddings).__name__


def extract_sam_features(
    image_path: Path,
    out_path: Path,
    sam_model_dir: Path,
    sam_bundle: dict[str, Any],
    overwrite: bool,
) -> dict[str, Any]:
    if out_path.exists() and not overwrite:
        return {
            "sam_feat_pt": out_path.resolve().as_posix(),
            "sam_feat_status": "reused",
        }
    if not sam_bundle:
        raise ValueError("sam_bundle is required when --skip-sam-feat is not set.")

    processor = sam_bundle["processor"]
    model = sam_bundle["model"]
    device = sam_bundle["device"]
    dtype = sam_bundle["dtype"]
    sam_backend = sam_bundle["sam_backend"]
    image_size = int(sam_bundle.get("image_size", DEFAULT_SAM_IMAGE_SIZE))
    mask_size = int(sam_bundle.get("mask_size", DEFAULT_SAM_MASK_SIZE))
    image = Image.open(image_path).convert("RGB")
    letterboxed_image, letterbox_meta = apply_letterbox_to_image(image, target_size=image_size)

    inputs = processor(images=letterboxed_image, return_tensors="pt")
    processor_original_sizes = cpuify(inputs.get("original_sizes"))
    inputs = move_to_device(inputs, device)

    with torch.no_grad():
        if sam_backend == "sam2":
            embeddings = run_sam2_image_encoder(model=model, pixel_values=inputs["pixel_values"])
            sam_feature_format = "sam2_multiscale_image_embeddings"
        elif sam_backend == "sam3":
            embeddings = run_sam3_vision_encoder(model=model, pixel_values=inputs["pixel_values"])
            sam_feature_format = "sam3_vision_encoder_output"
        else:
            raise ValueError(f"Unsupported sam backend: {sam_backend}")

    payload = {
        "source_image": image_path.resolve().as_posix(),
        "sam_model_dir": sam_model_dir.resolve().as_posix(),
        "sam_backend": sam_backend,
        "sam_feature_format": sam_feature_format,
        "device": device,
        "dtype": str(dtype).replace("torch.", ""),
        "created_at_utc": now_utc_iso(),
        "original_sizes": processor_original_sizes,
        "source_size_hw": [int(image.height), int(image.width)],
        "letterbox_metadata": {
            **letterbox_meta,
            "mask_target_size_hw": [int(mask_size), int(mask_size)],
        },
        "pixel_values_shape": list(inputs["pixel_values"].shape),
        "image_embedding_shapes": summarize_embedding_shapes(embeddings),
        "image_embeddings": cpuify(embeddings),
    }
    torch.save(payload, out_path)
    return {
        "sam_feat_pt": out_path.resolve().as_posix(),
        "sam_feat_status": "generated",
    }


def build_step_crop_cache(
    *,
    case_id: str,
    case_dir: Path,
    steps_root: Path | None,
    sam_model_dir: Path,
    sam_bundle: dict[str, Any] | None,
    skip_sam_feat: bool,
    overwrite: bool,
) -> list[StepCropRecord]:
    if steps_root is None:
        return []

    case_steps_dir = steps_root / case_id / "steps"
    if not case_steps_dir.exists():
        return []

    global_plan_path = case_steps_dir.parent / "global_plan.json"
    global_plan: dict[str, Any] = {}
    if global_plan_path.exists():
        try:
            global_plan = json.loads(global_plan_path.read_text(encoding="utf-8"))
        except Exception:
            global_plan = {}

    ann_lookup = _load_case_ann_token_lookup(case_dir)
    debug_image_size = int((sam_bundle or {}).get("image_size", DEFAULT_SAM_IMAGE_SIZE))
    debug_mask_size = int((sam_bundle or {}).get("mask_size", DEFAULT_SAM_MASK_SIZE))
    records: list[StepCropRecord] = []
    for step_dir in sorted(path for path in case_steps_dir.iterdir() if path.is_dir()):
        slot_path = step_dir / "slot.json"
        crop_png_path = step_dir / "crop.png"
        gt_local_svg_path = step_dir / "gt_local.svg"
        if not slot_path.exists():
            continue

        try:
            slot = json.loads(slot_path.read_text(encoding="utf-8"))
        except Exception:
            records.append(
                StepCropRecord(
                    step_id=step_dir.name,
                    step_dir=step_dir.resolve().as_posix(),
                    role="",
                    layer_id="",
                    crop_png=crop_png_path.resolve().as_posix() if crop_png_path.exists() else "",
                    crop_mask_png=(step_dir / "crop.mask.png").resolve().as_posix(),
                    crop_sam_feat_pt=(step_dir / "crop.sam_feat.pt").resolve().as_posix(),
                    crop_size=[],
                    mask_status="error",
                    sam_feat_status="skipped" if skip_sam_feat else "error",
                    reason="slot_json_parse_error",
                )
            )
            continue

        role = str(slot.get("role", "")).strip().lower()
        if role != "image":
            continue

        ann_asset_path, ann_bbox_xyxy, ann_source = _resolve_ann_image_payload(slot, ann_lookup)
        layer_id = ""
        layer_source = ""
        source_png = None
        if ann_asset_path:
            layer_id = Path(ann_asset_path).stem.strip()
            layer_source = ann_source
            source_png = case_dir / ann_asset_path
        if (source_png is None or not source_png.exists()) and gt_local_svg_path.exists():
            layer_id, layer_source = _resolve_layer_id_from_gt_local_svg(gt_local_svg_path)
            source_png = case_dir / f"{layer_id}.png" if layer_id else None
        if (source_png is None or not source_png.exists()) and not layer_id:
            layer_id, layer_source = _resolve_step_layer_id(slot)
            source_png = case_dir / f"{layer_id}.png" if layer_id else None
        crop_mask_path = step_dir / "crop.mask.png"
        crop_feat_path = step_dir / "crop.sam_feat.pt"
        crop_size: list[int] = []
        reason = ""
        mask_status = "generated"
        sam_feat_status = "generated"

        if crop_png_path.exists():
            with Image.open(crop_png_path) as crop_image:
                crop_size = [int(crop_image.width), int(crop_image.height)]

        local_alpha_mask = _build_crop_mask_from_slot_local_alpha(slot, source_png, crop_size)
        if not crop_png_path.exists():
            reason = "crop_png_missing"
            mask_status = "error"
            sam_feat_status = "skipped" if skip_sam_feat else "error"
        elif _is_background_image_slot(slot, crop_size):
            reason = "background_excluded"
            mask_status = "skipped_background_excluded"
            sam_feat_status = "skipped_background_excluded"
        elif source_png is None or not source_png.exists():
            reason = layer_source if layer_source else "source_png_missing"
            mask_status = "error"
            sam_feat_status = "skipped" if skip_sam_feat else "error"
        elif local_alpha_mask is None and ann_bbox_xyxy is None and not gt_local_svg_path.exists():
            reason = "gt_local_svg_missing"
            mask_status = "error"
            sam_feat_status = "skipped" if skip_sam_feat else "error"
        else:
            try:
                current_mask = None
                if overwrite or not crop_mask_path.exists():
                    if local_alpha_mask is not None:
                        current_mask = local_alpha_mask
                    elif ann_bbox_xyxy is not None:
                        current_mask = _build_crop_mask_from_slot_payload(
                            slot,
                            source_png,
                            ann_bbox_xyxy,
                            crop_size,
                        )
                    else:
                        current_mask = _build_crop_mask_from_local_svg(gt_local_svg_path, source_png)
                    current_mask.save(crop_mask_path)
                    mask_status = "generated"
                else:
                    current_mask = Image.open(crop_mask_path).convert("L")
                    mask_status = "reused"

                if current_mask is not None and _mask_foreground_count(current_mask) == 0:
                    if sam_bundle is None:
                        reason = "crop_mask_all_black_no_sam_bundle"
                        mask_status = "error"
                    else:
                        current_mask = _build_crop_mask_with_sam(crop_png_path, slot, sam_bundle)
                        current_mask.save(crop_mask_path)
                        if _mask_foreground_count(current_mask) == 0:
                            reason = "crop_mask_all_black_after_sam_fallback"
                            mask_status = "error"
                        else:
                            reason = "crop_mask_all_black_fallback_to_sam"
                            mask_status = "sam_fallback"

                if current_mask is not None and mask_status != "error":
                    export_step_seg_debug_visuals(
                        step_dir=step_dir,
                        crop_png_path=crop_png_path,
                        crop_mask_image=current_mask,
                        image_size=debug_image_size,
                        mask_size=debug_mask_size,
                        overwrite=overwrite,
                    )
            except Exception as exc:
                reason = f"crop_mask_error:{type(exc).__name__}"
                mask_status = "error"

            if skip_sam_feat:
                sam_feat_status = "skipped"
            elif mask_status == "error":
                sam_feat_status = "error"
            else:
                try:
                    feat_info = extract_sam_features(
                        image_path=crop_png_path,
                        out_path=crop_feat_path,
                        sam_model_dir=sam_model_dir,
                        sam_bundle=sam_bundle,
                        overwrite=overwrite,
                    )
                    sam_feat_status = str(feat_info.get("sam_feat_status", "generated"))
                except Exception as exc:
                    reason = reason or f"crop_sam_feat_error:{type(exc).__name__}"
                    sam_feat_status = "error"

        records.append(
            StepCropRecord(
                step_id=step_dir.name,
                step_dir=step_dir.resolve().as_posix(),
                role=role,
                layer_id=layer_id,
                crop_png=crop_png_path.resolve().as_posix() if crop_png_path.exists() else "",
                crop_mask_png=crop_mask_path.resolve().as_posix(),
                crop_sam_feat_pt=crop_feat_path.resolve().as_posix(),
                crop_size=crop_size,
                mask_status=mask_status,
                sam_feat_status=sam_feat_status,
                reason=reason,
            )
        )

    return records


def maybe_load_ann_summary(case_dir: Path) -> dict[str, Any]:
    ann_path = case_dir / "ann.json"
    if not ann_path.exists():
        return {}
    try:
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
    except Exception:
        return {"ann_json": ann_path.resolve().as_posix(), "ann_parse_error": True}

    summary: dict[str, Any] = {"ann_json": ann_path.resolve().as_posix()}
    if isinstance(ann, dict):
        summary["ann_keys"] = sorted(ann.keys())
        for key in ("id", "vb", "norm_size", "off"):
            if key in ann:
                summary[key] = ann[key]
        if isinstance(ann.get("decor_layers"), list):
            summary["decor_layer_count"] = len(ann["decor_layers"])
        if isinstance(ann.get("text_layers"), list):
            summary["text_layer_count"] = len(ann["text_layers"])
        if isinstance(ann.get("token_items"), list):
            summary["token_item_count"] = len(ann["token_items"])
    return summary


def build_case_cache(
    case_dir: Path,
    steps_root: Path | None,
    seg_cache_root: Path,
    sam_model_dir: Path,
    sam_bundle: dict[str, Any] | None,
    skip_sam_feat: bool,
    crop_only: bool,
    overwrite: bool,
) -> dict[str, Any]:
    ensure_case_inputs(case_dir)
    case_id = case_dir.name
    out_dir = seg_cache_root / case_id
    out_dir.mkdir(parents=True, exist_ok=True)

    layer_records: list[LayerMaskRecord] = []
    layer_feat_status_counts: dict[str, int] = {}
    if not crop_only:
        layer_records = [
            save_alpha_and_mask(layer_png=layer_png, out_dir=out_dir, overwrite=overwrite)
            for layer_png in list_layer_pngs(case_dir)
        ]

        for record in layer_records:
            layer_feat_path = out_dir / f"{record.layer_id}.sam_feat.pt"
            if skip_sam_feat:
                sam_feat_info = {
                    "sam_feat_pt": layer_feat_path.resolve().as_posix(),
                    "sam_feat_status": "skipped",
                }
            else:
                sam_feat_info = extract_sam_features(
                    image_path=Path(record.source_png),
                    out_path=layer_feat_path,
                    sam_model_dir=sam_model_dir,
                    sam_bundle=sam_bundle,
                    overwrite=overwrite,
                )

            record.sam_feat_pt = str(sam_feat_info.get("sam_feat_pt", ""))
            record.sam_feat_status = str(sam_feat_info.get("sam_feat_status", ""))
            layer_feat_status_counts[record.sam_feat_status] = layer_feat_status_counts.get(record.sam_feat_status, 0) + 1

    step_crop_records = build_step_crop_cache(
        case_id=case_id,
        case_dir=case_dir,
        steps_root=steps_root,
        sam_model_dir=sam_model_dir,
        sam_bundle=sam_bundle,
        skip_sam_feat=skip_sam_feat,
        overwrite=overwrite,
    )
    step_crop_mask_status_counts: dict[str, int] = {}
    step_crop_feat_status_counts: dict[str, int] = {}
    for record in step_crop_records:
        step_crop_mask_status_counts[record.mask_status] = step_crop_mask_status_counts.get(record.mask_status, 0) + 1
        step_crop_feat_status_counts[record.sam_feat_status] = step_crop_feat_status_counts.get(record.sam_feat_status, 0) + 1

    input_image = Image.open(case_dir / "input.png")
    manifest = {
        "case_id": case_id,
        "case_dir": case_dir.resolve().as_posix(),
        "seg_cache_dir": out_dir.resolve().as_posix(),
        "created_at_utc": now_utc_iso(),
        "input_png": (case_dir / "input.png").resolve().as_posix(),
        "canvas_size": [int(input_image.width), int(input_image.height)],
        "sam_model_dir": sam_model_dir.resolve().as_posix(),
        "sam_backend": (sam_bundle or {}).get("sam_backend"),
        "sam_feat_scope": "step_crop_only" if crop_only else "layer_local",
        "sam_feat_pt": "",
        "sam_feat_status": "crop_only" if crop_only else "per_layer_only",
        "crop_only": bool(crop_only),
        "layer_sam_feat_status_counts": layer_feat_status_counts,
        "layers": [asdict(record) for record in layer_records],
        "layer_count": len(layer_records),
        "step_crop_count": len(step_crop_records),
        "step_crop_mask_status_counts": step_crop_mask_status_counts,
        "step_crop_sam_feat_status_counts": step_crop_feat_status_counts,
        "step_crops": [asdict(record) for record in step_crop_records],
        "source_summary": maybe_load_ann_summary(case_dir),
    }

    manifest_path = out_dir / "seg_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    args = parse_args()
    manifests = []
    sam_bundle = None
    sam_backend = "sam2"
    steps_root = infer_steps_root(args.case_root, args.steps_root)
    if args.cases:
        case_dirs = [resolve_case_dir(case_arg, args.case_root) for case_arg in args.cases]
    else:
        case_dirs = discover_case_dirs(args.case_root)
        print(f"[INFO] discovered {len(case_dirs)} cases under {args.case_root}")

    if not args.skip_sam_feat:
        sam_bundle = load_sam_bundle(
            sam_model_dir=args.sam_model_dir,
            device_arg=args.device,
            dtype_arg=args.dtype,
            sam_backend=sam_backend,
        )
        print(f"[INFO] using {sam_backend} from {args.sam_model_dir}")
    if steps_root is not None:
        print(f"[INFO] using steps root {steps_root} for crop-based SAM caches")

    for case_dir in case_dirs:
        manifest = build_case_cache(
            case_dir=case_dir,
            steps_root=steps_root,
            seg_cache_root=args.seg_cache_root,
            sam_model_dir=args.sam_model_dir,
            sam_bundle=sam_bundle,
            skip_sam_feat=args.skip_sam_feat,
            crop_only=True,
            overwrite=args.overwrite,
        )
        manifests.append(manifest)
        print(
            f"[OK] {manifest['case_id']} -> {manifest['seg_cache_dir']} "
            f"(layers={manifest['layer_count']}, step_crops={manifest['step_crop_count']}, sam_feat={manifest['sam_feat_status']})"
        )

    if len(manifests) > 1:
        print(f"[DONE] processed {len(manifests)} cases")


if __name__ == "__main__":
    main()