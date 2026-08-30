from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps


class InpaintServerError(RuntimeError):
    """Kept for API compatibility; the open-source path is non-generative."""


def dilate_binary_mask(mask: Image.Image, *, kernel_size: int = 10, iterations: int = 1) -> Image.Image:
    binary = mask.convert("L").point(lambda v: 255 if v > 0 else 0)
    kernel_size = max(1, int(kernel_size))
    iterations = max(1, int(iterations))
    try:
        import cv2
        import numpy as np

        mask_np = np.array(binary, dtype="uint8")
        kernel = np.ones((kernel_size, kernel_size), dtype="uint8")
        dilated = cv2.dilate(mask_np, kernel, iterations=iterations)
        return Image.fromarray(dilated, mode="L")
    except Exception:
        if kernel_size <= 1:
            return binary
        radius = max(1, int(round((kernel_size - 1) / 2.0)))
        filter_size = radius * 2 + 1
        result = binary
        for _ in range(iterations):
            result = result.filter(ImageFilter.MaxFilter(filter_size))
        return result


def _sorted_bbox(bbox) -> list[float]:
    vals = [float(v) for v in list(bbox or [0, 0, 0, 0])[:4]]
    x1, y1, x2, y2 = vals
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def _bbox_intersection(a, b) -> list[float] | None:
    ax1, ay1, ax2, ay2 = _sorted_bbox(a)
    bx1, by1, bx2, by2 = _sorted_bbox(b)
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def _bbox_area(bbox) -> float:
    x1, y1, x2, y2 = _sorted_bbox(bbox)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _union_area(rects: list[list[float]]) -> float:
    if not rects:
        return 0.0
    xs = sorted({v for r in rects for v in (r[0], r[2])})
    area = 0.0
    for left, right in zip(xs, xs[1:]):
        if right <= left:
            continue
        intervals = []
        for x1, y1, x2, y2 in rects:
            if x1 < right and x2 > left:
                intervals.append((y1, y2))
        if not intervals:
            continue
        intervals.sort()
        merged = []
        for y1, y2 in intervals:
            if not merged or y1 > merged[-1][1]:
                merged.append([y1, y2])
            else:
                merged[-1][1] = max(merged[-1][1], y2)
        area += (right - left) * sum(max(0.0, y2 - y1) for y1, y2 in merged)
    return area


def compute_ioa_with_later_union(target_bbox, later_bboxes: list[list[float]]) -> float:
    target_area = _bbox_area(target_bbox)
    if target_area <= 0:
        return 0.0
    intersections = []
    for later in later_bboxes or []:
        inter = _bbox_intersection(target_bbox, later)
        if inter is not None:
            intersections.append(inter)
    return min(1.0, _union_area(intersections) / target_area)


def svg_bbox_to_image_rect(
    bbox,
    *,
    image_size: tuple[int, int],
    svg_canvas_size: tuple[int, int],
    pad: int = 0,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = _sorted_bbox(bbox)
    img_w, img_h = int(image_size[0]), int(image_size[1])
    svg_w, svg_h = max(1.0, float(svg_canvas_size[0])), max(1.0, float(svg_canvas_size[1]))
    left = int(round(x1 / svg_w * img_w)) - int(pad)
    top = int(round(y1 / svg_h * img_h)) - int(pad)
    right = int(round(x2 / svg_w * img_w)) + int(pad)
    bottom = int(round(y2 / svg_h * img_h)) + int(pad)
    left, top = max(0, left), max(0, top)
    right, bottom = min(img_w, right), min(img_h, bottom)
    if right <= left:
        right = min(img_w, left + 1)
    if bottom <= top:
        bottom = min(img_h, top + 1)
    return left, top, right, bottom


def build_union_mask_for_later_boxes_in_target_crop(
    *,
    target_bbox,
    later_bboxes: list[list[float]],
    image_size: tuple[int, int],
    svg_canvas_size: tuple[int, int],
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    target_rect = svg_bbox_to_image_rect(target_bbox, image_size=image_size, svg_canvas_size=svg_canvas_size)
    crop_w = max(1, target_rect[2] - target_rect[0])
    crop_h = max(1, target_rect[3] - target_rect[1])
    mask = Image.new("L", (crop_w, crop_h), 0)
    draw = ImageDraw.Draw(mask)
    for bbox in later_bboxes or []:
        rect = svg_bbox_to_image_rect(bbox, image_size=image_size, svg_canvas_size=svg_canvas_size)
        x1, y1 = max(rect[0], target_rect[0]), max(rect[1], target_rect[1])
        x2, y2 = min(rect[2], target_rect[2]), min(rect[3], target_rect[3])
        if x2 > x1 and y2 > y1:
            draw.rectangle([x1 - target_rect[0], y1 - target_rect[1], x2 - target_rect[0], y2 - target_rect[1]], fill=255)
    return mask, target_rect


def _asset_url(asset_base_url: str, asset_name: str) -> str:
    base = str(asset_base_url or "").rstrip("/")
    return f"{base}/{asset_name}" if base else asset_name


@dataclass
class ImageBranchResult:
    mode: str
    ioa: float
    image_slot: int
    asset_name: str
    asset_path: Path
    asset_url: str
    reason: str = ""


def _asset_paths(assets_dir: Path, asset_base_url: str, asset_name: str | None, image_slot: int, idx: int):
    assets_dir.mkdir(parents=True, exist_ok=True)
    if str(asset_name or "").strip():
        name = Path(str(asset_name)).name
        name = name if name.lower().endswith(".png") else f"{name}.png"
    else:
        name = f"image_slot{int(image_slot):03d}_idx{int(idx):03d}.png"
    path = assets_dir / name
    return name, path, _asset_url(asset_base_url, name)


def _save_rgba_asset(crop: Image.Image, visible_mask: Image.Image | None, asset_path: Path) -> None:
    crop_rgba = crop.convert("RGBA")
    if visible_mask is not None:
        alpha = visible_mask.convert("L").resize(crop_rgba.size, Image.NEAREST).point(lambda v: 255 if v > 0 else 0)
        crop_rgba.putalpha(alpha)
    crop_rgba.save(asset_path, format="PNG")


def build_image_asset_with_branching(
    *,
    source_image: Image.Image,
    svg_canvas_size: tuple[int, int],
    target_bbox: list[float],
    order: int,
    image_slot: int,
    idx: int,
    later_bboxes: list[list[float]],
    assets_dir: Path,
    asset_base_url: str,
    ioa_threshold: float,
    max_order_for_inpaint: int,
    work_dir: Path,
    asset_name: str | None = None,
    **_: object,
) -> ImageBranchResult:
    name, path, url = _asset_paths(assets_dir, asset_base_url, asset_name, image_slot, idx)
    ioa = compute_ioa_with_later_union(target_bbox, later_bboxes)
    occlusion_mask, rect = build_union_mask_for_later_boxes_in_target_crop(
        target_bbox=target_bbox,
        later_bboxes=later_bboxes,
        image_size=source_image.size,
        svg_canvas_size=svg_canvas_size,
    )
    crop = source_image.crop(rect).convert("RGB")
    visible_mask = None
    if occlusion_mask.getbbox() is not None:
        visible_mask = ImageOps.invert(dilate_binary_mask(occlusion_mask, kernel_size=10, iterations=1))
    _save_rgba_asset(crop, visible_mask, path)
    return ImageBranchResult(
        mode="rgba_visible_asset" if visible_mask is not None else "image_crop",
        ioa=ioa,
        image_slot=int(image_slot),
        asset_name=name,
        asset_path=path,
        asset_url=url,
        reason="non_generative_visible_mask",
    )


def build_image_asset_with_explicit_mask(
    *,
    source_image: Image.Image,
    svg_canvas_size: tuple[int, int],
    target_bbox: list[float],
    order: int,
    image_slot: int,
    idx: int,
    later_bboxes: list[list[float]],
    visible_mask: Image.Image | None = None,
    occlusion_mask: Image.Image | None = None,
    assets_dir: Path,
    asset_base_url: str,
    work_dir: Path,
    asset_name: str | None = None,
    **_: object,
) -> ImageBranchResult:
    if (visible_mask is None) == (occlusion_mask is None):
        raise ValueError("exactly one of visible_mask or occlusion_mask must be provided")
    name, path, url = _asset_paths(assets_dir, asset_base_url, asset_name, image_slot, idx)
    ioa = compute_ioa_with_later_union(target_bbox, later_bboxes)
    rect = svg_bbox_to_image_rect(target_bbox, image_size=source_image.size, svg_canvas_size=svg_canvas_size)
    crop = source_image.crop(rect).convert("RGB")
    if visible_mask is None:
        visible_mask = ImageOps.invert(dilate_binary_mask(occlusion_mask, kernel_size=10, iterations=1))
    _save_rgba_asset(crop, visible_mask, path)
    return ImageBranchResult(
        mode="rgba_explicit_mask",
        ioa=ioa,
        image_slot=int(image_slot),
        asset_name=name,
        asset_path=path,
        asset_url=url,
        reason="explicit_seg_mask",
    )
