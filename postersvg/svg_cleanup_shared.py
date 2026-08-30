from __future__ import annotations

import re

from lxml import etree
from PIL import ImageColor

SVG_DRAWABLE_TAGS = {"image", "rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "text"}
HUGE_PARSER = etree.XMLParser(remove_blank_text=True, recover=True, huge_tree=True)
_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", flags=re.IGNORECASE)
_RGB_FUNC_RE = re.compile(r"^(rgba?)\((.*)\)$", flags=re.IGNORECASE)


def _qname_local(node) -> str:
    tag = getattr(node, "tag", None)
    if not isinstance(tag, str):
        return ""
    return etree.QName(tag).localname.lower()


def _parse_inline_style(style_text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for chunk in str(style_text or "").split(";"):
        part = str(chunk or "").strip()
        if not part or ":" not in part:
            continue
        key, value = part.split(":", 1)
        key = str(key or "").strip().lower()
        value = str(value or "").strip()
        if key:
            out[key] = value
    return out


def _get_attr_or_style(node, attr_name: str) -> str | None:
    if node is None:
        return None
    value = node.get(attr_name)
    if value is not None:
        return str(value)
    return _parse_inline_style(node.get("style") or "").get(str(attr_name or "").strip().lower())


def _float_attr_or_style(node, attr_name: str, default: float = 0.0) -> float:
    value = _get_attr_or_style(node, attr_name)
    if value is None or str(value).strip() == "":
        return float(default)
    try:
        return float(str(value).strip())
    except Exception:
        nums = _NUM_RE.findall(str(value))
        if not nums:
            return float(default)
        try:
            return float(nums[0])
        except Exception:
            return float(default)


def _is_none_paint(value: str | None) -> bool:
    normalized = str(value or "").strip().lower()
    return normalized in {"none", "transparent"}


def _find_primary_drawable(node):
    if node is None or not isinstance(getattr(node, "tag", None), str):
        return None
    if _qname_local(node) in SVG_DRAWABLE_TAGS:
        return node
    for child in node.iter():
        if child is node:
            continue
        if _qname_local(child) in SVG_DRAWABLE_TAGS:
            return child
    return None


def _parse_pure_color(value: str | None) -> tuple[int, int, int, int] | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    lowered = raw.lower()
    if lowered in {"none", "transparent", "currentcolor", "currentColor", "inherit", "unset"}:
        return None
    if lowered.startswith("url("):
        return None
    rgb_match = _RGB_FUNC_RE.match(raw)
    if rgb_match:
        fn_name = str(rgb_match.group(1) or "").lower()
        payload = str(rgb_match.group(2) or "").strip()
        alpha_part = None
        if "/" in payload:
            color_part, alpha_part = payload.split("/", 1)
            channels = [part for part in re.split(r"[\s,]+", color_part.strip()) if part]
        else:
            channels = [part for part in re.split(r"[\s,]+", payload) if part]
            if fn_name == "rgba" and len(channels) >= 4:
                alpha_part = channels.pop()
        if len(channels) != 3:
            return None

        def _parse_rgb_channel(token: str) -> int | None:
            token = str(token or "").strip()
            if not token:
                return None
            try:
                if token.endswith("%"):
                    value = float(token[:-1])
                    return int(round(max(0.0, min(100.0, value)) * 255.0 / 100.0))
                value = float(token)
                return int(round(max(0.0, min(255.0, value))))
            except Exception:
                return None

        def _parse_alpha_channel(token: str | None) -> int | None:
            token = str(token or "").strip()
            if not token:
                return 255
            try:
                if token.endswith("%"):
                    value = float(token[:-1]) / 100.0
                else:
                    value = float(token)
                    if value > 1.0:
                        value = value / 255.0
                value = max(0.0, min(1.0, value))
                return int(round(value * 255.0))
            except Exception:
                return None

        rgb = [_parse_rgb_channel(token) for token in channels]
        alpha = _parse_alpha_channel(alpha_part)
        if any(channel is None for channel in rgb) or alpha is None:
            return None
        return (int(rgb[0]), int(rgb[1]), int(rgb[2]), int(alpha))
    try:
        rgba = ImageColor.getcolor(raw, "RGBA")
    except Exception:
        return None
    return tuple(int(v) for v in rgba)


def _apply_alpha(color: tuple[int, int, int, int] | None, alpha_scale: float) -> tuple[int, int, int, int] | None:
    if color is None:
        return None
    alpha = max(0.0, min(1.0, float(alpha_scale)))
    return (color[0], color[1], color[2], int(round(float(color[3]) * alpha)))


def _color_rgb(color: tuple[int, int, int, int] | None) -> tuple[int, int, int] | None:
    if color is None:
        return None
    return (int(color[0]), int(color[1]), int(color[2]))


def _effective_paint_color(node, attr_name: str, *, default_color: str | None) -> tuple[int, int, int, int] | None:
    raw_value = _get_attr_or_style(node, attr_name)
    if raw_value is None or str(raw_value).strip() == "":
        raw_value = default_color
    color = _parse_pure_color(raw_value)
    if color is None:
        return None
    alpha_scale = _float_attr_or_style(node, "opacity", 1.0)
    if attr_name == "fill":
        alpha_scale *= _float_attr_or_style(node, "fill-opacity", 1.0)
    elif attr_name == "stroke":
        alpha_scale *= _float_attr_or_style(node, "stroke-opacity", 1.0)
    return _apply_alpha(color, alpha_scale)


def _stroke_is_effective(node) -> bool:
    stroke_color = _effective_paint_color(node, "stroke", default_color=None)
    if stroke_color is None or int(stroke_color[3]) <= 0:
        return False
    stroke_width = _float_attr_or_style(node, "stroke-width", 1.0)
    if stroke_width <= 1e-6:
        return False
    return True


def _paint_features_from_primary_drawable(node) -> dict[str, object]:
    drawable = _find_primary_drawable(node)
    if drawable is None:
        return {
            "tag": "",
            "fill": None,
            "stroke": None,
            "stroke_visible": False,
        }
    return {
        "tag": _qname_local(drawable),
        "fill": _effective_paint_color(drawable, "fill", default_color="black"),
        "stroke": _effective_paint_color(drawable, "stroke", default_color=None),
        "stroke_visible": _stroke_is_effective(drawable),
    }


def is_opaque_rect_node(node) -> bool:
    rect_node = _find_primary_drawable(node)
    if rect_node is None or _qname_local(rect_node) != "rect":
        return False
    if str(_get_attr_or_style(rect_node, "display") or "").strip().lower() == "none":
        return False
    if str(_get_attr_or_style(rect_node, "visibility") or "").strip().lower() in {"hidden", "collapse"}:
        return False
    if _float_attr_or_style(rect_node, "opacity", 1.0) < 1.0 - 1e-6:
        return False
    if _float_attr_or_style(rect_node, "fill-opacity", 1.0) < 1.0 - 1e-6:
        return False
    fill_value = _get_attr_or_style(rect_node, "fill")
    if _is_none_paint(fill_value):
        return False
    return True


def is_opaque_rect_fragment(svg_text: str) -> bool:
    text = str(svg_text or "").strip()
    if not text:
        return False
    try:
        root = etree.fromstring(text.encode("utf-8"), parser=HUGE_PARSER)
    except Exception:
        return False
    return is_opaque_rect_node(root)


def extract_paint_features_from_node(node) -> dict[str, object]:
    return _paint_features_from_primary_drawable(node)


def extract_paint_features_from_fragment(svg_text: str) -> dict[str, object]:
    text = str(svg_text or "").strip()
    if not text:
        return {
            "tag": "",
            "fill": None,
            "stroke": None,
            "stroke_visible": False,
        }
    try:
        root = etree.fromstring(text.encode("utf-8"), parser=HUGE_PARSER)
    except Exception:
        return {
            "tag": "",
            "fill": None,
            "stroke": None,
            "stroke_visible": False,
        }
    return extract_paint_features_from_node(root)


def normalize_occlusion_bbox(bbox) -> list[float] | None:
    vals = list(bbox or [])[:4]
    if len(vals) < 4:
        return None
    try:
        x0, y0, x1, y1 = [float(v) for v in vals]
    except Exception:
        return None
    left = min(x0, x1)
    top = min(y0, y1)
    right = max(x0, x1)
    bottom = max(y0, y1)
    if right <= left or bottom <= top:
        return None
    return [left, top, right, bottom]


def bbox_is_inside(inner_bbox, outer_bbox, eps: float = 1.0) -> bool:
    inner = normalize_occlusion_bbox(inner_bbox)
    outer = normalize_occlusion_bbox(outer_bbox)
    if inner is None or outer is None:
        return False
    return (
        float(inner[0]) >= float(outer[0]) - float(eps)
        and float(inner[1]) >= float(outer[1]) - float(eps)
        and float(inner[2]) <= float(outer[2]) + float(eps)
        and float(inner[3]) <= float(outer[3]) + float(eps)
    )


def find_fully_occluded_prior_indices(records: list[dict], *, eps: float = 1.0) -> set[int]:
    prepared = []
    for idx, record in enumerate(records or []):
        bbox = normalize_occlusion_bbox((record or {}).get("bbox"))
        if bbox is None:
            continue
        try:
            order = int((record or {}).get("order", idx))
        except Exception:
            order = idx
        prepared.append(
            {
                "idx": idx,
                "order": order,
                "bbox": bbox,
                "tag": str((record or {}).get("tag") or "").strip().lower(),
                "can_occlude": bool((record or {}).get("can_occlude")),
                "can_be_occluded": bool((record or {}).get("can_be_occluded")),
            }
        )

    removed: set[int] = set()
    for front in prepared:
        if not front["can_be_occluded"] or front["idx"] in removed:
            continue
        for back in prepared:
            if not back["can_occlude"] or back["order"] <= front["order"]:
                continue
            if front["tag"] == "image" and back["tag"] != "image":
                continue
            if bbox_is_inside(front["bbox"], back["bbox"], eps=eps):
                removed.add(front["idx"])
                break
    return removed


def _has_same_color_visibility_blocker(
    prepared: list[dict],
    front: dict,
    best_bg: dict,
    *,
    eps: float,
) -> bool:
    for mid in prepared:
        if mid["order"] <= best_bg["order"] or mid["order"] >= front["order"]:
            continue
        if not bbox_is_inside(front["bbox"], mid["bbox"], eps=eps):
            continue
        if bool(mid.get("can_block_same_color")):
            return True
        if str(mid.get("tag") or "").strip().lower() == "image":
            return True
    return False


def find_same_color_camouflage_indices(records: list[dict], *, eps: float = 1.0) -> set[int]:
    prepared = []
    for idx, record in enumerate(records or []):
        bbox = normalize_occlusion_bbox((record or {}).get("bbox"))
        if bbox is None:
            continue
        try:
            order = int((record or {}).get("order", idx))
        except Exception:
            order = idx
        prepared.append(
            {
                "idx": idx,
                "order": order,
                "bbox": bbox,
                "tag": str((record or {}).get("tag") or "").strip().lower(),
                "can_cover_same_color": bool((record or {}).get("can_cover_same_color")),
                "can_block_same_color": bool((record or {}).get("can_block_same_color")),
                "can_be_pruned": bool((record or {}).get("can_be_pruned")),
                "is_bg_candidate": bool((record or {}).get("is_bg_candidate")),
                "fill_rgb": _color_rgb((record or {}).get("fill")),
                "stroke_rgb": _color_rgb((record or {}).get("stroke")),
                "stroke_visible": bool((record or {}).get("stroke_visible")),
                "bg_fill_rgb": _color_rgb((record or {}).get("bg_fill")),
            }
        )

    removed: set[int] = set()
    for front in prepared:
        if not front["can_be_pruned"] or front["fill_rgb"] is None:
            continue

        nearest_cover = None
        for back in prepared:
            if back["order"] >= front["order"]:
                continue
            if not bbox_is_inside(front["bbox"], back["bbox"], eps=eps):
                continue
            if not (back.get("can_cover_same_color") or str(back.get("tag") or "").strip().lower() == "image"):
                continue
            if nearest_cover is None or back["order"] > nearest_cover["order"]:
                nearest_cover = back
        if nearest_cover is None:
            continue

        if str(nearest_cover.get("tag") or "").strip().lower() == "image":
            continue

        nearest_fill = nearest_cover["bg_fill_rgb"] if nearest_cover["bg_fill_rgb"] is not None else nearest_cover["fill_rgb"]
        if nearest_fill is None:
            continue
        if front["fill_rgb"] != nearest_fill:
            continue
        if front["stroke_visible"] and front["stroke_rgb"] is not None and front["stroke_rgb"] != nearest_fill:
            continue
        removed.add(front["idx"])
    return removed


__all__ = [
    "bbox_is_inside",
    "find_fully_occluded_prior_indices",
    "find_same_color_camouflage_indices",
    "extract_paint_features_from_fragment",
    "extract_paint_features_from_node",
    "is_opaque_rect_fragment",
    "is_opaque_rect_node",
    "normalize_occlusion_bbox",
]
