from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import re
import shutil
import signal
import sys
import time
from copy import deepcopy
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

from lxml import etree
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

from build_sft1 import SYSTEM_PROMPT_STAGE1, format_stage1_user_prompt
from build_sft2 import (
    DEFAULT_STAGE2_INPUT_MODE,
    SEG_MASK_PLACEHOLDER,
    SYSTEM_PROMPT_STAGE2,
    STAGE2_INPUT_MODE_CHOICES,
    STAGE2_INPUT_MODE_BOXED_FULL,
    STAGE2_INPUT_MODE_CROP,
    format_stage2_user_prompt,
    infer_stage2_prompt_role,
    _resolve_seg_target_flags,
)
from build_mask import (
    apply_letterbox_to_image,
    build_letterbox_metadata,
    load_sam_bundle,
    move_to_device,
    run_sam2_image_encoder,
)
from font_match import build_family_matcher, extract_svg_font_families, get_all_fonts, _resolve_font_family_request
from inpaint import (
    InpaintServerError,
    build_image_asset_with_branching,
    build_image_asset_with_explicit_mask,
    compute_ioa_with_later_union,
    dilate_binary_mask,
    svg_bbox_to_image_rect,
)
from sft_stage_utils import SVG_NS, HUGE_PARSER, build_boxed_image, format_bbox, format_num, qname_local, visible_bbox_from_node
from svg_io import serialize_svg_root


SKIP_TAGS = {"defs", "style", "desc", "title", "metadata"}
XLINK_NS = "http://www.w3.org/1999/xlink"


class _PreviewRenderTimeout(RuntimeError):
    pass


class _Stage1SkeletonFailure(RuntimeError):
    pass


def _suppress_fonttools_post_warnings() -> None:
    logging.getLogger("fontTools.ttLib.tables._p_o_s_t").setLevel(logging.ERROR)


def _run_with_timeout(timeout_sec: float, func, *args, **kwargs):
    timeout_sec = float(timeout_sec or 0.0)
    if timeout_sec <= 0.0:
        return func(*args, **kwargs)

    def _handle_timeout(signum, frame):
        raise _PreviewRenderTimeout(f"preview render timed out after {timeout_sec:.1f}s")

    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.setitimer(signal.ITIMER_REAL, timeout_sec)
    signal.signal(signal.SIGALRM, _handle_timeout)
    try:
        return func(*args, **kwargs)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
        if old_timer != (0.0, 0.0):
            signal.setitimer(signal.ITIMER_REAL, *old_timer)


def _normalize_text(text: str) -> str:
    text = str(text or "").strip()
    text = re.sub(r"^\s*```(?:xml|svg|html)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^\s*<\?xml[^>]*\?>\s*", "", text, flags=re.IGNORECASE)
    return text.strip()


def _prepare_model_image(image: Image.Image) -> Image.Image:
    # Keep the original aspect ratio so inference matches training-time geometry.
    return image.convert("RGB").copy()


def _parse_bbox_attr(text: str) -> list[float] | None:
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", str(text or ""))]
    if len(nums) < 4:
        return None
    return [float(nums[0]), float(nums[1]), float(nums[2]), float(nums[3])]


def _clamp_bbox(bbox, canvas_size: tuple[int, int]) -> list[float]:
    canvas_w = max(int(canvas_size[0]), 1)
    canvas_h = max(int(canvas_size[1]), 1)
    x1, y1, x2, y2 = [float(v) for v in list(bbox or [0, 0, 1, 1])[:4]]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1 = max(0.0, min(float(canvas_w - 1), x1))
    y1 = max(0.0, min(float(canvas_h - 1), y1))
    x2 = max(x1 + 1.0, min(float(canvas_w), x2))
    y2 = max(y1 + 1.0, min(float(canvas_h), y2))
    return [x1, y1, x2, y2]


def _sorted_bbox(bbox) -> list[float]:
    x1, y1, x2, y2 = [float(v) for v in list(bbox or [0, 0, 0, 0])[:4]]
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def _first_float_attr(node, attr_name: str) -> float | None:
    value = node.get(attr_name)
    if value is None:
        return None
    try:
        return float(str(value).replace("px", "").strip())
    except Exception:
        return None


def _xywh_bbox_from_node(node) -> list[float] | None:
    x = _first_float_attr(node, "x")
    y = _first_float_attr(node, "y")
    width = _first_float_attr(node, "width")
    height = _first_float_attr(node, "height")
    if None in {x, y, width, height}:
        return None
    return [float(x), float(y), float(x + width), float(y + height)]


def _path_bbox_from_d(path_d: str) -> list[float] | None:
    nums = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", str(path_d or ""))]
    if len(nums) < 2:
        return None
    xs = nums[0::2]
    ys = nums[1::2]
    if not xs or not ys:
        return None
    return [min(xs), min(ys), max(xs), max(ys)]


def _text_bbox_fallback(node, canvas_size: tuple[int, int], default_w: float, default_h: float) -> list[float]:
    xs = []
    ys = []
    for elem in node.iter():
        if not isinstance(getattr(elem, "tag", None), str):
            continue
        if qname_local(elem).lower() not in {"text", "tspan"}:
            continue
        x = _first_float_attr(elem, "x")
        y = _first_float_attr(elem, "y")
        if x is not None:
            xs.append(float(x))
        if y is not None:
            ys.append(float(y))

    canvas_w, canvas_h = canvas_size
    box_w = max(32.0, float(default_w))
    box_h = max(24.0, float(default_h))

    if xs:
        anchor = str(node.get("text-anchor") or "start").strip().lower()
        x = min(xs)
        if anchor == "middle":
            x1 = x - box_w / 2.0
            x2 = x + box_w / 2.0
        elif anchor == "end":
            x1 = x - box_w
            x2 = x
        else:
            x1 = x
            x2 = x + box_w
    else:
        x1 = max(0.0, (canvas_w - box_w) / 2.0)
        x2 = x1 + box_w

    if ys:
        y = min(ys)
        y1 = y - box_h * 0.8
        y2 = y1 + box_h
    else:
        y1 = max(0.0, (canvas_h - box_h) / 2.0)
        y2 = y1 + box_h

    return _clamp_bbox([x1, y1, x2, y2], canvas_size)


def _infer_node_bbox(
    node,
    *,
    canvas_size: tuple[int, int],
    text_fallback_w: float,
    text_fallback_h: float,
) -> list[float]:
    bbox = _parse_bbox_attr(node.get("bbox")) or _parse_bbox_attr(node.get("data-bbox"))
    if bbox:
        return _clamp_bbox(bbox, canvas_size)

    # New stage-1 skeleton uses generic xywh placeholders on arbitrary tags,
    # so always try x/y/width/height first regardless of the element name.
    bbox = _xywh_bbox_from_node(node)
    if bbox:
        return _clamp_bbox(bbox, canvas_size)

    tag = qname_local(node).lower()
    if tag == "path":
        bbox = _path_bbox_from_d(node.get("d"))
        if bbox:
            return _clamp_bbox(bbox, canvas_size)
    bbox = visible_bbox_from_node(node)
    if bbox:
        return _clamp_bbox(bbox, canvas_size)
    if tag in {"text", "g"}:
        return _text_bbox_fallback(node, canvas_size, text_fallback_w, text_fallback_h)
    return _clamp_bbox([0.0, 0.0, 1.0, 1.0], canvas_size)


def _raw_bbox_from_stage1_node(
    node,
    *,
    canvas_size: tuple[int, int],
    text_fallback_w: float,
    text_fallback_h: float,
) -> list[float]:
    bbox = _parse_bbox_attr(node.get("bbox")) or _parse_bbox_attr(node.get("data-bbox"))
    if bbox:
        return _sorted_bbox(bbox)

    bbox = _xywh_bbox_from_node(node)
    if bbox:
        return _sorted_bbox(bbox)

    tag = qname_local(node).lower()
    if tag == "path":
        bbox = _path_bbox_from_d(node.get("d"))
        if bbox:
            return _sorted_bbox(bbox)

    bbox = visible_bbox_from_node(node)
    if bbox:
        return _sorted_bbox(bbox)

    if tag in {"text", "g"}:
        return _sorted_bbox(_text_bbox_fallback(node, canvas_size, text_fallback_w, text_fallback_h))
    return _sorted_bbox([0.0, 0.0, 1.0, 1.0])


def _detect_role(node) -> str:
    role = str(node.get("data-role") or "").strip().lower()
    if role in {"text", "simple_decor", "complex_decor"}:
        return role
    tag = qname_local(node).lower()
    if tag == "image":
        return "complex_decor"
    if tag == "text":
        return "text"
    return "simple_decor"


def _bbox_outside_canvas(bbox, canvas_size: tuple[int, int], *, tol: float = 1.0) -> bool:
    x1, y1, x2, y2 = _sorted_bbox(bbox)
    canvas_w = float(max(int(canvas_size[0]), 1))
    canvas_h = float(max(int(canvas_size[1]), 1))
    return (
        x1 < -tol
        or y1 < -tol
        or x2 > canvas_w + tol
        or y2 > canvas_h + tol
        or x2 <= x1
        or y2 <= y1
    )


def _bbox_inside_canvas(bbox, canvas_size: tuple[int, int], *, tol: float = 1.0) -> bool:
    x1, y1, x2, y2 = _sorted_bbox(bbox)
    canvas_w = float(max(int(canvas_size[0]), 1))
    canvas_h = float(max(int(canvas_size[1]), 1))
    return (
        x1 >= -tol
        and y1 >= -tol
        and x2 <= canvas_w + tol
        and y2 <= canvas_h + tol
    )


def _bbox_size_xy(bbox) -> tuple[float, float]:
    x1, y1, x2, y2 = _sorted_bbox(bbox)
    return max(0.0, x2 - x1), max(0.0, y2 - y1)


def _bbox_area(bbox) -> float:
    width, height = _bbox_size_xy(bbox)
    return float(width) * float(height)


def _bbox_overlap_ratio(a, b) -> float:
    inter_area = float(_bbox_intersection_area(a, b))
    min_area = min(float(_bbox_area(a)), float(_bbox_area(b)))
    if min_area <= 0.0:
        return 0.0
    return float(inter_area) / float(min_area)


def _is_stage1_tiny_non_text_bbox(role: str, bbox) -> bool:
    if str(role or "").strip().lower() == "text":
        return False
    width, height = _bbox_size_xy(bbox)
    return width <= 12.0 and height <= 12.0


def _longest_stage1_fragmented_tiny_run(items: list[dict]) -> int:
    if not items:
        return 0

    best = 0
    current = 0
    prev = None
    for item in items:
        role = str(item.get("role") or "").strip().lower()
        bbox = item.get("bbox") or [0, 0, 0, 0]
        if not _is_stage1_tiny_non_text_bbox(role, bbox):
            current = 0
            prev = None
            continue

        x1, y1, x2, y2 = _sorted_bbox(bbox)
        width, height = _bbox_size_xy(bbox)
        if prev is None:
            current = 1
        else:
            prev_x1, prev_y1, prev_x2, prev_y2 = prev["bbox"]
            prev_w, prev_h = prev["size"]
            gap_x = x1 - prev_x2
            same_row = abs(y1 - prev_y1) <= 2.0 and abs(y2 - prev_y2) <= 2.0
            similar_size = abs(width - prev_w) <= 2.0 and abs(height - prev_h) <= 2.0
            monotonic = x1 >= prev_x1 - 1.0
            if same_row and similar_size and monotonic and gap_x <= 6.0:
                current += 1
            else:
                current = 1

        prev = {"bbox": (x1, y1, x2, y2), "size": (width, height)}
        best = max(best, current)

    return best


def _strip_debug_attrs_deep(node) -> None:
    for elem in node.iter():
        if not isinstance(getattr(elem, "tag", None), str):
            continue
        for attr_name in list(elem.attrib):
            attr_local = attr_name.split("}", 1)[-1].lower()
            if attr_local.startswith("data-"):
                elem.attrib.pop(attr_name, None)


def _unwrap_trivial_top_level_group(node):
    current = node
    while (
        isinstance(getattr(current, "tag", None), str)
        and qname_local(current).lower() == "g"
        and not (current.text or "").strip()
        and not (current.tail or "").strip()
        and len(current.attrib) == 0
    ):
        children = [child for child in list(current) if isinstance(getattr(child, "tag", None), str)]
        if len(children) != 1:
            break
        current = deepcopy(children[0])
    return current


def _strip_fragment_top_level_xmlns(fragment_text: str) -> str:
    text = str(fragment_text or "").strip()
    if not text.startswith("<"):
        return text
    text = re.sub(r'\s+xmlns(?::[A-Za-z_][\w.\-]*)?="[^"]*"', "", text, count=2)
    return text


def _node_has_text_desc(node) -> bool:
    for elem in node.iter():
        if not isinstance(getattr(elem, "tag", None), str):
            continue
        if qname_local(elem).lower() in {"text", "tspan"}:
            return True
    return False


def _node_has_image_desc(node) -> bool:
    for elem in node.iter():
        if not isinstance(getattr(elem, "tag", None), str):
            continue
        if qname_local(elem).lower() == "image":
            return True
    return False


def _validate_fragment_role(node, expected_role: str) -> None:
    role = str(expected_role or "").strip().lower()
    if not role:
        return

    tag = qname_local(node).lower()
    has_text = _node_has_text_desc(node)
    has_image = _node_has_image_desc(node)

    if role == "text":
        if not has_text or has_image:
            raise ValueError(f"role/tag mismatch: expected text, got top-level <{tag}>")
        return

    if role == "simple_decor":
        if has_text or has_image:
            raise ValueError(f"role/tag mismatch: expected simple_decor, got top-level <{tag}>")
        return

    if role == "complex_decor":
        if not has_image:
            raise ValueError(f"role/tag mismatch: expected complex_decor, got top-level <{tag}>")


def _serialize_fragment_nodes(nodes: list, *, compact: bool = False) -> str:
    parts = []
    for node in nodes:
        _strip_debug_attrs_deep(node)
        parts.append(etree.tostring(node, encoding="unicode", pretty_print=not compact).strip())
    return "".join(parts) if compact else "\n".join(part for part in parts if part)


def _extract_svg_document(raw_text: str) -> str:
    text = _normalize_text(raw_text)
    matches = re.findall(r"<svg\b[\s\S]*?</svg>", text, flags=re.IGNORECASE)
    if matches:
        return max(matches, key=len).strip()
    start = text.lower().find("<svg")
    end = text.lower().rfind("</svg>")
    if start != -1 and end != -1 and end > start:
        return text[start : end + len("</svg>")].strip()
    return text


def _parse_svg_root(svg_text: str):
    svg_text = _extract_svg_document(svg_text)
    return etree.fromstring(svg_text.encode("utf-8"), parser=etree.XMLParser(huge_tree=True, recover=True))


def _svg_inner_to_fragment_text(raw_text: str, *, compact: bool = False, expected_role: str = "") -> str:
    text = _normalize_text(raw_text)
    if not text:
        raise ValueError("empty stage-2 output")

    svg_matches = re.findall(r"<svg\b[\s\S]*?</svg>", text, flags=re.IGNORECASE)
    wrapped = max(svg_matches, key=len).strip() if svg_matches else f'<svg xmlns="{SVG_NS}">{text}</svg>'

    try:
        root = etree.fromstring(wrapped.encode("utf-8"), parser=etree.XMLParser(huge_tree=True, recover=False))
    except Exception as exc:
        try:
            root = etree.fromstring(wrapped.encode("utf-8"), parser=etree.XMLParser(huge_tree=True, recover=True))
        except Exception:
            raise ValueError(f"invalid stage-2 SVG/XML output: {exc}") from exc

    children = [
        deepcopy(child)
        for child in list(root)
        if isinstance(getattr(child, "tag", None), str) and qname_local(child).lower() not in SKIP_TAGS
    ]
    if len(children) != 1:
        if str(expected_role or "").strip().lower() == "text" and children:
            for child in children:
                _strip_debug_attrs_deep(child)
                _validate_fragment_role(child, expected_role)
            return _strip_fragment_top_level_xmlns(
                _serialize_fragment_nodes(children, compact=compact)
            )
        role_hint = f" for role={expected_role}" if expected_role else ""
        raise ValueError(f"expected exactly one top-level node{role_hint}, got {len(children)}")

    node = children[0]
    _strip_debug_attrs_deep(node)
    node = _unwrap_trivial_top_level_group(node)
    _validate_fragment_role(node, expected_role)
    fragment_text = etree.tostring(node, encoding="unicode", pretty_print=not compact).strip()
    return _strip_fragment_top_level_xmlns(fragment_text)


def _top_level_nodes(svg_root) -> list:
    return [
        child
        for child in list(svg_root)
        if isinstance(getattr(child, "tag", None), str) and qname_local(child).lower() not in SKIP_TAGS
    ]


def _validate_stage1_skeleton(
    svg_root,
    *,
    canvas_size: tuple[int, int],
    text_fallback_w: float,
    text_fallback_h: float,
) -> dict:
    issues: list[str] = []
    nodes = _top_level_nodes(svg_root)
    if not nodes:
        issues.append("no top-level drawable nodes found in stage-1 skeleton")
        return {"valid": False, "issues": issues}

    node_infos: list[dict] = []
    for idx, node in enumerate(nodes):
        role = _detect_role(node)
        bbox = _raw_bbox_from_stage1_node(
            node,
            canvas_size=canvas_size,
            text_fallback_w=text_fallback_w,
            text_fallback_h=text_fallback_h,
        )
        if _bbox_outside_canvas(bbox, canvas_size):
            if role == "simple_decor" and _bbox_inside_canvas(bbox, canvas_size):
                bbox = _clamp_bbox(bbox, canvas_size)
            else:
                issues.append(f"node {idx:03d} {role} bbox is outside canvas: {format_bbox(bbox)}")
                continue
        if role == "simple_decor" and _bbox_inside_canvas(bbox, canvas_size):
            bbox = _clamp_bbox(bbox, canvas_size)
        if _bbox_outside_canvas(bbox, canvas_size):
            issues.append(f"node {idx:03d} {role} bbox is outside canvas: {format_bbox(bbox)}")
            continue
        node_infos.append({"index": idx, "role": role, "bbox": bbox})

    if len(nodes) > 96:
        issues.append(f"suspicious stage-1 skeleton: too many top-level nodes ({len(nodes)} > 96)")

    tiny_non_text_count = sum(1 for info in node_infos if _is_stage1_tiny_non_text_bbox(info["role"], info["bbox"]))
    if tiny_non_text_count >= 48 and tiny_non_text_count >= max(24, int(len(nodes) * 0.5)):
        issues.append(
            "suspicious stage-1 skeleton: too many tiny non-text nodes "
            f"({tiny_non_text_count}/{len(nodes)})"
        )

    tiny_run = _longest_stage1_fragmented_tiny_run(node_infos)
    if tiny_run >= 24:
        issues.append(f"suspicious stage-1 skeleton: fragmented tiny-node run detected (run={tiny_run})")

    overlap_issue_count = 0
    for i in range(len(node_infos)):
        left = node_infos[i]
        left_role = str(left["role"] or "").strip().lower()
        left_bbox = left["bbox"]
        for j in range(i + 1, len(node_infos)):
            right = node_infos[j]
            right_role = str(right["role"] or "").strip().lower()
            right_bbox = right["bbox"]
            overlap_ratio = _bbox_overlap_ratio(left_bbox, right_bbox)
            if overlap_ratio <= 0.0:
                continue

            text_info = None
            decor_info = None
            if left_role == "text" and right_role == "complex_decor":
                text_info, decor_info = left, right
            elif right_role == "text" and left_role == "complex_decor":
                text_info, decor_info = right, left
            if text_info is not None and decor_info is not None:
                text_area_ratio = _bbox_area_ratio(text_info["bbox"], canvas_size)
                decor_area_ratio = _bbox_area_ratio(decor_info["bbox"], canvas_size)
                if (
                    0.05 <= decor_area_ratio <= 0.55
                    and 0.50 <= overlap_ratio < 0.90
                    and text_area_ratio >= 0.035
                ):
                    issues.append(
                        "suspicious stage-1 skeleton: text bbox heavily overlaps a non-background complex_decor "
                        f"(text node {int(text_info['index']):03d}, complex_decor node {int(decor_info['index']):03d}, "
                        f"overlap={overlap_ratio:.3f})"
                    )
                    overlap_issue_count += 1
                    if overlap_issue_count >= 6:
                        break

            if left_role == "text" and right_role == "text" and overlap_ratio >= 0.35:
                issues.append(
                    "suspicious stage-1 skeleton: text bboxes heavily overlap "
                    f"(node {int(left['index']):03d} vs node {int(right['index']):03d}, overlap={overlap_ratio:.3f})"
                )
                overlap_issue_count += 1
                if overlap_issue_count >= 6:
                    break
        if overlap_issue_count >= 6:
            break

    return {"valid": not issues, "issues": issues}


def _canonicalize_stage1_skeleton(
    svg_root,
    *,
    canvas_size: tuple[int, int],
    text_fallback_w: float,
    text_fallback_h: float,
):
    canvas_w, canvas_h = [int(v) for v in canvas_size[:2]]
    root = etree.Element(f"{{{SVG_NS}}}svg", nsmap={None: SVG_NS})
    root.set("viewBox", f"0 0 {canvas_w} {canvas_h}")

    for idx, node in enumerate(_top_level_nodes(svg_root)):
        tag = qname_local(node).lower() or "rect"
        role = _detect_role(node)
        bbox = _raw_bbox_from_stage1_node(
            node,
            canvas_size=canvas_size,
            text_fallback_w=text_fallback_w,
            text_fallback_h=text_fallback_h,
        )
        placeholder = etree.Element(f"{{{SVG_NS}}}{tag}")
        placeholder.set("bbox", format_bbox(_clamp_bbox(bbox, canvas_size)))
        placeholder.set("data-role", role)
        placeholder.set("data-order", str(_extract_stage1_order(node, fallback_idx=idx)))
        if tag == "image":
            placeholder.set("href", "__IMAGE__")
        if str(node.get("data-target") or "").strip().lower() == "true":
            placeholder.set("data-target", "true")
        root.append(placeholder)
    return root


def _extract_stage1_order(node, *, fallback_idx: int) -> int:
    for attr_name in ("data-order", "data-flow-order", "order"):
        raw = str(node.get(attr_name) or "").strip()
        if not raw:
            continue
        try:
            return int(raw)
        except Exception:
            continue
    return int(fallback_idx)


def _build_target_skeleton_context(
    svg_root,
    target_index: int,
    *,
    target_bbox: list[float] | None = None,
) -> str:
    root_copy = deepcopy(svg_root)
    for idx, child in enumerate(_top_level_nodes(root_copy)):
        child.attrib.pop("data-target", None)
        if idx == target_index:
            child.set("data-target", "true")
            bbox = _parse_bbox_attr(child.get("bbox")) or _parse_bbox_attr(child.get("data-bbox")) or target_bbox
            if bbox:
                child.set("bbox", format_bbox(bbox))
    return etree.tostring(root_copy, encoding="unicode", pretty_print=False).strip()


def _build_stage2_prompt(
    *,
    case_id: str,
    canvas_size: tuple[int, int],
    role: str,
    tag: str,
    token_id: str,
    order: int,
    target_index: int,
    bbox: list[float],
    skeleton_context: str,
    stage2_input_mode: str,
) -> str:
    prompt_role = infer_stage2_prompt_role(
        role=role,
        target_bbox=bbox,
        canvas_size=canvas_size,
        tag=tag,
        token_id=token_id,
        order=order,
    )
    seg_target, _seg_target_reason = _resolve_inference_seg_target_flags(
        prompt_role=prompt_role,
        target_bbox=bbox,
        canvas_size=canvas_size,
        tag=tag,
        token_id=token_id,
        order=order,
    )
    return format_stage2_user_prompt(
        case_id=case_id,
        canvas_size=canvas_size,
        role=role,
        prompt_role=prompt_role,
        target_bbox=bbox,
        skeleton_context=skeleton_context,
        stage2_input_mode=stage2_input_mode,
        seg_target=seg_target,
        include_image_tokens=False,
    )


def _stage2_prompt_role_metadata(node, *, target_index: int) -> tuple[str, int]:
    tag = qname_local(node).lower() or "node"

    token_id = ""
    for attr_name in ("data-token-id", "id", "data-node-id"):
        value = str(node.get(attr_name) or "").strip()
        if value:
            token_id = value
            break
    if not token_id:
        token_id = f"{tag}_{target_index:04d}"

    raw_order = str(node.get("data-order") or "").strip()
    try:
        order = int(raw_order)
    except Exception:
        # Match training-time fallback semantics from sft_stage_utils._node_meta(),
        # which uses the one-based top-level index when explicit order is absent.
        order = int(target_index) + 1

    return token_id, order


def _build_svg_image_fragment(bbox: list[float], href: str) -> str:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    return (
        f'<image x="{format_num(x1)}" y="{format_num(y1)}" '
        f'width="{format_num(max(1.0, x2 - x1))}" height="{format_num(max(1.0, y2 - y1))}" '
        f'href="{href}"/>'
    )


def _bbox_from_crop_rect(
    crop_rect: tuple[int, int, int, int],
    *,
    image_size: tuple[int, int],
    svg_canvas_size: tuple[int, int],
) -> list[float]:
    image_w, image_h = [max(int(v), 1) for v in image_size]
    canvas_w, canvas_h = [max(float(v), 1.0) for v in svg_canvas_size]
    scale_x = float(image_w) / canvas_w
    scale_y = float(image_h) / canvas_h
    left, top, right, bottom = [float(v) for v in crop_rect]
    return _clamp_bbox(
        [left / scale_x, top / scale_y, right / scale_x, bottom / scale_y],
        (int(canvas_w), int(canvas_h)),
    )


def _padded_crop_bbox_in_svg(
    bbox: list[float],
    *,
    image_size: tuple[int, int],
    svg_canvas_size: tuple[int, int],
    pad: int,
) -> list[float]:
    crop_rect = _crop_rect_from_bbox(bbox, image_size, svg_canvas_size=svg_canvas_size, pad=pad)
    return _bbox_from_crop_rect(crop_rect, image_size=image_size, svg_canvas_size=svg_canvas_size)


def _get_image_href(elem) -> str:
    href = elem.get("href")
    if href:
        return str(href)
    href = elem.get(f"{{{XLINK_NS}}}href")
    return str(href) if href else ""


def _set_image_geometry(elem, bbox: list[float]) -> None:
    x1, y1, x2, y2 = [float(v) for v in bbox]
    elem.set("x", format_num(x1))
    elem.set("y", format_num(y1))
    elem.set("width", format_num(max(1.0, x2 - x1)))
    elem.set("height", format_num(max(1.0, y2 - y1)))


def _rewrite_fragment_image_geometry_by_href(fragment: str, *, href: str, bbox: list[float]) -> str:
    text = str(fragment or "").strip()
    target_href = str(href or "").strip()
    if not text or not target_href:
        return text

    wrapped = f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}">{text}</svg>'
    try:
        root = etree.fromstring(wrapped.encode("utf-8"), parser=HUGE_PARSER)
    except Exception:
        return text

    changed = False
    for elem in root.iter():
        if not isinstance(getattr(elem, "tag", None), str):
            continue
        if qname_local(elem).lower() != "image":
            continue
        if _get_image_href(elem) != target_href:
            continue
        _set_image_geometry(elem, bbox)
        changed = True

    if not changed:
        return text
    return "".join(etree.tostring(child, encoding="unicode") for child in root)


def _crop_rect_from_bbox(
    bbox: list[float],
    image_size: tuple[int, int],
    *,
    svg_canvas_size: tuple[int, int],
    pad: int,
) -> tuple[int, int, int, int]:
    width, height = image_size
    canvas_w = max(float(svg_canvas_size[0]), 1.0)
    canvas_h = max(float(svg_canvas_size[1]), 1.0)
    scale_x = float(width) / canvas_w
    scale_y = float(height) / canvas_h
    x1, y1, x2, y2 = [float(v) for v in bbox]
    x1 *= scale_x
    x2 *= scale_x
    y1 *= scale_y
    y2 *= scale_y
    left = max(0, min(width - 1, int(x1 - pad)))
    top = max(0, min(height - 1, int(y1 - pad)))
    right = max(left + 1, min(width, int(x2 + pad + 0.9999)))
    bottom = max(top + 1, min(height, int(y2 + pad + 0.9999)))
    return left, top, right, bottom


def _save_crop(
    image: Image.Image,
    bbox: list[float],
    out_path: Path,
    *,
    svg_canvas_size: tuple[int, int],
    pad: int,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop_rect = _crop_rect_from_bbox(bbox, image.size, svg_canvas_size=svg_canvas_size, pad=pad)
    image.crop(crop_rect).save(out_path)
    return out_path


def _load_model_bundle(
    *,
    model_path: str,
    lora_path: str,
    dtype: str,
    device_map: str,
    size: int,
    use_sam_head: bool,
    sam_model_path: str,
    seg_projector_hidden_size: int,
):
    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor
    except ImportError as exc:
        raise RuntimeError("Missing inference dependencies. Please install torch, peft, and transformers.") from exc

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    processor = AutoProcessor.from_pretrained(model_path)
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=dtype_map[dtype],
        device_map=device_map,
    )
    model = base_model
    if use_sam_head:
        llf_src = Path(__file__).resolve().parent.parent / "LLaMA-Factory" / "src"
        if llf_src.exists():
            llf_src_text = llf_src.resolve().as_posix()
            if llf_src_text not in sys.path:
                sys.path.insert(0, llf_src_text)

        from llamafactory.model.qwen_vl_with_sam import QwenVLWithSAM

        sam_model = AutoModel.from_pretrained(
            sam_model_path,
            torch_dtype="auto",
            low_cpu_mem_usage=True,
        )
        sam_args = SimpleNamespace(
            seg_projector_hidden_size=seg_projector_hidden_size or None,
            use_sam_head=True,
            seg_loss_weight=1.0,
            seg_bce_weight=2.0,
            seg_dice_weight=5.0,
            freeze_sam_prompt_encoder=True,
        )
        model = QwenVLWithSAM(base_model, sam_model, sam_args)
    if str(lora_path or "").strip():
        model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    if hasattr(processor, "image_processor"):
        processor.image_processor.max_pixels = size * size
        processor.image_processor.min_pixels = 32 * 32
    if not hasattr(processor, "apply_chat_template"):
        raise RuntimeError("AutoProcessor has no apply_chat_template; please upgrade transformers.")
    return model, processor


def _unload_model_bundle(model, processor) -> None:
    import torch

    del model
    del processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _decode_generated_text(processor, gen_ids) -> str:
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return processor.decode(gen_ids, skip_special_tokens=True).strip()


def _find_subsequence(source_ids: list[int], target_ids: list[int], *, reverse: bool = False) -> int:
    if not source_ids or not target_ids or len(target_ids) > len(source_ids):
        return -1

    if reverse:
        start_range = range(len(source_ids) - len(target_ids), -1, -1)
    else:
        start_range = range(0, len(source_ids) - len(target_ids) + 1)

    for start in start_range:
        if source_ids[start : start + len(target_ids)] == target_ids:
            return start
    return -1


def _contains_seg_mask_href(text: str) -> bool:
    return f'href="{SEG_MASK_PLACEHOLDER}"' in str(text or "")


def _extract_seg_tag_text(text: str) -> str:
    pattern = rf"<image\b[^>]*href\s*=\s*[\"']{re.escape(SEG_MASK_PLACEHOLDER)}[\"'][^>]*/>"
    match = re.search(pattern, str(text or ""), flags=re.IGNORECASE | re.DOTALL)
    return match.group(0).strip() if match else ""



def _resolve_svg_output_href(relative_path: str) -> str:
    return str(relative_path or "").lstrip("/")




def _locate_sam_head(model):
    pending = [model]
    seen = set()
    while pending:
        current = pending.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if all(hasattr(current, attr) for attr in ("seg_projector", "sam_prompt_encoder", "sam_mask_decoder")):
            return current
        for attr_name in ("base_model", "model", "module"):
            next_obj = getattr(current, attr_name, None)
            if next_obj is not None:
                pending.append(next_obj)
    return None


def _unwrap_trainable_module(module):
    # Keep inference consistent with training when PEFT wraps modules_to_save
    # in AuxiliaryTrainingWrapper / ModulesToSaveWrapper.
    if hasattr(module, "modules_to_save") and hasattr(module, "active_adapters"):
        active_adapters = getattr(module, "active_adapters", [])
        if isinstance(active_adapters, str):
            active_adapters = [active_adapters]
        if active_adapters:
            active_name = active_adapters[0]
            modules_to_save = getattr(module, "modules_to_save", None)
            if modules_to_save is not None and active_name in modules_to_save:
                return modules_to_save[active_name]

    if hasattr(module, "original_module"):
        return getattr(module, "original_module")

    return module


def _generate_details(model, processor, messages: list[dict], images: list[Image.Image], max_new_tokens: int) -> dict:
    import torch

    chat = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat], images=images, return_tensors="pt")
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            inputs[key] = value.to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
    )
    input_len = inputs["input_ids"].shape[-1]
    gen_ids = output_ids[0][input_len:]
    return {
        "text": _decode_generated_text(processor, gen_ids),
        "input_ids": inputs["input_ids"].detach().cpu(),
        "output_ids": output_ids.detach().cpu(),
        "generated_ids": gen_ids.detach().cpu(),
    }


def _generate(model, processor, messages: list[dict], images: list[Image.Image], max_new_tokens: int) -> str:
    return _generate_details(model, processor, messages, images, max_new_tokens)["text"]


def _forward_response_with_hidden_states(model, processor, messages: list[dict], images: list[Image.Image], response_text: str):
    import torch

    full_messages = list(messages) + [{"role": "assistant", "content": str(response_text or "")}]
    chat = processor.apply_chat_template(full_messages, tokenize=False, add_generation_prompt=False)
    inputs = processor(text=[chat], images=images, return_tensors="pt")
    for key, value in inputs.items():
        if isinstance(value, torch.Tensor):
            inputs[key] = value.to(model.device)
    outputs = model(**inputs, output_hidden_states=True, return_dict=True)
    return outputs, inputs


def _infer_seg_token_index(processor, full_input_ids, response_text: str) -> int:
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        return -1

    seg_text = _extract_seg_tag_text(response_text) or str(response_text or "")
    content_ids = tokenizer.encode(seg_text, add_special_tokens=False)
    if not content_ids:
        return -1

    if hasattr(full_input_ids, "detach"):
        source_ids = full_input_ids[0].detach().cpu().tolist()
    else:
        source_ids = list(full_input_ids[0])

    start = _find_subsequence(source_ids, content_ids, reverse=True)
    if start < 0:
        return -1
    return start + len(content_ids) - 1


def _extract_sam_image_embeddings(sam_bundle: dict, image_path: Path):
    import torch

    processor = sam_bundle["processor"]
    model = sam_bundle["model"]
    device = sam_bundle["device"]
    sam_backend = sam_bundle["sam_backend"]
    image_size = int(sam_bundle.get("image_size") or 1024)

    with Image.open(image_path) as image_source:
        image = image_source.convert("RGB")
        letterboxed_image, _ = apply_letterbox_to_image(image, target_size=image_size)
        inputs = processor(images=letterboxed_image, return_tensors="pt")

    inputs = move_to_device(inputs, device)
    with torch.no_grad():
        if sam_backend != "sam2":
            raise ValueError(f"Unsupported sam backend: {sam_backend}; open-source inference uses sam2")
        embeddings = run_sam2_image_encoder(model=model, pixel_values=inputs["pixel_values"])

    if not isinstance(embeddings, (list, tuple)) or len(embeddings) < 3:
        raise RuntimeError(f"Expected multiscale SAM image embeddings, got: {type(embeddings).__name__}")

    return embeddings[0], embeddings[1], embeddings[2]


def _restore_letterboxed_mask_logits_to_crop(
    square_mask_logits,
    *,
    crop_size: tuple[int, int],
):
    import torch
    import torch.nn.functional as F

    crop_w = max(1, int(crop_size[0]))
    crop_h = max(1, int(crop_size[1]))
    target_h = int(square_mask_logits.shape[-2])
    target_w = int(square_mask_logits.shape[-1])
    if target_h != target_w:
        raise RuntimeError(f"Expected square decoder mask logits, got {(target_h, target_w)}")

    meta = build_letterbox_metadata(crop_w, crop_h, target_h)
    resized_h, resized_w = [int(v) for v in meta["resized_size_hw"]]
    pad_top = int(meta["pad_top"])
    pad_left = int(meta["pad_left"])

    logits = square_mask_logits.to(dtype=torch.float32).view(1, 1, target_h, target_w)
    cropped_logits = logits[:, :, pad_top : pad_top + resized_h, pad_left : pad_left + resized_w]
    restored_logits = F.interpolate(
        cropped_logits,
        size=(crop_h, crop_w),
        mode="bilinear",
        align_corners=False,
    )
    return restored_logits[0, 0]


def _mask_coverage(mask: Image.Image) -> float:
    binary = mask.convert("L").point(lambda v: 255 if v > 0 else 0)
    width, height = binary.size
    total = max(1, int(width) * int(height))
    hist = binary.histogram()
    white = int(sum(hist[1:])) if hist else 0
    return float(white) / float(total)


def _mask_boundary_white_ratio(mask: Image.Image) -> float:
    binary = mask.convert("L").point(lambda v: 255 if v > 0 else 0)
    width, height = binary.size
    if width <= 0 or height <= 0:
        return 0.0
    px = binary.load()
    boundary = []
    for x in range(width):
        boundary.append(px[x, 0])
        boundary.append(px[x, height - 1])
    for y in range(height):
        boundary.append(px[0, y])
        boundary.append(px[width - 1, y])
    if not boundary:
        return 0.0
    return float(sum(1 for v in boundary if v > 0)) / float(len(boundary))


def _mask_center_white_ratio(mask: Image.Image) -> float:
    binary = mask.convert("L").point(lambda v: 255 if v > 0 else 0)
    width, height = binary.size
    if width <= 0 or height <= 0:
        return 0.0
    center_w = max(1, int(round(float(width) * 0.40)))
    center_h = max(1, int(round(float(height) * 0.40)))
    x1 = max(0, (width - center_w) // 2)
    y1 = max(0, (height - center_h) // 2)
    center = binary.crop((x1, y1, x1 + center_w, y1 + center_h))
    return _mask_coverage(center)


def _bbox_area_ratio(target_bbox: list[float], canvas_size: tuple[int, int]) -> float:
    canvas_w = max(1.0, float(canvas_size[0]))
    canvas_h = max(1.0, float(canvas_size[1]))
    x1, y1, x2, y2 = [float(v) for v in list(target_bbox or [0, 0, 0, 0])[:4]]
    area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    return float(area) / float(canvas_w * canvas_h)


def _bbox_intersection_area(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = _sorted_bbox(a)
    bx1, by1, bx2, by2 = _sorted_bbox(b)
    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _later_overlap_ratio(target_bbox: list[float], later_bboxes: list[list[float]]) -> float:
    x1, y1, x2, y2 = _sorted_bbox(target_bbox)
    target_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if target_area <= 0.0:
        return 0.0
    overlap_area = 0.0
    for bbox in later_bboxes or []:
        overlap_area += _bbox_intersection_area(target_bbox, bbox)
    return max(0.0, min(1.0, overlap_area / target_area))


def _count_later_boxes_inside(target_bbox: list[float], later_bboxes: list[list[float]]) -> int:
    x1, y1, x2, y2 = _sorted_bbox(target_bbox)
    count = 0
    for bbox in later_bboxes or []:
        bx1, by1, bx2, by2 = _sorted_bbox(bbox)
        cx = (bx1 + bx2) * 0.5
        cy = (by1 + by2) * 0.5
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            count += 1
    return count


def _count_touched_edges(target_bbox: list[float], canvas_size: tuple[int, int], *, tol: float = 1.0) -> int:
    x1, y1, x2, y2 = [float(v) for v in list(target_bbox or [0, 0, 0, 0])[:4]]
    canvas_w = float(canvas_size[0])
    canvas_h = float(canvas_size[1])
    touches = 0
    if x1 <= float(tol):
        touches += 1
    if y1 <= float(tol):
        touches += 1
    if x2 >= canvas_w - float(tol):
        touches += 1
    if y2 >= canvas_h - float(tol):
        touches += 1
    return touches


def _classify_seg_mask_semantics(
    *,
    mask: Image.Image,
    target_bbox: list[float],
    canvas_size: tuple[int, int],
) -> tuple[str, dict[str, float | int | bool | str]]:
    white_ratio = _mask_coverage(mask)
    boundary_white_ratio = _mask_boundary_white_ratio(mask)
    center_white_ratio = _mask_center_white_ratio(mask)
    area_ratio = _bbox_area_ratio(target_bbox, canvas_size)
    edge_touch_count = _count_touched_edges(target_bbox, canvas_size)

    is_background_visible_mask = bool(
        area_ratio >= 0.40
        and edge_touch_count >= 2
        and boundary_white_ratio >= 0.85
        and white_ratio >= 0.15
        and white_ratio < 0.995
    )
    semantics = "background_visible_mask" if is_background_visible_mask else "foreground_alpha_mask"
    return semantics, {
        "mask_white_ratio": float(white_ratio),
        "mask_boundary_white_ratio": float(boundary_white_ratio),
        "mask_center_white_ratio": float(center_white_ratio),
        "target_bbox_area_ratio": float(area_ratio),
        "target_edge_touch_count": int(edge_touch_count),
        "background_visible_mask": bool(is_background_visible_mask),
    }


def _build_soft_foreground_alpha(
    pred_probs,
    *,
    mask_threshold: float,
) -> Image.Image:
    import numpy as np

    probs_np = pred_probs.detach().cpu().numpy().astype("float32")
    probs_np = np.clip(probs_np, 0.0, 1.0)
    low_cut = max(0.01, min(0.20, float(mask_threshold) * 0.35))
    alpha_np = np.clip((probs_np - low_cut) / max(1.0e-6, 1.0 - low_cut), 0.0, 1.0)
    alpha_image = Image.fromarray(np.uint8(alpha_np * 255.0), mode="L")
    return alpha_image.filter(ImageFilter.GaussianBlur(radius=1.0))


def _inpaint_holes_from_visible_mask(
    crop_rgb: Image.Image,
    visible_mask: Image.Image,
) -> tuple[Image.Image, Image.Image, dict[str, float | str]]:
    import cv2
    import numpy as np

    visible_binary = visible_mask.convert("L").point(lambda v: 255 if v > 0 else 0)
    hole_mask = ImageOps.invert(visible_binary)
    hole_mask_np = np.array(hole_mask, dtype="uint8")
    kernel_size = 3
    kernel = np.ones((kernel_size, kernel_size), dtype="uint8")
    hole_mask_np = cv2.dilate(hole_mask_np, kernel, iterations=1)

    rgb = np.array(crop_rgb.convert("RGB"), dtype="uint8")
    radius = max(3, min(9, int(round(min(crop_rgb.size) * 0.02))))
    inpainted = cv2.inpaint(rgb, hole_mask_np, float(radius), cv2.INPAINT_TELEA)
    result = Image.fromarray(inpainted).convert("RGBA")
    result.putalpha(255)
    return result, Image.fromarray(hole_mask_np, mode="L"), {
        "seg_hole_mask_coverage": float((hole_mask_np > 0).mean()),
        "seg_inpaint_radius": float(radius),
        "seg_inpaint_backend": "opencv_telea",
    }


def _inpaint_crop_occlusions(
    crop_rgb: Image.Image,
    occlusion_mask: Image.Image,
) -> tuple[Image.Image, dict[str, float | int | str]]:
    binary_mask = occlusion_mask.convert("L").point(lambda v: 255 if v > 0 else 0)
    binary_mask = dilate_binary_mask(binary_mask, kernel_size=10, iterations=1)
    try:
        import cv2
        import numpy as np

        rgb = np.array(crop_rgb.convert("RGB"), dtype="uint8")
        mask_np = np.array(binary_mask, dtype="uint8")
        known_np = (mask_np == 0).astype("float32")

        sigma = max(8.0, min(40.0, float(min(crop_rgb.size)) * 0.06))
        denom = cv2.GaussianBlur(known_np, (0, 0), sigmaX=sigma, sigmaY=sigma)
        denom = np.maximum(denom, 1.0e-6)
        propagated = np.empty_like(rgb, dtype="float32")
        rgb_float = rgb.astype("float32")
        for channel_idx in range(3):
            numer = cv2.GaussianBlur(
                rgb_float[:, :, channel_idx] * known_np,
                (0, 0),
                sigmaX=sigma,
                sigmaY=sigma,
            )
            propagated[:, :, channel_idx] = numer / denom

        radius = max(3, min(9, int(round(min(crop_rgb.size) * 0.02))))
        telea = cv2.inpaint(rgb, mask_np, float(radius), cv2.INPAINT_TELEA).astype("float32")
        blend_selector = np.clip((denom * 8.0)[:, :, None], 0.0, 1.0)
        filled = propagated * blend_selector + telea * (1.0 - blend_selector)
        result_np = np.where((mask_np > 0)[:, :, None], filled, rgb_float)
        result_np = np.clip(result_np, 0.0, 255.0).astype("uint8")
        return Image.fromarray(result_np).convert("RGB"), {
            "seg_inpaint_backend": "local_color_propagation+opencv_telea",
            "seg_inpaint_radius": int(radius),
            "seg_inpaint_sigma": float(round(sigma, 2)),
        }
    except Exception:
        inverse_mask = ImageOps.invert(binary_mask)
        fill = Image.new("RGB", crop_rgb.size, (0, 0, 0))
        try:
            from PIL import ImageStat

            stat = ImageStat.Stat(crop_rgb.convert("RGB"), inverse_mask)
            fill_color = tuple(int(round(v)) for v in stat.mean[:3])
            fill = Image.new("RGB", crop_rgb.size, fill_color)
        except Exception:
            fill_color = (0, 0, 0)
        soft_mask = binary_mask.filter(ImageFilter.GaussianBlur(radius=3))
        return Image.composite(fill, crop_rgb.convert("RGB"), soft_mask).convert("RGB"), {
            "seg_inpaint_backend": "mean_fill",
            "seg_inpaint_fill_color": list(fill_color),
        }


def _render_later_bbox_occlusion_mask_for_crop(
    *,
    crop_bbox: list[float],
    later_bboxes: list[list[float]],
    crop_size: tuple[int, int],
) -> Image.Image:
    crop_w, crop_h = [max(1, int(v)) for v in crop_size]
    cx1, cy1, cx2, cy2 = _sorted_bbox(crop_bbox)
    svg_w = max(1.0e-6, float(cx2 - cx1))
    svg_h = max(1.0e-6, float(cy2 - cy1))
    sx = float(crop_w) / svg_w
    sy = float(crop_h) / svg_h

    mask = Image.new("L", (crop_w, crop_h), 0)
    draw = ImageDraw.Draw(mask)
    for bbox in later_bboxes or []:
        lx1, ly1, lx2, ly2 = _sorted_bbox(bbox)
        ix1 = max(cx1, lx1)
        iy1 = max(cy1, ly1)
        ix2 = min(cx2, lx2)
        iy2 = min(cy2, ly2)
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        px1 = max(0, min(crop_w - 1, int((ix1 - cx1) * sx)))
        py1 = max(0, min(crop_h - 1, int((iy1 - cy1) * sy)))
        px2 = max(px1 + 1, min(crop_w, int((ix2 - cx1) * sx + 0.9999)))
        py2 = max(py1 + 1, min(crop_h, int((iy2 - cy1) * sy + 0.9999)))
        draw.rectangle([px1, py1, max(px1, px2 - 1), max(py1, py2 - 1)], fill=255)
    return mask


def _bbox_matches_canvas_size(target_bbox: list[float], canvas_size: tuple[int, int], *, tol: float = 1.0) -> bool:
    x1, y1, x2, y2 = [float(v) for v in list(target_bbox or [0, 0, 0, 0])[:4]]
    canvas_w = float(canvas_size[0])
    canvas_h = float(canvas_size[1])
    return (
        x1 <= float(tol)
        and y1 <= float(tol)
        and x2 >= canvas_w - float(tol)
        and y2 >= canvas_h - float(tol)
    )


def _resolve_inference_seg_target_flags(
    *,
    prompt_role: str,
    target_bbox: list[float] | list[int],
    canvas_size: tuple[int, int] | list[int],
    tag: str = "",
    token_id: str = "",
    order: int | None = None,
) -> tuple[bool, str]:
    seg_target, reason = _resolve_seg_target_flags(
        prompt_role=prompt_role,
        target_bbox=target_bbox,
        canvas_size=canvas_size,
        tag=tag,
        token_id=token_id,
        order=order,
        step_slot_json=None,
    )
    is_complex_image = (
        str(prompt_role or "").strip().lower() == "complex_decor"
        and str(tag or "").strip().lower() == "image"
    )
    if is_complex_image:
        try:
            order_value = int(order) if order is not None else None
        except Exception:
            order_value = None
        if (order_value is None or order_value <= 1) and _bbox_matches_canvas_size(
            list(target_bbox),
            tuple(canvas_size),
            tol=1.0,
        ):
            return False, "background_excluded_full_canvas"
        if order_value is not None and order_value <= 1 and _bbox_area_ratio(
            list(target_bbox),
            tuple(canvas_size),
        ) >= 0.60:
            return False, "background_excluded_large_early_image"
    return bool(seg_target), str(reason)


def _should_force_modal_background_branch(
    *,
    target_bbox: list[float],
    canvas_size: tuple[int, int],
    later_bboxes: list[list[float]],
) -> bool:
    if not later_bboxes:
        return False
    if _bbox_matches_canvas_size(target_bbox, canvas_size, tol=1.0):
        return True

    area_ratio = _bbox_area_ratio(target_bbox, canvas_size)
    overlap_ratio = _later_overlap_ratio(target_bbox, later_bboxes)
    inside_count = _count_later_boxes_inside(target_bbox, later_bboxes)

    return bool(
        area_ratio >= 0.18
        and overlap_ratio >= 0.08
        and inside_count >= 2
    )

def _render_text_bbox_occlusion_mask(
    *,
    text_bboxes: list[list[float]],
    source_image_size: tuple[int, int],
    svg_canvas_size: tuple[int, int],
) -> Image.Image:
    mask = Image.new("L", source_image_size, 0)
    if not text_bboxes:
        return mask

    draw = ImageDraw.Draw(mask)
    image_w = max(1, int(source_image_size[0]))
    image_h = max(1, int(source_image_size[1]))
    for bbox in text_bboxes:
        rect = svg_bbox_to_image_rect(
            bbox,
            image_size=source_image_size,
            svg_canvas_size=svg_canvas_size,
            pad=0,
        )
        x1, y1, x2, y2 = [int(v) for v in rect]
        width = max(1, x2 - x1)
        height = max(1, y2 - y1)
        pad_x = max(2, min(24, int(round(float(width) * 0.12))))
        pad_y = max(2, min(28, int(round(float(height) * 0.28))))
        rx1 = max(0, x1 - pad_x)
        ry1 = max(0, y1 - pad_y)
        rx2 = min(image_w, x2 + pad_x)
        ry2 = min(image_h, y2 + pad_y)
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        draw.rectangle(
            [
                int(rx1),
                int(ry1),
                max(int(rx1), int(rx2) - 1),
                max(int(ry1), int(ry2) - 1),
            ],
            fill=255,
        )
    return mask

def _render_later_svg_occlusion_mask(
    *,
    later_fragments: list[str],
    later_text_bboxes: list[list[float]],
    target_bbox: list[float],
    source_image_size: tuple[int, int],
    svg_canvas_size: tuple[int, int],
    font_family_cache: dict[str, list[dict]] | None = None,
) -> tuple[Image.Image, Image.Image, Image.Image, str]:
    from raster_aux import png_bytes_to_rgba, render_svg_to_png_bytes, rgba_to_binary_mask

    full_mask = Image.new("L", source_image_size, 0)
    if later_fragments:
        later_svg = _merge_fragments(svg_canvas_size, later_fragments)
        later_font_specs = _collect_preview_font_specs(
            later_svg,
            font_family_cache=font_family_cache,
        )
        rgba = png_bytes_to_rgba(
            render_svg_to_png_bytes(
                later_svg,
                int(source_image_size[0]),
                int(source_image_size[1]),
                font_files=None,
                font_specs=later_font_specs,
            )
        )
        full_mask = rgba_to_binary_mask(rgba, thr=1).convert("L")
    else:
        later_svg = _merge_fragments(svg_canvas_size, [])

    if later_text_bboxes:
        text_bbox_mask = _render_text_bbox_occlusion_mask(
            text_bboxes=later_text_bboxes,
            source_image_size=source_image_size,
            svg_canvas_size=svg_canvas_size,
        )
        full_mask = ImageChops.lighter(full_mask, text_bbox_mask)

    target_rect = svg_bbox_to_image_rect(
        target_bbox,
        image_size=source_image_size,
        svg_canvas_size=svg_canvas_size,
        pad=0,
    )
    crop_occlusion_mask = full_mask.crop(target_rect).convert("L").point(lambda v: 255 if v > 0 else 0)
    crop_visible_mask = ImageOps.invert(crop_occlusion_mask)
    return full_mask, crop_occlusion_mask, crop_visible_mask, later_svg


def _run_deferred_modal_background_inpaint_branch(
    *,
    source_image: Image.Image,
    target_bbox: list[float],
    later_bboxes: list[list[float]],
    later_fragments: list[str],
    later_text_bboxes: list[list[float]],
    svg_canvas_size: tuple[int, int],
    order: int,
    image_slot: int,
    idx: int,
    node_out_dir: Path,
    node_stub: str,
    assets_dir: Path,
    asset_base_url: str,
    work_dir: Path,
    asset_name: str | None = None,
    font_family_cache: dict[str, list[dict]] | None = None,
) -> dict:
    full_occlusion_mask, occlusion_mask, visible_mask, later_svg = _render_later_svg_occlusion_mask(
        later_fragments=later_fragments,
        later_text_bboxes=later_text_bboxes,
        target_bbox=target_bbox,
        source_image_size=source_image.size,
        svg_canvas_size=svg_canvas_size,
        font_family_cache=font_family_cache,
    )
    full_occlusion_mask_path = node_out_dir / "mask_later_fragments_full.png"
    full_occlusion_mask.save(full_occlusion_mask_path)
    mask_path = node_out_dir / "mask_modal_visible.png"
    visible_mask.save(mask_path)
    occlusion_mask_path = node_out_dir / "mask_modal_occlusion.png"
    occlusion_mask.save(occlusion_mask_path)
    later_svg_path = node_out_dir / "later_fragments_for_mask.svg"
    later_svg_path.write_text(later_svg, encoding="utf-8")

    result = build_image_asset_with_explicit_mask(
        source_image=source_image,
        svg_canvas_size=svg_canvas_size,
        target_bbox=target_bbox,
        order=order,
        image_slot=int(image_slot or 0),
        idx=idx,
        later_bboxes=later_bboxes,
        visible_mask=visible_mask,
        assets_dir=assets_dir,
        asset_base_url=asset_base_url,
        work_dir=work_dir,
        asset_name=asset_name or f"{node_stub}_rgba.png",
    )

    target_rect = svg_bbox_to_image_rect(
        target_bbox,
        image_size=source_image.size,
        svg_canvas_size=svg_canvas_size,
        pad=0,
    )
    crop_rgb = source_image.crop(target_rect).convert("RGB")
    inpainted_rgb, inpaint_meta = _inpaint_crop_occlusions(crop_rgb, occlusion_mask)
    inpainted_rgb.save(result.asset_path, format="PNG")
    result.mode = "local_background_inpaint"
    result.reason = "later_svg_occlusion"

    return {
        "seg_token_index": None,
        "mask_path": mask_path.resolve().as_posix(),
        "asset_rgba_path": result.asset_path.resolve().as_posix(),
        "asset_path": result.asset_path.resolve().as_posix(),
        "asset_url": result.asset_url,
        "mask_semantics": "background_visible_mask",
        "meta": {
            "background_visible_mask": True,
            "forced_modal_background_branch": True,
            "mask_status": "modal_visible_mask_from_later_svg",
            "mask_source_reason": "later_svg_render_alpha",
            "modal_visible_mask_source": "later_svg_render_alpha",
            "later_bbox_count": int(len(later_bboxes)),
            "later_fragment_count": int(len(later_fragments)),
            "later_text_bbox_count": int(len(later_text_bboxes)),
            "later_fragments_svg_path": later_svg_path.resolve().as_posix(),
            "mask_later_fragments_full_path": full_occlusion_mask_path.resolve().as_posix(),
            "mask_modal_occlusion_path": occlusion_mask_path.resolve().as_posix(),
            "image_branch_mode": str(result.mode),
            "image_branch_reason": str(result.reason or ""),
            "background_inpaint_applied": True,
            "target_bbox_area_ratio": float(_bbox_area_ratio(target_bbox, svg_canvas_size)),
            "target_edge_touch_count": int(_count_touched_edges(target_bbox, svg_canvas_size)),
            **inpaint_meta,
        },
    }


def _run_segmentation_inference(
    *,
    model,
    processor,
    sam_bundle: dict,
    messages: list[dict],
    images: list[Image.Image],
    response_text: str,
    crop_path: Path,
    node_out_dir: Path,
    node_stub: str,
    assets_dir: Path,
    asset_base_url: str,
    mask_threshold: float,
    target_bbox: list[float],
    crop_bbox: list[float] | None,
    later_bboxes: list[list[float]],
    canvas_size: tuple[int, int],
    order: int,
    image_inpaint_ioa_threshold: float,
    image_inpaint_max_order: int,
) -> dict:
    import torch

    sam_head = _locate_sam_head(model)
    if sam_head is None:
        raise RuntimeError("Current model does not expose seg_projector / sam_mask_decoder.")

    forward_outputs, forward_inputs = _forward_response_with_hidden_states(
        model=model,
        processor=processor,
        messages=messages,
        images=images,
        response_text=response_text,
    )
    seg_token_index = _infer_seg_token_index(processor, forward_inputs["input_ids"], response_text)
    if seg_token_index < 0:
        raise RuntimeError("Failed to locate the SEG_MASK token span in the generated response.")

    hidden_states = forward_outputs["hidden_states"][-1]
    seg_hidden = hidden_states[:, seg_token_index, :]

    projector_module = _unwrap_trainable_module(sam_head.seg_projector)
    decoder_module = _unwrap_trainable_module(sam_head.sam_mask_decoder)

    projector_param = next(projector_module.parameters())
    decoder_param = next(decoder_module.parameters())
    projector_device = projector_param.device
    projector_dtype = projector_param.dtype
    decoder_device = decoder_param.device
    decoder_dtype = decoder_param.dtype

    sparse_prompt_embeddings = projector_module(
        seg_hidden.to(device=projector_device, dtype=projector_dtype)
    )
    sparse_prompt_embeddings = sparse_prompt_embeddings.to(device=decoder_device, dtype=decoder_dtype)
    sparse_prompt_embeddings = sparse_prompt_embeddings.unsqueeze(1).unsqueeze(1)

    sam_feat_0, sam_feat_1, sam_feat_2 = _extract_sam_image_embeddings(sam_bundle, crop_path)
    image_embeddings = sam_feat_2.to(device=decoder_device, dtype=decoder_dtype)
    high_resolution_features = [
        sam_feat_0.to(device=decoder_device, dtype=decoder_dtype),
        sam_feat_1.to(device=decoder_device, dtype=decoder_dtype),
    ]

    dense_prompt_embeddings = sam_head.sam_prompt_encoder.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(
        1,
        -1,
        sam_head.sam_prompt_encoder.image_embedding_size[0],
        sam_head.sam_prompt_encoder.image_embedding_size[1],
    )
    dense_prompt_embeddings = dense_prompt_embeddings.to(device=decoder_device, dtype=decoder_dtype)
    image_positional_embeddings = sam_head._get_image_wide_positional_embeddings(
        batch_size=1,
        device=decoder_device,
        dtype=decoder_dtype,
    )

    with torch.no_grad():
        low_res_masks, _, _, _ = decoder_module(
            image_embeddings=image_embeddings,
            image_positional_embeddings=image_positional_embeddings,
            sparse_prompt_embeddings=sparse_prompt_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            multimask_output=False,
            high_resolution_features=high_resolution_features,
        )

    with Image.open(crop_path) as crop_source:
        crop_rgba = crop_source.convert("RGBA")
    crop_w, crop_h = crop_rgba.size
    pred_mask_logits = low_res_masks[:, 0, 0].to(dtype=torch.float32)
    restored_mask_logits = _restore_letterboxed_mask_logits_to_crop(
        pred_mask_logits[0],
        crop_size=(crop_w, crop_h),
    )
    pred_probs = restored_mask_logits.sigmoid().detach().cpu().clamp(0.0, 1.0)
    pred_mask = (pred_probs >= float(mask_threshold)).to(dtype=torch.uint8).numpy() * 255
    mask_image = Image.fromarray(pred_mask).convert("L")

    legacy_mask_semantics, seg_meta = _classify_seg_mask_semantics(
        mask=mask_image,
        target_bbox=target_bbox,
        canvas_size=canvas_size,
    )
    mask_semantics = "foreground_alpha_mask"
    seg_meta["legacy_mask_semantics_classifier"] = str(legacy_mask_semantics)
    seg_meta["foreground_only_mask_policy"] = True
    seg_meta["foreground_alpha_mode"] = "soft_probability_alpha"
    seg_meta["foreground_alpha_blur_radius"] = 1.0
    alpha_mask_image = _build_soft_foreground_alpha(
        pred_probs,
        mask_threshold=float(mask_threshold),
    )
    mask_path = node_out_dir / "mask_sam.png"
    alpha_mask_image.save(mask_path)

    asset_rgba_path = node_out_dir / "asset_rgba.png"
    hole_mask_path = None
    later_ioa = compute_ioa_with_later_union(target_bbox, later_bboxes)
    seg_meta["later_bbox_ioa"] = float(later_ioa)
    max_order_ok = int(image_inpaint_max_order) < 0 or int(order) <= int(image_inpaint_max_order)
    crop_bbox_for_mask = list(crop_bbox or target_bbox)
    should_inpaint_crop = bool(
        max_order_ok
        and float(later_ioa) >= float(image_inpaint_ioa_threshold)
        and later_bboxes
    )
    if should_inpaint_crop:
        occlusion_mask = _render_later_bbox_occlusion_mask_for_crop(
            crop_bbox=crop_bbox_for_mask,
            later_bboxes=later_bboxes,
            crop_size=crop_rgba.size,
        )
        if occlusion_mask.getbbox() is not None:
            occlusion_mask_path = node_out_dir / "mask_later_bbox_occlusion.png"
            occlusion_mask.save(occlusion_mask_path)
            inpainted_rgb, inpaint_meta = _inpaint_crop_occlusions(
                crop_rgba.convert("RGB"),
                occlusion_mask,
            )
            crop_rgba = inpainted_rgb.convert("RGBA")
            seg_meta.update(inpaint_meta)
            seg_meta["seg_inpaint_applied"] = True
            seg_meta["seg_inpaint_reason"] = "later_bbox_ioa_threshold"
            seg_meta["seg_inpaint_occlusion_mask_path"] = occlusion_mask_path.resolve().as_posix()
        else:
            seg_meta["seg_inpaint_applied"] = False
            seg_meta["seg_inpaint_skip_reason"] = "empty_later_bbox_occlusion_mask"
    else:
        seg_meta["seg_inpaint_applied"] = False
        if not max_order_ok:
            seg_meta["seg_inpaint_skip_reason"] = "order_above_image_inpaint_max_order"
        elif float(later_ioa) < float(image_inpaint_ioa_threshold):
            seg_meta["seg_inpaint_skip_reason"] = "later_bbox_ioa_below_threshold"
        else:
            seg_meta["seg_inpaint_skip_reason"] = "no_later_bboxes"
    crop_rgba.putalpha(alpha_mask_image)
    crop_rgba.save(asset_rgba_path)

    asset_name = f"{node_stub}_rgba.png"
    asset_path = assets_dir / asset_name
    crop_rgba.save(asset_path)

    relative_asset_path = f"assets/{asset_name}"
    return {
        "seg_token_index": int(seg_token_index),
        "mask_path": mask_path.resolve().as_posix(),
        "asset_rgba_path": asset_rgba_path.resolve().as_posix(),
        "asset_path": asset_path.resolve().as_posix(),
        "asset_url": _resolve_svg_output_href(relative_asset_path),
        "mask_semantics": mask_semantics,
        "meta": seg_meta,
        "hole_mask_path": hole_mask_path.resolve().as_posix() if hole_mask_path is not None else "",
    }


def _build_stage1_prompt(*, canvas_size: tuple[int, int]) -> str:
    return format_stage1_user_prompt(canvas_size, include_image_tokens=False)


def _build_stage1_retry_prompt(*, canvas_size: tuple[int, int], failure_reasons: list[str]) -> str:
    canvas_w, canvas_h = [int(v) for v in list(canvas_size)[:2]]
    reasons = "\n".join(f"- {reason}" for reason in (failure_reasons or [])[:6])
    return (
        f"{_build_stage1_prompt(canvas_size=canvas_size)}\n\n"
        "The previous skeleton attempt was invalid. Regenerate the entire skeleton from scratch and fix these issues:\n"
        f"{reasons}\n"
        "Hard constraints for the new attempt:\n"
        f"- Every bbox must stay fully inside the {canvas_w}x{canvas_h} canvas.\n"
        "- Do not fragment one visual object into dozens of tiny adjacent nodes.\n"
        "- Merge repeated separators, dot-runs, borders, and decorative strips into one node when they belong to one object.\n"
        "- Do not emit long runs of tiny <path> boxes to approximate texture or decoration.\n"
        "- Do not let text bboxes heavily overlap non-background images or complex illustrations.\n"
        "- Keep separate text blocks from heavily overlapping each other.\n"
        "- Output one complete valid <svg>...</svg> document only."
    ).strip()


def _write_stage1_failure_artifacts(
    out_dir: Path,
    *,
    stage1_raw: str,
    stage1_attempt_log: list[dict],
) -> None:
    if str(stage1_raw or "").strip():
        (out_dir / "stage1_raw.txt").write_text(stage1_raw, encoding="utf-8")
    if stage1_attempt_log:
        (out_dir / "stage1_validation.json").write_text(
            json.dumps(stage1_attempt_log, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _messages_stage1(image: Image.Image, *, prompt: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT_STAGE1},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        },
    ]


def _messages_stage2(images: list[Image.Image], prompt: str) -> list[dict]:
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": SYSTEM_PROMPT_STAGE2},
        {
            "role": "user",
            "content": content,
        },
    ]


def _merge_fragments(canvas_size: tuple[int, int], fragments: list[str]) -> str:
    canvas_w, canvas_h = canvas_size
    root = etree.Element(f"{{{SVG_NS}}}svg", nsmap={None: SVG_NS})
    root.set("width", str(canvas_w))
    root.set("height", str(canvas_h))
    root.set("viewBox", f"0 0 {canvas_w} {canvas_h}")

    for fragment in fragments:
        if not str(fragment or "").strip():
            continue
        wrapped = f'<svg xmlns="{SVG_NS}">{fragment}</svg>'
        parsed = etree.fromstring(wrapped.encode("utf-8"), parser=etree.XMLParser(huge_tree=True, recover=True))
        for child in list(parsed):
            if not isinstance(getattr(child, "tag", None), str):
                continue
            if qname_local(child).lower() in SKIP_TAGS:
                continue
            root.append(deepcopy(child))
    return serialize_svg_root(root, pretty_print=True)



def _load_font_family_cache(cache_path: Path) -> dict[str, list[dict]]:
    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError(f"failed to load font metadata cache: {cache_path}") from exc
    font_families = payload.get("font_families")
    if not isinstance(font_families, dict):
        raise RuntimeError(f"invalid font metadata cache format: {cache_path}")
    return font_families


def _dedupe_preview_font_roots(paths: list[Path]) -> list[Path]:
    deduped: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        try:
            resolved = path.resolve()
        except Exception:
            resolved = path
        key = str(resolved)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(resolved)
    return deduped


def _collect_preview_font_search_roots(args) -> list[Path]:
    candidates = [args.font_cn_dir, args.font_com_dir, *(list(args.font_dir or []))]
    roots: list[Path] = []
    for raw_path in candidates:
        path_text = str(raw_path or "").strip()
        if not path_text:
            continue
        path = Path(path_text).expanduser()
        if path.exists() and path.is_dir():
            roots.append(path)
        else:
            print(f"[WARN] preview font search root missing/unreadable: {path}")
    roots = _dedupe_preview_font_roots(roots)
    if roots:
        print("[INFO] preview font search roots:")
        for root in roots:
            print(f"[INFO]   - {root}")
    else:
        print("[WARN] no preview font search roots configured; stale font cache paths cannot be remapped.")
    return roots


def _build_preview_font_basename_index(font_search_roots: list[Path]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = {}
    for root in font_search_roots:
        try:
            font_paths = get_all_fonts(root)
        except Exception as exc:
            print(f"[WARN] failed to scan preview font root {root}: {exc}")
            continue
        for font_path in font_paths:
            key = font_path.name.lower()
            index.setdefault(key, []).append(str(font_path))
    print(
        "[INFO] preview font basename index built: "
        f"roots={len(font_search_roots)} unique_names={len(index)}"
    )
    return index


def _is_preview_font_readable(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            handle.read(64)
        return True
    except Exception:
        return False


def _resolve_preview_font_source_path(
    raw_path: str,
    *,
    font_search_roots: list[Path] | None,
    font_path_basename_index: dict[str, list[str]] | None,
) -> tuple[Path | None, str]:
    path_text = str(raw_path or "").strip()
    if not path_text:
        return None, "empty_path"

    source_path = Path(path_text).expanduser()
    if source_path.exists():
        return source_path, "cache_exact"

    normalized = source_path.as_posix()
    roots = list(font_search_roots or [])
    root_by_anchor: dict[str, list[Path]] = {}
    for root in roots:
        lowered = root.as_posix().lower()
        for anchor in ("font_cn", "font_com", "gaoding"):
            if lowered.endswith(f"/{anchor}") or f"/{anchor}/" in lowered:
                root_by_anchor.setdefault(anchor, []).append(root)

    lower_text = normalized.lower()
    for anchor in ("font_cn", "font_com", "gaoding"):
        marker = f"/{anchor}/"
        idx = lower_text.find(marker)
        if idx < 0:
            continue
        suffix = normalized[idx + len(marker) :]
        for root in root_by_anchor.get(anchor, []):
            candidate = root / Path(suffix)
            if candidate.exists():
                return candidate, f"anchor_suffix:{anchor}"

    basename = source_path.name.lower()
    matches = list((font_path_basename_index or {}).get(basename, []))
    if len(matches) == 1:
        return Path(matches[0]), "basename_unique"
    if len(matches) > 1:
        parent_name = source_path.parent.name.lower()
        narrowed = [match for match in matches if Path(match).parent.name.lower() == parent_name]
        if len(narrowed) == 1:
            return Path(narrowed[0]), "basename_parent_unique"

    return None, "unresolved"


def _safe_served_font_filename(font_path: Path) -> str:
    suffix = font_path.suffix.lower()
    digest = hashlib.sha1(str(font_path).encode("utf-8")).hexdigest()[:12]
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", font_path.stem).strip("._") or "font"
    return f"{stem}.{digest}{suffix}"


def _stage_served_font_files(
    out_dir: Path,
    endpoint: str,
    font_specs: list[dict],
) -> list[dict]:
    if not font_specs:
        return []

    served_dir = out_dir / "preview_fonts"
    served_dir.mkdir(parents=True, exist_ok=True)
    served_specs: list[dict] = []

    for spec in font_specs:
        source_path = Path(str(spec.get("path") or "")).expanduser()
        original_path = str(spec.get("original_path") or spec.get("path") or "").strip()
        requested_family = str(spec.get("family") or "").strip()
        if not source_path.exists():
            print(
                "[WARN] preview font staging skipped: "
                f'family="{requested_family}" missing source path={source_path} '
                f'original_path="{original_path}"'
            )
            continue
        if not _is_preview_font_readable(source_path):
            print(
                "[WARN] preview font staging skipped: "
                f'family="{requested_family}" unreadable source path={source_path} '
                f'original_path="{original_path}"'
            )
            continue
        served_name = _safe_served_font_filename(source_path)
        served_path = served_dir / served_name
        staging_mode = "reuse"
        if not served_path.exists():
            try:
                served_path.symlink_to(source_path.resolve())
                staging_mode = "symlink"
            except Exception as symlink_exc:
                try:
                    shutil.copy2(source_path, served_path)
                    staging_mode = "copy"
                except Exception as copy_exc:
                    print(
                        "[WARN] preview font staging failed: "
                        f'family="{requested_family}" source_path={source_path} '
                        f'served_path={served_path} symlink_error={symlink_exc!r} copy_error={copy_exc!r}'
                    )
                    continue
        served_spec = dict(spec)
        served_spec["path"] = str(served_path)
        served_spec["browser_src_url"] = f"{endpoint.rstrip('/')}/preview_fonts/{served_name}"
        served_spec["staging_mode"] = staging_mode
        served_specs.append(served_spec)
        print(
            "[INFO] preview font staged: "
            f'family="{requested_family}" source_path={source_path} served_path={served_path} mode={staging_mode}'
        )

    return served_specs


def _collect_preview_font_specs(
    merged_svg: str,
    *,
    font_family_cache: dict[str, list[dict]] | None,
    font_search_roots: list[Path] | None = None,
    font_path_basename_index: dict[str, list[str]] | None = None,
) -> list[dict]:
    if not font_family_cache:
        return []

    try:
        svg_root = _parse_svg_root(merged_svg)
    except Exception as exc:
        print(f"[WARN] failed to parse merged SVG for font selection: {exc}")
        return []

    requested_families = extract_svg_font_families(svg_root)
    if not requested_families:
        return []
    print(
        "[INFO] preview merged SVG font-family values: "
        + ", ".join(str(family) for family in requested_families)
    )

    matcher = build_family_matcher(font_family_cache)
    selected_specs: list[dict] = []
    seen_paths: set[str] = set()

    for requested in requested_families:
        cache_key_hit = requested in font_family_cache
        actual_family, _info = _resolve_font_family_request(requested, matcher, font_family_cache, {})
        if not actual_family:
            print(
                "[WARN] preview font family could not be resolved: "
                f'requested="{requested}" cache_key_hit={cache_key_hit}'
            )
            continue
        faces = font_family_cache.get(actual_family, [])
        if not faces:
            print(
                "[WARN] preview font family resolved but has no faces: "
                f'requested="{requested}" resolved_family="{actual_family}"'
            )
            continue

        for face in faces:
            original_face_path = str(face.get("path") or "").strip()
            if not original_face_path:
                continue
            resolved_face_path, resolve_reason = _resolve_preview_font_source_path(
                original_face_path,
                font_search_roots=font_search_roots,
                font_path_basename_index=font_path_basename_index,
            )
            if resolved_face_path is None:
                print(
                    "[WARN] preview font face path unresolved: "
                    f'requested="{requested}" resolved_family="{actual_family}" '
                    f'cache_key_hit={cache_key_hit} original_path="{original_face_path}" '
                    f"resolve_reason={resolve_reason}"
                )
                continue
            resolved_face_path_text = str(resolved_face_path)
            if resolved_face_path_text in seen_paths:
                continue
            seen_paths.add(resolved_face_path_text)
            readable = _is_preview_font_readable(resolved_face_path)
            selected_specs.append(
                {
                    "family": requested,
                    "path": resolved_face_path_text,
                    "original_path": original_face_path,
                    "path_resolve_reason": resolve_reason,
                    "cache_key_hit": bool(cache_key_hit),
                    "format": str(face.get("ext") or resolved_face_path.suffix or ".ttf").lstrip(".").lower(),
                    "weight": str(face.get("weight", 400)),
                    "style": str(face.get("style") or "normal"),
                    "resolved_family": actual_family,
                }
            )
            print(
                "[INFO] preview font spec selected: "
                f'requested="{requested}" cache_key_hit={cache_key_hit} '
                f'resolved_family="{actual_family}" original_path="{original_face_path}" '
                f'resolved_path="{resolved_face_path_text}" readable={readable} '
                f"resolve_reason={resolve_reason}"
            )

    return selected_specs



def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="PosterSVG inference: poster image -> skeleton -> role-conditioned nodes -> merged SVG.",
    )
    parser.add_argument("--input_image", type=str, required=True, help="Poster image path.")
    parser.add_argument("--out_dir", type=str, default="inferDOM_out", help="Output directory.")
    parser.add_argument("--model_path", type=str, required=True, help="Qwen3-VL base model path.")
    parser.add_argument("--lora_path", type=str, default="", help="Optional PosterSVG LoRA checkpoint.")
    parser.add_argument("--max_new_tokens_stage1", type=int, default=4096)
    parser.add_argument("--max_new_tokens_stage2", type=int, default=4096)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--device_map", type=str, default="auto")
    parser.add_argument("--size", type=int, default=1024, help="Processor max_pixels=size*size; original aspect ratio is preserved.")
    parser.add_argument("--use_sam_head", action="store_true", help="Enable SEG_MASK/SAM2 asset extraction.")
    parser.add_argument("--sam_model_path", type=str, default="PATH/TO/sam2-hiera-small", help="Local SAM2 model path.")
    parser.add_argument("--seg_projector_hidden_size", type=int, default=0, help="Optional hidden size of the segmentation projector MLP.")
    parser.add_argument("--sam_mask_threshold", type=float, default=0.5, help="Threshold for predicted SAM2 masks.")
    parser.add_argument("--crop_pad", type=int, default=12, help="Padding for fallback image crops.")
    parser.add_argument("--text_fallback_box_w", type=float, default=192.0)
    parser.add_argument("--text_fallback_box_h", type=float, default=128.0)
    parser.add_argument("--stage1_retries", type=int, default=2)
    parser.add_argument("--stage2_text_retries", type=int, default=1)
    parser.add_argument("--case_id", type=str, default="", help="Optional poster id used in outputs/metadata.")
    parser.add_argument("--asset_base_url", type=str, default="", help="Optional base URL for SVG image hrefs.")
    parser.add_argument("--image_inpaint_ioa_threshold", type=float, default=0.3)
    parser.add_argument("--image_inpaint_max_order", type=int, default=-1)
    parser.add_argument("--font_cn_dir", type=str, default="PATH/TO/font_cn", help="Chinese font directory.")
    parser.add_argument("--font_com_dir", type=str, default="PATH/TO/font_com", help="Latin/common font directory.")
    parser.add_argument("--font_dir", action="append", default=["PATH/TO/extra_fonts"], help="Additional font directory; repeatable.")
    parser.add_argument("--font_meta_cache", type=str, default=str(Path(__file__).with_name("font_meta_cache.json")))
    parser.add_argument("--disable_preview_fonts", action="store_true", help="Disable custom font matching during occlusion-mask rendering.")
    parser.add_argument("--print_raw", action="store_true", help="Print raw model outputs.")
    return parser


def _load_preview_font_family_cache(font_meta_cache_path: Path):
    font_family_cache = None
    if font_meta_cache_path.exists():
        try:
            font_family_cache = _load_font_family_cache(font_meta_cache_path)
            print(f"[INFO] preview font metadata loaded: {font_meta_cache_path}")
        except Exception as exc:
            print(f"[WARN] failed to load preview font metadata cache {font_meta_cache_path}: {exc}")
    else:
        print(f"[WARN] preview font metadata cache not found: {font_meta_cache_path}")
    return font_family_cache




def _run_single_case(
    *,
    args,
    input_image_path: Path,
    out_dir: Path,
    case_id: str,
    model,
    processor,
    sam_bundle,
    font_family_cache,
    preview_font_search_roots,
    preview_font_path_basename_index,
) -> dict:
    import torch

    input_image_path = Path(input_image_path).expanduser()
    out_dir = Path(out_dir).expanduser()
    nodes_dir = out_dir / "nodes"
    assets_dir = out_dir / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    nodes_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    try:
        stage2_input_mode = STAGE2_INPUT_MODE_BOXED_FULL

        source_image = Image.open(input_image_path).convert("RGB")
        true_canvas_size = tuple(int(v) for v in source_image.size[:2])
        canvas_size = true_canvas_size
        full_image_for_model = _prepare_model_image(source_image)
        stage1_attempt_log: list[dict] = []
        stage1_raw = ""
        skeleton_root = None
        retry_reasons: list[str] = []

        max_stage1_attempts = 1 + max(0, int(args.stage1_retries))
        for attempt in range(1, max_stage1_attempts + 1):
            stage1_prompt = (
                _build_stage1_prompt(canvas_size=true_canvas_size)
                if attempt == 1
                else _build_stage1_retry_prompt(canvas_size=true_canvas_size, failure_reasons=retry_reasons)
            )
            with torch.inference_mode():
                stage1_raw = _generate(
                    model,
                    processor,
                    _messages_stage1(full_image_for_model, prompt=stage1_prompt),
                    [full_image_for_model],
                    args.max_new_tokens_stage1,
                )
            if args.print_raw:
                print(f"===== STAGE1 RAW attempt {attempt} =====")
                print(stage1_raw)
            (out_dir / f"stage1_raw_attempt_{attempt:02d}.txt").write_text(stage1_raw, encoding="utf-8")

            try:
                candidate_root = _parse_svg_root(stage1_raw)
            except Exception as exc:
                retry_reasons = [f"invalid SVG/XML output: {exc}"]
                stage1_attempt_log.append(
                    {
                        "attempt": attempt,
                        "valid": False,
                        "issues": list(retry_reasons),
                    }
                )
                if attempt < max_stage1_attempts:
                    print(f"[WARN] stage1 attempt {attempt} failed to parse: {exc}; retrying...")
                    continue
                _write_stage1_failure_artifacts(
                    out_dir,
                    stage1_raw=stage1_raw,
                    stage1_attempt_log=stage1_attempt_log,
                )
                raise _Stage1SkeletonFailure(f"stage1 parsing failed after {attempt} attempts: {exc}") from exc

            validation = _validate_stage1_skeleton(
                candidate_root,
                canvas_size=true_canvas_size,
                text_fallback_w=args.text_fallback_box_w,
                text_fallback_h=args.text_fallback_box_h,
            )
            stage1_attempt_log.append(
                {
                    "attempt": attempt,
                    "valid": bool(validation["valid"]),
                    "issues": list(validation["issues"]),
                }
            )
            if validation["valid"]:
                skeleton_root = _canonicalize_stage1_skeleton(
                    candidate_root,
                    canvas_size=true_canvas_size,
                    text_fallback_w=args.text_fallback_box_w,
                    text_fallback_h=args.text_fallback_box_h,
                )
                break

            retry_reasons = list(validation["issues"])
            if attempt < max_stage1_attempts:
                print(f"[WARN] stage1 attempt {attempt} failed validation: {'; '.join(retry_reasons[:3])}; retrying...")
                continue
            _write_stage1_failure_artifacts(
                out_dir,
                stage1_raw=stage1_raw,
                stage1_attempt_log=stage1_attempt_log,
            )
            raise _Stage1SkeletonFailure(
                f"stage1 validation failed after {attempt} attempts: {'; '.join(retry_reasons[:6])}"
            )

        (out_dir / "stage1_raw.txt").write_text(stage1_raw, encoding="utf-8")
        (out_dir / "stage1_validation.json").write_text(
            json.dumps(stage1_attempt_log, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if skeleton_root is None:
            _write_stage1_failure_artifacts(
                out_dir,
                stage1_raw=stage1_raw,
                stage1_attempt_log=stage1_attempt_log,
            )
            raise _Stage1SkeletonFailure("stage1 did not produce a usable skeleton after validation.")

        stage1_svg_text = serialize_svg_root(
            skeleton_root,
            pretty_print=True,
            keep_data_attrs={"data-role", "data-target", "data-bbox", "data-order"},
        )
        (out_dir / "stage1_skeleton.svg").write_text(stage1_svg_text, encoding="utf-8")

        nodes = _top_level_nodes(skeleton_root)

        node_contexts: list[dict] = []
        image_slot_counter = 0
        for idx, node in enumerate(nodes):
            role = _detect_role(node)
            bbox = _infer_node_bbox(
                node,
                canvas_size=canvas_size,
                text_fallback_w=args.text_fallback_box_w,
                text_fallback_h=args.text_fallback_box_h,
            )
            tag = qname_local(node).lower()
            token_id, order = _stage2_prompt_role_metadata(node, target_index=idx)
            image_slot = None
            if tag == "image":
                image_slot_counter += 1
                image_slot = image_slot_counter
            node_contexts.append(
                {
                    "index": idx,
                    "node": node,
                    "role": role,
                    "tag": tag,
                    "bbox": bbox,
                    "token_id": token_id,
                    "order": int(order),
                    "image_slot": image_slot,
                }
            )

        fragments: list[str] = []
        manifest: list[dict] = []
        fragment_records: list[dict] = []
        deferred_background_jobs: list[dict] = []
        image_asset_url_by_idx: dict[int, str] = {}
        image_asset_url_by_token: dict[str, str] = {}

        for ctx in node_contexts:
            idx = int(ctx["index"])
            node = ctx["node"]
            role = str(ctx["role"])
            tag = str(ctx["tag"])
            bbox = list(ctx["bbox"])
            token_id = str(ctx["token_id"])
            order = int(ctx["order"])
            image_slot = ctx.get("image_slot")

            node_stub = f"{idx:03d}_{role}"
            node_out_dir = nodes_dir / node_stub
            node_out_dir.mkdir(parents=True, exist_ok=True)

            prompt_role = infer_stage2_prompt_role(
                role=role,
                target_bbox=bbox,
                canvas_size=canvas_size,
                tag=tag,
                token_id=token_id,
                order=order,
            )
            seg_target, seg_target_reason = _resolve_inference_seg_target_flags(
                prompt_role=prompt_role,
                target_bbox=bbox,
                canvas_size=canvas_size,
                tag=tag,
                token_id=token_id,
                order=order,
            )
            entry = {
                "index": idx,
                "token_id": token_id,
                "order": order,
                "role": role,
                "tag": tag,
                "bbox": bbox,
                "prompt_role": prompt_role,
                "seg_target": bool(seg_target),
                "seg_target_reason": str(seg_target_reason),
                "status": "ok",
                "stage2_input_mode": stage2_input_mode,
            }

            if tag == "image" and (not args.use_sam_head or not seg_target):
                later_bboxes = [list(other["bbox"]) for other in node_contexts if int(other["order"]) > int(order)]
                deferred_background_branch = _should_force_modal_background_branch(
                    target_bbox=bbox,
                    canvas_size=canvas_size,
                    later_bboxes=later_bboxes,
                )
                if deferred_background_branch:
                    asset_name = f"image_slot{int(image_slot or 0):03d}_idx{int(idx):03d}.png"
                    deferred_asset_url = _resolve_svg_output_href(f"assets/{asset_name}")
                    fragment = _build_svg_image_fragment(bbox, deferred_asset_url)
                    image_asset_url_by_idx[idx] = deferred_asset_url
                    image_asset_url_by_token[token_id] = deferred_asset_url

                    entry["image_slot"] = int(image_slot or 0)
                    entry["ioa"] = float(compute_ioa_with_later_union(bbox, later_bboxes))
                    entry["mode"] = "deferred_background_pending"
                    entry["asset_path"] = (assets_dir / asset_name).resolve().as_posix()
                    entry["asset_url"] = deferred_asset_url
                    entry["image_branch_reason"] = "deferred_background_visible_mask_from_later_svg"
                    entry["deferred_background_branch"] = True

                    (node_out_dir / "raw.txt").write_text("", encoding="utf-8")
                    (node_out_dir / "fragment.svg").write_text(fragment, encoding="utf-8")
                    fragments.append(fragment)
                    fragment_records.append({"index": idx, "order": order, "fragment": fragment})
                    manifest.append(entry)
                    deferred_background_jobs.append(
                        {
                            "index": idx,
                            "order": order,
                            "image_slot": int(image_slot or 0),
                            "bbox": list(bbox),
                            "node_out_dir": node_out_dir,
                            "node_stub": node_stub,
                            "later_bboxes": [list(x) for x in later_bboxes],
                            "entry": entry,
                            "asset_name": asset_name,
                        }
                    )
                    print(f"[OK] node {idx:03d} image -> deferred_background_pending ({asset_name})")
                    continue

                result = build_image_asset_with_branching(
                    source_image=source_image,
                    svg_canvas_size=canvas_size,
                    target_bbox=bbox,
                    order=order,
                    image_slot=int(image_slot or 0),
                    idx=idx,
                    later_bboxes=later_bboxes,
                    assets_dir=assets_dir,
                    asset_base_url="",
                    ioa_threshold=float(args.image_inpaint_ioa_threshold),
                    max_order_for_inpaint=int(args.image_inpaint_max_order),
                    work_dir=out_dir,
                    inpaint_backend="local",
                )
                fragment = _build_svg_image_fragment(bbox, result.asset_url)
                image_asset_url_by_idx[idx] = result.asset_url
                image_asset_url_by_token[token_id] = result.asset_url

                entry["image_slot"] = int(result.image_slot)
                entry["ioa"] = float(result.ioa)
                entry["mode"] = str(result.mode)
                entry["asset_path"] = result.asset_path.resolve().as_posix()
                entry["asset_url"] = result.asset_url
                if result.reason:
                    entry["image_branch_reason"] = str(result.reason)
                if "fallback" in str(result.mode):
                    entry["status"] = "fallback"
                    entry["warn_reason"] = str(result.reason or result.mode)
                    print(f"[WARN] node {idx:03d} image fallback -> {result.mode}: {result.reason}")

                (node_out_dir / "raw.txt").write_text("", encoding="utf-8")
                (node_out_dir / "fragment.svg").write_text(fragment, encoding="utf-8")
                fragments.append(fragment)
                fragment_records.append({"index": idx, "order": order, "fragment": fragment})
                manifest.append(entry)
                print(f"[OK] node {idx:03d} image -> {result.mode} ({result.asset_name})")
                continue

            stage2_images: list[Image.Image] = []
            crop_path = None
            padded_crop_bbox_svg = None
            if stage2_input_mode == STAGE2_INPUT_MODE_CROP:
                stage2_images.append(full_image_for_model)
                crop_path = _save_crop(
                    source_image,
                    bbox,
                    node_out_dir / "crop.png",
                    svg_canvas_size=canvas_size,
                    pad=args.crop_pad,
                )
                padded_crop_bbox_svg = _padded_crop_bbox_in_svg(
                    bbox,
                    image_size=source_image.size,
                    svg_canvas_size=canvas_size,
                    pad=args.crop_pad,
                )
                with Image.open(crop_path) as crop_source:
                    stage2_images.append(_prepare_model_image(crop_source))
            elif stage2_input_mode == STAGE2_INPUT_MODE_BOXED_FULL:
                boxed_path = node_out_dir / "boxed.png"
                build_boxed_image(source_image, bbox).save(boxed_path)
                with Image.open(boxed_path) as boxed_source:
                    stage2_images.append(_prepare_model_image(boxed_source))
                entry["boxed_path"] = boxed_path.resolve().as_posix()
            else:
                stage2_images.append(full_image_for_model)
            skeleton_context = _build_target_skeleton_context(skeleton_root, idx, target_bbox=bbox)
            prompt = _build_stage2_prompt(
                case_id=case_id,
                canvas_size=canvas_size,
                role=role,
                tag=tag,
                token_id=token_id,
                order=order,
                target_index=idx,
                bbox=bbox,
                skeleton_context=skeleton_context,
                stage2_input_mode=stage2_input_mode,
            )
            (node_out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
            (node_out_dir / "skeleton_context.svg").write_text(skeleton_context, encoding="utf-8")
            if crop_path is not None:
                entry["crop_path"] = crop_path.resolve().as_posix()

            retry_budget = max(0, int(args.stage2_text_retries))
            max_attempts = 1 + (retry_budget if role in {"text", "simple_decor"} else 0)
            stage2_raw = ""
            fragment = ""
            stage2_messages = _messages_stage2(stage2_images, prompt)
            for attempt in range(1, max_attempts + 1):
                with torch.inference_mode():
                    stage2_raw = _generate(
                        model,
                        processor,
                        stage2_messages,
                        stage2_images,
                        args.max_new_tokens_stage2,
                    )
                if args.print_raw:
                    print(f"===== STAGE2 RAW node {idx:03d} attempt {attempt} =====")
                    print(stage2_raw)
                (node_out_dir / f"raw_attempt_{attempt:02d}.txt").write_text(stage2_raw, encoding="utf-8")

                try:
                    fragment = _svg_inner_to_fragment_text(stage2_raw, compact=False, expected_role=role).strip()
                    entry["attempts"] = attempt
                    entry["mode"] = "stage2"
                    break
                except Exception as exc:
                    if attempt < max_attempts:
                        print(f"[WARN] node {idx:03d} {role} validation failed on attempt {attempt}: {exc}; retrying...")
                        continue
                    fallback_name = f"fallback_node{idx:03d}.png"
                    fallback_path = _save_crop(
                        source_image,
                        bbox,
                        assets_dir / fallback_name,
                        svg_canvas_size=canvas_size,
                        pad=0,
                    )
                    fallback_url = _resolve_svg_output_href(f"assets/{fallback_name}")
                    fragment = _build_svg_image_fragment(bbox, fallback_url)
                    entry["attempts"] = attempt
                    entry["mode"] = "fallback_crop"
                    entry["status"] = "fallback"
                    entry["fallback_reason"] = str(exc)
                    entry["fallback_asset_path"] = fallback_path.resolve().as_posix()
                    entry["fallback_asset_url"] = fallback_url
                    print(f"[WARN] node {idx:03d} {role} fell back to assets/{fallback_name}: {exc}")
                    break

            (node_out_dir / "raw.txt").write_text(stage2_raw, encoding="utf-8")

            if _contains_seg_mask_href(fragment) and not seg_target:
                fragment = fragment.replace(SEG_MASK_PLACEHOLDER, "__IMAGE__")
                entry["seg_triggered"] = False
                entry["unexpected_seg_mask_placeholder"] = True
                entry["status"] = "warn"
                entry["warn_reason"] = (
                    "fragment has __SEG_MASK__ for a non-seg target; "
                    f"rewritten to __IMAGE__ ({seg_target_reason})"
                )

            if _contains_seg_mask_href(fragment):
                if crop_path is None:
                    crop_path = _save_crop(
                        source_image,
                        bbox,
                        node_out_dir / "crop.png",
                        svg_canvas_size=canvas_size,
                        pad=args.crop_pad,
                    )
                    entry["crop_path"] = crop_path.resolve().as_posix()
                if padded_crop_bbox_svg is None:
                    padded_crop_bbox_svg = _padded_crop_bbox_in_svg(
                        bbox,
                        image_size=source_image.size,
                        svg_canvas_size=canvas_size,
                        pad=args.crop_pad,
                    )

                if not args.use_sam_head or sam_bundle is None:
                    entry["status"] = "warn"
                    entry["warn_reason"] = "fragment has __SEG_MASK__ but --use_sam_head is disabled"
                else:
                    later_bboxes = [list(other["bbox"]) for other in node_contexts if int(other["order"]) > int(order)]
                    seg_result = None
                    # New training policy supervises masks only for foreground image nodes.
                    # Background/full-canvas image reconstruction should use the non-SEG
                    # image path instead of the old modal-background visible-mask branch.
                    modal_branch_used = False

                    try:
                        if seg_result is None:
                            if modal_branch_used:
                                deferred_asset_url = _resolve_svg_output_href(f"assets/{node_stub}_rgba.png")
                                seg_result = {
                                    "seg_token_index": None,
                                    "mask_path": "",
                                    "asset_rgba_path": (assets_dir / f"{node_stub}_rgba.png").resolve().as_posix(),
                                    "asset_path": (assets_dir / f"{node_stub}_rgba.png").resolve().as_posix(),
                                    "asset_url": deferred_asset_url,
                                    "mask_semantics": "background_visible_mask",
                                    "meta": {
                                        "background_visible_mask": True,
                                        "forced_modal_background_branch": True,
                                        "mask_status": "deferred_later_svg_render",
                                        "mask_source_reason": "later_svg_render_pending",
                                        "modal_visible_mask_source": "later_svg_render_alpha",
                                        "later_bbox_count": int(len(later_bboxes)),
                                        "deferred_background_inpaint": True,
                                    },
                                    "hole_mask_path": "",
                                }
                                deferred_background_jobs.append(
                                    {
                                        "index": idx,
                                        "order": order,
                                        "image_slot": int(image_slot or 0),
                                        "bbox": list(bbox),
                                        "node_out_dir": node_out_dir,
                                        "node_stub": node_stub,
                                        "later_bboxes": [list(x) for x in later_bboxes],
                                        "entry": entry,
                                    }
                                )
                            else:
                                seg_result = _run_segmentation_inference(
                                    model=model,
                                    processor=processor,
                                    sam_bundle=sam_bundle,
                                    messages=stage2_messages,
                                    images=stage2_images,
                                    response_text=stage2_raw,
                                    crop_path=crop_path,
                                    node_out_dir=node_out_dir,
                                    node_stub=node_stub,
                                    assets_dir=assets_dir,
                                    asset_base_url="",
                                    mask_threshold=float(args.sam_mask_threshold),
                                    target_bbox=bbox,
                                    crop_bbox=padded_crop_bbox_svg,
                                    later_bboxes=later_bboxes,
                                    canvas_size=canvas_size,
                                    order=order,
                                    image_inpaint_ioa_threshold=float(args.image_inpaint_ioa_threshold),
                                    image_inpaint_max_order=int(args.image_inpaint_max_order),
                                )
                        fragment = fragment.replace(SEG_MASK_PLACEHOLDER, seg_result["asset_url"])
                        if padded_crop_bbox_svg is not None:
                            fragment = _rewrite_fragment_image_geometry_by_href(
                                fragment,
                                href=seg_result["asset_url"],
                                bbox=padded_crop_bbox_svg,
                            )
                        entry["seg_triggered"] = not modal_branch_used
                        if seg_result.get("seg_token_index") is not None:
                            entry["seg_token_index"] = int(seg_result["seg_token_index"])
                        if modal_branch_used:
                            entry["modal_background_branch"] = True
                            entry["mask_sam_path"] = seg_result["mask_path"]
                            entry["mask_modal_visible_path"] = seg_result["mask_path"]
                            entry["asset_rgba_path"] = seg_result["asset_rgba_path"]
                        else:
                            entry["mask_sam_path"] = seg_result["mask_path"]
                            entry["asset_rgba_path"] = seg_result["asset_rgba_path"]
                        entry["asset_path"] = seg_result["asset_path"]
                        entry["asset_url"] = seg_result["asset_url"]
                        entry["seg_mask_semantics"] = str(seg_result.get("mask_semantics") or "")
                        entry["seg_postprocess_meta"] = dict(seg_result.get("meta") or {})
                        if seg_result.get("hole_mask_path"):
                            entry["mask_inpaint_holes_path"] = str(seg_result["hole_mask_path"])
                        image_branch_mode = str((seg_result.get("meta") or {}).get("image_branch_mode") or "")
                        image_branch_reason = str((seg_result.get("meta") or {}).get("image_branch_reason") or "")
                        if image_branch_mode:
                            entry["image_branch_mode"] = image_branch_mode
                        if image_branch_reason:
                            entry["image_branch_reason"] = image_branch_reason
                        if "fallback" in image_branch_mode:
                            entry["status"] = "fallback"
                            entry["warn_reason"] = image_branch_reason or image_branch_mode
                            print(
                                f"[WARN] node {idx:03d} modal background branch fallback -> "
                                f"{image_branch_mode}: {image_branch_reason or 'unknown reason'}"
                            )
                    except Exception as exc:
                        fallback_url = _resolve_svg_output_href(f"nodes/{node_stub}/crop.png")
                        fragment = fragment.replace(SEG_MASK_PLACEHOLDER, fallback_url)
                        if padded_crop_bbox_svg is not None:
                            fragment = _rewrite_fragment_image_geometry_by_href(
                                fragment,
                                href=fallback_url,
                                bbox=padded_crop_bbox_svg,
                            )
                        entry["status"] = "fallback"
                        entry["seg_triggered"] = False
                        entry["seg_fallback_reason"] = str(exc)
                        entry["asset_url"] = fallback_url
                        print(f"[WARN] node {idx:03d} image SAM decode failed, fallback to crop.png: {exc}")

            if "__IMAGE__" in fragment:
                replacement_url = image_asset_url_by_idx.get(idx) or image_asset_url_by_token.get(token_id)
                if replacement_url:
                    fragment = fragment.replace("__IMAGE__", replacement_url)
                    entry["image_href_rewritten"] = True
                    entry["image_href"] = replacement_url
                elif tag == "image" and crop_path is not None:
                    replacement_url = _resolve_svg_output_href(f"nodes/{node_stub}/crop.png")
                    fragment = fragment.replace("__IMAGE__", replacement_url)
                    if padded_crop_bbox_svg is None:
                        padded_crop_bbox_svg = _padded_crop_bbox_in_svg(
                            bbox,
                            image_size=source_image.size,
                            svg_canvas_size=canvas_size,
                            pad=args.crop_pad,
                        )
                    if padded_crop_bbox_svg is not None:
                        fragment = _rewrite_fragment_image_geometry_by_href(
                            fragment,
                            href=replacement_url,
                            bbox=padded_crop_bbox_svg,
                        )
                    entry["image_href_rewritten"] = True
                    entry["image_href"] = replacement_url
                    entry["status"] = "fallback"
                    entry["warn_reason"] = "fragment has __IMAGE__ for image node; replaced with crop.png"
                else:
                    entry["image_href_rewritten"] = False
                    entry["status"] = "warn"
                    entry["warn_reason"] = "fragment has __IMAGE__ but no image asset mapping for current idx/token"

            (node_out_dir / "fragment.svg").write_text(fragment, encoding="utf-8")
            fragments.append(fragment)
            fragment_records.append({"index": idx, "order": order, "fragment": fragment})
            manifest.append(entry)
            print(f"[OK] node {idx:03d} {role} -> fragment.svg")

        if deferred_background_jobs:
            for job in sorted(deferred_background_jobs, key=lambda item: int(item["order"]), reverse=True):
                later_fragments = [
                    str(record["fragment"])
                    for record in fragment_records
                    if int(record["order"]) > int(job["order"])
                ]
                later_text_bboxes = [
                    list(ctx["bbox"])
                    for ctx in node_contexts
                    if int(ctx["order"]) > int(job["order"]) and str(ctx["role"]).strip().lower() == "text"
                ]
                try:
                    seg_result = _run_deferred_modal_background_inpaint_branch(
                        source_image=source_image,
                        target_bbox=list(job["bbox"]),
                        later_bboxes=[list(x) for x in job["later_bboxes"]],
                        later_fragments=later_fragments,
                        later_text_bboxes=later_text_bboxes,
                        svg_canvas_size=canvas_size,
                        order=int(job["order"]),
                        image_slot=int(job["image_slot"]),
                        idx=int(job["index"]),
                        node_out_dir=Path(job["node_out_dir"]),
                        node_stub=str(job["node_stub"]),
                        assets_dir=assets_dir,
                        asset_base_url="",
                        work_dir=out_dir,
                        asset_name=str(job.get("asset_name") or ""),
                        font_family_cache=font_family_cache,
                    )
                except InpaintServerError:
                    raise
                except Exception as exc:
                    print(f"[WARN] deferred modal background inpaint failed for node {int(job['index']):03d}: {exc}")
                    continue

                entry = job["entry"]
                entry["mask_sam_path"] = seg_result["mask_path"]
                entry["mask_modal_visible_path"] = seg_result["mask_path"]
                entry["asset_rgba_path"] = seg_result["asset_rgba_path"]
                entry["asset_path"] = seg_result["asset_path"]
                entry["asset_url"] = seg_result["asset_url"]
                entry["seg_mask_semantics"] = str(seg_result.get("mask_semantics") or "")
                entry["seg_postprocess_meta"] = dict(seg_result.get("meta") or {})
                image_branch_mode = str((seg_result.get("meta") or {}).get("image_branch_mode") or "")
                image_branch_reason = str((seg_result.get("meta") or {}).get("image_branch_reason") or "")
                if image_branch_mode:
                    entry["image_branch_mode"] = image_branch_mode
                    entry["mode"] = image_branch_mode
                if image_branch_reason:
                    entry["image_branch_reason"] = image_branch_reason
                print(f"[OK] node {int(job['index']):03d} deferred background image -> {image_branch_mode or 'completed'}")

        merged_svg = _merge_fragments(canvas_size, fragments)
        merged_svg_path = out_dir / "merged_pred.svg"
        merged_svg_path.write_text(merged_svg, encoding="utf-8")
        (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"[OK] stage1 skeleton -> {out_dir / 'stage1_skeleton.svg'}")
        print(f"[OK] merged SVG -> {merged_svg_path}")

        return {
            "case_id": case_id,
            "input_image": input_image_path.resolve().as_posix(),
            "out_dir": out_dir.resolve().as_posix(),
            "status": "ok",
            "merged_svg": merged_svg_path.resolve().as_posix(),
        }
    finally:
        gc.collect()


def _run_inference(args) -> dict:
    try:
        import importlib.util
    except ImportError as exc:
        raise RuntimeError("Missing importlib support in this Python environment.") from exc
    if importlib.util.find_spec("torch") is None:
        raise RuntimeError("Missing torch. Please install the inference environment before running inferDOM.py.")

    font_meta_cache_path = Path(str(args.font_meta_cache or "")).expanduser()
    font_family_cache = _load_preview_font_family_cache(font_meta_cache_path)
    preview_font_search_roots = _collect_preview_font_search_roots(args)
    preview_font_path_basename_index = _build_preview_font_basename_index(preview_font_search_roots)

    model = None
    processor = None
    sam_bundle = None
    try:
        model, processor = _load_model_bundle(
            model_path=args.model_path,
            lora_path=args.lora_path,
            dtype=args.dtype,
            device_map=args.device_map,
            size=args.size,
            use_sam_head=bool(args.use_sam_head),
            sam_model_path=args.sam_model_path,
            seg_projector_hidden_size=int(args.seg_projector_hidden_size),
        )
        if args.use_sam_head:
            sam_bundle = load_sam_bundle(
                sam_model_dir=Path(args.sam_model_path),
                device_arg="auto",
                dtype_arg=args.dtype,
                sam_backend="sam2",
            )
            print(f"[INFO] SAM crop inference enabled: backend=sam2 model={args.sam_model_path}")

        input_image_path = Path(args.input_image).expanduser()
        case_id = str(args.case_id or "").strip() or input_image_path.stem
        return _run_single_case(
            args=args,
            input_image_path=input_image_path,
            out_dir=Path(args.out_dir).expanduser(),
            case_id=case_id,
            model=model,
            processor=processor,
            sam_bundle=sam_bundle,
            font_family_cache=font_family_cache,
            preview_font_search_roots=preview_font_search_roots,
            preview_font_path_basename_index=preview_font_path_basename_index,
        )
    finally:
        if model is not None and processor is not None:
            _unload_model_bundle(model, processor)
        if sam_bundle is not None:
            _unload_model_bundle(sam_bundle["model"], sam_bundle["processor"])

def main() -> None:
    if not os.environ.get("OMP_NUM_THREADS", "").isdigit():
        os.environ["OMP_NUM_THREADS"] = "1"
    _suppress_fonttools_post_warnings()

    parser = _build_arg_parser()
    args = parser.parse_args()

    # Fixed main-method settings for the release version.
    args.stage2_input_mode = STAGE2_INPUT_MODE_BOXED_FULL

    _run_inference(args)


if __name__ == "__main__":
    main()
