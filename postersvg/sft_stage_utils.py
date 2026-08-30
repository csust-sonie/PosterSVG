from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path

from lxml import etree
from PIL import Image, ImageDraw
from svg_cleanup_shared import (
    extract_paint_features_from_node,
    find_fully_occluded_prior_indices,
    find_same_color_camouflage_indices,
    is_opaque_rect_node,
)

IMG_TOKEN = "<image>"
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
DRAWABLE_TAGS = {"image", "rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "text"}
ANNOTATION_ATTRS = {
    "data-target",
    "data-role",
    "data-token-id",
    "data-node-type",
    "data-node-tag",
    "data-node-model",
    "data-order",
    "data-bbox",
}
HUGE_PARSER = etree.XMLParser(remove_blank_text=True, recover=True, huge_tree=True)
_XML_DECL_RE = re.compile(r"^\s*<\?xml[^>]*\?>\s*", flags=re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", flags=re.IGNORECASE)
_SKIPPED_TOP_LEVEL_TAGS = {"defs", "style", "metadata", "desc", "title"}
BBOX_OVERRIDE_FILENAME = "bbox_overrides.json"
ALIGNMENT_MISMATCH_FILENAME = "alignment_mismatch.json"
ALIGNMENT_IMAGE_COVER_ALPHA_THRESHOLD = 200
ALIGNMENT_IMAGE_COVER_RATIO_THRESHOLD = 0.985


def compact_svg(svg_text: str) -> str:
    if not svg_text:
        return ""
    svg_text = _XML_DECL_RE.sub("", str(svg_text).strip())
    svg_text = re.sub(r">\s+<", "><", svg_text)
    svg_text = re.sub(r"\s+", " ", svg_text)
    return svg_text.strip()


def count_image_tokens_in_text(text: str) -> int:
    return str(text or "").count(IMG_TOKEN)


def count_image_tokens_in_conversations(conversations) -> int:
    total = 0
    for message in conversations or []:
        total += count_image_tokens_in_text((message or {}).get("value"))
    return total


def validate_multimodal_sample(sample: dict) -> None:
    if not isinstance(sample, dict):
        raise TypeError("sample must be a dict")
    conversations = sample.get("conversations") or []
    images = sample.get("images") or []
    if not isinstance(conversations, list) or not conversations:
        raise ValueError("sample.conversations must be a non-empty list")
    if not isinstance(images, list):
        raise ValueError("sample.images must be a list")
    expected = count_image_tokens_in_conversations(conversations)
    if expected != len(images):
        raise ValueError(f"image token count mismatch: expected {expected}, got {len(images)}")


def format_num(value) -> str:
    try:
        number = float(value)
    except Exception:
        return "0"
    if abs(number - round(number)) <= 1e-6:
        return str(int(round(number)))
    return f"{number:.3f}".rstrip("0").rstrip(".")


def format_int(value) -> str:
    return str(int(round(float(value))))


def format_bbox(bbox) -> str:
    vals = list(bbox or [])[:4]
    if len(vals) < 4:
        vals = [0, 0, 0, 0]
    return f"[{', '.join(format_int(v) for v in vals)}]"


def bbox_to_xywh(bbox) -> list[float]:
    vals = [float(v) for v in list(bbox or [])[:4]]
    if len(vals) < 4:
        return [0.0, 0.0, 0.0, 0.0]
    x0, y0, x1, y1 = vals
    return [x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0)]


def xywh_to_bbox(x, y, width, height) -> list[float]:
    x0 = float(x)
    y0 = float(y)
    w = max(0.0, float(width))
    h = max(0.0, float(height))
    return [x0, y0, x0 + w, y0 + h]


def parse_bbox_attr(raw) -> list[float] | None:
    if raw is None:
        return None
    nums = [float(x) for x in _NUM_RE.findall(str(raw))[:4]]
    if len(nums) < 4:
        return None
    return nums


def read_svg_root(path: Path):
    text = Path(path).read_text(encoding="utf-8")
    text = _XML_DECL_RE.sub("", text)
    return etree.fromstring(text.encode("utf-8"), parser=HUGE_PARSER)


def serialize_node(node, pretty_print: bool = True) -> str:
    return etree.tostring(node, encoding="unicode", pretty_print=pretty_print)


def strip_redundant_ns(svg_text: str) -> str:
    return str(svg_text or "")


def qname_local(node) -> str:
    tag = getattr(node, "tag", None)
    if not isinstance(tag, str):
        return ""
    return etree.QName(node.tag).localname


def to_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def detect_canvas_size(root) -> tuple[int, int]:
    vb = str(root.get("viewBox") or "").strip()
    nums = [float(x) for x in _NUM_RE.findall(vb)]
    if len(nums) >= 4:
        return int(round(nums[2])), int(round(nums[3]))
    width = root.get("width")
    height = root.get("height")
    if width is not None and height is not None:
        return int(round(float(_NUM_RE.findall(str(width))[0]))), int(round(float(_NUM_RE.findall(str(height))[0])))
    return 1024, 1024


def _round1(v) -> float:
    return round(float(v), 1)


def rect_bbox(elem) -> list[float]:
    return xywh_to_bbox(elem.get("x", 0), elem.get("y", 0), elem.get("width", 0), elem.get("height", 0))


def circle_bbox(elem) -> list[float]:
    cx = to_float(elem.get("cx", 0))
    cy = to_float(elem.get("cy", 0))
    r = max(0.0, to_float(elem.get("r", 0)))
    return [cx - r, cy - r, cx + r, cy + r]


def ellipse_bbox(elem) -> list[float]:
    cx = to_float(elem.get("cx", 0))
    cy = to_float(elem.get("cy", 0))
    rx = max(0.0, to_float(elem.get("rx", 0)))
    ry = max(0.0, to_float(elem.get("ry", 0)))
    return [cx - rx, cy - ry, cx + rx, cy + ry]


def line_bbox(elem) -> list[float]:
    x1 = to_float(elem.get("x1", 0))
    y1 = to_float(elem.get("y1", 0))
    x2 = to_float(elem.get("x2", 0))
    y2 = to_float(elem.get("y2", 0))
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def points_bbox(points_raw: str) -> list[float]:
    nums = [float(x) for x in _NUM_RE.findall(str(points_raw or ""))]
    if len(nums) < 2:
        return [0.0, 0.0, 0.0, 0.0]
    xs = nums[0::2]
    ys = nums[1::2]
    if not xs or not ys:
        return [0.0, 0.0, 0.0, 0.0]
    return [min(xs), min(ys), max(xs), max(ys)]


def path_bbox_rough(d_raw: str) -> list[float]:
    nums = [float(x) for x in _NUM_RE.findall(str(d_raw or ""))]
    if len(nums) < 2:
        return [0.0, 0.0, 0.0, 0.0]
    xs = nums[0::2]
    ys = nums[1::2]
    if not xs or not ys:
        return [0.0, 0.0, 0.0, 0.0]
    return [min(xs), min(ys), max(xs), max(ys)]


def text_bbox(elem) -> list[float]:
    bbox = parse_bbox_attr(elem.get("bbox"))
    if bbox is not None:
        return bbox
    x = to_float(elem.get("x", 0))
    y = to_float(elem.get("y", 0))
    font_size = max(1.0, to_float(elem.get("font-size", 16)))
    lines = [line for line in "".join(elem.itertext()).splitlines() if line] or [""]
    max_len = max((len(line) for line in lines), default=1)
    width = max(1.0, font_size * max_len * 0.6)
    height = max(font_size, font_size * 1.2 * len(lines))
    anchor = str(elem.get("text-anchor") or "").strip().lower()
    if anchor == "middle":
        x -= width / 2.0
    elif anchor == "end":
        x -= width
    return [x, y - font_size, x + width, y - font_size + height]


def element_bbox(elem) -> list[float]:
    tag = qname_local(elem).lower()
    if tag in {"image", "rect"}:
        return rect_bbox(elem)
    if tag == "circle":
        return circle_bbox(elem)
    if tag == "ellipse":
        return ellipse_bbox(elem)
    if tag == "line":
        return line_bbox(elem)
    if tag in {"polygon", "polyline"}:
        return points_bbox(elem.get("points"))
    if tag == "path":
        return path_bbox_rough(elem.get("d"))
    if tag == "text":
        return text_bbox(elem)
    return [0.0, 0.0, 0.0, 0.0]


def collect_drawable_elements(node):
    return [elem for elem in node.iter() if qname_local(elem).lower() in DRAWABLE_TAGS]


def union_bbox(boxes) -> list[float] | None:
    valid = [list(box) for box in (boxes or []) if box and len(box) >= 4]
    if not valid:
        return None
    return [
        min(float(box[0]) for box in valid),
        min(float(box[1]) for box in valid),
        max(float(box[2]) for box in valid),
        max(float(box[3]) for box in valid),
    ]


def visible_bbox_from_node(node) -> list[float] | None:
    boxes = []
    for drawable in collect_drawable_elements(node):
        bbox = element_bbox(drawable)
        if bbox[2] > bbox[0] or bbox[3] > bbox[1]:
            boxes.append(bbox)
    return union_bbox(boxes)


def placeholder_bbox_from_node(node) -> list[float] | None:
    bbox = parse_bbox_attr(node.attrib.get("bbox"))
    if bbox is not None:
        return bbox
    x = node.attrib.get("x")
    y = node.attrib.get("y")
    width = node.attrib.get("width")
    height = node.attrib.get("height")
    if None in {x, y, width, height}:
        return None
    try:
        return xywh_to_bbox(x, y, width, height)
    except Exception:
        return None


def extract_target_bbox_from_skeleton_svg(skeleton_svg: str) -> list[float]:
    root = etree.fromstring(str(skeleton_svg or "").encode("utf-8"), parser=HUGE_PARSER)
    for child in list(root):
        if not isinstance(getattr(child, "tag", None), str):
            continue
        if str(child.attrib.get("data-target") or "").strip().lower() != "true":
            continue
        bbox = placeholder_bbox_from_node(child)
        if bbox is not None:
            return bbox
        bbox = visible_bbox_from_node(child)
        if bbox is not None:
            return bbox
        raise ValueError('Target skeleton node has no readable bbox placeholder.')
    raise ValueError('No data-target="true" node found in skeleton SVG.')


def _resolve_image_href(node) -> str | None:
    href = str(node.get("href") or "").strip()
    if href:
        return href
    return str(node.get(f"{{{XLINK_NS}}}href") or "").strip() or None


def _derive_token_id(node, idx: int, *, primary_drawable=None) -> str:
    for elem in (node, primary_drawable):
        if elem is None:
            continue
        token_id = str(elem.get("data-flow-token-id") or elem.get("id") or "").strip()
        if token_id:
            return token_id
    base_elem = primary_drawable if primary_drawable is not None else node
    base_tag = qname_local(base_elem).lower() or "node"
    return f"{base_tag}_{idx:04d}"


def _is_fullscreen_bbox(bbox, canvas_size: tuple[int, int], tol: float = 1.0) -> bool:
    if not bbox or len(bbox) < 4:
        return False
    out_w, out_h = [float(v) for v in canvas_size]
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    return (
        abs(x0) <= tol
        and abs(y0) <= tol
        and abs(x1 - out_w) <= tol
        and abs(y1 - out_h) <= tol
    )


def _normalized_text_key(value) -> str:
    return " ".join(str(value or "").strip().lower().split())


def _bbox_max_abs_diff(box_a, box_b) -> float:
    vals_a = [float(v) for v in list(box_a or [])[:4]]
    vals_b = [float(v) for v in list(box_b or [])[:4]]
    if len(vals_a) < 4 or len(vals_b) < 4:
        return float("inf")
    return max(abs(a - b) for a, b in zip(vals_a, vals_b))


def _bbox_iou(box_a, box_b) -> float:
    vals_a = [float(v) for v in list(box_a or [])[:4]]
    vals_b = [float(v) for v in list(box_b or [])[:4]]
    if len(vals_a) < 4 or len(vals_b) < 4:
        return 0.0
    ax0, ay0, ax1, ay1 = vals_a
    bx0, by0, bx1, by1 = vals_b
    inter_x0 = max(ax0, bx0)
    inter_y0 = max(ay0, by0)
    inter_x1 = min(ax1, bx1)
    inter_y1 = min(ay1, by1)
    inter_w = max(0.0, inter_x1 - inter_x0)
    inter_h = max(0.0, inter_y1 - inter_y0)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def _node_debug_id(node, idx: int) -> str:
    primary_drawable = None
    drawables = [node] if qname_local(node).lower() in DRAWABLE_TAGS else collect_drawable_elements(node)
    if drawables:
        primary_drawable = drawables[0]
    return _derive_token_id(node, idx, primary_drawable=primary_drawable)


def _is_bg_wrapper_node(node, idx: int) -> bool:
    for elem in [node] + collect_drawable_elements(node):
        token_id = str(elem.get("data-flow-token-id") or elem.get("id") or "").strip().lower()
        if token_id == "bg_0":
            return True
    return _node_debug_id(node, idx).strip().lower() == "bg_0"


def _fullscreen_priority(meta: dict, node, idx: int, canvas_size: tuple[int, int]) -> tuple[int, int, int]:
    tag = str(meta.get("tag") or "").strip().lower()
    is_bg = _is_bg_wrapper_node(node, idx)
    is_full = _is_fullscreen_bbox(meta.get("bbox"), canvas_size)
    if not is_full:
        return (-1, 0, -idx)
    if is_bg:
        return (0, 0, -idx)
    if tag == "image":
        return (3, 0, -idx)
    if tag in {"rect", "path"}:
        return (2, 0, -idx)
    return (1, 0, -idx)


def _prefilter_fullscreen_duplicate_indices(nodes, canvas_size: tuple[int, int]) -> set[int]:
    fullscreen_items = []
    for idx, node in enumerate(list(nodes or []), start=1):
        meta = _node_meta(node, idx)
        if not _is_fullscreen_bbox(meta.get("bbox"), canvas_size):
            continue
        fullscreen_items.append((idx - 1, node, meta))
    if len(fullscreen_items) <= 1:
        return set()

    keep_idx, _, _ = max(
        fullscreen_items,
        key=lambda item: _fullscreen_priority(item[2], item[1], item[0] + 1, canvas_size),
    )
    return {idx for idx, _, _ in fullscreen_items if idx != keep_idx}


def _node_match_score(train_meta: dict, merged_meta: dict, canvas_size: tuple[int, int]) -> int:
    train_tag = str(train_meta.get("tag") or "").strip().lower()
    merged_tag = str(merged_meta.get("tag") or "").strip().lower()
    train_bbox = list(train_meta.get("bbox") or [])
    merged_bbox = list(merged_meta.get("bbox") or [])
    bbox_diff = _bbox_max_abs_diff(train_bbox, merged_bbox)
    iou = _bbox_iou(train_bbox, merged_bbox)
    train_full = _is_fullscreen_bbox(train_bbox, canvas_size)
    merged_full = _is_fullscreen_bbox(merged_bbox, canvas_size)

    if train_tag == "text" or merged_tag == "text":
        if train_tag != "text" or merged_tag != "text":
            return 0
        train_text = _normalized_text_key(train_meta.get("text"))
        merged_text = _normalized_text_key(merged_meta.get("text"))
        if train_text and merged_text and train_text == merged_text and (iou >= 0.15 or bbox_diff <= 12.0):
            return 240
        if train_text and merged_text and train_text == merged_text:
            return 160
        if train_text and merged_text and train_text.replace(" ", "") == merged_text.replace(" ", ""):
            return 155
        if train_text and merged_text and (train_text in merged_text or merged_text in train_text) and (iou >= 0.25 or bbox_diff <= 16.0):
            return 180
        if iou >= 0.92 or bbox_diff <= 4.0:
            return 120
        return 0

    same_role = coarse_role(train_meta) == coarse_role(merged_meta)
    if train_tag == merged_tag:
        if iou >= 0.98 or bbox_diff <= 1.5:
            return 180
        if iou >= 0.92 or bbox_diff <= 4.0:
            return 140
        if same_role and (iou >= 0.75 or bbox_diff <= 12.0):
            return 90
    if train_full and merged_full and same_role:
        return 60
    return 0


def _order_preserving_match_pairs(train_nodes, merged_nodes, canvas_size: tuple[int, int]) -> list[tuple[int, int]]:
    train_nodes = list(train_nodes or [])
    merged_nodes = list(merged_nodes or [])
    train_meta = [_node_meta(node, idx + 1) for idx, node in enumerate(train_nodes)]
    merged_meta = [_node_meta(node, idx + 1) for idx, node in enumerate(merged_nodes)]
    n = len(train_meta)
    m = len(merged_meta)
    scores = [[0] * (m + 1) for _ in range(n + 1)]
    choice = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            best_score = scores[i + 1][j]
            best_choice = 1

            if scores[i][j + 1] > best_score:
                best_score = scores[i][j + 1]
                best_choice = 2

            match_score = _node_match_score(train_meta[i], merged_meta[j], canvas_size)
            if match_score > 0:
                candidate = match_score + scores[i + 1][j + 1]
                if candidate > best_score:
                    best_score = candidate
                    best_choice = 3

            scores[i][j] = best_score
            choice[i][j] = best_choice

    pairs = []
    i = 0
    j = 0
    while i < n and j < m:
        step = choice[i][j]
        if step == 3:
            pairs.append((i, j))
            i += 1
            j += 1
        elif step == 1:
            i += 1
        else:
            j += 1
    return pairs


def _resolve_candidate_alignment(train_nodes, merged_nodes, canvas_size: tuple[int, int]) -> dict:
    train_nodes = list(train_nodes or [])
    merged_nodes = list(merged_nodes or [])
    removed_train = set(_prefilter_fullscreen_duplicate_indices(train_nodes, canvas_size))
    removed_merged = set(_prefilter_fullscreen_duplicate_indices(merged_nodes, canvas_size))

    filtered_train = [node for idx, node in enumerate(train_nodes) if idx not in removed_train]
    filtered_merged = [node for idx, node in enumerate(merged_nodes) if idx not in removed_merged]

    if len(filtered_train) == len(filtered_merged):
        return {
            "train_nodes": filtered_train,
            "merged_nodes": filtered_merged,
            "removed_train_indices": sorted(removed_train),
            "removed_merged_indices": sorted(removed_merged),
        }

    pairs = _order_preserving_match_pairs(filtered_train, filtered_merged, canvas_size)
    if pairs:
        matched_train = {i for i, _ in pairs}
        matched_merged = {j for _, j in pairs}
        if len(pairs) == min(len(filtered_train), len(filtered_merged)):
            extra_train_local = {idx for idx in range(len(filtered_train)) if idx not in matched_train}
            extra_merged_local = {idx for idx in range(len(filtered_merged)) if idx not in matched_merged}

            filtered_train = [node for idx, node in enumerate(filtered_train) if idx in matched_train]
            filtered_merged = [node for idx, node in enumerate(filtered_merged) if idx in matched_merged]

            train_index_map = [idx for idx in range(len(train_nodes)) if idx not in removed_train]
            merged_index_map = [idx for idx in range(len(merged_nodes)) if idx not in removed_merged]
            removed_train |= {train_index_map[idx] for idx in extra_train_local}
            removed_merged |= {merged_index_map[idx] for idx in extra_merged_local}

    return {
        "train_nodes": filtered_train,
        "merged_nodes": filtered_merged,
        "removed_train_indices": sorted(removed_train),
        "removed_merged_indices": sorted(removed_merged),
    }


def _build_alignment_occlusion_record(item: dict, idx: int) -> dict:
    meta = (item or {}).get("meta") or {}
    merged_node = (item or {}).get("merged_node")
    tag = str(meta.get("tag") or "").strip().lower()
    role = coarse_role(meta)
    can_be_occluded = tag in {"text", "image"} or (role == "simple_decor" and tag == "rect")
    can_occlude = tag == "image" or (tag == "rect" and is_opaque_rect_node(merged_node))
    return {
        "bbox": list(meta.get("bbox") or []),
        "order": int(meta.get("order") or (idx + 1)),
        "tag": tag,
        "can_be_occluded": can_be_occluded,
        "can_occlude": can_occlude,
    }


def _filter_alignment_nodes_by_occlusion(nodes: list[dict]) -> list[dict]:
    records = [_build_alignment_occlusion_record(item, idx) for idx, item in enumerate(nodes or [])]
    removed = find_fully_occluded_prior_indices(records, eps=1.0)
    if not removed:
        return list(nodes or [])
    return [item for idx, item in enumerate(nodes or []) if idx not in removed]


def _build_alignment_same_color_record(item: dict, idx: int) -> dict:
    meta = (item or {}).get("meta") or {}
    merged_node = (item or {}).get("merged_node")
    tag = str(meta.get("tag") or "").strip().lower()
    role = coarse_role(meta)
    paint = extract_paint_features_from_node(merged_node)
    fill = paint.get("fill")
    fill_alpha = int(fill[3]) if isinstance(fill, (tuple, list)) and len(fill) >= 4 else 0
    has_opaque_fill = fill_alpha >= 250
    cover_fill_tags = {"rect", "circle", "ellipse", "polygon", "path"}
    can_cover_same_color = tag == "image" or (tag in cover_fill_tags and has_opaque_fill)
    is_bg_candidate = tag in cover_fill_tags and has_opaque_fill
    can_be_pruned = tag != "image" and (
        tag == "text" or role == "simple_decor"
    )
    return {
        "bbox": list(meta.get("bbox") or []),
        "order": int(meta.get("order") or (idx + 1)),
        "tag": tag,
        "can_be_pruned": can_be_pruned,
        "can_cover_same_color": can_cover_same_color,
        "can_block_same_color": can_cover_same_color,
        "is_bg_candidate": is_bg_candidate,
        "fill": fill,
        "stroke": paint.get("stroke"),
        "stroke_visible": paint.get("stroke_visible"),
        "bg_fill": fill if is_bg_candidate else None,
    }


def _filter_alignment_nodes_by_same_color(nodes: list[dict]) -> list[dict]:
    records = [_build_alignment_same_color_record(item, idx) for idx, item in enumerate(nodes or [])]
    removed = find_same_color_camouflage_indices(records, eps=1.0)
    if not removed:
        return list(nodes or [])
    return [item for idx, item in enumerate(nodes or []) if idx not in removed]


def _is_same_bbox(box_a, box_b, tol: float = 1.0) -> bool:
    vals_a = [float(v) for v in list(box_a or [])[:4]]
    vals_b = [float(v) for v in list(box_b or [])[:4]]
    if len(vals_a) < 4 or len(vals_b) < 4:
        return False
    return max(abs(a - b) for a, b in zip(vals_a, vals_b)) <= float(tol)


def _find_fullscreen_image_mask_indices(nodes: list[dict], canvas_size: tuple[int, int], tol: float = 1.0) -> set[int]:
    prepared = []
    for idx, item in enumerate(nodes or []):
        meta = (item or {}).get("meta") or {}
        merged_node = (item or {}).get("merged_node")
        tag = str(meta.get("tag") or "").strip().lower()
        bbox = list(meta.get("bbox") or [])
        if not _is_fullscreen_bbox(bbox, canvas_size, tol=float(tol)):
            continue
        prepared.append(
            {
                "idx": idx,
                "order": int(meta.get("order") or (idx + 1)),
                "tag": tag,
                "bbox": bbox,
                "node": merged_node,
            }
        )

    removed: set[int] = set()
    fullscreen_images = [item for item in prepared if item["tag"] == "image"]
    if not fullscreen_images:
        return removed

    for item in prepared:
        if item["tag"] != "rect":
            continue
        if not is_opaque_rect_node(item["node"]):
            continue
        for image_item in fullscreen_images:
            if image_item["order"] >= item["order"]:
                continue
            if not _is_same_bbox(image_item["bbox"], item["bbox"], tol=float(tol)):
                continue
            removed.add(item["idx"])
            break
    return removed


def _bbox_contains(outer_bbox, inner_bbox, eps: float = 1.0) -> bool:
    outer = [float(v) for v in list(outer_bbox or [])[:4]]
    inner = [float(v) for v in list(inner_bbox or [])[:4]]
    if len(outer) < 4 or len(inner) < 4:
        return False
    return (
        inner[0] >= outer[0] - eps
        and inner[1] >= outer[1] - eps
        and inner[2] <= outer[2] + eps
        and inner[3] <= outer[3] + eps
    )


def _resolve_asset_path(asset_root: Path | None, asset_path: str | None) -> Path | None:
    raw = str(asset_path or "").strip()
    if not raw or raw.startswith("data:image/"):
        return None
    path = Path(raw)
    if path.is_absolute():
        return path if path.exists() else None
    if asset_root is not None:
        candidate = Path(asset_root) / path
        if candidate.exists():
            return candidate
    return path if path.exists() else None


def _load_image_alpha(image_path: Path, alpha_cache: dict[str, Image.Image]) -> Image.Image | None:
    cache_key = str(image_path)
    cached = alpha_cache.get(cache_key)
    if cached is not None:
        return cached
    try:
        with Image.open(image_path) as image:
            alpha = image.convert("RGBA").getchannel("A").copy()
    except Exception:
        return None
    alpha_cache[cache_key] = alpha
    return alpha


def _image_alpha_cover_ratio_for_bbox(
    image_bbox,
    target_bbox,
    *,
    image_path: Path,
    alpha_cache: dict[str, Image.Image],
    alpha_threshold: int = ALIGNMENT_IMAGE_COVER_ALPHA_THRESHOLD,
) -> float | None:
    alpha = _load_image_alpha(image_path, alpha_cache)
    if alpha is None:
        return None
    ix0, iy0, ix1, iy1 = [float(v) for v in list(image_bbox or [])[:4]]
    tx0, ty0, tx1, ty1 = [float(v) for v in list(target_bbox or [])[:4]]
    width = max(1e-6, ix1 - ix0)
    height = max(1e-6, iy1 - iy0)
    img_w, img_h = alpha.size
    left = max(0, min(img_w, int(math.floor((tx0 - ix0) / width * img_w))))
    top = max(0, min(img_h, int(math.floor((ty0 - iy0) / height * img_h))))
    right = max(0, min(img_w, int(math.ceil((tx1 - ix0) / width * img_w))))
    bottom = max(0, min(img_h, int(math.ceil((ty1 - iy0) / height * img_h))))
    if right <= left or bottom <= top:
        return None
    crop = alpha.crop((left, top, right, bottom))
    total = crop.width * crop.height
    if total <= 0:
        return None
    hist = crop.histogram()
    covered = sum(hist[int(alpha_threshold):])
    return float(covered) / float(total)


def _rescue_text_indices_from_image_holes(
    nodes: list[dict],
    removed_indices: set[int],
    *,
    asset_root: Path | None = None,
) -> tuple[set[int], dict[int, float]]:
    if not removed_indices:
        return set(), {}
    alpha_cache: dict[str, Image.Image] = {}
    rescued: set[int] = set()
    cover_ratios: dict[int, float] = {}
    indexed_nodes = list(nodes or [])
    for idx in sorted(removed_indices):
        if idx < 0 or idx >= len(indexed_nodes):
            continue
        item = indexed_nodes[idx] or {}
        meta = item.get("meta") or {}
        if str(meta.get("tag") or "").strip().lower() != "text":
            continue
        text_bbox = list(meta.get("bbox") or [])
        if len(text_bbox) < 4:
            continue
        for later in indexed_nodes[idx + 1:]:
            later_meta = (later or {}).get("meta") or {}
            if str(later_meta.get("tag") or "").strip().lower() != "image":
                continue
            image_bbox = list(later_meta.get("bbox") or [])
            if len(image_bbox) < 4 or not _bbox_contains(image_bbox, text_bbox, eps=1.0):
                continue
            image_path = _resolve_asset_path(asset_root, later_meta.get("asset_path"))
            if image_path is None:
                continue
            ratio = _image_alpha_cover_ratio_for_bbox(
                image_bbox,
                text_bbox,
                image_path=image_path,
                alpha_cache=alpha_cache,
            )
            if ratio is None:
                continue
            cover_ratios[idx] = ratio
            if ratio < ALIGNMENT_IMAGE_COVER_RATIO_THRESHOLD:
                rescued.add(idx)
            break
    return rescued, cover_ratios


def compute_alignment_filter_plan(nodes: list[dict], *, asset_root: Path | None = None) -> dict:
    indexed_nodes = list(enumerate(list(nodes or [])))
    removed_by_occlusion: set[int] = set()
    removed_by_same_color: set[int] = set()
    removed_by_fullscreen_mask: set[int] = set()
    rescued_text_from_image_holes: set[int] = set()
    image_cover_ratios: dict[int, float] = {}

    canvas_size = (1024, 1024)
    for item in nodes or []:
        bbox = ((item or {}).get("meta") or {}).get("bbox") or []
        if len(bbox) >= 4:
            canvas_size = (int(round(float(bbox[2]))), int(round(float(bbox[3]))))
            break

    if indexed_nodes:
        occlusion_records = [
            _build_alignment_occlusion_record(item, idx)
            for idx, (_, item) in enumerate(indexed_nodes)
        ]
        occlusion_removed_local = find_fully_occluded_prior_indices(occlusion_records, eps=1.0)
        removed_by_occlusion = {
            indexed_nodes[idx][0]
            for idx in occlusion_removed_local
            if 0 <= idx < len(indexed_nodes)
        }
        indexed_nodes = [
            pair for idx, pair in enumerate(indexed_nodes)
            if idx not in occlusion_removed_local
        ]

    if removed_by_occlusion:
        rescued_text_from_image_holes, image_cover_ratios = _rescue_text_indices_from_image_holes(
            [item for _, item in list(enumerate(list(nodes or [])))],
            removed_by_occlusion,
            asset_root=Path(asset_root) if asset_root is not None else None,
        )
        if rescued_text_from_image_holes:
            removed_by_occlusion -= rescued_text_from_image_holes
            indexed_nodes = [
                (orig_idx, item)
                for orig_idx, item in enumerate(list(nodes or []))
                if orig_idx not in removed_by_occlusion
            ]

    if indexed_nodes:
        fullscreen_removed_local = _find_fullscreen_image_mask_indices(
            [item for _, item in indexed_nodes],
            canvas_size,
            tol=1.0,
        )
        removed_by_fullscreen_mask = {
            indexed_nodes[idx][0]
            for idx in fullscreen_removed_local
            if 0 <= idx < len(indexed_nodes)
        }
        indexed_nodes = [
            pair for idx, pair in enumerate(indexed_nodes)
            if idx not in fullscreen_removed_local
        ]

    # Same-color camouflage pruning is disabled because it can remove valid
    # foreground text blocks that intentionally share colors with nearby filled
    # background elements.
    removed_by_same_color = set()

    removed_indices = removed_by_occlusion | removed_by_same_color | removed_by_fullscreen_mask
    filtered_nodes = [
        item for idx, item in enumerate(nodes or [])
        if idx not in removed_indices
    ]
    return {
        "filtered_nodes": filtered_nodes,
        "removed_indices": sorted(removed_indices),
        "removed_by_occlusion": sorted(removed_by_occlusion),
        "removed_by_same_color": sorted(removed_by_same_color),
        "removed_by_fullscreen_mask": sorted(removed_by_fullscreen_mask),
        "rescued_text_from_image_holes": sorted(rescued_text_from_image_holes),
        "image_cover_ratios": {str(k): round(float(v), 4) for k, v in image_cover_ratios.items()},
        "removed_count": len(removed_indices),
    }


def _prune_top_level_candidates_inplace(
    root,
    removed_indices: set[int],
    *,
    expected_count: int | None = None,
    label: str,
) -> int:
    if not removed_indices:
        return 0

    canvas_size = detect_canvas_size(root)
    candidates = _top_level_candidate_nodes(root, canvas_size)
    if expected_count is not None and len(candidates) != int(expected_count):
        raise ValueError(
            f"{label} top-level candidate count mismatch "
            f"({len(candidates)} vs expected {expected_count})"
        )

    removed = 0
    for idx, node in enumerate(candidates):
        if idx not in removed_indices:
            continue
        parent = node.getparent()
        if parent is None:
            continue
        parent.remove(node)
        removed += 1
    return removed


def prune_aligned_roots_inplace(train_root, merged_root, *, extra_roots=None, asset_root: Path | None = None) -> dict:
    canvas_size = detect_canvas_size(train_root)
    raw_train_nodes = _top_level_candidate_nodes(train_root, canvas_size)
    raw_merged_nodes = _top_level_candidate_nodes(merged_root, canvas_size)
    resolved = _resolve_candidate_alignment(raw_train_nodes, raw_merged_nodes, canvas_size)
    train_nodes = resolved["train_nodes"]
    merged_nodes = resolved["merged_nodes"]
    pre_removed_train = set(resolved["removed_train_indices"])
    pre_removed_merged = set(resolved["removed_merged_indices"])
    if len(train_nodes) != len(merged_nodes):
        raise ValueError(
            f"train/merged node count mismatch before alignment pruning "
            f"({len(train_nodes)} vs {len(merged_nodes)})"
        )

    nodes = []
    for idx, (train_node, merged_node) in enumerate(zip(train_nodes, merged_nodes), start=1):
        nodes.append(
            {
                "train_node": train_node,
                "merged_node": merged_node,
                "meta": _node_meta(merged_node, idx),
            }
        )

    plan = compute_alignment_filter_plan(nodes, asset_root=asset_root)
    removed_indices = set(plan["removed_indices"])
    if not removed_indices:
        if pre_removed_train or pre_removed_merged:
            plan["pre_removed_train_indices"] = sorted(pre_removed_train)
            plan["pre_removed_merged_indices"] = sorted(pre_removed_merged)
            expected_train_count = len(raw_train_nodes)
            expected_merged_count = len(raw_merged_nodes)
            _prune_top_level_candidates_inplace(
                train_root,
                pre_removed_train,
                expected_count=expected_train_count,
                label="train_root_pre",
            )
            _prune_top_level_candidates_inplace(
                merged_root,
                pre_removed_merged,
                expected_count=expected_merged_count,
                label="merged_root_pre",
            )
        return plan

    if pre_removed_train or pre_removed_merged:
        train_index_map = [idx for idx in range(len(raw_train_nodes)) if idx not in pre_removed_train]
        merged_index_map = [idx for idx in range(len(raw_merged_nodes)) if idx not in pre_removed_merged]
        removed_indices_train = pre_removed_train | {train_index_map[idx] for idx in removed_indices if 0 <= idx < len(train_index_map)}
        removed_indices_merged = pre_removed_merged | {merged_index_map[idx] for idx in removed_indices if 0 <= idx < len(merged_index_map)}
    else:
        removed_indices_train = set(removed_indices)
        removed_indices_merged = set(removed_indices)

    expected_train_count = len(raw_train_nodes)
    expected_merged_count = len(raw_merged_nodes)
    plan["pruned_train_count"] = _prune_top_level_candidates_inplace(
        train_root,
        removed_indices_train,
        expected_count=expected_train_count,
        label="train_root",
    )
    plan["pruned_merged_count"] = _prune_top_level_candidates_inplace(
        merged_root,
        removed_indices_merged,
        expected_count=expected_merged_count,
        label="merged_root",
    )

    extra_counts = []
    for idx, root in enumerate(list(extra_roots or []), start=1):
        extra_counts.append(
            _prune_top_level_candidates_inplace(
                root,
                removed_indices_merged,
                expected_count=expected_merged_count,
                label=f"extra_root[{idx}]",
            )
        )
    plan["pruned_extra_counts"] = extra_counts
    plan["pre_removed_train_indices"] = sorted(pre_removed_train)
    plan["pre_removed_merged_indices"] = sorted(pre_removed_merged)
    return plan


def _top_level_candidate_nodes(root, canvas_size: tuple[int, int]):
    nodes = []
    for child in list(root):
        if not isinstance(getattr(child, "tag", None), str):
            continue
        tag = qname_local(child).lower()
        if tag in _SKIPPED_TOP_LEVEL_TAGS:
            continue
        if tag in DRAWABLE_TAGS:
            drawables = [child]
        elif tag == "g":
            drawables = collect_drawable_elements(child)
        else:
            drawables = []
        if not drawables:
            continue
        bbox = visible_bbox_from_node(child)
        if bbox is None:
            continue
        nodes.append(child)
    return nodes


def _node_meta(node, idx: int) -> dict:
    drawables = [node] if qname_local(node).lower() in DRAWABLE_TAGS else collect_drawable_elements(node)
    primary_drawable = drawables[0] if drawables else node
    primary_tag = qname_local(primary_drawable).lower()

    bbox_raw = str(node.attrib.get("data-flow-bbox") or primary_drawable.attrib.get("data-flow-bbox") or "").strip()
    bbox = parse_bbox_attr(bbox_raw) if bbox_raw else None
    if bbox is None:
        bbox = visible_bbox_from_node(node) or [0.0, 0.0, 0.0, 0.0]

    node_type = str(
        node.attrib.get("data-flow-token-type")
        or primary_drawable.attrib.get("data-flow-token-type")
        or ("text" if primary_tag == "text" else "decor")
    ).strip().lower()
    explicit_model = str(node.attrib.get("data-flow-model-type") or primary_drawable.attrib.get("data-flow-model-type") or "").strip().lower()
    if explicit_model:
        node_model = explicit_model
    elif node_type == "text":
        node_model = "text"
    elif primary_tag == "image":
        node_model = "complex_raster"
    else:
        node_model = "decor"

    token_id = _derive_token_id(node, idx, primary_drawable=primary_drawable)

    text_value = str(node.attrib.get("data-flow-text") or primary_drawable.attrib.get("data-flow-text") or "").strip()
    if not text_value:
        text_value = "".join(node.itertext()).strip()
    if not text_value:
        text_value = None

    asset_path = str(node.attrib.get("data-flow-asset-path") or primary_drawable.attrib.get("data-flow-asset-path") or "").strip()
    if not asset_path:
        asset_path = _resolve_image_href(primary_drawable)

    return {
        "token_id": token_id,
        "tag": primary_tag or "rect",
        "type": node_type,
        "model": node_model,
        "bbox": [_round1(v) for v in bbox[:4]],
        "order": idx,
        "text": text_value,
        "asset_path": asset_path or None,
    }


def coarse_role(meta: dict) -> str:
    node_type = str(meta.get("type") or "").strip().lower()
    node_model = str(meta.get("model") or "").strip().lower()
    if node_type == "text":
        return "text"
    if node_model == "complex_raster":
        return "complex_decor"
    return "simple_decor"


def _clear_text_content(node) -> None:
    node.text = None
    for elem in node.iter():
        if qname_local(elem).lower() == "text":
            elem.text = None
        if elem.tail:
            elem.tail = None


def skeletonize_node(node, meta: dict):
    tag = str(meta.get("tag") or qname_local(node) or "rect").strip().lower() or "rect"
    placeholder = etree.Element(f"{{{SVG_NS}}}{tag}")
    placeholder.set("bbox", format_bbox(meta.get("bbox")))
    if tag == "image":
        placeholder.set("href", "__IMAGE__")
    return placeholder


def annotate_top_level_node(node, meta: dict, *, target: bool = False, annotation_mode: str = "minimal"):
    node_copy = copy.deepcopy(node)
    for attr_name in ANNOTATION_ATTRS:
        node_copy.attrib.pop(attr_name, None)

    if annotation_mode == "full":
        node_copy.set("data-token-id", str(meta["token_id"]))
        node_copy.set("data-node-type", str(meta["type"]))
        node_copy.set("data-node-tag", str(meta["tag"]))
        node_copy.set("data-node-model", str(meta["model"]))
        node_copy.set("data-order", str(int(meta["order"])))
        node_copy.set("data-bbox", format_bbox(meta["bbox"]))
    elif annotation_mode == "minimal":
        node_copy.set("data-role", coarse_role(meta))
    elif annotation_mode != "none":
        raise ValueError(f"Unsupported annotation mode: {annotation_mode}")

    if target:
        node_copy.set("data-target", "true")
    else:
        node_copy.attrib.pop("data-target", None)
    return node_copy


def clean_full_node(node, meta: dict, annotation_mode: str = "none", keep_top_level_id: bool = False):
    node_copy = copy.deepcopy(node)
    for elem in node_copy.iter():
        if not isinstance(getattr(elem, "tag", None), str):
            continue
        for attr_name in list(elem.attrib.keys()):
            attr_local = attr_name.split("}")[-1].lower()
            if attr_name.startswith("data-flow-") or attr_local in ANNOTATION_ATTRS:
                elem.attrib.pop(attr_name, None)
    if not keep_top_level_id:
        node_copy.attrib.pop("id", None)
    return annotate_top_level_node(node_copy, meta, target=False, annotation_mode=annotation_mode)


def build_skeleton_svg_doc(
    case_record: dict,
    target_token_id: str | None = None,
    target_order: int | None = None,
    compact: bool = True,
    annotation_mode: str = "minimal",
) -> str:
    root = etree.Element(f"{{{SVG_NS}}}svg", nsmap={None: SVG_NS})
    canvas_w, canvas_h = case_record["canvas_size"]
    root.set("viewBox", f"0 0 {canvas_w} {canvas_h}")
    for item in case_record["nodes"]:
        meta = item["meta"]
        is_target = meta["token_id"] == target_token_id
        if is_target and target_order is not None:
            is_target = int(meta["order"]) == int(target_order)
        skeleton_node = annotate_top_level_node(
            skeletonize_node(item["train_node"], meta),
            meta,
            target=is_target,
            annotation_mode=annotation_mode,
        )
        root.append(skeleton_node)
    svg_text = serialize_node(root, pretty_print=not compact)
    return compact_svg(svg_text) if compact else svg_text


def build_full_node_svg(item: dict, compact: bool = True, annotation_mode: str = "none", keep_top_level_id: bool = False) -> str:
    node = clean_full_node(item["merged_node"], item["meta"], annotation_mode=annotation_mode, keep_top_level_id=keep_top_level_id)
    svg_text = serialize_node(node, pretty_print=not compact)
    return compact_svg(svg_text) if compact else svg_text


def _load_bbox_overrides(case_dir: Path) -> dict[str, dict]:
    path = Path(case_dir) / BBOX_OVERRIDE_FILENAME
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}

    overrides = {}
    for token_id, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        bbox = entry.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        try:
            normalized_bbox = [_round1(float(v)) for v in list(bbox)[:4]]
        except Exception:
            continue
        normalized = {
            "bbox": normalized_bbox,
            "source": str(entry.get("source") or "bbox_override"),
        }
        order = entry.get("order")
        if order is not None:
            try:
                normalized["order"] = int(order)
            except Exception:
                pass
        overrides[str(token_id)] = normalized
    return overrides


def _apply_bbox_overrides(nodes: list[dict], overrides: dict[str, dict]) -> list[dict]:
    if not overrides:
        return list(nodes or [])

    order_lookup = {}
    for entry in overrides.values():
        order = entry.get("order")
        if order is not None and int(order) not in order_lookup:
            order_lookup[int(order)] = entry

    updated = []
    for item in list(nodes or []):
        meta = (item or {}).get("meta") or {}
        token_id = str(meta.get("token_id") or "").strip()
        order = meta.get("order")
        override = overrides.get(token_id)
        if override is None and order is not None:
            try:
                override = order_lookup.get(int(order))
            except Exception:
                override = None
        if override is not None:
            if "original_bbox" not in meta:
                meta["original_bbox"] = list(meta.get("bbox") or [])
            meta["bbox"] = list(override["bbox"])
            meta["bbox_source"] = str(override.get("source") or "bbox_override")
        updated.append(item)
    return updated


def _resolve_aligned_node_pairs(
    left_nodes,
    right_nodes,
    canvas_size: tuple[int, int],
) -> tuple[list[object], list[object]]:
    resolved = _resolve_candidate_alignment(left_nodes, right_nodes, canvas_size)
    return list(resolved["train_nodes"]), list(resolved["merged_nodes"])


def _alignment_node_summary(node, idx: int) -> dict:
    meta = _node_meta(node, idx)
    return {
        "index": int(idx),
        "token_id": str(meta.get("token_id") or ""),
        "tag": str(meta.get("tag") or ""),
        "type": str(meta.get("type") or ""),
        "model": str(meta.get("model") or ""),
        "bbox": list(meta.get("bbox") or []),
        "order": int(meta.get("order") or idx),
        "text": meta.get("text") or "",
        "asset_path": meta.get("asset_path") or "",
    }


def _write_alignment_mismatch_report(
    case_dir: Path,
    *,
    canvas_size: tuple[int, int],
    train_nodes,
    canonical_nodes,
    pairs: list[tuple[int, int]],
    reason: str,
) -> None:
    matched_train = {int(i) for i, _ in pairs}
    matched_merged = {int(j) for _, j in pairs}
    train_list = list(train_nodes or [])
    canonical_list = list(canonical_nodes or [])
    report = {
        "case_id": Path(case_dir).name,
        "reason": str(reason),
        "canvas_size": [int(canvas_size[0]), int(canvas_size[1])],
        "gt_train_node_count": len(train_list),
        "gt_merged_node_count": len(canonical_list),
        "matched_pair_count": len(pairs),
        "matched_pairs": [
            {
                "gt_train_index": int(train_idx) + 1,
                "gt_merged_index": int(merged_idx) + 1,
            }
            for train_idx, merged_idx in pairs
        ],
        "unmatched_gt_train_nodes": [
            _alignment_node_summary(node, idx + 1)
            for idx, node in enumerate(train_list)
            if idx not in matched_train
        ],
        "unmatched_gt_merged_nodes": [
            _alignment_node_summary(node, idx + 1)
            for idx, node in enumerate(canonical_list)
            if idx not in matched_merged
        ],
    }
    try:
        Path(case_dir, ALIGNMENT_MISMATCH_FILENAME).write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        pass


def _remove_stale_alignment_mismatch_report(case_dir: Path) -> None:
    try:
        Path(case_dir, ALIGNMENT_MISMATCH_FILENAME).unlink(missing_ok=True)
    except Exception:
        pass


def _align_case_nodes_with_mismatch_report(
    case_dir: Path,
    train_nodes,
    canonical_nodes,
    canvas_size: tuple[int, int],
) -> tuple[list[object], list[object | None], dict]:
    train_nodes = list(train_nodes or [])
    canonical_nodes = list(canonical_nodes or [])
    aligned_train, aligned_canonical = _resolve_aligned_node_pairs(train_nodes, canonical_nodes, canvas_size)
    if len(aligned_train) == len(aligned_canonical):
        if len(train_nodes) == len(canonical_nodes):
            _remove_stale_alignment_mismatch_report(case_dir)
            return aligned_train, aligned_canonical, {}

        pairs = _order_preserving_match_pairs(train_nodes, canonical_nodes, canvas_size)
        matched_train = {int(i) for i, _ in pairs}
        matched_merged = {int(j) for _, j in pairs}
        reason = (
            "gt_train/gt_merged raw node count mismatch; resolved by pruning "
            "unmatched nodes from comparison metadata while keeping gt_train as training target"
        )
        _write_alignment_mismatch_report(
            case_dir,
            canvas_size=canvas_size,
            train_nodes=train_nodes,
            canonical_nodes=canonical_nodes,
            pairs=pairs,
            reason=reason,
        )
        return aligned_train, aligned_canonical, {
            "alignment_mismatch_report": Path(case_dir, ALIGNMENT_MISMATCH_FILENAME).resolve().as_posix(),
            "gt_train_node_count": len(train_nodes),
            "gt_merged_node_count": len(canonical_nodes),
            "matched_pair_count": len(pairs),
            "unmatched_gt_train_count": len(train_nodes) - len(matched_train),
            "unmatched_gt_merged_count": len(canonical_nodes) - len(matched_merged),
        }

    pairs = _order_preserving_match_pairs(train_nodes, canonical_nodes, canvas_size)
    pair_by_train = {int(train_idx): int(merged_idx) for train_idx, merged_idx in pairs}
    matched_train = {int(i) for i, _ in pairs}
    matched_merged = {int(j) for _, j in pairs}

    # Keep gt_train as the source of truth. Extra gt_merged nodes are retained
    # only in the mismatch report so later train nodes do not shift alignment.
    reconciled_train = list(train_nodes)
    reconciled_canonical = [
        canonical_nodes[pair_by_train[idx]] if idx in pair_by_train else None
        for idx in range(len(train_nodes))
    ]
    reason = (
        "gt_train/gt_merged node count mismatch; kept gt_train order and "
        "matched gt_merged nodes by order-preserving tag/text/bbox similarity"
    )
    _write_alignment_mismatch_report(
        case_dir,
        canvas_size=canvas_size,
        train_nodes=train_nodes,
        canonical_nodes=canonical_nodes,
        pairs=pairs,
        reason=reason,
    )
    return reconciled_train, reconciled_canonical, {
        "alignment_mismatch_report": Path(case_dir, ALIGNMENT_MISMATCH_FILENAME).resolve().as_posix(),
        "gt_train_node_count": len(train_nodes),
        "gt_merged_node_count": len(canonical_nodes),
        "matched_pair_count": len(pairs),
        "unmatched_gt_train_count": len(train_nodes) - len(matched_train),
        "unmatched_gt_merged_count": len(canonical_nodes) - len(matched_merged),
    }


def _build_render_node_lookup(
    canonical_nodes,
    render_nodes,
    canvas_size: tuple[int, int],
) -> tuple[dict[tuple[str, int], object], dict[str, object], dict[int, object]]:
    canonical_aligned, render_aligned = _resolve_aligned_node_pairs(canonical_nodes, render_nodes, canvas_size)
    render_by_token_order: dict[tuple[str, int], object] = {}
    render_by_token: dict[str, object] = {}
    render_by_order: dict[int, object] = {}
    for idx, (canonical_node, render_node) in enumerate(zip(canonical_aligned, render_aligned), start=1):
        canonical_meta = _node_meta(canonical_node, idx)
        token_id = str(canonical_meta.get("token_id") or "").strip()
        order = int(canonical_meta.get("order") or idx)
        if token_id:
            render_by_token_order[(token_id, order)] = render_node
        if token_id and token_id not in render_by_token:
            render_by_token[token_id] = render_node
        if order not in render_by_order:
            render_by_order[order] = render_node
    return render_by_token_order, render_by_token, render_by_order


def _apply_render_bbox(meta: dict, render_node, order: int) -> dict:
    if render_node is None:
        return dict(meta)
    render_meta = _node_meta(render_node, order)
    updated = dict(meta)
    render_bbox = list(render_meta.get("bbox") or [])
    if len(render_bbox) >= 4:
        updated["bbox"] = render_bbox[:4]
        updated["bbox_source"] = "gt_merged_rander.svg"
    return updated


def load_case_alignment(case_dir: Path) -> dict:
    gt_root = read_svg_root(case_dir / "gt_train.svg")
    canonical_root = read_svg_root(case_dir / "gt_merged.svg")
    render_root = read_svg_root(case_dir / "gt_merged_rander.svg")
    canvas_size = detect_canvas_size(canonical_root)
    train_nodes = _top_level_candidate_nodes(gt_root, canvas_size)
    canonical_nodes = _top_level_candidate_nodes(canonical_root, canvas_size)
    train_nodes, canonical_nodes, alignment_meta = _align_case_nodes_with_mismatch_report(
        case_dir,
        train_nodes,
        canonical_nodes,
        canvas_size,
    )
    render_nodes = _top_level_candidate_nodes(render_root, canvas_size)
    lookup_canonical_nodes = [node for node in canonical_nodes if node is not None]
    render_by_token_order, render_by_token, render_by_order = _build_render_node_lookup(
        lookup_canonical_nodes,
        render_nodes,
        canvas_size,
    )
    nodes = []
    for idx, (train_node, canonical_node) in enumerate(zip(train_nodes, canonical_nodes), start=1):
        meta_source_node = canonical_node if canonical_node is not None else train_node
        meta = _node_meta(meta_source_node, idx)
        token_id = str(meta.get("token_id") or "").strip()
        order = int(meta.get("order") or idx)
        render_node = render_by_token_order.get((token_id, order))
        if render_node is None:
            render_node = render_by_order.get(order)
        if render_node is None:
            render_node = render_by_token.get(token_id)
        meta = _apply_render_bbox(meta, render_node, idx)
        nodes.append(
            {
                "train_node": train_node,
                "merged_node": canonical_node,
                "render_node": render_node,
                "meta": meta,
            }
        )
    nodes = compute_alignment_filter_plan(nodes, asset_root=case_dir)["filtered_nodes"]
    nodes = _apply_bbox_overrides(nodes, _load_bbox_overrides(case_dir))
    record = {
        "case_id": case_dir.name,
        "case_dir": case_dir,
        "canvas_size": canvas_size,
        "nodes": nodes,
    }
    if alignment_meta:
        record["alignment_mismatch"] = alignment_meta
    return record


def ensure_bbox_crop(case_dir: Path, bbox, crop_root: Path, token_id: str) -> Path:
    image_path = case_dir / "input.png"
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    image = Image.open(image_path).convert("RGBA")
    width, height = image.size
    vals = [float(v) for v in list(bbox or [])[:4]]
    if len(vals) < 4:
        vals = [0.0, 0.0, float(width), float(height)]
    x0 = max(0, min(width - 1, int(vals[0])))
    y0 = max(0, min(height - 1, int(vals[1])))
    x1 = max(x0 + 1, min(width, int(round(vals[2]))))
    y1 = max(y0 + 1, min(height, int(round(vals[3]))))
    crop = image.crop((x0, y0, x1, y1))
    crop_root.mkdir(parents=True, exist_ok=True)
    safe_token = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(token_id or "").strip()) or "token"
    out_path = crop_root / f"{safe_token}.png"
    crop.save(out_path)
    return out_path


def build_boxed_image(
    image: Image.Image,
    bbox,
    *,
    outline_color=(255, 0, 0, 255),
    fill_color=None,
    outline_width: int | None = None,
    pad: int = 12,
) -> Image.Image:
    base = image.convert("RGBA").copy()
    width, height = base.size
    vals = [float(v) for v in list(bbox or [])[:4]]
    if len(vals) < 4:
        vals = [0.0, 0.0, float(width), float(height)]
    x0 = max(0, min(width - 1, int(math.floor(vals[0] - pad))))
    y0 = max(0, min(height - 1, int(math.floor(vals[1] - pad))))
    x1 = max(x0 + 1, min(width, int(math.ceil(vals[2] + pad))))
    y1 = max(y0 + 1, min(height, int(math.ceil(vals[3] + pad))))
    short_side = max(1.0, min(float(vals[2]) - float(vals[0]), float(vals[3]) - float(vals[1])))
    if outline_width is None:
        if short_side < 48.0:
            outline_width = 2
        elif short_side <= 160.0:
            outline_width = 4
        else:
            outline_width = 6

    draw = ImageDraw.Draw(base, "RGBA")
    if fill_color is not None:
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), fill=fill_color)
    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=outline_color, width=max(1, int(outline_width)))
    return base


def save_boxed_image(
    image_path: Path,
    bbox,
    out_path: Path,
    *,
    outline_color=(255, 0, 0, 255),
    fill_color=None,
    outline_width: int | None = None,
    pad: int = 12,
) -> Path:
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    with Image.open(image_path) as image:
        boxed = build_boxed_image(
            image,
            bbox,
            outline_color=outline_color,
            fill_color=fill_color,
            outline_width=outline_width,
            pad=pad,
        )
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        boxed.save(out_path)
        return out_path


def ensure_bbox_boxed_image(case_dir: Path, bbox, boxed_root: Path, token_id: str) -> Path:
    image_path = case_dir / "input.png"
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    boxed_root.mkdir(parents=True, exist_ok=True)
    safe_token = re.sub(r"[^0-9A-Za-z_.-]+", "_", str(token_id or "").strip()) or "token"
    out_path = boxed_root / f"{safe_token}.png"
    return save_boxed_image(image_path, bbox, out_path)


def ensure_token_crop(case_dir: Path, item: dict, crop_root: Path) -> Path:
    bbox = ((item or {}).get("meta") or {}).get("bbox")
    token_id = ((item or {}).get("meta") or {}).get("token_id") or "token"
    return ensure_bbox_crop(case_dir, bbox, crop_root, str(token_id))


def iter_case_dirs(root: Path):
    if not root.exists():
        return
    for case_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        if not (case_dir / "input.png").exists():
            continue
        if not (case_dir / "gt_train.svg").exists():
            continue
        if not (case_dir / "gt_merged.svg").exists():
            continue
        if not (case_dir / "gt_merged_rander.svg").exists():
            continue
        yield case_dir


def dataset_entry(save_path: Path, dataset_info_path: Path) -> dict:
    return {
        "file_name": save_path.resolve().as_posix(),
        "formatting": "sharegpt",
        "columns": {
            "messages": "conversations",
            "images": "images",
        },
        "tags": {
            "role_tag": "from",
            "content_tag": "value",
            "user_tag": "human",
            "assistant_tag": "gpt",
        },
    }


def update_dataset_info(dataset_info_path: Path, dataset_name: str, entry: dict) -> None:
    if dataset_info_path.exists():
        try:
            dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in dataset_info file: {dataset_info_path}") from exc
        if not isinstance(dataset_info, dict):
            raise ValueError(f"dataset_info file must contain a JSON object: {dataset_info_path}")
    else:
        dataset_info = {}

    dataset_info[dataset_name] = entry
    dataset_info_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_info_path.write_text(json.dumps(dataset_info, ensure_ascii=False, indent=2), encoding="utf-8")
