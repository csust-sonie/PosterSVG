import argparse
import base64
import os
import re
import json
import copy
import math
import asyncio
import mimetypes
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET
import shutil

from PIL import Image
from sft_stage_utils import load_case_alignment, save_boxed_image, serialize_node
import unicodedata
try:
    import raster_aux
except ModuleNotFoundError:
    raster_aux = None

DEFAULT_INPUT_ROOT = Path.cwd()
DEFAULT_OUTPUT_ROOT = Path.cwd() / "stepreal"

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"

ET.register_namespace("", SVG_NS)
ET.register_namespace("xlink", XLINK_NS)

def resolve_step_output_dir(svg_path: Path, input_root: Path, output_root: Path) -> Path:
    input_root = Path(input_root)
    output_root = Path(output_root).resolve()
    svg_parent = svg_path.parent
    try:
        rel_parent = svg_parent.relative_to(input_root)
    except ValueError:
        # Fallback for callers that pass already-resolved real paths instead of
        # the symlink-preserving paths discovered under input_root.
        input_root_resolved = input_root.resolve()
        svg_parent_resolved = svg_parent.resolve()
        try:
            rel_parent = svg_parent_resolved.relative_to(input_root_resolved)
        except ValueError:
            rel_parent = Path(svg_path.stem)
    return output_root / rel_parent

CROP_PAD = 12
DRAWABLE_TAGS = {"image", "rect", "circle", "ellipse", "line", "polygon", "polyline", "path", "text"}
BBOX_OVERRIDE_FILENAME = "bbox_overrides.json"
HIGH_RISK_TEXT_RE = re.compile(r"writing-mode|vertical-rl|vertical-lr|<tspan\b|letter-spacing|transform=|rotate=", re.IGNORECASE)


def find_target_svgs(input_root: Path, target_svg_name: str) -> list[Path]:
    target_name = str(target_svg_name or "").strip()
    if not target_name:
        return []
    matches: list[Path] = []
    for root, _, files in os.walk(input_root, followlinks=True):
        if target_name in files:
            matches.append(Path(root) / target_name)
    return sorted(matches)


def strip_ns(tag: str) -> str:
    return tag.split("}")[-1]


def qname(ns: str, tag: str) -> str:
    return f"{{{ns}}}{tag}"


def to_float(x, default=0.0):
    if x is None:
        return default
    try:
        return float(str(x).replace("px", "").strip())
    except Exception:
        return default


def round1(x):
    return round(float(x), 1)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def write_text(path: Path, text: str):
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def union_bbox(bboxes):
    x1 = min(b[0] for b in bboxes)
    y1 = min(b[1] for b in bboxes)
    x2 = max(b[2] for b in bboxes)
    y2 = max(b[3] for b in bboxes)
    return [round1(x1), round1(y1), round1(x2), round1(y2)]


def crop_rect_from_bbox(bbox, canvas_w, canvas_h, pad=CROP_PAD):
    x1, y1, x2, y2 = (bbox or [0.0, 0.0, 0.0, 0.0])[:4]
    left = int(math.floor(clamp(min(x1, x2) - pad, 0, canvas_w)))
    top = int(math.floor(clamp(min(y1, y2) - pad, 0, canvas_h)))
    right = int(math.ceil(clamp(max(x1, x2) + pad, 0, canvas_w)))
    bottom = int(math.ceil(clamp(max(y1, y2) + pad, 0, canvas_h)))

    if right <= left:
        right = min(canvas_w, left + 1)
        left = max(0, right - 1)
    if bottom <= top:
        bottom = min(canvas_h, top + 1)
        top = max(0, bottom - 1)
    return [left, top, right, bottom]


def bbox_to_local(bbox, crop_rect):
    if not bbox or len(bbox) < 4 or not crop_rect or len(crop_rect) < 4:
        return [0.0, 0.0, 0.0, 0.0]
    left, top = float(crop_rect[0]), float(crop_rect[1])
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return [round1(x1 - left), round1(y1 - top), round1(x2 - left), round1(y2 - top)]


def intersect_bbox_with_rect(bbox, rect):
    if not bbox or len(bbox) < 4 or not rect or len(rect) < 4:
        return [0.0, 0.0, 0.0, 0.0]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    left, top, right, bottom = [float(v) for v in rect[:4]]
    ix1 = max(min(x1, x2), left)
    iy1 = max(min(y1, y2), top)
    ix2 = min(max(x1, x2), right)
    iy2 = min(max(y1, y2), bottom)
    if ix2 <= ix1 or iy2 <= iy1:
        return [0.0, 0.0, 0.0, 0.0]
    return [round1(ix1), round1(iy1), round1(ix2), round1(iy2)]

def normalize_bbox(bbox, canvas_w, canvas_h):
    x1, y1, x2, y2 = (bbox or [0.0, 0.0, 0.0, 0.0])[:4]

    x1 = float(x1)
    y1 = float(y1)
    x2 = float(x2)
    y2 = float(y2)

    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    cx = x1 + w / 2.0
    cy = y1 + h / 2.0

    cw = max(float(canvas_w), 1.0)
    ch = max(float(canvas_h), 1.0)

    bbox_norm = [
        round(x1 / cw, 6),
        round(y1 / ch, 6),
        round(x2 / cw, 6),
        round(y2 / ch, 6),
    ]
    center_norm = [
        round(cx / cw, 6),
        round(cy / ch, 6),
    ]
    size_norm = [
        round(w / cw, 6),
        round(h / ch, 6),
    ]

    return {
        "bbox_norm": bbox_norm,
        "center_norm": center_norm,
        "size_norm": size_norm,
    }


def _bbox_area(bbox):
    if not bbox or len(bbox) < 4:
        return 0.0
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _bbox_iou(a, b):
    if _bbox_area(a) <= 0.0 or _bbox_area(b) <= 0.0:
        return 0.0
    ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    union = _bbox_area(a) + _bbox_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def _bbox_center_distance(a, b):
    if not a or len(a) < 4 or not b or len(b) < 4:
        return 0.0
    acx = (float(a[0]) + float(a[2])) * 0.5
    acy = (float(a[1]) + float(a[3])) * 0.5
    bcx = (float(b[0]) + float(b[2])) * 0.5
    bcy = (float(b[1]) + float(b[3])) * 0.5
    return math.hypot(acx - bcx, acy - bcy)


def _bbox_aspect_kind(bbox):
    if _bbox_area(bbox) <= 0.0:
        return "invalid"
    width = max(1e-6, float(bbox[2]) - float(bbox[0]))
    height = max(1e-6, float(bbox[3]) - float(bbox[1]))
    ratio = height / width
    if ratio >= 1.8:
        return "tall"
    if ratio <= (1.0 / 1.8):
        return "wide"
    return "mid"


def _is_large_bbox_mismatch(old_bbox, new_bbox):
    if _bbox_area(old_bbox) <= 0.0 or _bbox_area(new_bbox) <= 0.0:
        return False
    if _bbox_iou(old_bbox, new_bbox) < 0.5:
        return True
    if _bbox_center_distance(old_bbox, new_bbox) >= 80.0:
        return True
    old_kind = _bbox_aspect_kind(old_bbox)
    new_kind = _bbox_aspect_kind(new_bbox)
    if {old_kind, new_kind} == {"tall", "wide"}:
        return True
    deltas = [abs(float(x) - float(y)) for x, y in zip(list(old_bbox)[:4], list(new_bbox)[:4])]
    return any(delta >= 48.0 for delta in deltas)


def _is_high_risk_text_step(slot, gt_svg_text: str) -> bool:
    slot_type = str((slot or {}).get("type") or "").strip().lower()
    slot_role = str((slot or {}).get("role") or "").strip().lower()
    canonical_tag = str((slot or {}).get("canonical_tag") or "").strip().lower()
    if slot_type != "text" and slot_role != "text" and canonical_tag != "text":
        return False
    return bool(HIGH_RISK_TEXT_RE.search(str(gt_svg_text or "")))


def _pixel_bbox_from_png_alpha(png_path: Path):
    with Image.open(png_path) as image:
        alpha_bbox = image.convert("RGBA").getchannel("A").getbbox()
    if alpha_bbox is None:
        return None
    x1, y1, x2, y2 = alpha_bbox
    return [round1(x1), round1(y1), round1(x2), round1(y2)]


def _pixel_bbox_from_png_bytes_alpha(png_bytes: bytes):
    with Image.open(BytesIO(png_bytes)) as image:
        alpha_bbox = image.convert("RGBA").getchannel("A").getbbox()
    if alpha_bbox is None:
        return None
    x1, y1, x2, y2 = alpha_bbox
    return [round1(x1), round1(y1), round1(x2), round1(y2)]


def _pixel_bbox_from_gt_svg(gt_svg_text: str, out_png: Path, canvas_w: int, canvas_h: int, font_files=None):
    render_svg_to_png(gt_svg_text, out_png, canvas_w, canvas_h, font_files or [])
    return _pixel_bbox_from_png_alpha(out_png)


async def _compute_case_pixel_bboxes_async(step_gt_svgs, canvas_w: int, canvas_h: int, font_files=None):
    if not step_gt_svgs:
        return {}
    if raster_aux is None:
        raise RuntimeError("raster_aux/playwright is unavailable; pixel bbox export cannot run in this environment.")

    render_async = getattr(raster_aux, "render_svg_to_png_bytes_async", None)
    browser_session_cls = getattr(raster_aux, "BrowserSession", None)
    if render_async is None or browser_session_cls is None:
        raise RuntimeError("raster_aux browser reuse helpers are unavailable")

    results = {}
    async with browser_session_cls() as browser_session:
        for step_index, gt_svg_text in step_gt_svgs:
            png_bytes = await render_async(
                gt_svg_text,
                canvas_w,
                canvas_h,
                font_files or [],
                False,
                browser=browser_session.browser,
            )
            results[int(step_index)] = _pixel_bbox_from_png_bytes_alpha(png_bytes)
    return results


def _compute_case_pixel_bboxes(step_gt_svgs, canvas_w: int, canvas_h: int, font_files=None):
    if not step_gt_svgs:
        return {}
    try:
        return asyncio.run(
            _compute_case_pixel_bboxes_async(
                step_gt_svgs,
                canvas_w,
                canvas_h,
                font_files or [],
            )
        )
    except Exception as exc:
        print(f"[INFO] pixel bbox browser reuse fallback: {type(exc).__name__}: {exc}")
        return {}


def _bbox_override_path(case_dir: Path) -> Path:
    return Path(case_dir) / BBOX_OVERRIDE_FILENAME


def _save_case_bbox_overrides(case_dir: Path, overrides: dict):
    path = _bbox_override_path(case_dir)
    if not overrides:
        if path.exists():
            path.unlink()
        return
    normalized = {}
    for token_id, entry in sorted(overrides.items()):
        if not isinstance(entry, dict):
            continue
        bbox = entry.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) < 4:
            continue
        record = {
            "bbox": [round1(v) for v in list(bbox)[:4]],
            "source": str(entry.get("source") or "pixel_gt_svg"),
        }
        order = entry.get("order")
        if order is not None:
            record["order"] = int(order)
        normalized[str(token_id)] = record
    if not normalized:
        if path.exists():
            path.unlink()
        return
    write_text(path, json.dumps(normalized, ensure_ascii=False, indent=2))


def extract_svg_inner(svg_text: str) -> str:
    if not svg_text:
        return ""
    svg_text = svg_text.strip()
    m = re.search(r"<svg\b[^>]*>(.*)</svg>\s*$", svg_text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return svg_text


def build_local_svg_doc(svg_text: str, crop_rect):
    left, top, right, bottom = [int(v) for v in (crop_rect or [0, 0, 1, 1])[:4]]
    crop_w = max(1, right - left)
    crop_h = max(1, bottom - top)
    inner = extract_svg_inner(svg_text)
    root = ET.Element(
        qname(SVG_NS, "svg"),
        {
            "width": str(crop_w),
            "height": str(crop_h),
            "viewBox": f"0 0 {crop_w} {crop_h}",
        },
    )
    group = ET.SubElement(
        root,
        qname(SVG_NS, "g"),
        {"transform": f"translate({-left} {-top})"},
    )
    if inner:
        wrapper = ET.fromstring(
            f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK_NS}">{inner}</svg>'
        )
        for child in list(wrapper):
            group.append(child)
    _sanitize_svg_output_tree(root)
    return ET.tostring(root, encoding="unicode")

def detect_canvas_size(root):
    w = to_float(root.attrib.get("width"), 0)
    h = to_float(root.attrib.get("height"), 0)
    if w > 0 and h > 0:
        return int(math.ceil(w)), int(math.ceil(h))

    view_box = root.attrib.get("viewBox")
    if view_box:
        parts = re.split(r"[,\s]+", view_box.strip())
        if len(parts) == 4:
            return int(math.ceil(float(parts[2]))), int(math.ceil(float(parts[3])))

    return 1024, 1024


def rect_bbox(elem):
    x = to_float(elem.attrib.get("x"))
    y = to_float(elem.attrib.get("y"))
    w = to_float(elem.attrib.get("width"))
    h = to_float(elem.attrib.get("height"))
    return [round1(x), round1(y), round1(x + w), round1(y + h)]


def circle_bbox(elem):
    cx = to_float(elem.attrib.get("cx"))
    cy = to_float(elem.attrib.get("cy"))
    r = to_float(elem.attrib.get("r"))
    return [round1(cx - r), round1(cy - r), round1(cx + r), round1(cy + r)]


def ellipse_bbox(elem):
    cx = to_float(elem.attrib.get("cx"))
    cy = to_float(elem.attrib.get("cy"))
    rx = to_float(elem.attrib.get("rx"))
    ry = to_float(elem.attrib.get("ry"))
    return [round1(cx - rx), round1(cy - ry), round1(cx + rx), round1(cy + ry)]


def line_bbox(elem):
    x1 = to_float(elem.attrib.get("x1"))
    y1 = to_float(elem.attrib.get("y1"))
    x2 = to_float(elem.attrib.get("x2"))
    y2 = to_float(elem.attrib.get("y2"))
    return [round1(min(x1, x2)), round1(min(y1, y2)), round1(max(x1, x2)), round1(max(y1, y2))]


def points_bbox(elem):
    nums = re.findall(r"[-+]?\d*\.?\d+", elem.attrib.get("points", "") or "")
    vals = [float(n) for n in nums]
    if len(vals) < 2:
        return [0.0, 0.0, 0.0, 0.0]
    xs = vals[0::2]
    ys = vals[1::2]
    return [round1(min(xs)), round1(min(ys)), round1(max(xs)), round1(max(ys))]


def path_bbox_rough(d):
    token_re = re.compile(r"[MmZzLlHhVvCcSsQqTtAa]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")
    tokens = token_re.findall(d or "")
    if not tokens:
        return [0.0, 0.0, 0.0, 0.0]

    points = []
    current = [0.0, 0.0]
    subpath_start = [0.0, 0.0]
    command = None
    idx = 0

    def is_command(value):
        return len(value) == 1 and value.isalpha()

    def has_number(offset=0):
        return idx + offset < len(tokens) and not is_command(tokens[idx + offset])

    def read_number():
        nonlocal idx
        value = float(tokens[idx])
        idx += 1
        return value

    def add_point(x, y, relative=False):
        if relative:
            x += current[0]
            y += current[1]
        current[0] = x
        current[1] = y
        points.append((x, y))

    while idx < len(tokens):
        if is_command(tokens[idx]):
            command = tokens[idx]
            idx += 1
        if command is None:
            break

        cmd = command
        lower = cmd.lower()
        relative = cmd.islower()

        if lower == "z":
            current = list(subpath_start)
            points.append(tuple(current))
            command = None
            continue

        if lower == "m":
            first = True
            while has_number(1):
                x = read_number()
                y = read_number()
                add_point(x, y, relative=relative)
                if first:
                    subpath_start = list(current)
                    first = False
                command = "l" if relative else "L"
                if idx >= len(tokens) or is_command(tokens[idx]):
                    break
            continue

        if lower == "l":
            while has_number(1):
                add_point(read_number(), read_number(), relative=relative)
                if idx >= len(tokens) or is_command(tokens[idx]):
                    break
            continue

        if lower == "h":
            while has_number():
                x = read_number()
                if relative:
                    x += current[0]
                add_point(x, current[1])
                if idx >= len(tokens) or is_command(tokens[idx]):
                    break
            continue

        if lower == "v":
            while has_number():
                y = read_number()
                if relative:
                    y += current[1]
                add_point(current[0], y)
                if idx >= len(tokens) or is_command(tokens[idx]):
                    break
            continue

        if lower == "c":
            while has_number(5):
                base_x, base_y = current
                coords = [read_number() for _ in range(6)]
                curve_points = list(zip(coords[0::2], coords[1::2]))
                if relative:
                    curve_points = [(base_x + x, base_y + y) for x, y in curve_points]
                for x, y in curve_points[:-1]:
                    points.append((x, y))
                add_point(curve_points[-1][0], curve_points[-1][1])
                if idx >= len(tokens) or is_command(tokens[idx]):
                    break
            continue

        if lower == "s" or lower == "q":
            while has_number(3):
                base_x, base_y = current
                coords = [read_number() for _ in range(4)]
                curve_points = list(zip(coords[0::2], coords[1::2]))
                if relative:
                    curve_points = [(base_x + x, base_y + y) for x, y in curve_points]
                for x, y in curve_points[:-1]:
                    points.append((x, y))
                add_point(curve_points[-1][0], curve_points[-1][1])
                if idx >= len(tokens) or is_command(tokens[idx]):
                    break
            continue

        if lower == "t":
            while has_number(1):
                add_point(read_number(), read_number(), relative=relative)
                if idx >= len(tokens) or is_command(tokens[idx]):
                    break
            continue

        if lower == "a":
            while has_number(6):
                base_x, base_y = current
                _rx = read_number()
                _ry = read_number()
                _rotation = read_number()
                _large_arc = read_number()
                _sweep = read_number()
                x = read_number()
                y = read_number()
                if relative:
                    x += base_x
                    y += base_y
                add_point(x, y)
                if idx >= len(tokens) or is_command(tokens[idx]):
                    break
            continue

        # Unknown command: consume numeric pairs as a conservative fallback.
        while has_number(1):
            add_point(read_number(), read_number(), relative=False)
            if idx >= len(tokens) or is_command(tokens[idx]):
                break

    if not points:
        return [0.0, 0.0, 0.0, 0.0]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return [round1(min(xs)), round1(min(ys)), round1(max(xs)), round1(max(ys))]


def _estimate_text_run_bbox(x, y, fs, text_value, anchor="start"):
    width = 0.0
    for ch in text_value or "":
        if "\u4e00" <= ch <= "\u9fff":
            width += fs
        else:
            width += fs * 0.6

    height = fs * 1.2
    if anchor == "middle":
        x1 = x - width / 2
        x2 = x + width / 2
    elif anchor == "end":
        x1 = x - width
        x2 = x
    else:
        x1 = x
        x2 = x + width

    y1 = y - fs
    y2 = y1 + height
    return [round1(x1), round1(y1), round1(x2), round1(y2)]


def _text_chunks_for_matching(elem):
    chunks = []
    direct_text = (elem.text or "").strip()
    if direct_text:
        chunks.append(direct_text)
    for child in list(elem):
        if not isinstance(getattr(child, "tag", None), str):
            continue
        if strip_ns(child.tag) != "tspan":
            tail = (child.tail or "").strip()
            if tail:
                chunks.append(tail)
            continue
        chunk = "".join(child.itertext()).strip()
        if chunk:
            chunks.append(chunk)
        tail = (child.tail or "").strip()
        if tail:
            chunks.append(tail)
    return [chunk for chunk in chunks if chunk]


def text_content_for_matching(elem):
    chunks = _text_chunks_for_matching(elem)
    if chunks:
        return " ".join(chunks).strip()
    return "".join(elem.itertext()).strip()


def text_anchor_xy(elem):
    x = to_float(elem.attrib.get("x"), None)
    y = to_float(elem.attrib.get("y"), None)
    if x is not None and y is not None:
        return x, y
    for child in list(elem):
        if not isinstance(getattr(child, "tag", None), str):
            continue
        if strip_ns(child.tag) != "tspan":
            continue
        tx = to_float(child.attrib.get("x"), None)
        ty = to_float(child.attrib.get("y"), None)
        if tx is not None and ty is not None:
            return tx, ty
    return None, None


def text_element_bbox(elem):
    fs_default = to_float(elem.attrib.get("font-size"), 20.0)
    anchor_default = elem.attrib.get("text-anchor", "start")
    base_x = to_float(elem.attrib.get("x"), None)
    base_y = to_float(elem.attrib.get("y"), None)
    boxes = []

    direct_text = (elem.text or "").strip()
    if direct_text and base_x is not None and base_y is not None:
        boxes.append(_estimate_text_run_bbox(base_x, base_y, fs_default, direct_text, anchor_default))

    current_x = base_x
    current_y = base_y
    for child in list(elem):
        if not isinstance(getattr(child, "tag", None), str):
            continue
        if strip_ns(child.tag) != "tspan":
            tail = (child.tail or "").strip()
            if tail and current_x is not None and current_y is not None:
                boxes.append(_estimate_text_run_bbox(current_x, current_y, fs_default, tail, anchor_default))
            continue

        chunk = "".join(child.itertext()).strip()
        fs = to_float(child.attrib.get("font-size"), fs_default)
        anchor = child.attrib.get("text-anchor", anchor_default)
        x = to_float(child.attrib.get("x"), current_x)
        y = to_float(child.attrib.get("y"), current_y)
        dx = to_float(child.attrib.get("dx"), 0.0)
        dy = to_float(child.attrib.get("dy"), 0.0)
        if x is not None:
            x += dx
        if y is not None:
            y += dy
        if chunk and x is not None and y is not None:
            boxes.append(_estimate_text_run_bbox(x, y, fs, chunk, anchor))
            current_x = x
            current_y = y
        tail = (child.tail or "").strip()
        if tail and current_x is not None and current_y is not None:
            boxes.append(_estimate_text_run_bbox(current_x, current_y, fs_default, tail, anchor_default))

    if boxes:
        return union_bbox(boxes)

    text_value = "".join(elem.itertext()).strip()
    x = to_float(elem.attrib.get("x"))
    y = to_float(elem.attrib.get("y"))
    return _estimate_text_run_bbox(x, y, fs_default, text_value, anchor_default)


def text_bbox(elem, text_value):
    x = to_float(elem.attrib.get("x"))
    y = to_float(elem.attrib.get("y"))
    fs = to_float(elem.attrib.get("font-size"), 20.0)
    anchor = elem.attrib.get("text-anchor", "start")
    return _estimate_text_run_bbox(x, y, fs, text_value, anchor)


def element_bbox(elem):
    tag = strip_ns(elem.tag)
    if tag in {"image", "rect"}:
        return rect_bbox(elem)
    if tag == "circle":
        return circle_bbox(elem)
    if tag == "ellipse":
        return ellipse_bbox(elem)
    if tag == "line":
        return line_bbox(elem)
    if tag in {"polygon", "polyline"}:
        return points_bbox(elem)
    if tag == "path":
        return path_bbox_rough(elem.attrib.get("d", ""))
    if tag == "text":
        return text_element_bbox(elem)
    return [0.0, 0.0, 0.0, 0.0]


def static_svg_visible_bbox(svg_text: str):
    try:
        root = ET.fromstring(svg_text)
    except Exception:
        return None

    boxes = []
    for elem in root.iter():
        if not isinstance(elem.tag, str):
            continue
        tag = strip_ns(elem.tag)
        if tag in {"svg", "defs", "style", "desc", "title", "metadata", "g", "tspan"}:
            continue
        if tag not in DRAWABLE_TAGS:
            continue
        bbox = element_bbox(elem)
        if not bbox or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        if x2 <= x1 and y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])

    if not boxes:
        return None
    return union_bbox(boxes)


def elem_to_string(elem):
    return ET.tostring(elem, encoding="unicode")


def extract_simple_text_style(elem):
    if strip_ns(elem.tag) != "text":
        return None
    return {
        "fill": (elem.attrib.get("fill") or "").strip(),
        "font_family": (elem.attrib.get("font-family") or "").strip(),
        "font_size": (elem.attrib.get("font-size") or "").strip(),
        "font_weight": (elem.attrib.get("font-weight") or "").strip(),
    }


def collect_drawable_elements(root):
    return [elem for elem in root.iter() if strip_ns(elem.tag) in DRAWABLE_TAGS]


def _visible_bbox_from_drawables(drawables):
    boxes = []
    for drawable in drawables:
        bbox = element_bbox(drawable)
        if not bbox or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        if x2 <= x1 and y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
    if not boxes:
        return None
    return union_bbox(boxes)


def _resolve_image_href(elem):
    href_key = qname(XLINK_NS, "href")
    return (
        str(elem.attrib.get("href") or "").strip()
        or str(elem.attrib.get(href_key) or "").strip()
        or None
    )


def _derive_elem_id(node, fallback_idx, primary_drawable=None):
    candidate_ids = []
    if node is not None:
        candidate_ids.append(str(node.attrib.get("id") or "").strip())
    if primary_drawable is not None:
        candidate_ids.append(str(primary_drawable.attrib.get("id") or "").strip())
        if strip_ns(primary_drawable.tag) == "image":
            href = _resolve_image_href(primary_drawable)
            if href:
                candidate_ids.append(Path(href).stem.strip())

    for candidate in candidate_ids:
        if candidate:
            return candidate
    return f"elem_{fallback_idx:04d}"


def _build_plain_target_elements(root):
    canvas_w, canvas_h = detect_canvas_size(root)
    elements = []
    for idx, child in enumerate(list(root), start=1):
        if not isinstance(getattr(child, "tag", None), str):
            continue

        child_tag = strip_ns(child.tag)
        if child_tag in {"defs", "style", "desc", "title", "metadata"}:
            continue

        if child_tag in DRAWABLE_TAGS:
            drawables = [child]
            primary_drawable = child
        elif child_tag == "g":
            drawables = collect_drawable_elements(child)
            primary_drawable = drawables[0] if drawables else None
        else:
            continue

        if not drawables or primary_drawable is None:
            continue

        bbox = _visible_bbox_from_drawables(drawables)
        if bbox is None:
            continue

        primary_tag = strip_ns(primary_drawable.tag)
        text_nodes = [elem for elem in drawables if strip_ns(elem.tag) == "text"]
        elem_type = "text" if text_nodes and len(text_nodes) == len(drawables) else "decor"
        model_type = "text" if elem_type == "text" else ("complex_raster" if primary_tag == "image" else "decor")
        text_node = text_nodes[0] if text_nodes else None
        text_value = text_content_for_matching(child) if elem_type == "text" else None
        asset_path = _resolve_image_href(primary_drawable) if primary_tag == "image" else None

        text_x = None
        text_y = None
        if text_node is not None:
            text_x, text_y = text_anchor_xy(text_node)

        elements.append(
            {
                "elem_id": _derive_elem_id(child, idx, primary_drawable=primary_drawable),
                "node_index": len(elements),
                "tag": primary_tag,
                "type": elem_type,
                "model_type": model_type,
                "bbox": [round1(bbox[0]), round1(bbox[1]), round1(bbox[2]), round1(bbox[3])],
                "cx": round1((bbox[0] + bbox[2]) / 2),
                "cy": round1((bbox[1] + bbox[3]) / 2),
                "text": text_value,
                "svg": elem_to_string(child),
                "source_ids": [],
                "render_ids": [],
                "asset_path": asset_path,
                "text_x": text_x,
                "text_y": text_y,
                "simple_style": extract_simple_text_style(text_node) if text_node is not None else None,
                "merged_order": idx,
            }
        )
    return elements


def _iter_group_drawables(node, group_id=None):
    if not isinstance(node.tag, str):
        return
    tag = strip_ns(node.tag)
    current_group_id = group_id
    if tag == "g":
        node_group_id = str(node.attrib.get("id") or "").strip()
        if node_group_id in {"decor", "texts"}:
            current_group_id = node_group_id
    elif tag in DRAWABLE_TAGS:
        yield node, current_group_id

    for child in list(node):
        yield from _iter_group_drawables(child, current_group_id)


def build_elements_from_merged_svg(root):
    def _first_drawable_descendant(node):
        for child in node.iter():
            if not isinstance(child.tag, str):
                continue
            tag = strip_ns(child.tag)
            if tag in DRAWABLE_TAGS:
                return child
        return None

    token_wrappers = []
    for child in list(root):
        if not isinstance(getattr(child, "tag", None), str):
            continue
        child_id = str(child.attrib.get("id") or "").strip()
        if child.attrib.get("data-flow-token-id") or child_id == "bg_0":
            token_wrappers.append(child)

    if token_wrappers:
        elements = []
        for idx, wrapper in enumerate(token_wrappers, start=1):
            elem_id = str(wrapper.attrib.get("data-flow-token-id") or wrapper.attrib.get("id") or f"elem_{idx:04d}")
            elem_type = str(wrapper.attrib.get("data-flow-token-type") or "decor")
            model_type = str(wrapper.attrib.get("data-flow-model-type") or elem_type)
            source_ids_raw = str(wrapper.attrib.get("data-flow-source-ids") or "").strip()
            render_ids_raw = str(wrapper.attrib.get("data-flow-render-ids") or "").strip()
            bbox_raw = str(wrapper.attrib.get("data-flow-bbox") or "").strip()
            asset_path = str(wrapper.attrib.get("data-flow-asset-path") or "").strip() or None
            bbox_vals = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", bbox_raw)[:4]]
            bbox = [round1(v) for v in bbox_vals] if len(bbox_vals) == 4 else None

            drawable = _first_drawable_descendant(wrapper)
            tag = strip_ns(drawable.tag) if drawable is not None else (elem_type if elem_type != "background" else "image")
            text_value = str(wrapper.attrib.get("data-flow-text") or "").strip() or (text_content_for_matching(drawable) if drawable is not None and tag == "text" else None)

            if bbox is None and drawable is not None:
                bbox = element_bbox(drawable)
            if bbox is None:
                bbox = [0.0, 0.0, 0.0, 0.0]

            text_x = None
            text_y = None
            if elem_type == "text" and drawable is not None:
                text_x, text_y = text_anchor_xy(drawable)
            simple_style = extract_simple_text_style(drawable) if elem_type == "text" and drawable is not None else None

            elements.append(
                {
                    "elem_id": elem_id,
                    "node_index": len(elements),
                    "tag": tag,
                    "type": elem_type,
                    "model_type": model_type,
                    "bbox": [round1(bbox[0]), round1(bbox[1]), round1(bbox[2]), round1(bbox[3])],
                    "cx": round1((bbox[0] + bbox[2]) / 2),
                    "cy": round1((bbox[1] + bbox[3]) / 2),
                    "text": text_value,
                    "svg": elem_to_string(wrapper),
                    "source_ids": [sid for sid in source_ids_raw.split("|") if sid],
                    "render_ids": [sid for sid in render_ids_raw.split("|") if sid],
                    "asset_path": asset_path,
                    "text_x": text_x,
                    "text_y": text_y,
                    "simple_style": simple_style,
                    "merged_order": idx,
                }
            )
        return elements

    elements = []
    for idx, (elem, group_id) in enumerate(_iter_group_drawables(root), start=1):
        tag = strip_ns(elem.tag)
        if group_id not in {"decor", "texts"}:
            continue
        elem_type = "text" if group_id == "texts" or tag == "text" else "decor"
        text_value = text_content_for_matching(elem) if tag == "text" else None
        bbox = element_bbox(elem)
        x1, y1, x2, y2 = (bbox + [0.0, 0.0, 0.0, 0.0])[:4]
        text_x = None
        text_y = None
        if elem_type == "text":
            text_x, text_y = text_anchor_xy(elem)
        simple_style = extract_simple_text_style(elem) if elem_type == "text" else None
        elements.append(
            {
                "elem_id": str(elem.attrib.get("id") or f"elem_{idx:04d}"),
                "node_index": len(elements),
                "tag": tag,
                "type": elem_type,
                "bbox": [round1(x1), round1(y1), round1(x2), round1(y2)],
                "cx": round1((x1 + x2) / 2),
                "cy": round1((y1 + y2) / 2),
                "text": text_value,
                "svg": elem_to_string(elem),
                "source_ids": [],
                "text_x": text_x,
                "text_y": text_y,
                "simple_style": simple_style,
                "merged_order": idx,
            }
        )
    if elements:
        return elements
    return _build_plain_target_elements(root)


def _normalize_bbox_values(values):
    vals = list(values or [])
    if len(vals) < 4:
        return None
    try:
        return [round1(vals[0]), round1(vals[1]), round1(vals[2]), round1(vals[3])]
    except Exception:
        return None


def _canonical_order_value(item, fallback_idx):
    for key in ("merged_order", "order"):
        value = (item or {}).get(key)
        if value is None:
            continue
        try:
            return int(value)
        except Exception:
            continue
    return int(fallback_idx) + 1


def _normalized_asset_key(value):
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return Path(raw).stem.strip().lower() or None
    except Exception:
        return raw.lower() or None


def _build_canonical_item_lookup(items):
    by_index = {}
    by_elem_id = {}
    by_asset_key = {}
    all_items = []
    for idx, item in enumerate(items or []):
        bbox = _normalize_bbox_values((item or {}).get("bbox"))
        if bbox is None:
            continue
        asset_path = str((item or {}).get("asset_path") or "").strip() or None
        asset_key = _normalized_asset_key(asset_path)
        canonical_item = {
            "bbox": bbox,
            "token_id": str((item or {}).get("token_id") or (item or {}).get("id") or (item or {}).get("elem_id") or "").strip() or None,
            "order": _canonical_order_value(item, idx),
            "tag": str((item or {}).get("tag") or "").strip() or None,
            "text": str((item or {}).get("text") or "").strip() or None,
            "type": str((item or {}).get("type") or "").strip() or None,
            "asset_path": asset_path,
            "asset_key": asset_key,
        }
        by_index[idx] = canonical_item
        all_items.append(canonical_item)
        for key in ("token_id", "id", "elem_id"):
            raw = str((item or {}).get(key) or "").strip()
            if raw and raw not in by_elem_id:
                by_elem_id[raw] = canonical_item
        if asset_key:
            by_asset_key.setdefault(asset_key, []).append(canonical_item)
    return {"by_index": by_index, "by_elem_id": by_elem_id, "by_asset_key": by_asset_key, "items": all_items}


def _normalized_text_key(value):
    text = unicodedata.normalize("NFKC", str(value or "").strip().lower())
    text = text.replace("\u3000", " ")
    text = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", text)
    text = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    text = text.replace("—", "-").replace("–", "-").replace("−", "-")
    text = text.replace("“", '"').replace("”", '"')
    text = text.replace("‘", "\'").replace("’", "\'")
    text = re.sub(r"\s+", "", text)
    return text

def _canonical_match_score(elem, canonical_item):
    if not canonical_item:
        return None
    elem_tag = str(elem.get("tag") or "").strip().lower()
    canonical_tag = str(canonical_item.get("tag") or "").strip().lower()
    elem_type = str(elem.get("type") or "").strip().lower()
    elem_bbox = _normalize_bbox_values(elem.get("bbox"))
    canonical_bbox = _normalize_bbox_values(canonical_item.get("bbox"))
    if elem_bbox is None or canonical_bbox is None:
        return None

    elem_text = _normalized_text_key(elem.get("text"))
    canonical_text = _normalized_text_key(canonical_item.get("text"))
    is_text_like = elem_type == "text" or elem_tag == "text" or canonical_tag == "text"
    if is_text_like:
        if not elem_text or not canonical_text:
            return None
        if elem_text != canonical_text:
            return None
        iou = _bbox_iou(elem_bbox, canonical_bbox)
        center_dist = _bbox_center_distance(elem_bbox, canonical_bbox)
        return (3.0, iou, -center_dist)

    if elem_tag and canonical_tag and elem_tag != canonical_tag:
        if not ({elem_tag, canonical_tag} <= {"image", "g"}):
            return None

    iou = _bbox_iou(elem_bbox, canonical_bbox)
    center_dist = _bbox_center_distance(elem_bbox, canonical_bbox)
    if iou >= 0.85:
        return (2.0, iou, -center_dist)
    if iou >= 0.45:
        return (1.0, iou, -center_dist)
    return None


def _is_image_like(elem, canonical_item=None):
    elem_tag = str((elem or {}).get("tag") or "").strip().lower()
    elem_type = str((elem or {}).get("type") or "").strip().lower()
    if elem_tag == "image" or elem_type == "image":
        return True
    if canonical_item is not None:
        canonical_tag = str((canonical_item or {}).get("tag") or "").strip().lower()
        canonical_type = str((canonical_item or {}).get("type") or "").strip().lower()
        if canonical_tag == "image" or canonical_type == "image":
            return True
    return False


def _best_unused_asset_match(elem, canonical_lookup, used_keys):
    asset_key = _normalized_asset_key((elem or {}).get("asset_path"))
    if not asset_key:
        return None
    candidates = []
    for canonical_item in ((canonical_lookup or {}).get("by_asset_key") or {}).get(asset_key, []):
        key = (canonical_item.get("token_id"), canonical_item.get("order"))
        if key in used_keys:
            continue
        score = _canonical_match_score(elem, canonical_item)
        if score is None:
            continue
        candidates.append((score, canonical_item))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def _index_fallback_is_safe(elem, canonical_item):
    if canonical_item is None:
        return False
    if _is_image_like(elem, canonical_item):
        elem_asset = _normalized_asset_key((elem or {}).get("asset_path"))
        canonical_asset = _normalized_asset_key((canonical_item or {}).get("asset_path"))
        if elem_asset and canonical_asset:
            return elem_asset == canonical_asset
    return _canonical_match_score(elem, canonical_item) is not None


def _match_canonical_item(elem, canonical_lookup, used_keys):
    by_elem_id = (canonical_lookup or {}).get("by_elem_id") or {}
    all_items = list((canonical_lookup or {}).get("items") or [])

    if _is_image_like(elem):
        asset_match = _best_unused_asset_match(elem, canonical_lookup, used_keys)
        if asset_match is not None:
            return asset_match

    elem_id = str(elem.get("elem_id") or "").strip()
    if elem_id:
        direct = by_elem_id.get(elem_id)
        if direct is not None:
            key = (direct.get("token_id"), direct.get("order"))
            if key not in used_keys:
                if _is_image_like(elem, direct):
                    elem_asset = _normalized_asset_key(elem.get("asset_path"))
                    direct_asset = _normalized_asset_key(direct.get("asset_path"))
                    if elem_asset and direct_asset and elem_asset != direct_asset:
                        direct = None
                if direct is not None:
                    return direct

    candidates = []
    for canonical_item in all_items:
        key = (canonical_item.get("token_id"), canonical_item.get("order"))
        if key in used_keys:
            continue
        score = _canonical_match_score(elem, canonical_item)
        if score is None:
            continue
        candidates.append((score, canonical_item))
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        return candidates[0][1]
    return None


def _load_ann_token_items(ann_path: Path):
    if not ann_path.exists():
        return []
    try:
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    token_items = ann.get("token_items")
    return token_items if isinstance(token_items, list) else []


def _load_canonical_bbox_lookup(svg_path: Path):
    try:
        case_record = load_case_alignment(svg_path.parent)
    except Exception:
        case_record = None
    if case_record is not None:
        alignment_items = []
        for item in case_record.get("nodes") or []:
            meta = (item or {}).get("meta") or {}
            alignment_items.append(
                {
                    "bbox": meta.get("bbox"),
                    "token_id": meta.get("token_id"),
                    "order": meta.get("order"),
                    "tag": meta.get("tag"),
                    "type": meta.get("type"),
                    "text": meta.get("text"),
                    "asset_path": meta.get("asset_path"),
                }
            )
        lookup = _build_canonical_item_lookup(alignment_items)
        if lookup["by_index"] or lookup["by_elem_id"]:
            return lookup, f"{svg_path.parent}\\[alignment_nodes]"

    merged_svg_path = svg_path.with_name("gt_merged_rander.svg")
    if merged_svg_path.exists():
        try:
            merged_root = ET.parse(merged_svg_path).getroot()
            merged_items = build_elements_from_merged_svg(merged_root)
        except Exception:
            merged_items = []
        lookup = _build_canonical_item_lookup(merged_items)
        if lookup["by_index"] or lookup["by_elem_id"]:
            return lookup, str(merged_svg_path)

    ann_path = svg_path.with_name("ann.json")
    ann_items = _load_ann_token_items(ann_path)
    lookup = _build_canonical_item_lookup(ann_items)
    if lookup["by_index"] or lookup["by_elem_id"]:
        return lookup, str(ann_path)

    return {"by_index": {}, "by_elem_id": {}}, ""


def _apply_canonical_bboxes(elements, canonical_lookup):
    applied = 0
    by_index = (canonical_lookup or {}).get("by_index") or {}
    used_keys = set()
    for idx, elem in enumerate(elements or []):
        original_bbox = _normalize_bbox_values(elem.get("bbox"))
        if original_bbox is not None and elem.get("gt_train_bbox") is None:
            elem["gt_train_bbox"] = list(original_bbox)
        node_index = int(elem.get("node_index", idx))
        canonical_item = _match_canonical_item(elem, canonical_lookup, used_keys)
        if canonical_item is None:
            fallback = by_index.get(node_index)
            if fallback is not None:
                fallback_key = (fallback.get("token_id"), fallback.get("order"))
                if fallback_key not in used_keys and _index_fallback_is_safe(elem, fallback):
                    canonical_item = fallback
        if canonical_item is None:
            continue
        bbox = list(canonical_item.get("bbox") or [])
        if len(bbox) < 4:
            continue
        used_keys.add((canonical_item.get("token_id"), canonical_item.get("order")))
        elem["node_index"] = node_index
        elem["bbox"] = bbox
        elem["cx"] = round1((bbox[0] + bbox[2]) / 2)
        elem["cy"] = round1((bbox[1] + bbox[3]) / 2)
        elem["canonical_token_id"] = canonical_item.get("token_id")
        elem["canonical_order"] = canonical_item.get("order")
        elem["canonical_tag"] = canonical_item.get("tag")
        _sync_canonical_image_payload(elem, canonical_item)
        applied += 1
    return applied



def _sync_canonical_image_payload(elem, canonical_item):
    if not _is_image_like(elem, canonical_item):
        return

    bbox = _normalize_bbox_values((canonical_item or {}).get("bbox"))
    if bbox is None:
        return

    asset_path = str((canonical_item or {}).get("asset_path") or "").strip() or None
    elem["gt_train_bbox"] = list(bbox)
    if asset_path:
        elem["asset_path"] = asset_path

    svg_text = str((elem or {}).get("svg") or "").strip()
    if not svg_text:
        return

    try:
        node = ET.fromstring(svg_text)
    except Exception:
        return

    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    width = max(0.0, x2 - x1)
    height = max(0.0, y2 - y1)

    node.attrib["data-flow-bbox"] = f"[{round1(x1)}, {round1(y1)}, {round1(x2)}, {round1(y2)}]"
    if asset_path:
        node.attrib["data-flow-asset-path"] = asset_path

    image_nodes = []
    if strip_ns(node.tag) == "image":
        image_nodes.append(node)
    for child in node.iter():
        if isinstance(getattr(child, "tag", None), str) and strip_ns(child.tag) == "image":
            image_nodes.append(child)

    seen = set()
    for image_node in image_nodes:
        node_id = id(image_node)
        if node_id in seen:
            continue
        seen.add(node_id)
        image_node.attrib["x"] = str(round1(x1))
        image_node.attrib["y"] = str(round1(y1))
        image_node.attrib["width"] = str(round1(width))
        image_node.attrib["height"] = str(round1(height))
        if asset_path:
            image_node.attrib["href"] = asset_path
            image_node.attrib[qname(XLINK_NS, "href")] = asset_path

    elem["svg"] = ET.tostring(node, encoding="unicode")


def _alignment_keep_keys(svg_path: Path):
    try:
        case_record = load_case_alignment(svg_path.parent)
    except Exception:
        return set(), set(), set()

    keep_token_ids = set()
    keep_orders = set()
    keep_pairs = set()
    for item in case_record.get("nodes") or []:
        meta = (item or {}).get("meta") or {}
        token_id = str(meta.get("token_id") or "").strip()
        order_raw = meta.get("order")
        order = None
        try:
            order = int(order_raw)
        except Exception:
            order = None
        if token_id:
            keep_token_ids.add(token_id)
        if order is not None:
            keep_orders.add(order)
        if token_id and order is not None:
            keep_pairs.add((token_id, order))
    return keep_token_ids, keep_orders, keep_pairs


def _filter_elements_by_alignment(elements, keep_token_ids, keep_orders, keep_pairs):
    if not keep_token_ids and not keep_orders and not keep_pairs:
        return list(elements or []), 0, 0

    filtered = []
    removed = 0
    removed_text = 0
    for elem in elements or []:
        token_id = str(elem.get("canonical_token_id") or "").strip()
        order_raw = elem.get("canonical_order")
        order = None
        try:
            order = int(order_raw)
        except Exception:
            order = None

        keep = False
        if token_id and order is not None and (token_id, order) in keep_pairs:
            keep = True
        elif token_id and token_id in keep_token_ids and order is None:
            keep = True
        elif order is not None and order in keep_orders and not token_id:
            keep = True
        elif not token_id and order is None:
            keep = True

        if keep:
            filtered.append(elem)
        else:
            removed += 1
            if str(elem.get("type") or "").strip().lower() == "text":
                removed_text += 1
    return filtered, removed, removed_text


def _build_elements_from_alignment_case(svg_path: Path):
    try:
        case_record = load_case_alignment(svg_path.parent)
    except Exception:
        return []

    token_meta_by_id = {}
    token_counts = {}
    for item in case_record.get("nodes") or []:
        meta = (item or {}).get("meta") or {}
        token_id = str(meta.get("token_id") or "").strip()
        if token_id:
            token_counts[token_id] = token_counts.get(token_id, 0) + 1
        if token_id and token_id not in token_meta_by_id:
            token_meta_by_id[token_id] = meta

    elements = []
    for idx, item in enumerate(case_record.get("nodes") or [], start=1):
        meta = (item or {}).get("meta") or {}
        train_node = (item or {}).get("train_node")
        if train_node is None:
            continue

        svg_text = serialize_node(train_node, pretty_print=False)
        try:
            train_elem = ET.fromstring(svg_text)
        except Exception:
            continue

        if strip_ns(train_elem.tag) in DRAWABLE_TAGS:
            train_drawables = [train_elem]
        elif strip_ns(train_elem.tag) == "g":
            train_drawables = collect_drawable_elements(train_elem)
        else:
            train_drawables = []

        train_bbox = _visible_bbox_from_drawables(train_drawables)
        if train_bbox is None:
            train_bbox = list(meta.get("bbox") or [0.0, 0.0, 0.0, 0.0])
        canonical_bbox = list(meta.get("bbox") or train_bbox or [0.0, 0.0, 0.0, 0.0])
        if len(canonical_bbox) < 4:
            canonical_bbox = [0.0, 0.0, 0.0, 0.0]
        if len(train_bbox) < 4:
            train_bbox = canonical_bbox

        elem_type = str(meta.get("type") or ("text" if str(meta.get("tag") or "").strip().lower() == "text" else "decor"))
        tag = str(meta.get("tag") or strip_ns(train_elem.tag) or "rect")
        image_href = None
        if str(tag).strip().lower() == "image":
            image_href = str(
                train_elem.attrib.get("href")
                or train_elem.attrib.get("{http://www.w3.org/1999/xlink}href")
                or ""
            ).strip() or None
        if not image_href:
            for drawable in train_drawables:
                drawable_tag = strip_ns(getattr(drawable, "tag", ""))
                if drawable_tag != "image":
                    continue
                image_href = str(
                    drawable.attrib.get("href")
                    or drawable.attrib.get("{http://www.w3.org/1999/xlink}href")
                    or ""
                ).strip() or None
                if image_href:
                    break
        synced_asset_path = str(meta.get("asset_path") or "").strip() or None
        synced_token_id = str(meta.get("token_id") or "").strip() or None
        synced_order = meta.get("order")
        is_image_like = (
            str(tag).strip().lower() == "image"
            or str(elem_type).strip().lower() == "image"
            or str(meta.get("asset_path") or "").strip().lower().startswith("img")
            or bool(image_href)
        )
        if image_href:
            href_stem = Path(image_href).stem.strip()
            if href_stem.startswith("img"):
                synced_asset_path = image_href
                synced_token_id = href_stem
                synced_meta = token_meta_by_id.get(href_stem) or {}
                synced_order = synced_meta.get("order", synced_order)
        if is_image_like and _is_large_bbox_mismatch(canonical_bbox, train_bbox):
            canonical_bbox = [round1(v) for v in train_bbox[:4]]

        text_x = None
        text_y = None
        if elem_type == "text":
            text_x = to_float(train_elem.attrib.get("x"), None)
            text_y = to_float(train_elem.attrib.get("y"), None)
        token_id = str(meta.get("token_id") or f"elem_{idx:04d}")
        order_value = meta.get("order")
        if token_counts.get(token_id, 0) > 1 and order_value is not None:
            elem_id = f"{token_id}__order_{int(order_value):04d}"
        else:
            elem_id = token_id

        elements.append(
            {
                "elem_id": elem_id,
                "node_index": idx - 1,
                "tag": tag,
                "type": elem_type,
                "model_type": str(meta.get("model") or elem_type),
                "bbox": [round1(v) for v in canonical_bbox[:4]],
                "gt_train_bbox": [round1(v) for v in train_bbox[:4]],
                "cx": round1((canonical_bbox[0] + canonical_bbox[2]) / 2),
                "cy": round1((canonical_bbox[1] + canonical_bbox[3]) / 2),
                "text": meta.get("text"),
                "svg": svg_text,
                "source_ids": [],
                "render_ids": [],
                "asset_path": synced_asset_path,
                "text_x": text_x,
                "text_y": text_y,
                "simple_style": extract_simple_text_style(train_elem) if elem_type == "text" else None,
                "merged_order": idx,
                "canonical_token_id": synced_token_id,
                "canonical_order": synced_order,
                "canonical_tag": tag,
            }
        )
    return elements


def _extract_single_image_href_stem_from_svg(gt_svg_text: str):
    try:
        root = ET.fromstring(gt_svg_text)
    except Exception:
        return ""

    href_stems = []
    for node in root.iter():
        if not isinstance(getattr(node, "tag", None), str):
            continue
        if strip_ns(node.tag) != "image":
            continue
        href = str(
            node.attrib.get("href")
            or node.attrib.get(qname(XLINK_NS, "href"))
            or node.attrib.get("{http://www.w3.org/1999/xlink}href")
            or ""
        ).strip()
        if not href or href.startswith("data:"):
            continue
        stem = Path(href).stem.strip()
        if stem.startswith("img"):
            href_stems.append(stem)
    if len(href_stems) != 1:
        return ""
    return href_stems[0]


def _sync_image_slot_ids_from_gt_svg(slot_json, gt_svg_text: str, lookup):
    role = str((slot_json or {}).get("role") or "").strip().lower()
    if role != "image":
        return slot_json

    href_stem = _extract_single_image_href_stem_from_svg(gt_svg_text)
    members = list((slot_json or {}).get("members") or [])
    member_img = ""
    for member in members:
        member_text = str(member or "").strip()
        if member_text.startswith("img"):
            member_img = member_text
            break

    resolved_img = href_stem or member_img
    if not resolved_img:
        return slot_json

    slot_json["canonical_token_id"] = resolved_img
    if members:
        slot_json["members"] = [resolved_img if str(m).strip().startswith("img") else m for m in members]
    else:
        slot_json["members"] = [resolved_img]

    member_elem = (lookup or {}).get(resolved_img) or {}
    member_order = member_elem.get("canonical_order")
    if member_order is not None:
        slot_json["canonical_order"] = member_order

    member_asset = str(member_elem.get("asset_path") or "").strip()
    if member_asset:
        slot_json["asset_path"] = member_asset
    elif resolved_img.startswith("img"):
        slot_json["asset_path"] = f"{resolved_img}.png"

    return slot_json


def _step_gt_bbox(gt_svg_text: str):
    try:
        root = ET.fromstring(gt_svg_text)
    except Exception:
        return None

    boxes = []
    for child in list(root):
        if not isinstance(getattr(child, "tag", None), str):
            continue
        tag = strip_ns(child.tag)
        if tag in DRAWABLE_TAGS:
            drawables = [child]
        elif tag == "g":
            drawables = collect_drawable_elements(child)
        else:
            continue
        bbox = _visible_bbox_from_drawables(drawables)
        if bbox is not None:
            boxes.append(bbox)

    if len(boxes) != 1:
        return None
    return [round1(boxes[0][0]), round1(boxes[0][1]), round1(boxes[0][2]), round1(boxes[0][3])]


def _bbox_matches(a, b, tol=1.0):
    aa = _normalize_bbox_values(a)
    bb = _normalize_bbox_values(b)
    if aa is None or bb is None:
        return False
    return all(abs(float(x) - float(y)) <= float(tol) for x, y in zip(aa, bb))


def _step_gt_bbox_matches_expected(actual_bbox, expected_bbox, slot) -> bool:
    if _bbox_matches(actual_bbox, expected_bbox, tol=3.0):
        return True
    slot_type = str((slot or {}).get("type") or "").strip().lower()
    slot_role = str((slot or {}).get("role") or "").strip().lower()
    canonical_tag = str((slot or {}).get("canonical_tag") or "").strip().lower()
    if _bbox_area(actual_bbox) <= 0.0 or _bbox_area(expected_bbox) <= 0.0:
        return False
    area_ratio = min(_bbox_area(actual_bbox), _bbox_area(expected_bbox)) / max(_bbox_area(actual_bbox), _bbox_area(expected_bbox))
    iou = _bbox_iou(actual_bbox, expected_bbox)
    if slot_type == "text" or slot_role == "text" or canonical_tag == "text":
        return iou >= 0.45 and area_ratio >= 0.40
    return iou >= 0.45 and area_ratio >= 0.35 and _bbox_center_distance(actual_bbox, expected_bbox) <= 80.0


def _sanitize_svg_output_tree(node, keep_data_attrs=()):
    keep_data_attrs = {str(x) for x in (keep_data_attrs or ())}
    for attr_name in list(node.attrib):
        if str(attr_name).startswith("data-") and attr_name not in keep_data_attrs:
            node.attrib.pop(attr_name, None)

    for child in list(node):
        if not isinstance(child.tag, str):
            node.remove(child)
            continue
        _sanitize_svg_output_tree(child, keep_data_attrs=keep_data_attrs)
        tag = strip_ns(child.tag)
        has_element_children = any(isinstance(grand.tag, str) for grand in child)
        has_text = bool((child.text or "").strip())
        if tag == "desc":
            node.remove(child)
            continue
        if tag in {"g", "defs"} and not has_element_children and not has_text:
            node.remove(child)

def build_svg_doc(canvas_w, canvas_h, elem_svgs):
    # 不要手动再写 xmlns / xmlns:xlink，避免重复声明
    root = ET.Element(
        qname(SVG_NS, "svg"),
        {
            "width": str(canvas_w),
            "height": str(canvas_h),
            "viewBox": f"0 0 {canvas_w} {canvas_h}",
        },
    )
    for s in elem_svgs:
        node = ET.fromstring(s)
        root.append(node)
    _sanitize_svg_output_tree(root)
    return ET.tostring(root, encoding="unicode")


def _image_mime_type(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    if mime_type and mime_type.startswith("image/"):
        return mime_type
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
        ".svg": "image/svg+xml",
    }.get(path.suffix.lower(), "application/octet-stream")


def _resolve_local_image_path(href: str, asset_root: Path) -> Path | None:
    raw_href = str(href or "").strip()
    if not raw_href or raw_href.startswith(("data:", "http://", "https://", "#")):
        return None
    raw_href = raw_href.replace("\\", "/")
    candidate = Path(raw_href)
    candidates = [candidate] if candidate.is_absolute() else [asset_root / candidate, asset_root / candidate.name]
    for candidate_path in candidates:
        try:
            resolved = candidate_path.resolve()
        except Exception:
            continue
        if resolved.is_file():
            return resolved
    return None


def embed_local_images_in_svg(
    svg_text: str,
    asset_root: Path,
    data_uri_cache: dict[str, str] | None = None,
) -> str:
    """Replace local image hrefs with self-contained data URIs."""
    try:
        root = ET.fromstring(svg_text)
    except Exception:
        return svg_text

    cache = data_uri_cache if data_uri_cache is not None else {}
    changed = False
    href_key = qname(XLINK_NS, "href")
    for node in root.iter():
        if not isinstance(getattr(node, "tag", None), str) or strip_ns(node.tag) != "image":
            continue
        href = str(node.attrib.get("href") or node.attrib.get(href_key) or "").strip()
        image_path = _resolve_local_image_path(href, asset_root)
        if image_path is None:
            continue
        cache_key = str(image_path)
        data_uri = cache.get(cache_key)
        if data_uri is None:
            payload = base64.b64encode(image_path.read_bytes()).decode("ascii")
            data_uri = f"data:{_image_mime_type(image_path)};base64,{payload}"
            cache[cache_key] = data_uri
        node.attrib["href"] = data_uri
        node.attrib[href_key] = data_uri
        changed = True
    return ET.tostring(root, encoding="unicode") if changed else svg_text


def build_lookup(parsed):
    return {e["elem_id"]: e for e in parsed["elements"]}


def make_element_ids_unique(elements):
    counts = {}
    for elem in elements or []:
        elem_id = str((elem or {}).get("elem_id") or "").strip()
        if elem_id:
            counts[elem_id] = counts.get(elem_id, 0) + 1

    seen = {}
    for idx, elem in enumerate(elements or []):
        raw_id = str((elem or {}).get("elem_id") or f"elem_{idx:04d}").strip() or f"elem_{idx:04d}"
        if counts.get(raw_id, 0) <= 1:
            elem["elem_id"] = raw_id
            continue
        seen[raw_id] = seen.get(raw_id, 0) + 1
        order = elem.get("canonical_order")
        if order is not None:
            elem["elem_id"] = f"{raw_id}__order_{int(order):04d}"
        else:
            elem["elem_id"] = f"{raw_id}__dup_{seen[raw_id]:04d}"
    return elements


def build_slots_in_ann_order(parsed):
    slots = []
    elements = list(parsed["elements"])
    for i, e in enumerate(elements):
        bbox = e.get("bbox") or [0.0, 0.0, 0.0, 0.0]
        node_index = int(e.get("node_index", i))
        slot_type = e.get("type") or "decor"
        slots.append(
            {
                "slot_id": i,
                "node_index": node_index,
                "type": slot_type,
                "role": e.get("tag") or slot_type or "token",
                "z": 0 if slot_type == "background" else (1 if slot_type == "decor" else 2),
                "bbox": bbox,
                "gt_train_bbox": e.get("gt_train_bbox") or bbox,
                "members": [e["elem_id"]],
                "canonical_token_id": e.get("canonical_token_id"),
                "canonical_order": e.get("canonical_order"),
                "canonical_tag": e.get("canonical_tag") or e.get("tag"),
            }
        )
    return slots


def load_sample_font_files(svg_path: Path):
    ann_path = svg_path.with_name("ann.json")
    if not ann_path.exists():
        return []
    try:
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    font_files = ((ann.get("font_debug") or {}).get("font_files") or [])
    out = []
    seen = set()
    for raw_path in font_files:
        try:
            path = Path(raw_path)
        except Exception:
            continue
        path_key = str(path)
        if path_key in seen or not path.exists():
            continue
        seen.add(path_key)
        out.append(path)
    return out


def render_svg_to_png(svg_text: str, out_png: Path, width: int, height: int, font_files=None):
    if raster_aux is None:
        raise RuntimeError("raster_aux/playwright is unavailable; before/after PNG export cannot run in this environment.")
    png_bytes = raster_aux.render_svg_to_png_bytes(
        svg_text,
        width,
        height,
        font_files or [],
        False,
    )
    out_png.write_bytes(png_bytes)


def extract_text_content(slot, lookup):
    texts = []
    for mid in slot.get("members") or []:
        t = (lookup.get(mid) or {}).get("text")
        if t:
            texts.append(str(t).strip())
    return " ".join([t for t in texts if t]).strip()


def extract_text_style_hint(slot, lookup):
    for mid in slot.get("members") or []:
        item = lookup.get(mid) or {}
        if item.get("type") != "text":
            continue
        svg_text = item.get("svg") or ""
        if not svg_text:
            continue
        try:
            node = ET.fromstring(svg_text)
        except Exception:
            continue

        hint = {}
        for k in ["fill", "font-family", "font-size", "font-weight", "text-anchor"]:
            if k in node.attrib:
                hint[k.replace("-", "_")] = node.attrib[k]
        return hint
    return {}


def infer_slot_role(slot, lookup):
    slot_type = slot.get("type") or "decor"
    if slot_type == "background":
        return "background"

    if slot_type == "text":
        text_content = extract_text_content(slot, lookup)
        bbox = slot.get("bbox") or [0, 0, 0, 0]
        w = max(0.0, float(bbox[2]) - float(bbox[0]))
        h = max(0.0, float(bbox[3]) - float(bbox[1]))
        y = float(bbox[1])

        if w > 0.55 * 1024 and h > 40 and y < 0.35 * 1024:
            return "title"
        if w > 0.4 * 1024 and y < 0.55 * 1024:
            return "subtitle"
        if len(text_content) <= 6 and y > 0.8 * 1024:
            return "footer"
        return "text"

    tag = slot.get("role") or "decor"
    if "path" in str(tag):
        return "shape"
    if tag in {"rect", "circle", "ellipse", "polygon", "polyline"}:
        return "shape"
    if tag == "image":
        return "image"
    return "decor"

def crop_png(in_png: Path, out_png: Path, bbox, canvas_w, canvas_h, pad=CROP_PAD):
    left, top, right, bottom = crop_rect_from_bbox(bbox, canvas_w, canvas_h, pad=pad)
    with Image.open(in_png) as im:
        cropped = im.crop((left, top, right, bottom))
        cropped.save(out_png)


def process_one_svg_from_merged(
    svg_path: Path,
    *,
    input_root: Path,
    output_root: Path,
    export_before_after_pngs: bool = False,
    export_crop_pngs: bool = True,
    force: bool = False,
):
    out_dir = resolve_step_output_dir(svg_path, input_root, output_root)
    global_plan_path = out_dir / "global_plan.json"
    if global_plan_path.exists():
        if not force:
            print(f"[SKIP] {svg_path} -> {out_dir} | global_plan.json exists")
            return
        shutil.rmtree(out_dir, ignore_errors=True)

    ann_path = svg_path.with_name("ann.json")
    input_png_path = svg_path.with_name("input.png")
    if not input_png_path.exists():
        raise FileNotFoundError(f"missing input.png: {input_png_path}")
    if not ann_path.exists():
        print(f"[WARN] missing ann.json: {ann_path}; continue without font_debug metadata")

    merged_tree = ET.parse(svg_path)
    merged_root = merged_tree.getroot()
    resolved_font_files = load_sample_font_files(svg_path)
    canvas_w, canvas_h = detect_canvas_size(merged_root)
    token_items = build_elements_from_merged_svg(merged_root)
    canonical_lookup, canonical_source = _load_canonical_bbox_lookup(svg_path)
    applied_bbox_count = _apply_canonical_bboxes(token_items, canonical_lookup)
    if applied_bbox_count != len(token_items):
        print(
            f"[WARN] {svg_path.name}: canonical bbox applied to "
            f"{applied_bbox_count}/{len(token_items)} elements from {canonical_source or 'inline elements'}"
        )
    keep_token_ids, keep_orders, keep_pairs = _alignment_keep_keys(svg_path)
    token_items, filtered_count, removed_text_count = _filter_elements_by_alignment(token_items, keep_token_ids, keep_orders, keep_pairs)
    if filtered_count:
        print(f"[INFO] {svg_path.name}: filtered {filtered_count} steps to match alignment nodes")
    should_rebuild_from_alignment = bool(
        keep_orders
        and len(token_items) != len(keep_orders)
        and removed_text_count == 0
    )
    if removed_text_count:
        print(
            f"[WARN] {svg_path.name}: alignment filtering would remove {removed_text_count} text steps; "
            "keeping merged/train elements instead of rebuilding from alignment nodes"
        )
    if should_rebuild_from_alignment:
        aligned_token_items = _build_elements_from_alignment_case(svg_path)
        if aligned_token_items:
            token_items = aligned_token_items
            print(f"[INFO] {svg_path.name}: rebuilt steps from aligned train nodes ({len(token_items)} items)")

    steps_root = out_dir / "steps"
    ensure_dir(steps_root)

    image_data_uri_cache = {}
    full_target_svg = embed_local_images_in_svg(
        svg_path.read_text(encoding="utf-8"),
        svg_path.parent,
        image_data_uri_cache,
    )
    write_text(out_dir / "full_target.svg", full_target_svg)
    shutil.copy2(input_png_path, out_dir / "full_render.png")

    token_items = make_element_ids_unique(token_items)
    parsed = {"canvas": [canvas_w, canvas_h], "elements": token_items}
    slots = build_slots_in_ann_order(parsed)
    lookup = build_lookup(parsed)
    full_render_png = out_dir / "full_render.png"

    total_steps = len(slots)
    expected_steps = len(token_items)
    if total_steps != expected_steps:
        raise ValueError(
            f"{svg_path.name}: step count mismatch before export (slots={total_steps}, elements={expected_steps})"
        )
    final_slots_for_plan = []
    rendered_so_far = []
    bbox_overrides = {}
    step_payloads = []
    pixel_bbox_requests = []

    for i, slot in enumerate(slots, start=0):
        step_dir = steps_root / f"{i:03d}"
        ensure_dir(step_dir)

        current_svgs = [lookup[mid]["svg"] for mid in slot["members"]]
        before_svg = embed_local_images_in_svg(
            build_svg_doc(canvas_w, canvas_h, rendered_so_far),
            svg_path.parent,
            image_data_uri_cache,
        )
        after_svg = embed_local_images_in_svg(
            build_svg_doc(canvas_w, canvas_h, rendered_so_far + current_svgs),
            svg_path.parent,
            image_data_uri_cache,
        )
        gt_svg = embed_local_images_in_svg(
            build_svg_doc(canvas_w, canvas_h, current_svgs),
            svg_path.parent,
            image_data_uri_cache,
        )
        needs_pixel_bbox = _is_high_risk_text_step(slot, gt_svg)

        step_payloads.append(
            {
                "step_index": i,
                "step_dir": step_dir,
                "slot": slot,
                "before_svg": before_svg,
                "after_svg": after_svg,
                "gt_svg": gt_svg,
                "needs_pixel_bbox": needs_pixel_bbox,
            }
        )
        if needs_pixel_bbox:
            pixel_bbox_requests.append((i, gt_svg))
        rendered_so_far.extend(current_svgs)

    case_pixel_bboxes = _compute_case_pixel_bboxes(
        pixel_bbox_requests,
        canvas_w,
        canvas_h,
        resolved_font_files,
    )

    for payload in step_payloads:
        i = int(payload["step_index"])
        step_dir = payload["step_dir"]
        slot = payload["slot"]
        before_svg = payload["before_svg"]
        after_svg = payload["after_svg"]
        gt_svg = payload["gt_svg"]

        write_text(step_dir / "before.svg", before_svg)
        write_text(step_dir / "after.svg", after_svg)
        write_text(step_dir / "gt.svg", gt_svg)

        canonical_bbox = [round1(v) for v in (slot.get("bbox") or [0.0, 0.0, 0.0, 0.0])[:4]]
        gt_train_bbox = [round1(v) for v in (slot.get("gt_train_bbox") or canonical_bbox)[:4]]
        effective_bbox = list(canonical_bbox)
        pixel_bbox = case_pixel_bboxes.get(i)
        bbox_source = canonical_source or "slot"
        if payload["needs_pixel_bbox"] and pixel_bbox is None:
            pixel_bbox_tmp = step_dir / "_pixel_bbox_tmp.png"
            try:
                pixel_bbox = _pixel_bbox_from_gt_svg(gt_svg, pixel_bbox_tmp, canvas_w, canvas_h, resolved_font_files)
            finally:
                if pixel_bbox_tmp.exists():
                    pixel_bbox_tmp.unlink()
        if pixel_bbox and _is_large_bbox_mismatch(canonical_bbox, pixel_bbox):
            effective_bbox = [round1(v) for v in pixel_bbox[:4]]
            bbox_source = "pixel_gt_svg"
            token_id = str(slot.get("canonical_token_id") or "").strip()
            if token_id:
                bbox_overrides[token_id] = {
                    "order": int(slot.get("canonical_order")) if slot.get("canonical_order") is not None else (i + 1),
                    "bbox": list(effective_bbox),
                    "source": "pixel_gt_svg",
                }
        crop_bbox = list(effective_bbox)
        crop_rect = crop_rect_from_bbox(crop_bbox, canvas_w, canvas_h, pad=CROP_PAD)
        bbox_local = bbox_to_local(effective_bbox, crop_rect)
        gt_bbox_visible = intersect_bbox_with_rect(effective_bbox, crop_rect)
        bbox_local_visible = bbox_to_local(gt_bbox_visible, crop_rect)
        gt_local_svg = build_local_svg_doc(gt_svg, crop_rect)

        slot_json = copy.deepcopy(slot)
        slot_json["step_index"] = i
        slot_json["total_steps"] = total_steps
        slot_json["role"] = infer_slot_role(slot, lookup)
        slot_json["before_svg"] = "before.svg"
        slot_json["after_svg"] = "after.svg"
        slot_json["gt_svg"] = "gt.svg"
        slot_json["gt_local_svg"] = "gt_local.svg"
        slot_json["boxed_png"] = "boxed.png"
        slot_json["source_ids"] = []
        slot_json["bbox_source"] = bbox_source
        slot_json["render_bbox"] = list(effective_bbox)
        slot_json["canonical_bbox"] = list(canonical_bbox)
        slot_json["gt_bbox"] = list(gt_train_bbox)
        slot_json["gt_train_bbox"] = list(gt_train_bbox)
        slot_json["bbox"] = list(effective_bbox)
        slot_json["crop_bbox"] = list(effective_bbox)
        slot_json["crop_rect"] = crop_rect
        slot_json["crop_size"] = [int(crop_rect[2] - crop_rect[0]), int(crop_rect[3] - crop_rect[1])]
        slot_json["bbox_local"] = bbox_local
        slot_json["gt_bbox_visible"] = gt_bbox_visible
        slot_json["bbox_local_visible"] = bbox_local_visible
        slot_json["original_bbox"] = list(canonical_bbox)
        if pixel_bbox is not None:
            slot_json["pixel_bbox"] = [round1(v) for v in pixel_bbox[:4]]
        slot_json["text_content"] = extract_text_content(slot, lookup)
        slot_json["style_hint"] = extract_text_style_hint(slot, lookup)
        norm = normalize_bbox(slot_json["bbox"], canvas_w, canvas_h)
        slot_json["bbox_norm"] = norm["bbox_norm"]
        slot_json["center_norm"] = norm["center_norm"]
        slot_json["size_norm"] = norm["size_norm"]
        slot_json["canonical_token_id"] = slot.get("canonical_token_id")
        slot_json["canonical_order"] = slot.get("canonical_order")
        slot_json["canonical_tag"] = slot.get("canonical_tag")
        slot_json = _sync_image_slot_ids_from_gt_svg(slot_json, gt_svg, lookup)

        gt_bbox_from_svg = _step_gt_bbox(gt_svg)
        if not _step_gt_bbox_matches_expected(gt_bbox_from_svg, gt_train_bbox, slot_json):
            raise ValueError(
                f"{svg_path.name}: step {i:03d} gt.svg bbox mismatch; expected={gt_train_bbox}, got={gt_bbox_from_svg}"
            )

        write_text(step_dir / "gt_local.svg", gt_local_svg)
        save_boxed_image(full_render_png, effective_bbox, step_dir / "boxed.png")
        write_text(step_dir / "slot.json", json.dumps(slot_json, ensure_ascii=False, indent=2))
        final_slots_for_plan.append(copy.deepcopy(slot_json))
        if export_before_after_pngs:
            render_svg_to_png(before_svg, step_dir / "before.png", canvas_w, canvas_h, resolved_font_files)
            render_svg_to_png(after_svg, step_dir / "after.png", canvas_w, canvas_h, resolved_font_files)
        if export_crop_pngs:
            crop_png(full_render_png, step_dir / "crop.png", crop_bbox, canvas_w, canvas_h, pad=CROP_PAD)
        rendered_so_far.extend(current_svgs)

    if len(final_slots_for_plan) != expected_steps:
        raise ValueError(
            f"{svg_path.name}: exported step count mismatch (expected={expected_steps}, got={len(final_slots_for_plan)})"
        )

    global_plan = {
        "source_svg": str(svg_path),
        "render_svg": str(svg_path),
        "target_svg": str(svg_path),
        "render_png": str(input_png_path),
        "target_svg_name": svg_path.name,
        "canvas": [canvas_w, canvas_h],
        "num_steps": total_steps,
        "slots": final_slots_for_plan,
    }
    _save_case_bbox_overrides(svg_path.parent, bbox_overrides)
    write_text(out_dir / "global_plan.json", json.dumps(global_plan, ensure_ascii=False, indent=2))
    print(f"[OK] {svg_path} -> {out_dir} | steps={total_steps}")


async def main():
    parser = argparse.ArgumentParser(description="Split target SVGs into step-wise samples.")
    parser.add_argument("--input_root", type=str, default=str(DEFAULT_INPUT_ROOT), help="Root directory to search for target SVG files.")
    parser.add_argument("--output_root", type=str, default=str(DEFAULT_OUTPUT_ROOT), help="Root directory for generated step outputs.")
    parser.add_argument("--target_svg_name", type=str, default="gt_merged.svg", help="Target SVG filename to split, e.g. gt_merged.svg or gt_train.svg.")
    parser.add_argument("--export_before_after_pngs", action="store_true", help="Export before.png / after.png for debugging.")
    parser.add_argument("--no_crop_pngs", action="store_true", help="Disable crop.png export.")
    parser.add_argument("--concurrency", type=int, default=4, help="Number of SVG files to process in parallel.")
    parser.add_argument("--force", action="store_true", help="Rebuild outputs even when global_plan.json already exists.")
    args = parser.parse_args()

    input_root = Path(args.input_root).resolve()
    output_root = Path(args.output_root).resolve()

    ensure_dir(output_root)
    svg_files = find_target_svgs(input_root, args.target_svg_name)
    if not svg_files:
        print(f"[WARN] no {args.target_svg_name} found under {input_root}")
        return

    print(f"[INFO] found {len(svg_files)} {args.target_svg_name} files")

    semaphore = asyncio.Semaphore(max(1, int(args.concurrency)))
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=max(1, int(args.concurrency)))
    loop.set_default_executor(executor)

    async def run_one(svg_path: Path):
        async with semaphore:
            try:
                await asyncio.to_thread(
                    process_one_svg_from_merged,
                    svg_path,
                    input_root=input_root,
                    output_root=output_root,
                    export_before_after_pngs=args.export_before_after_pngs,
                    export_crop_pngs=not args.no_crop_pngs,
                    force=args.force,
                )
            except Exception as e:
                print(f"[ERROR] failed on {svg_path}: {e}")
    try:
        await asyncio.gather(*(run_one(svg_path) for svg_path in svg_files))
    finally:
        executor.shutdown(wait=True)

    print("[DONE]")


if __name__ == "__main__":
    asyncio.run(main())
