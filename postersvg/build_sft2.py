from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

from lxml import etree

from stage2_sampler import sample_stage2_candidates
from sft_stage_utils import (
    IMG_TOKEN,
    build_full_node_svg,
    build_skeleton_svg_doc,
    compact_svg,
    coarse_role,
    dataset_entry,
    ensure_bbox_boxed_image,
    ensure_bbox_crop,
    format_bbox,
    extract_target_bbox_from_skeleton_svg,
    iter_case_dirs,
    load_case_alignment,
    qname_local,
    read_svg_root,
    serialize_node,
    strip_redundant_ns,
    update_dataset_info,
    validate_multimodal_sample,
)

STAGE2_INPUT_MODE_CROP = "crop"
STAGE2_INPUT_MODE_BBOX_ONLY = "bbox_only"
STAGE2_INPUT_MODE_BOXED_FULL = "boxed_full"
STAGE2_INPUT_MODE_CHOICES = (STAGE2_INPUT_MODE_CROP, STAGE2_INPUT_MODE_BBOX_ONLY, STAGE2_INPUT_MODE_BOXED_FULL)
DEFAULT_STAGE2_INPUT_MODE = STAGE2_INPUT_MODE_BOXED_FULL
ROLE_PROMPT_MODE_GENERIC = "generic"
ROLE_PROMPT_MODE_DYNAMIC = "dynamic"
ROLE_PROMPT_MODE_CHOICES = (ROLE_PROMPT_MODE_GENERIC, ROLE_PROMPT_MODE_DYNAMIC)
DEFAULT_ROLE_PROMPT_MODE = ROLE_PROMPT_MODE_DYNAMIC
SEG_MODE_OFF = "off"
SEG_MODE_SVG_PLACEHOLDER = "svg_placeholder"
SEG_MODE_MASK = "mask"
SEG_MODE_CHOICES = (SEG_MODE_OFF, SEG_MODE_SVG_PLACEHOLDER, SEG_MODE_MASK)
DEFAULT_SEG_MODE = SEG_MODE_MASK
PROMPT_ROLE_TEXT = "text"
PROMPT_ROLE_COMPLEX_DECOR = "complex_decor"
PROMPT_ROLE_SIMPLE_DECOR = "simple_decor"
PROMPT_ROLE_SIMPLE_DECOR_BACKGROUND = "simple_decor_background"

SYSTEM_PROMPT_STAGE2 = (
    "You are a high-precision SVG engine. Reconstruct production-ready SVG code for the specified target node "
    "with pixel-level accuracy, using exact global coordinates.\n"
)

_IMAGE_TAG_RE = re.compile(r"<image\b[^>]*?/?>", flags=re.IGNORECASE)
_IMAGE_HREF_ATTR_RE = re.compile(r"""\s(?:xlink:)?href\s*=\s*(?:"[^"]*"|'[^']*')""", flags=re.IGNORECASE)
SEG_MASK_PLACEHOLDER = "__SEG_MASK__"

PROMPT_STAGE2_META_AND_CONSTRAINTS = (
    "Target Node: data-target=\"true\"\n"
    "Canvas Size: {canvas_w}x{canvas_h}\n"
    "Target BBox: {bbox}\n"
    "Role: {prompt_role}\n"
    "\n"
    "[CONSTRAINTS]\n"
    "1. GLOBAL COORDS: All paths and attributes MUST use {canvas_w}x{canvas_h} absolute coordinates.\n"
    "2. ISOLATION: Output ONLY the target node. NO <svg> wrappers, NO <defs>, NO sibling nodes.\n"
    "3. OUTPUT FORMAT: Return ONLY valid raw SVG/XML code. NO conversational text.\n"
    "4. CLEANUP: Remove all dummy/debug attributes from the final output, including bbox, data-role, data-target, data-bbox, and other data-* attributes unless they are required by standard SVG syntax.\n"
)

PROMPT_STAGE2_MODE_CROP = (
    "[VISUAL CUE] Input 1: Full image. Input 2: Zoomed crop of Target BBox.\n"
)

PROMPT_STAGE2_MODE_BOXED_FULL = (
    "[VISUAL CUE] Red box on full image = Target BBox. (Localization cue only, strictly keep global coords).\n"
)

PROMPT_STAGE2_MODE_BBOX_ONLY = (
    "[VISUAL CUE] Target region is defined implicitly by the Target BBox coordinates.\n"
)

PROMPT_STAGE2_ROLE_TEXT = (
    "[ROLE GUIDANCE: Text]\n"
    "Extract exact text content and layout.\n"
    "OUTPUT: <text> or <tspan> tags with exact fill, font-family, font-weight, font-size, and text-anchor.\n"
    "PROHIBITED: DO NOT trace text as <path>. DO NOT output placeholders.\n"
)

PROMPT_STAGE2_ROLE_COMPLEX_DECOR = (
    "[ROLE GUIDANCE: Complex_Decor]\n"
    "This is complex imagery/effect. Vectorization is not required.\n"
    f'OUTPUT: A single image placeholder tag containing correct x, y, width, height, preserveAspectRatio, and href="{SEG_MASK_PLACEHOLDER}".\n'
    "PROHIBITED: DO NOT output <path> or <text>.\n"
)

PROMPT_STAGE2_ROLE_COMPLEX_DECOR_REFERENCE = (
    "[ROLE GUIDANCE: Complex_Decor (Non-SEG Reference)]\n"
    "This is complex imagery/effect. Keep it as an image placeholder for SVG reconstruction only.\n"
    'OUTPUT: A single image placeholder tag containing correct x, y, width, height, preserveAspectRatio, and href="__IMAGE__".\n'
    "PROHIBITED: DO NOT output <path> or <text>. DO NOT use SEG_MASK placeholders.\n"
)

PROMPT_STAGE2_ROLE_SIMPLE_DECOR = (
    "[ROLE GUIDANCE: Simple_Decor (Foreground)]\n"
    "Reverse-engineer local vector geometry.\n"
    "OUTPUT: Clean geometric tags (<path>, <rect>, <circle>) with correct contours and fill/opacity.\n"
    "PROHIBITED: DO NOT include <text> tags. Ignore background elements.\n"
)

PROMPT_STAGE2_ROLE_SIMPLE_DECOR_BACKGROUND = (
    "[ROLE GUIDANCE: Background Modeling]\n"
    "Model the underlying background layer. Ignore all foreground overlays.\n"
    "OUTPUT: A covering <rect> or large geometric shape reconstructing the background layer.\n"
    "PROHIBITED: DO NOT output foreground text. DO NOT use image placeholders.\n"
)


PROMPT_STAGE2_ROLE_GENERIC = (
    "[ROLE GUIDANCE: Generic Target Node]\n"
    "Reconstruct only the target node as valid SVG/XML using the visual evidence, skeleton role, and target bbox.\n"
    "Choose appropriate SVG elements and attributes for the target. Use image placeholders with href=\"__IMAGE__\" when the target is a complex raster/photo-like asset.\n"
)


def normalize_stage2_input_mode(stage2_input_mode: str) -> str:
    mode = str(stage2_input_mode or DEFAULT_STAGE2_INPUT_MODE).strip().lower()
    if mode not in STAGE2_INPUT_MODE_CHOICES:
        raise ValueError(f"Unsupported stage2_input_mode: {stage2_input_mode}")
    return mode


def normalize_role_prompt_mode(role_prompt_mode: str) -> str:
    mode = str(role_prompt_mode or DEFAULT_ROLE_PROMPT_MODE).strip().lower()
    if mode not in ROLE_PROMPT_MODE_CHOICES:
        raise ValueError(f"Unsupported role_prompt_mode: {role_prompt_mode}")
    return mode


def normalize_seg_mode(seg_mode: str) -> str:
    mode = str(seg_mode or DEFAULT_SEG_MODE).strip().lower()
    if mode not in SEG_MODE_CHOICES:
        raise ValueError(f"Unsupported seg_mode: {seg_mode}")
    return mode


def stage2_task_type_for_mode(stage2_input_mode: str) -> str:
    mode = normalize_stage2_input_mode(stage2_input_mode)
    if mode == STAGE2_INPUT_MODE_BBOX_ONLY:
        return "stage2_bbox_only_svg"
    return "stage2_local_svg"


def default_stage2_full_save_name(stage2_input_mode: str) -> str:
    mode = normalize_stage2_input_mode(stage2_input_mode)
    if mode == STAGE2_INPUT_MODE_CROP:
        return "sft2_crop_full.json"
    if mode == STAGE2_INPUT_MODE_BBOX_ONLY:
        return "sft2_bbox_only_full.json"
    return "sft2_bboxed_full.json"


def _target_bbox_area(target_bbox) -> float:
    vals = [float(v) for v in list(target_bbox or [])[:4]]
    if len(vals) < 4:
        return 0.0
    x0, y0, x1, y1 = vals
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _canvas_area(canvas_size) -> float:
    vals = [float(v) for v in list(canvas_size or [])[:2]]
    if len(vals) < 2:
        return 0.0
    return max(0.0, vals[0]) * max(0.0, vals[1])


def _is_full_canvas_bbox(target_bbox, canvas_size, tol: float = 1.0) -> bool:
    bbox = [float(v) for v in list(target_bbox or [])[:4]]
    canvas = [float(v) for v in list(canvas_size or [])[:2]]
    if len(bbox) < 4 or len(canvas) < 2:
        return False
    x0, y0, x1, y1 = bbox
    canvas_w, canvas_h = canvas
    return (
        abs(x0) <= tol
        and abs(y0) <= tol
        and abs(x1 - canvas_w) <= tol
        and abs(y1 - canvas_h) <= tol
    )


def infer_stage2_prompt_role(
    *,
    role: str,
    target_bbox: list[float] | list[int],
    canvas_size: tuple[int, int] | list[int],
    tag: str = "",
    token_id: str = "",
    order: int | None = None,
) -> str:
    normalized_role = str(role or "").strip().lower()
    normalized_tag = str(tag or "").strip().lower()
    normalized_token_id = str(token_id or "").strip().lower()
    normalized_order = int(order) if order is not None else None

    if normalized_role == PROMPT_ROLE_TEXT:
        return PROMPT_ROLE_TEXT
    if normalized_role == PROMPT_ROLE_COMPLEX_DECOR:
        return PROMPT_ROLE_COMPLEX_DECOR

    if normalized_role == PROMPT_ROLE_SIMPLE_DECOR:
        canvas_area = _canvas_area(canvas_size)
        bbox_area = _target_bbox_area(target_bbox)
        area_ratio = (bbox_area / canvas_area) if canvas_area > 0 else 0.0
        is_background = False
        if normalized_token_id.startswith("bg_"):
            is_background = True
        elif _is_full_canvas_bbox(target_bbox, canvas_size):
            is_background = True
        elif area_ratio >= 0.5 and normalized_tag in {"rect", "path"} and normalized_order is not None and normalized_order <= 5:
            is_background = True
        if is_background:
            return PROMPT_ROLE_SIMPLE_DECOR_BACKGROUND
        return PROMPT_ROLE_SIMPLE_DECOR

    return PROMPT_ROLE_SIMPLE_DECOR


def _is_background_like_complex_image(
    *,
    prompt_role: str,
    target_bbox: list[float] | list[int],
    canvas_size: tuple[int, int] | list[int],
    tag: str = "",
    token_id: str = "",
    order: int | None = None,
    step_slot_json: dict | None = None,
) -> bool:
    if str(prompt_role or "").strip().lower() != PROMPT_ROLE_COMPLEX_DECOR:
        return False

    normalized_tag = str(tag or "").strip().lower()
    normalized_token_id = str(token_id or "").strip().lower()
    if normalized_token_id.startswith("bg_"):
        return True
    if normalized_tag != "image":
        return False
    if not _is_full_canvas_bbox(target_bbox, canvas_size):
        return False

    if isinstance(step_slot_json, dict):
        slot_role = str(step_slot_json.get("role", "")).strip().lower()
        canonical_token_id = str(step_slot_json.get("canonical_token_id", "")).strip().lower()
        if canonical_token_id.startswith("bg_"):
            return True
        if slot_role != "image":
            return False
        try:
            step_index = int(step_slot_json.get("step_index", -1))
        except Exception:
            step_index = -1
        try:
            total_steps = int(step_slot_json.get("total_steps", 0))
        except Exception:
            total_steps = 0
        return step_index == 0 and total_steps > 1

    normalized_order = int(order) if order is not None else None
    return normalized_order == 1


def _resolve_seg_target_flags(
    *,
    prompt_role: str,
    target_bbox: list[float] | list[int],
    canvas_size: tuple[int, int] | list[int],
    tag: str = "",
    token_id: str = "",
    order: int | None = None,
    step_slot_json: dict | None = None,
    seg_mode: str = DEFAULT_SEG_MODE,
) -> tuple[bool, str]:
    seg_mode = normalize_seg_mode(seg_mode)
    if seg_mode != SEG_MODE_MASK:
        return False, "seg_disabled"
    if str(prompt_role or "").strip().lower() != PROMPT_ROLE_COMPLEX_DECOR:
        return False, "non_complex_decor"
    if _is_background_like_complex_image(
        prompt_role=prompt_role,
        target_bbox=target_bbox,
        canvas_size=canvas_size,
        tag=tag,
        token_id=token_id,
        order=order,
        step_slot_json=step_slot_json,
    ):
        return False, "background_excluded"
    return True, "complex_foreground"


def _stage2_mode_prompt_block(stage2_input_mode: str) -> str:
    mode = normalize_stage2_input_mode(stage2_input_mode)
    if mode == STAGE2_INPUT_MODE_CROP:
        return PROMPT_STAGE2_MODE_CROP
    if mode == STAGE2_INPUT_MODE_BOXED_FULL:
        return PROMPT_STAGE2_MODE_BOXED_FULL
    return PROMPT_STAGE2_MODE_BBOX_ONLY


def _stage2_role_prompt_block(
    prompt_role: str,
    target_bbox: list[float] | list[int],
    *,
    seg_target: bool,
    role_prompt_mode: str = DEFAULT_ROLE_PROMPT_MODE,
) -> str:
    if normalize_role_prompt_mode(role_prompt_mode) == ROLE_PROMPT_MODE_GENERIC:
        return PROMPT_STAGE2_ROLE_GENERIC
    if prompt_role == PROMPT_ROLE_TEXT:
        return PROMPT_STAGE2_ROLE_TEXT
    if prompt_role == PROMPT_ROLE_COMPLEX_DECOR:
        return PROMPT_STAGE2_ROLE_COMPLEX_DECOR if seg_target else PROMPT_STAGE2_ROLE_COMPLEX_DECOR_REFERENCE
    if prompt_role == PROMPT_ROLE_SIMPLE_DECOR_BACKGROUND:
        return PROMPT_STAGE2_ROLE_SIMPLE_DECOR_BACKGROUND
    return PROMPT_STAGE2_ROLE_SIMPLE_DECOR


def format_stage2_user_prompt(
    *,
    case_id: str,
    canvas_size: tuple[int, int] | list[int],
    role: str,
    prompt_role: str,
    target_bbox: list[float] | list[int],
    skeleton_context: str,
    stage2_input_mode: str = DEFAULT_STAGE2_INPUT_MODE,
    role_prompt_mode: str = DEFAULT_ROLE_PROMPT_MODE,
    seg_target: bool = False,
    include_image_tokens: bool = True,
) -> str:
    stage2_input_mode = normalize_stage2_input_mode(stage2_input_mode)
    role_prompt_mode = normalize_role_prompt_mode(role_prompt_mode)
    canvas_w, canvas_h = [int(v) for v in list(canvas_size)[:2]]
    bbox_text = format_bbox(target_bbox)
    image_token_count = 2 if stage2_input_mode == STAGE2_INPUT_MODE_CROP else 1
    prefix = (IMG_TOKEN + "\n") * image_token_count if include_image_tokens else ""
    return (
        f"{prefix}"
        f"{PROMPT_STAGE2_META_AND_CONSTRAINTS.format(canvas_w=canvas_w, canvas_h=canvas_h, bbox=bbox_text, prompt_role=prompt_role)}\n"
        f"{_stage2_mode_prompt_block(stage2_input_mode)}"
        f"{_stage2_role_prompt_block(prompt_role, target_bbox, seg_target=seg_target, role_prompt_mode=role_prompt_mode)}"
        "\n[SKELETON CONTEXT]\n"
        f"{skeleton_context}\n\n"
        "ACTION: Replace the node marked `data-target=\"true\"` and output its raw SVG code now:"
    ).strip()


def _build_prompt(
    case_record: dict,
    item: dict,
    skeleton_context: str,
    target_bbox: list[float] | list[int],
    *,
    prompt_role: str,
    seg_target: bool,
    stage2_input_mode: str,
    role_prompt_mode: str = DEFAULT_ROLE_PROMPT_MODE,
) -> str:
    return format_stage2_user_prompt(
        case_id=case_record["case_id"],
        canvas_size=case_record["canvas_size"],
        role=coarse_role(item["meta"]),
        prompt_role=prompt_role,
        target_bbox=target_bbox,
        skeleton_context=skeleton_context,
        stage2_input_mode=stage2_input_mode,
        role_prompt_mode=role_prompt_mode,
        seg_target=seg_target,
        include_image_tokens=True,
    )


def _build_skeleton_context_and_bbox(
    case_record: dict,
    token_id: str,
    *,
    order: int | None = None,
    compact: bool,
) -> tuple[str, list[float]]:
    skeleton_context = build_skeleton_svg_doc(
        case_record,
        target_token_id=token_id,
        target_order=order,
        compact=compact,
        annotation_mode="minimal",
    )
    target_bbox = extract_target_bbox_from_skeleton_svg(skeleton_context)
    return skeleton_context, target_bbox


def _override_skeleton_target_bbox(skeleton_context: str, target_bbox, *, compact: bool) -> str:
    root = etree.fromstring(str(skeleton_context or "").encode("utf-8"), parser=etree.XMLParser(remove_blank_text=True, recover=True, huge_tree=True))
    for child in list(root):
        if not isinstance(getattr(child, "tag", None), str):
            continue
        if str(child.attrib.get("data-target") or "").strip().lower() != "true":
            continue
        child.set("bbox", format_bbox(target_bbox))
        svg_text = serialize_node(root, pretty_print=not compact)
        return compact_svg(svg_text) if compact else svg_text
    return skeleton_context


def _normalize_bbox_values(bbox) -> list[float] | None:
    vals = list(bbox or [])[:4]
    if len(vals) < 4:
        return None
    try:
        return [float(v) for v in vals]
    except Exception:
        return None


def _bbox_matches(a, b, tol: float = 21.0) -> bool:
    aa = _normalize_bbox_values(a)
    bb = _normalize_bbox_values(b)
    if aa is None or bb is None:
        return False
    return all(abs(x - y) <= tol for x, y in zip(aa, bb))


def _bbox_area(bbox: list[float] | None) -> float:
    if bbox is None:
        return 0.0
    return max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))


def _bbox_iou(a, b) -> float:
    aa = _normalize_bbox_values(a)
    bb = _normalize_bbox_values(b)
    if aa is None or bb is None:
        return 0.0
    ax0, ay0, ax1, ay1 = aa
    bx0, by0, bx1, by1 = bb
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = _bbox_area(aa) + _bbox_area(bb) - inter
    return float(inter / union) if union > 0 else 0.0


def _bbox_matches_with_text_tolerance(a, b, *, tag: str, tol: float = 21.0) -> bool:
    if _bbox_matches(a, b, tol=tol):
        return True
    if str(tag or "").strip().lower() != "text":
        return False

    aa = _normalize_bbox_values(a)
    bb = _normalize_bbox_values(b)
    if aa is None or bb is None:
        return False
    area_a = _bbox_area(aa)
    area_b = _bbox_area(bb)
    if area_a <= 0.0 or area_b <= 0.0:
        return False
    area_ratio = min(area_a, area_b) / max(area_a, area_b)
    return _bbox_iou(aa, bb) >= 0.60 and area_ratio >= 0.45


def _can_use_step_text_bbox_for_skeleton(
    *,
    step_target_bbox,
    skeleton_target_bbox,
    meta: dict,
    step_slot_json: dict | None,
    match_source: str,
) -> bool:
    if str((meta or {}).get("tag") or "").strip().lower() != "text":
        return False
    if str(match_source or "").strip() not in {"token_order", "order_bbox", "order"}:
        return False
    if step_target_bbox is None or skeleton_target_bbox is None:
        return False
    slot = step_slot_json if isinstance(step_slot_json, dict) else {}
    slot_order = slot.get("canonical_order")
    meta_order = (meta or {}).get("order")
    try:
        if slot_order is not None and int(slot_order) != int(meta_order):
            return False
    except Exception:
        return False
    slot_token = str(slot.get("canonical_token_id") or "").strip()
    meta_token = str((meta or {}).get("token_id") or "").strip()
    if slot_token and meta_token and slot_token != meta_token and str(match_source or "") == "token_order":
        return False
    return True


def _step_slot_bbox(step_slot_json: dict | None) -> list[float] | None:
    if not isinstance(step_slot_json, dict):
        return None
    return _normalize_bbox_values(step_slot_json.get("bbox"))


def _slot_bbox_matches_item(step_slot_json: dict | None, item: dict) -> bool:
    step_bbox = _step_slot_bbox(step_slot_json)
    if step_bbox is None:
        return False
    meta = (item or {}).get("meta") or {}
    return _bbox_matches_with_text_tolerance(step_bbox, meta.get("bbox"), tag=str(meta.get("tag") or ""))


def _build_sample_id(case_id: str, token_id: str, order: int | None) -> str:
    token = str(token_id or "").strip() or "token"
    if order is None:
        return f"{case_id}_{token}"
    return f"{case_id}_{token}_{int(order):04d}"


def _build_sample(
    case_record: dict,
    item: dict,
    *,
    crop_root: Path,
    compact: bool,
    stage2_input_mode: str,
    role_prompt_mode: str = DEFAULT_ROLE_PROMPT_MODE,
    seg_mode: str = DEFAULT_SEG_MODE,
) -> dict:
    case_dir = case_record["case_dir"]
    meta = item["meta"]
    stage2_input_mode = normalize_stage2_input_mode(stage2_input_mode)
    role_prompt_mode = normalize_role_prompt_mode(role_prompt_mode)
    seg_mode = normalize_seg_mode(seg_mode)
    skeleton_context, target_bbox = _build_skeleton_context_and_bbox(
        case_record,
        meta["token_id"],
        order=int(meta["order"]),
        compact=compact,
    )
    role = coarse_role(meta)
    prompt_role = infer_stage2_prompt_role(
        role=role,
        target_bbox=target_bbox,
        canvas_size=case_record["canvas_size"],
        tag=str(meta.get("tag") or ""),
        token_id=str(meta.get("token_id") or ""),
        order=int(meta.get("order")) if meta.get("order") is not None else None,
    )
    seg_target, seg_target_reason = _resolve_seg_target_flags(
        prompt_role=prompt_role,
        target_bbox=target_bbox,
        canvas_size=case_record["canvas_size"],
        tag=str(meta.get("tag") or ""),
        token_id=str(meta.get("token_id") or ""),
        order=int(meta.get("order")) if meta.get("order") is not None else None,
        step_slot_json=None,
        seg_mode=seg_mode,
    )
    target_svg = build_full_node_svg(item, compact=compact, annotation_mode="none", keep_top_level_id=False)
    target_svg = _normalize_image_href_placeholders(
        target_svg,
        href_value=_target_image_href_placeholder(prompt_role, seg_target=seg_target, seg_mode=seg_mode),
    )
    prompt = _build_prompt(
        case_record,
        item,
        skeleton_context,
        target_bbox,
        prompt_role=prompt_role,
        seg_target=seg_target,
        stage2_input_mode=stage2_input_mode,
        role_prompt_mode=role_prompt_mode,
    )
    images = []
    if stage2_input_mode == STAGE2_INPUT_MODE_CROP:
        images.append(case_dir.joinpath("input.png").resolve().as_posix())
        crop_path = ensure_bbox_crop(case_dir, target_bbox, crop_root, str(meta["token_id"]))
        images.append(crop_path.resolve().as_posix())
    elif stage2_input_mode == STAGE2_INPUT_MODE_BOXED_FULL:
        boxed_path = ensure_bbox_boxed_image(case_dir, target_bbox, crop_root, str(meta["token_id"]))
        images.append(boxed_path.resolve().as_posix())
    else:
        images.append(case_dir.joinpath("input.png").resolve().as_posix())
    sample = {
        "id": _build_sample_id(case_record["case_id"], str(meta["token_id"]), int(meta["order"])),
        "images": images,
        "conversations": [
            {"from": "system", "value": SYSTEM_PROMPT_STAGE2},
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": target_svg},
        ],
        "case_id": case_record["case_id"],
        "token_id": meta["token_id"],
        "canvas_size": case_record["canvas_size"],
        "bbox": list(target_bbox),
        "type": meta["type"],
        "tag": meta["tag"],
        "model": meta["model"],
        "order": int(meta["order"]),
        "prompt_role": prompt_role,
        "role_prompt_mode": role_prompt_mode,
        "seg_target": bool(seg_target),
        "seg_target_reason": str(seg_target_reason),
        "seg_mode": seg_mode,
        "stage2_input_mode": stage2_input_mode,
    }
    validate_multimodal_sample(sample)
    return sample


def _is_step_case_dir(path: Path) -> bool:
    return path.is_dir() and (path / "global_plan.json").exists() and (path / "steps").is_dir()


def _is_dataset_case_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "input.png").exists()
        and (path / "gt_train.svg").exists()
        and (path / "gt_merged.svg").exists()
        and (path / "gt_merged_rander.svg").exists()
    )


def _iter_step_case_dirs(steps_root: Path):
    if _is_step_case_dir(steps_root):
        yield steps_root
        return

    if not steps_root.exists():
        return

    for case_dir in sorted(path for path in steps_root.iterdir() if path.is_dir()):
        if _is_step_case_dir(case_dir):
            yield case_dir


def _resolve_dataset_case_dir(step_case_dir: Path, dataset_root: Path) -> Path | None:
    if _is_dataset_case_dir(dataset_root):
        return dataset_root

    step_name = step_case_dir.name
    candidates = []
    if step_name.endswith("-step"):
        stem = step_name[: -len("-step")]
        candidates.extend([f"{stem}-dataset", stem, step_name])
    else:
        candidates.extend([step_name, f"{step_name}-dataset"])

    seen = set()
    for candidate_name in candidates:
        candidate = dataset_root / candidate_name
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key in seen:
            continue
        seen.add(key)
        if _is_dataset_case_dir(candidate):
            return candidate
    return None


def _strip_step_target_annotations(node, *, drop_top_level_id: bool) -> object:
    node_copy = copy.deepcopy(node)
    for elem in node_copy.iter():
        if not isinstance(getattr(elem, "tag", None), str):
            continue
        for attr_name in list(elem.attrib):
            attr_local = attr_name.split("}", 1)[-1].lower()
            if attr_name.startswith("data-flow-") or attr_local.startswith("data-"):
                elem.attrib.pop(attr_name, None)
        if drop_top_level_id and elem is node_copy:
            elem.attrib.pop("id", None)
    return node_copy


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
        current = copy.deepcopy(children[0])
    return current


def _strip_fragment_top_level_xmlns(fragment_text: str) -> str:
    text = str(fragment_text or "").strip()
    if not text.startswith("<"):
        return text
    text = re.sub(r'\s+xmlns(?::[A-Za-z_][\w.\-]*)?="[^"]*"', "", text, count=2)
    return text


def _target_image_href_placeholder(prompt_role: str, *, seg_target: bool, seg_mode: str = DEFAULT_SEG_MODE) -> str:
    if (
        normalize_seg_mode(seg_mode) == SEG_MODE_MASK
        and seg_target
        and str(prompt_role or "").strip().lower() == PROMPT_ROLE_COMPLEX_DECOR
    ):
        return SEG_MASK_PLACEHOLDER
    return "__IMAGE__"


def _normalize_image_href_placeholders(svg_text: str, *, href_value: str = "__IMAGE__") -> str:
    text = str(svg_text or "")
    if not text:
        return ""

    def _replace_tag(match: re.Match) -> str:
        tag_text = match.group(0)
        end = "/>" if tag_text.endswith("/>") else ">"
        body = tag_text[:-2] if end == "/>" else tag_text[:-1]
        body = _IMAGE_HREF_ATTR_RE.sub("", body)
        return f'{body} href="{href_value}"{end}'

    return _IMAGE_TAG_RE.sub(_replace_tag, text)


def _clean_step_target_svg(gt_svg_path: Path, *, compact: bool) -> str:
    root = read_svg_root(gt_svg_path)
    children = []
    for child in list(root):
        if not isinstance(getattr(child, "tag", None), str):
            continue
        if qname_local(child).lower() in {"defs", "style", "desc", "title", "metadata"}:
            continue
        children.append(child)

    if not children:
        return ""

    cleaned_parts = []
    for child in children:
        cleaned = _strip_step_target_annotations(child, drop_top_level_id=True)
        cleaned = _unwrap_trivial_top_level_group(cleaned)
        cleaned_text = strip_redundant_ns(serialize_node(cleaned, pretty_print=not compact))
        cleaned_text = _strip_fragment_top_level_xmlns(cleaned_text)
        cleaned_parts.append(compact_svg(cleaned_text) if compact else cleaned_text)
    return "".join(cleaned_parts) if compact else "\n".join(cleaned_parts)


def _build_step_sample(
    case_record: dict,
    item: dict,
    *,
    crop_path: Path | None,
    boxed_path: Path | None,
    step_slot_json: dict | None,
    target_svg_path: Path,
    step_dir: Path | None,
    compact: bool,
    stage2_input_mode: str,
    role_prompt_mode: str = DEFAULT_ROLE_PROMPT_MODE,
    seg_mode: str = DEFAULT_SEG_MODE,
    match_source: str = "",
) -> dict:
    meta = item["meta"]
    stage2_input_mode = normalize_stage2_input_mode(stage2_input_mode)
    role_prompt_mode = normalize_role_prompt_mode(role_prompt_mode)
    seg_mode = normalize_seg_mode(seg_mode)
    skeleton_context, skeleton_target_bbox = _build_skeleton_context_and_bbox(
        case_record,
        meta["token_id"],
        order=int(meta["order"]),
        compact=compact,
    )
    step_target_bbox = _step_slot_bbox(step_slot_json)
    skeleton_bbox_overridden = False
    original_skeleton_target_bbox = list(skeleton_target_bbox)
    if step_target_bbox is not None:
        if not _bbox_matches_with_text_tolerance(step_target_bbox, skeleton_target_bbox, tag=str(meta.get("tag") or "")):
            if _can_use_step_text_bbox_for_skeleton(
                step_target_bbox=step_target_bbox,
                skeleton_target_bbox=skeleton_target_bbox,
                meta=meta,
                step_slot_json=step_slot_json,
                match_source=match_source,
            ):
                skeleton_context = _override_skeleton_target_bbox(skeleton_context, step_target_bbox, compact=compact)
                skeleton_target_bbox = list(step_target_bbox)
                skeleton_bbox_overridden = True
            else:
                step_label = str(step_dir or target_svg_path.parent)
                raise ValueError(
                    f"{case_record['case_id']} {step_label}: step bbox mismatch with skeleton "
                    f"({step_target_bbox} vs {skeleton_target_bbox})"
                )
        target_bbox = list(step_target_bbox)
    else:
        target_bbox = list(skeleton_target_bbox)
    role = coarse_role(meta)
    prompt_role = infer_stage2_prompt_role(
        role=role,
        target_bbox=target_bbox,
        canvas_size=case_record["canvas_size"],
        tag=str(meta.get("tag") or ""),
        token_id=str(meta.get("token_id") or ""),
        order=int(meta.get("order")) if meta.get("order") is not None else None,
    )
    seg_target, seg_target_reason = _resolve_seg_target_flags(
        prompt_role=prompt_role,
        target_bbox=target_bbox,
        canvas_size=case_record["canvas_size"],
        tag=str(meta.get("tag") or ""),
        token_id=str(meta.get("token_id") or ""),
        order=int(meta.get("order")) if meta.get("order") is not None else None,
        step_slot_json=step_slot_json,
        seg_mode=seg_mode,
    )
    target_svg = _clean_step_target_svg(target_svg_path, compact=compact)
    target_svg = _normalize_image_href_placeholders(
        target_svg,
        href_value=_target_image_href_placeholder(prompt_role, seg_target=seg_target, seg_mode=seg_mode),
    )
    prompt = _build_prompt(
        case_record,
        item,
        skeleton_context,
        target_bbox,
        prompt_role=prompt_role,
        seg_target=seg_target,
        stage2_input_mode=stage2_input_mode,
        role_prompt_mode=role_prompt_mode,
    )
    images = []
    if stage2_input_mode == STAGE2_INPUT_MODE_CROP:
        if crop_path is None or not crop_path.exists():
            raise FileNotFoundError(f"missing crop.png for crop mode: {crop_path}")
        images.append(case_record["case_dir"].joinpath("input.png").resolve().as_posix())
        images.append(crop_path.resolve().as_posix())
    elif stage2_input_mode == STAGE2_INPUT_MODE_BOXED_FULL:
        if boxed_path is None or not boxed_path.exists():
            raise FileNotFoundError(f"missing boxed.png for boxed_full mode: {boxed_path}")
        images.append(boxed_path.resolve().as_posix())
    else:
        images.append(case_record["case_dir"].joinpath("input.png").resolve().as_posix())
    sample = {
        "id": _build_sample_id(case_record["case_id"], str(meta["token_id"]), int(meta["order"])),
        "images": images,
        "conversations": [
            {"from": "system", "value": SYSTEM_PROMPT_STAGE2},
            {"from": "human", "value": prompt},
            {"from": "gpt", "value": target_svg},
        ],
        "case_id": case_record["case_id"],
        "token_id": meta["token_id"],
        "canvas_size": case_record["canvas_size"],
        "bbox": list(target_bbox),
        "type": meta["type"],
        "tag": meta["tag"],
        "model": meta["model"],
        "order": int(meta["order"]),
        "prompt_role": prompt_role,
        "role_prompt_mode": role_prompt_mode,
        "seg_target": bool(seg_target),
        "seg_target_reason": str(seg_target_reason),
        "seg_mode": seg_mode,
        "step_index": int(meta["order"]) - 1,
        "stage2_input_mode": stage2_input_mode,
    }
    if skeleton_bbox_overridden:
        sample["skeleton_bbox_overridden"] = True
        sample["skeleton_bbox_original"] = list(original_skeleton_target_bbox)
        sample["skeleton_bbox_override_source"] = "step_text_bbox"
    if match_source:
        sample["match_source"] = str(match_source)
    validate_multimodal_sample(sample)
    return sample


def _load_step_slot_json(step_dir: Path) -> dict:
    slot_path = step_dir / "slot.json"
    if not slot_path.exists():
        return {}
    try:
        data = json.loads(slot_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"failed to parse slot.json at {slot_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"slot.json at {slot_path} must be a JSON object")
    return data


def _sampling_summary_path(save_path: Path) -> Path:
    return save_path.with_name(f"{save_path.stem}.sampling_summary.json")


def _merge_count_dict(total: dict[str, int], delta: dict[str, int]) -> None:
    for key, value in (delta or {}).items():
        total[str(key)] = int(total.get(str(key), 0)) + int(value)


def _write_sampling_summary(save_path: Path, summary: dict) -> Path:
    summary_path = _sampling_summary_path(save_path)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary_path


def _load_json_array(path: Path, *, label: str) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"failed to parse {label} at {path}: {exc}") from exc
    if not isinstance(data, list):
        raise ValueError(f"{label} at {path} must be a JSON array")
    out = []
    for item in data:
        if isinstance(item, dict):
            out.append(item)
    return out


def _load_json_object(path: Path, *, label: str) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"failed to parse {label} at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{label} at {path} must be a JSON object")
    return data


def _stage2_orders_by_case(stage2_samples: list[dict]) -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    for sample in list(stage2_samples or []):
        case_id = str(sample.get("case_id") or "").strip()
        if not case_id:
            continue
        order_raw = sample.get("order")
        if order_raw is None:
            order_raw = sample.get("canonical_order")
        try:
            order = int(order_raw)
        except Exception:
            continue
        out.setdefault(case_id, set()).add(order)
    return out


def _prune_stage1_sample_to_orders(sample: dict, kept_orders: set[int]) -> dict | None:
    normalized_orders = sorted({int(order) for order in (kept_orders or set()) if int(order) > 0})
    if not normalized_orders:
        return None

    sample_copy = copy.deepcopy(sample)
    keep_indices = {order - 1 for order in normalized_orders}
    conversations = list(sample_copy.get("conversations") or [])
    gpt_index = None
    for idx, message in enumerate(conversations):
        if str((message or {}).get("from") or "").strip().lower() == "gpt":
            gpt_index = idx
            break
    if gpt_index is None:
        raise ValueError(f"missing gpt conversation in sft1 sample {sample_copy.get('case_id')}")

    parser = etree.XMLParser(remove_blank_text=True, recover=True, huge_tree=True)
    gpt_value = str(conversations[gpt_index].get("value") or "")
    root = etree.fromstring(gpt_value.encode("utf-8"), parser=parser)
    for idx, child in enumerate(list(root)):
        if idx in keep_indices:
            continue
        root.remove(child)
    conversations[gpt_index]["value"] = compact_svg(serialize_node(root, pretty_print=False))
    sample_copy["conversations"] = conversations

    roles = list(sample_copy.get("roles") or [])
    if roles:
        sample_copy["roles"] = [role for idx, role in enumerate(roles, start=1) if idx in normalized_orders]
    sample_copy["node_count"] = len(normalized_orders)
    return sample_copy


def _derive_skipped_selected_entries(summary: dict, stage2_samples: list[dict]) -> list[dict]:
    produced_keys = set()
    for sample in stage2_samples:
        step_case_id = str(sample.get("step_case_id") or sample.get("case_id") or "").strip()
        step_index_raw = sample.get("step_index")
        if not step_case_id or step_index_raw is None:
            continue
        try:
            produced_keys.add((step_case_id, int(step_index_raw)))
        except Exception:
            continue

    skipped_entries = []
    for case_summary in list(summary.get("cases") or []):
        case_id = str(case_summary.get("case_id") or "").strip()
        if not case_id:
            continue
        for entry in list(case_summary.get("selected_entries") or []):
            try:
                step_index = int(entry.get("source_index"))
            except Exception:
                continue
            key = (case_id, step_index)
            if key in produced_keys:
                continue
            skipped_entries.append(
                {
                    "case_id": case_id,
                    "step_index": step_index,
                    "token_id": str(entry.get("token_id") or ""),
                    "order": int(entry.get("order")) if entry.get("order") is not None else None,
                    "candidate_id": str(entry.get("candidate_id") or ""),
                    "bbox": list(entry.get("bbox") or []),
                    "category": str(entry.get("category") or ""),
                    "tag": str(entry.get("tag") or ""),
                }
            )
    return skipped_entries


def align_sft1_with_stage2_outputs(
    *,
    sft1_in_path: Path,
    sft1_out_path: Path,
    sft2_save_path: Path,
    strict_pair: bool = False,
) -> dict:
    sft1_samples = _load_json_array(sft1_in_path, label="sft1 json")
    stage2_samples = _load_json_array(sft2_save_path, label="stage2 json")
    summary_path = _sampling_summary_path(sft2_save_path)
    summary = _load_json_object(summary_path, label="stage2 sampling summary")

    orders_by_case = _stage2_orders_by_case(stage2_samples)
    skipped_entries = _derive_skipped_selected_entries(summary, stage2_samples)
    skipped_case_ids = {str(entry.get("case_id") or "") for entry in skipped_entries if entry.get("case_id")}

    filtered_sft1 = []
    pruned_case_ids = []
    dropped_case_ids = []
    for sample in sft1_samples:
        case_id = str(sample.get("case_id") or "").strip()
        kept_orders = orders_by_case.get(case_id) or set()
        if kept_orders:
            pruned = _prune_stage1_sample_to_orders(sample, kept_orders)
            if pruned is not None:
                filtered_sft1.append(pruned)
                if len(kept_orders) != int(sample.get("node_count") or 0):
                    pruned_case_ids.append(case_id)
            continue
        if strict_pair:
            dropped_case_ids.append(case_id)
            continue
        filtered_sft1.append(sample)

    sft1_out_path.parent.mkdir(parents=True, exist_ok=True)
    sft1_out_path.write_text(json.dumps(filtered_sft1, ensure_ascii=False, indent=2), encoding="utf-8")

    skipped_details_path = sft2_save_path.with_name(f"{sft2_save_path.stem}.skipped_selected.details.json")
    skipped_details_path.write_text(json.dumps(skipped_entries, ensure_ascii=False, indent=2), encoding="utf-8")

    report_path = sft1_out_path.with_name(f"{sft1_out_path.stem}.align_report.json")
    report = {
        "sft1_in_path": sft1_in_path.resolve().as_posix(),
        "sft1_out_path": sft1_out_path.resolve().as_posix(),
        "stage2_save_path": sft2_save_path.resolve().as_posix(),
        "stage2_summary_path": summary_path.resolve().as_posix(),
        "strict_pair": bool(strict_pair),
        "sft1_input_count": len(sft1_samples),
        "sft1_output_count": len(filtered_sft1),
        "stage2_sample_count": len(stage2_samples),
        "skipped_selected_entry_count": len(skipped_entries),
        "skipped_case_count": len(skipped_case_ids),
        "skipped_case_ids": sorted(skipped_case_ids),
        "pruned_case_ids": sorted(set(pruned_case_ids)),
        "dropped_case_ids": sorted(set(dropped_case_ids)),
        "skipped_details_path": skipped_details_path.resolve().as_posix(),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _selected_decor_similarity_diagnostics(selected_entries: list[dict]) -> dict:
    decor_categories = {
        "SIMPLE_FG_SHAPE",
        "SIMPLE_FG_PATH_EASY",
        "SIMPLE_FG_PATH_NORMAL",
        "SIMPLE_FG_PATH_HARD",
    }
    selected_decors = [
        entry for entry in (selected_entries or [])
        if str(entry.get("category") or "") in decor_categories
    ]
    grouped = {}
    for entry in selected_decors:
        category = str(entry.get("category") or "")
        bbox = [float(v) for v in list(entry.get("bbox") or [])[:4]]
        if len(bbox) < 4:
            continue
        width = max(0.0, float(bbox[2] - bbox[0]))
        height = max(0.0, float(bbox[3] - bbox[1]))
        area_px = width * height
        grouped.setdefault(category, []).append(
            {
                "token_id": str(entry.get("token_id") or ""),
                "decor_size_bucket": str(entry.get("decor_size_bucket") or ""),
                "area_px": float(area_px),
                "area_ratio": float(entry.get("area_ratio") or 0.0),
            }
        )

    by_category = {}
    for category, items in grouped.items():
        ordered = sorted(items, key=lambda item: item["area_px"])
        adjacent_ratios = []
        for idx in range(1, len(ordered)):
            prev_area = float(ordered[idx - 1]["area_px"])
            curr_area = float(ordered[idx]["area_px"])
            if prev_area <= 1e-6:
                adjacent_ratios.append(None)
            else:
                adjacent_ratios.append(round(curr_area / prev_area, 4))
        by_category[category] = {
            "count": len(ordered),
            "tokens_by_area": [item["token_id"] for item in ordered],
            "decor_size_buckets_by_area": [item["decor_size_bucket"] for item in ordered],
            "area_px_by_area": [round(float(item["area_px"]), 3) for item in ordered],
            "area_ratio_by_area": [round(float(item["area_ratio"]), 6) for item in ordered],
            "adjacent_area_ratios": adjacent_ratios,
        }

    return {
        "selected_decor_count": len(selected_decors),
        "selected_decor_token_ids": [str(entry.get("token_id") or "") for entry in selected_decors],
        "by_category": by_category,
    }


def _build_case_sampler_candidates(case_record: dict) -> list[dict]:
    candidates = []
    for idx, item in enumerate(case_record.get("nodes") or []):
        meta = (item or {}).get("meta") or {}
        candidates.append(
            {
                "candidate_id": str(meta.get("token_id") or f"node_{idx:04d}"),
                "source_index": idx,
                "item": item,
            }
        )
    return candidates


def _summary_entry_from_candidate(candidate: dict) -> dict:
    item = (candidate or {}).get("item") or {}
    meta = (item or {}).get("meta") or {}
    bbox = [float(v) for v in list(meta.get("bbox") or [])[:4]]
    while len(bbox) < 4:
        bbox.append(0.0)
    return {
        "token_id": str(meta.get("token_id") or ""),
        "candidate_id": str((candidate or {}).get("candidate_id") or meta.get("token_id") or ""),
        "category": "",
        "tag": str(meta.get("tag") or ""),
        "order": int(meta.get("order") or 0),
        "source_index": int((candidate or {}).get("source_index") or 0),
        "bbox": bbox[:4],
    }


_SAMPLER_COUNT_KEYS = (
    "available_category_counts",
    "selected_category_counts",
    "available_text_size_counts",
    "selected_text_size_counts",
    "available_decor_size_counts",
    "selected_decor_size_counts",
    "available_decor_size_counts_with_bg",
    "selected_decor_size_counts_with_bg",
    "available_complex_size_counts",
    "selected_complex_size_counts",
    "available_sequence_bucket_counts",
    "selected_sequence_bucket_counts",
    "available_font_signature_counts",
    "selected_font_signature_counts",
)


def _empty_sampler_counts() -> dict[str, dict]:
    return {key: {} for key in _SAMPLER_COUNT_KEYS}


def _merge_sampler_counts(totals: dict[str, dict], sampler_result: dict) -> None:
    for key in _SAMPLER_COUNT_KEYS:
        _merge_count_dict(totals[key], sampler_result.get(key) or {})


def _copy_sampler_counts(sampler_result: dict) -> dict[str, dict]:
    return {key: dict((sampler_result or {}).get(key) or {}) for key in _SAMPLER_COUNT_KEYS}


def _build_case_summary(
    *,
    case_id: str,
    sampler_result: dict,
    step_case_id: str | None = None,
) -> dict:
    summary = {
        "case_id": case_id,
        "available": int(sampler_result["available"]),
        "budget": int(sampler_result["budget"]),
        "selected": int(sampler_result["selected_count"]),
        "selected_token_ids": list(sampler_result["selected_token_ids"]),
        "selected_entries": list(sampler_result["selected_entry_summaries"]),
        "selected_decor_similarity": _selected_decor_similarity_diagnostics(
            sampler_result["selected_entry_summaries"]
        ),
    }
    if step_case_id is not None:
        summary["step_case_id"] = step_case_id
    summary.update(_copy_sampler_counts(sampler_result))
    return summary


def _build_sampling_summary(
    *,
    mode: str,
    save_path: Path,
    sample_count: int,
    case_summaries: list[dict],
    total_candidates: int,
    total_selected: int,
    totals: dict[str, dict],
    skipped_selected_due_validation: int | None = None,
) -> dict:
    summary = {
        "mode": mode,
        "save_path": save_path.resolve().as_posix(),
        "sample_count": sample_count,
        "case_count": len(case_summaries),
        "total_candidates": int(total_candidates),
        "total_selected": int(total_selected),
        "avg_selected_per_case": (float(total_selected) / float(len(case_summaries))) if case_summaries else 0.0,
        "avg_keep_ratio": (float(total_selected) / float(total_candidates)) if total_candidates else 0.0,
        "cases": case_summaries,
    }
    if skipped_selected_due_validation is not None:
        summary["skipped_selected_due_validation"] = int(skipped_selected_due_validation)
    summary.update({key: dict(totals.get(key) or {}) for key in _SAMPLER_COUNT_KEYS})
    return summary


def _no_sampling_result_from_candidates(candidates: list[dict]) -> dict:
    selected = sorted(list(candidates or []), key=lambda item: int(item.get("source_index") or 0))
    selected_entries = [_summary_entry_from_candidate(candidate) for candidate in selected]
    counts = _empty_sampler_counts()
    return {
        "selected": selected,
        "budget": int(len(selected)),
        "available": int(len(candidates or [])),
        "selected_count": int(len(selected)),
        "selected_token_ids": [str(entry.get("token_id") or "") for entry in selected_entries],
        "selected_entry_summaries": selected_entries,
        **counts,
    }


def build_stage2_sft_json(
    data_root: Path,
    save_path: Path,
    *,
    crop_root: Path | None = None,
    compact: bool = True,
    stage2_input_mode: str = DEFAULT_STAGE2_INPUT_MODE,
    role_prompt_mode: str = DEFAULT_ROLE_PROMPT_MODE,
    seg_mode: str = DEFAULT_SEG_MODE,
    no_sampling: bool = False,
) -> int:
    if not data_root.exists():
        print(f"[ERROR] root path not found: {data_root}")
        return 0

    stage2_input_mode = normalize_stage2_input_mode(stage2_input_mode)
    role_prompt_mode = normalize_role_prompt_mode(role_prompt_mode)
    seg_mode = normalize_seg_mode(seg_mode)
    crop_dir = Path(crop_root) if crop_root else save_path.parent / "_stage2_crops"
    samples = []
    total_candidates = 0
    total_selected = 0
    totals = _empty_sampler_counts()
    case_summaries = []
    for case_dir in iter_case_dirs(data_root):
        try:
            case_record = load_case_alignment(case_dir)
        except Exception as exc:
            print(f"[WARN] skip {case_dir.name}: {exc}")
            continue
        candidates = _build_case_sampler_candidates(case_record)
        sampler_result = (
            _no_sampling_result_from_candidates(candidates)
            if no_sampling
            else sample_stage2_candidates(case_record, candidates)
        )
        total_candidates += int(sampler_result["available"])
        total_selected += int(sampler_result["selected_count"])
        _merge_sampler_counts(totals, sampler_result)
        case_summaries.append(
            _build_case_summary(case_id=case_record["case_id"], sampler_result=sampler_result)
        )
        for selected in sampler_result["selected"]:
            item = selected["item"]
            samples.append(
                _build_sample(
                    case_record,
                    item,
                    crop_root=crop_dir,
                    compact=compact,
                    stage2_input_mode=stage2_input_mode,
                    role_prompt_mode=role_prompt_mode,
                    seg_mode=seg_mode,
                )
            )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = _build_sampling_summary(
        mode="regular",
        save_path=save_path,
        sample_count=len(samples),
        case_summaries=case_summaries,
        total_candidates=total_candidates,
        total_selected=total_selected,
        totals=totals,
    )
    summary_path = _write_sampling_summary(save_path, summary)
    mode_tag = "FULL" if no_sampling else "SAMPLER"
    print(f"[{mode_tag}] stage2 regular kept {total_selected}/{total_candidates} aligned nodes -> {summary_path}")
    return len(samples)


def build_stage2_sft_json_from_steps(
    steps_root: Path,
    dataset_root: Path,
    save_path: Path,
    *,
    compact: bool = True,
    stage2_input_mode: str = DEFAULT_STAGE2_INPUT_MODE,
    role_prompt_mode: str = DEFAULT_ROLE_PROMPT_MODE,
    seg_mode: str = DEFAULT_SEG_MODE,
    no_sampling: bool = False,
) -> int:
    if not steps_root.exists():
        print(f"[ERROR] steps root path not found: {steps_root}")
        return 0
    if not dataset_root.exists():
        print(f"[ERROR] dataset root path not found: {dataset_root}")
        return 0

    stage2_input_mode = normalize_stage2_input_mode(stage2_input_mode)
    role_prompt_mode = normalize_role_prompt_mode(role_prompt_mode)
    seg_mode = normalize_seg_mode(seg_mode)
    samples = []
    total_candidates = 0
    total_selected = 0
    totals = _empty_sampler_counts()
    skipped_selected_due_validation = 0
    case_summaries = []
    for step_case_dir in _iter_step_case_dirs(steps_root):
        dataset_case_dir = _resolve_dataset_case_dir(step_case_dir, dataset_root)
        if dataset_case_dir is None:
            print(f"[WARN] skip {step_case_dir.name}: matching dataset case dir not found under {dataset_root}")
            continue

        try:
            case_record = load_case_alignment(dataset_case_dir)
        except Exception as exc:
            print(f"[WARN] skip {step_case_dir.name}: {exc}")
            continue

        token_lookup = {str(item["meta"]["token_id"]): item for item in case_record["nodes"]}
        order_lookup = {int(item["meta"]["order"]): item for item in case_record["nodes"]}
        token_order_lookup = {
            (str(item["meta"]["token_id"]), int(item["meta"]["order"])): item
            for item in case_record["nodes"]
        }
        steps_dir = step_case_dir / "steps"
        step_dirs = sorted(path for path in steps_dir.iterdir() if path.is_dir() and path.name.isdigit())
        step_candidates = []
        for step_dir in step_dirs:
            step_index = int(step_dir.name)
            try:
                slot_json = _load_step_slot_json(step_dir)
            except Exception as exc:
                print(f"[WARN] skip {step_case_dir.name}/{step_dir.name}: {exc}")
                continue

            canonical_token_id = str(slot_json.get("canonical_token_id") or "").strip()
            canonical_order_raw = slot_json.get("canonical_order")
            canonical_order = None
            if canonical_order_raw is not None and str(canonical_order_raw).strip() != "":
                try:
                    canonical_order = int(canonical_order_raw)
                except Exception:
                    print(
                        f"[WARN] skip {step_case_dir.name}/{step_dir.name}: "
                        f"invalid canonical_order={canonical_order_raw}"
                    )
                    continue

            item = None
            match_source = ""
            if canonical_token_id:
                if canonical_order is not None:
                    item = token_order_lookup.get((canonical_token_id, canonical_order))
                    if item is not None:
                        match_source = "token_order"
                    else:
                        order_item = order_lookup.get(canonical_order)
                        if order_item is not None and _slot_bbox_matches_item(slot_json, order_item):
                            item = order_item
                            match_source = "order_bbox"
                if item is None:
                    item = token_lookup.get(canonical_token_id)
                    if item is not None:
                        match_source = "token"
                if item is None:
                    print(
                        f"[WARN] skip {step_case_dir.name}/{step_dir.name}: "
                        f"no aligned dataset node for canonical_token_id={canonical_token_id}"
                    )
                    continue
            elif canonical_order is not None:
                item = order_lookup.get(canonical_order)
                if item is not None:
                    match_source = "order"
                if item is None:
                    print(
                        f"[WARN] skip {step_case_dir.name}/{step_dir.name}: "
                        f"no aligned dataset node for canonical_order={canonical_order}"
                    )
                    continue
            else:
                fallback_order = step_index + 1
                item = order_lookup.get(fallback_order)
                if item is not None:
                    match_source = "fallback_order"
                if item is None:
                    print(
                        f"[WARN] skip {step_case_dir.name}/{step_dir.name}: "
                        f"no aligned dataset node for fallback order={fallback_order}"
                    )
                    continue

            meta = item["meta"]
            if canonical_token_id and match_source in {"token_order", "token"} and str(meta["token_id"]) != canonical_token_id:
                print(
                    f"[WARN] skip {step_case_dir.name}/{step_dir.name}: "
                    f"canonical_token_id mismatch ({canonical_token_id} vs {meta['token_id']})"
                )
                continue
            if canonical_order is not None and not canonical_token_id and int(meta["order"]) != canonical_order:
                print(
                    f"[WARN] skip {step_case_dir.name}/{step_dir.name}: "
                    f"canonical_order mismatch ({canonical_order} vs {meta['order']})"
                )
                continue

            crop_path = step_dir / "crop.png"
            boxed_path = step_dir / "boxed.png"
            target_svg_path = step_dir / "gt.svg"
            if not target_svg_path.exists():
                print(f"[WARN] skip {step_case_dir.name}/{step_dir.name}: missing gt.svg")
                continue
            if stage2_input_mode == STAGE2_INPUT_MODE_CROP and not crop_path.exists():
                print(f"[WARN] skip {step_case_dir.name}/{step_dir.name}: missing crop.png for crop mode")
                continue
            if stage2_input_mode == STAGE2_INPUT_MODE_BOXED_FULL and not boxed_path.exists():
                print(f"[WARN] skip {step_case_dir.name}/{step_dir.name}: missing boxed.png for boxed_full mode")
                continue

            step_candidates.append(
                {
                    "candidate_id": f"{meta['token_id']}__step_{step_index}",
                    "source_index": step_index,
                    "item": item,
                    "crop_path": crop_path if crop_path.exists() else None,
                    "boxed_path": boxed_path if boxed_path.exists() else None,
                    "target_svg_path": target_svg_path,
                    "step_index": step_index,
                    "step_case_id": step_case_dir.name,
                    "step_dir": step_dir.resolve().as_posix(),
                    "slot_json": slot_json,
                    "canonical_token_id": str(meta["token_id"]),
                    "slot_canonical_token_id": canonical_token_id,
                    "match_source": match_source,
                    "canonical_order": canonical_order if canonical_order is not None else int(meta["order"]),
                    "canonical_tag": str(slot_json.get("canonical_tag") or meta["tag"]),
                }
            )

        if len(step_dirs) != len(case_record["nodes"]):
            print(
                f"[WARN] continue {step_case_dir.name}: step count mismatch "
                f"({len(step_dirs)} vs {len(case_record['nodes'])}), keeping aligned subset only"
            )

        if not step_candidates:
            print(f"[WARN] skip {step_case_dir.name}: no valid aligned steps remain")
            continue

        sampler_result = (
            _no_sampling_result_from_candidates(step_candidates)
            if no_sampling
            else sample_stage2_candidates(case_record, step_candidates)
        )
        total_candidates += int(sampler_result["available"])
        total_selected += int(sampler_result["selected_count"])
        _merge_sampler_counts(totals, sampler_result)
        case_summaries.append(
            _build_case_summary(
                case_id=case_record["case_id"],
                step_case_id=step_case_dir.name,
                sampler_result=sampler_result,
            )
        )
        for selected in sampler_result["selected"]:
            try:
                sample = _build_step_sample(
                    case_record,
                    selected["item"],
                    crop_path=selected.get("crop_path"),
                    boxed_path=selected.get("boxed_path"),
                    step_slot_json=selected.get("slot_json"),
                    target_svg_path=selected["target_svg_path"],
                    step_dir=Path(str(selected["step_dir"])),
                    compact=compact,
                    stage2_input_mode=stage2_input_mode,
                    role_prompt_mode=role_prompt_mode,
                    seg_mode=seg_mode,
                    match_source=str(selected.get("match_source") or ""),
                )
            except Exception as exc:
                skipped_selected_due_validation += 1
                print(
                    f"[WARN] skip sample {selected.get('step_case_id')}/{selected.get('step_index')}: {exc}"
                )
                continue
            sample["step_index"] = int(selected["step_index"])
            sample["step_case_id"] = str(selected["step_case_id"])
            sample["step_dir"] = str(selected["step_dir"])
            sample["canonical_token_id"] = str(selected["canonical_token_id"])
            sample["canonical_order"] = int(selected["canonical_order"])
            sample["canonical_tag"] = str(selected["canonical_tag"])
            samples.append(sample)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = _build_sampling_summary(
        mode="steps",
        save_path=save_path,
        sample_count=len(samples),
        case_summaries=case_summaries,
        total_candidates=total_candidates,
        total_selected=total_selected,
        totals=totals,
        skipped_selected_due_validation=skipped_selected_due_validation,
    )
    summary_path = _write_sampling_summary(save_path, summary)
    mode_tag = "FULL" if no_sampling else "SAMPLER"
    extra = (
        f" (sampling disabled, skipped_selected_due_validation={skipped_selected_due_validation})"
        if no_sampling
        else ""
    )
    print(
        f"[{mode_tag}] stage2 steps kept {total_selected}/{total_candidates} aligned step candidates"
        f"{extra} -> {summary_path}"
    )
    return len(samples)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Build PosterSVG stage-2 SFT data from step.py outputs. "
            "The open-source main path is fixed to boxed_full + dynamic role prompts + SEG_MASK."
        )
    )
    parser.add_argument("--steps_root", type=str, required=True, help="Root containing <case_id>-step directories produced by step.py.")
    parser.add_argument("--dataset_root", type=str, default="", help="Root containing original case directories. Defaults to --steps_root parent/root.")
    parser.add_argument("--save", type=str, default="sft_stage2_boxed_seg.json", help="Output ShareGPT JSON path.")
    parser.add_argument("--no_compact", action="store_true", help="Keep multi-line SVG formatting in prompts and targets.")
    parser.add_argument("--dataset_name", type=str, default="", help="Optional LLaMA-Factory dataset name.")
    parser.add_argument("--dataset_info", type=str, default="", help="Optional dataset_info.json path to update.")
    args = parser.parse_args()

    steps_root = Path(args.steps_root)
    if args.dataset_root:
        dataset_root = Path(args.dataset_root)
    elif _is_step_case_dir(steps_root):
        dataset_root = steps_root.parent
    else:
        dataset_root = steps_root
    save_path = Path(args.save)
    sample_count = build_stage2_sft_json_from_steps(
        steps_root,
        dataset_root,
        save_path,
        compact=not args.no_compact,
        stage2_input_mode=STAGE2_INPUT_MODE_BOXED_FULL,
        role_prompt_mode=ROLE_PROMPT_MODE_DYNAMIC,
        seg_mode=SEG_MODE_MASK,
        no_sampling=False,
    )
    if not save_path.exists():
        raise SystemExit(f"stage2 json was not created: {save_path}")
    print(f"[OK] wrote {sample_count} PosterSVG stage-2 samples -> {save_path}")

    if args.dataset_name and args.dataset_info:
        update_dataset_info(Path(args.dataset_info), args.dataset_name, dataset_entry(save_path, Path(args.dataset_info)))
        print(f"[OK] updated dataset_info: {args.dataset_info} ({args.dataset_name})")


if __name__ == "__main__":
    main()
