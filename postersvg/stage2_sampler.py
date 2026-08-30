from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from sft_stage_utils import qname_local

PROMPT_ROLE_TEXT = "text"
PROMPT_ROLE_COMPLEX_DECOR = "complex_decor"
PROMPT_ROLE_SIMPLE_DECOR = "simple_decor"
PROMPT_ROLE_SIMPLE_DECOR_BACKGROUND = "simple_decor_background"

SAMPLER_VERSION = "stage2_sampler_v2"

SHAPE_TAGS = {"rect", "circle", "ellipse", "line", "polyline", "polygon"}
PATH_CMD_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]")
TEXT_TAGS = {"text", "tspan"}

CAT_TEXT = "TEXT"
CAT_SIMPLE_BG = "SIMPLE_BG"
CAT_SIMPLE_FG_SHAPE = "SIMPLE_FG_SHAPE"
CAT_SIMPLE_FG_PATH_EASY = "SIMPLE_FG_PATH_EASY"
CAT_SIMPLE_FG_PATH_NORMAL = "SIMPLE_FG_PATH_NORMAL"
CAT_SIMPLE_FG_PATH_HARD = "SIMPLE_FG_PATH_HARD"
CAT_MAIN_COMPLEX = "MAIN_COMPLEX"
CAT_LOCAL_COMPLEX = "LOCAL_COMPLEX"
CAT_ELONGATED_COMPLEX = "ELONGATED_COMPLEX"
CAT_SUSPECT_COMPLEX = "SUSPECT_COMPLEX"

CATEGORY_WEIGHTS = {
    CAT_TEXT: 1.25,
    CAT_SIMPLE_BG: 1.00,
    CAT_SIMPLE_FG_SHAPE: 1.00,
    CAT_SIMPLE_FG_PATH_EASY: 0.90,
    CAT_SIMPLE_FG_PATH_NORMAL: 0.70,
    CAT_SIMPLE_FG_PATH_HARD: 0.15,
    CAT_MAIN_COMPLEX: 0.80,
    CAT_LOCAL_COMPLEX: 0.25,
    CAT_ELONGATED_COMPLEX: 0.08,
    CAT_SUSPECT_COMPLEX: 0.01,
}

CATEGORY_PRIORITY = {
    CAT_TEXT: 90,
    CAT_SIMPLE_BG: 80,
    CAT_SIMPLE_FG_SHAPE: 70,
    CAT_SIMPLE_FG_PATH_EASY: 65,
    CAT_MAIN_COMPLEX: 60,
    CAT_SIMPLE_FG_PATH_NORMAL: 50,
    CAT_LOCAL_COMPLEX: 40,
    CAT_ELONGATED_COMPLEX: 25,
    CAT_SIMPLE_FG_PATH_HARD: 20,
    CAT_SUSPECT_COMPLEX: 10,
}

LOCAL_QUADRANT_CATEGORIES = {
    CAT_TEXT,
    CAT_SIMPLE_FG_SHAPE,
    CAT_SIMPLE_FG_PATH_EASY,
    CAT_SIMPLE_FG_PATH_NORMAL,
    CAT_SIMPLE_FG_PATH_HARD,
    CAT_LOCAL_COMPLEX,
}

FG_SIMPLE_DECOR_CATEGORIES = {
    CAT_SIMPLE_FG_SHAPE,
    CAT_SIMPLE_FG_PATH_EASY,
    CAT_SIMPLE_FG_PATH_NORMAL,
    CAT_SIMPLE_FG_PATH_HARD,
}

ALL_SIMPLE_DECOR_CATEGORIES = {CAT_SIMPLE_BG, *FG_SIMPLE_DECOR_CATEGORIES}

COMPLEX_CATEGORIES = {
    CAT_MAIN_COMPLEX,
    CAT_LOCAL_COMPLEX,
    CAT_ELONGATED_COMPLEX,
    CAT_SUSPECT_COMPLEX,
}

SEQUENCE_BUCKET_EARLY = "early"
SEQUENCE_BUCKET_MID = "mid"
SEQUENCE_BUCKET_LATE = "late"


def compute_stage2_budget(num_candidates: int) -> int:
    n = max(0, int(num_candidates))
    if n <= 5:
        return 3
    if n <= 8:
        return 4
    if n <= 13:
        return 5
    if n <= 19:
        return 6
    return 7


def infer_prompt_role_for_sampling(
    *,
    role: str,
    target_bbox,
    canvas_size,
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

    canvas_area = _canvas_area(canvas_size)
    bbox_area = _bbox_area(target_bbox)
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


def sample_stage2_candidates(case_record: dict, candidates: list[dict], *, sampler_version: str = SAMPLER_VERSION) -> dict:
    entries = _build_candidate_entries(case_record, candidates, sampler_version=sampler_version)
    valid_entries = list(entries or [])
    budget = min(compute_stage2_budget(len(valid_entries)), len(valid_entries))
    if not valid_entries or budget <= 0:
        return {
            "selected": [],
            "budget": budget,
            "available": len(valid_entries),
            "selected_count": 0,
            "available_category_counts": {},
            "selected_category_counts": {},
            "selected_token_ids": [],
            "available_text_size_counts": {},
            "selected_text_size_counts": {},
            "available_decor_size_counts": {},
            "selected_decor_size_counts": {},
            "available_decor_size_counts_with_bg": {},
            "selected_decor_size_counts_with_bg": {},
            "available_complex_size_counts": {},
            "selected_complex_size_counts": {},
            "available_sequence_bucket_counts": {},
            "selected_sequence_bucket_counts": {},
            "available_font_signature_counts": {},
            "selected_font_signature_counts": {},
            "selected_entry_summaries": [],
        }
    if len(valid_entries) <= budget:
        selected = [entry["candidate"] for entry in sorted(valid_entries, key=lambda item: item["source_index"])]
        selected_entries = sorted(valid_entries, key=lambda item: item["source_index"])
        return {
            "selected": selected,
            "budget": budget,
            "available": len(valid_entries),
            "selected_count": len(selected),
            "available_category_counts": _category_counts(valid_entries),
            "selected_category_counts": _category_counts(selected_entries),
            "selected_token_ids": [entry["token_id"] for entry in selected_entries],
            "available_text_size_counts": _text_size_counts(valid_entries),
            "selected_text_size_counts": _text_size_counts(selected_entries),
            "available_decor_size_counts": _decor_size_counts(valid_entries, include_background=False),
            "selected_decor_size_counts": _decor_size_counts(selected_entries, include_background=False),
            "available_decor_size_counts_with_bg": _decor_size_counts(valid_entries, include_background=True),
            "selected_decor_size_counts_with_bg": _decor_size_counts(selected_entries, include_background=True),
            "available_complex_size_counts": _complex_size_counts(valid_entries),
            "selected_complex_size_counts": _complex_size_counts(selected_entries),
            "available_sequence_bucket_counts": _sequence_bucket_counts(valid_entries),
            "selected_sequence_bucket_counts": _sequence_bucket_counts(selected_entries),
            "available_font_signature_counts": _font_signature_counts(valid_entries),
            "selected_font_signature_counts": _font_signature_counts(selected_entries),
            "selected_entry_summaries": [_entry_summary(entry) for entry in selected_entries],
        }

    state = _build_sampler_state(valid_entries, budget)

    _select_primary_text(valid_entries, state)
    _select_simple_bg(valid_entries, state)
    _select_primary_decor(valid_entries, state)

    if budget >= 5:
        _select_main_complex(valid_entries, state)

    _select_text_diversity(valid_entries, state)

    while len(state["selected_ids"]) < budget:
        entry = _choose_fill_candidate(valid_entries, state, strict=False)
        if entry is None:
            entry = _choose_fill_candidate(valid_entries, state, strict=True)
        if entry is None:
            break
        _commit_selection(entry, state)

    _enforce_sequence_guardrails(valid_entries, state)

    selected_entries = sorted(
        (entry for entry in valid_entries if entry["candidate_id"] in state["selected_ids"]),
        key=lambda item: item["source_index"],
    )
    return {
        "selected": [entry["candidate"] for entry in selected_entries],
        "budget": budget,
        "available": len(valid_entries),
        "selected_count": len(selected_entries),
        "available_category_counts": _category_counts(valid_entries),
        "selected_category_counts": _category_counts(selected_entries),
        "selected_token_ids": [entry["token_id"] for entry in selected_entries],
        "available_text_size_counts": _text_size_counts(valid_entries),
        "selected_text_size_counts": _text_size_counts(selected_entries),
        "available_decor_size_counts": _decor_size_counts(valid_entries, include_background=False),
        "selected_decor_size_counts": _decor_size_counts(selected_entries, include_background=False),
        "available_decor_size_counts_with_bg": _decor_size_counts(valid_entries, include_background=True),
        "selected_decor_size_counts_with_bg": _decor_size_counts(selected_entries, include_background=True),
        "available_complex_size_counts": _complex_size_counts(valid_entries),
        "selected_complex_size_counts": _complex_size_counts(selected_entries),
        "available_sequence_bucket_counts": _sequence_bucket_counts(valid_entries),
        "selected_sequence_bucket_counts": _sequence_bucket_counts(selected_entries),
        "available_font_signature_counts": _font_signature_counts(valid_entries),
        "selected_font_signature_counts": _font_signature_counts(selected_entries),
        "selected_entry_summaries": [_entry_summary(entry) for entry in selected_entries],
    }


def _build_sampler_state(entries: list[dict], budget: int) -> dict:
    text_entries = [entry for entry in entries if entry["category"] == CAT_TEXT]
    distinct_fonts = {entry["font_signature"] for entry in text_entries if entry["font_signature"]}
    distinct_font_count = len(distinct_fonts)
    raw_text_cap = max(1, int(math.ceil(float(budget) / 2.0)))
    if distinct_font_count <= 1:
        text_cap = min(raw_text_cap, 2)
    else:
        text_cap = min(raw_text_cap, distinct_font_count)
    return {
        "budget": int(budget),
        "selected_ids": set(),
        "selected_fonts": set(),
        "selected_text_buckets": set(),
        "selected_text_sizes": set(),
        "selected_decor_sizes": set(),
        "selected_complex_sizes": set(),
        "selected_sequence_buckets": set(),
        "selected_head_guard_count": 0,
        "selected_tail_guard_count": 0,
        "selected_fg_decor_entries": [],
        "selected_categories": Counter(),
        "covered_quadrants": set(),
        "text_cap": max(1, int(text_cap)),
    }


def _build_candidate_entries(case_record: dict, candidates: list[dict], *, sampler_version: str) -> list[dict]:
    canvas_size = tuple(int(v) for v in list(case_record.get("canvas_size") or [1024, 1024])[:2])
    case_id = str(case_record.get("case_id") or "")
    max_decor_area = 0.0
    for candidate in candidates or []:
        meta = ((candidate or {}).get("item") or {}).get("meta") or {}
        role = _coarse_role(meta)
        bbox = _normalize_bbox(meta.get("bbox"))
        width = max(0.0, float(bbox[2] - bbox[0]))
        height = max(0.0, float(bbox[3] - bbox[1]))
        area = width * height
        token_id = str(meta.get("token_id") or "")
        prompt_role = infer_prompt_role_for_sampling(
            role=role,
            target_bbox=bbox,
            canvas_size=canvas_size,
            tag=str(meta.get("tag") or ""),
            token_id=token_id,
            order=int(meta.get("order") or 0),
        )
        if (
            role == PROMPT_ROLE_SIMPLE_DECOR
            and prompt_role != PROMPT_ROLE_SIMPLE_DECOR_BACKGROUND
            and area > max_decor_area
        ):
            max_decor_area = area
    entries = []
    for source_index, candidate in enumerate(candidates or []):
        item = (candidate or {}).get("item")
        meta = (item or {}).get("meta") or {}
        merged_node = (item or {}).get("merged_node")
        token_id = str(meta.get("token_id") or f"node_{source_index:04d}")
        bbox = _normalize_bbox(meta.get("bbox"))
        width = max(0.0, float(bbox[2] - bbox[0]))
        height = max(0.0, float(bbox[3] - bbox[1]))
        area_ratio = (_bbox_area(bbox) / _canvas_area(canvas_size)) if _canvas_area(canvas_size) > 0 else 0.0
        aspect_ratio = _aspect_ratio(width, height)
        role = _coarse_role(meta)
        prompt_role = infer_prompt_role_for_sampling(
            role=role,
            target_bbox=bbox,
            canvas_size=canvas_size,
            tag=str(meta.get("tag") or ""),
            token_id=token_id,
            order=int(meta.get("order") or (source_index + 1)),
        )
        tag = str(meta.get("tag") or "").strip().lower()
        font_signature = _font_signature_from_node(merged_node) if role == PROMPT_ROLE_TEXT else ""
        text_value = str(meta.get("text") or _node_text(merged_node) or "")
        estimated_line_count = _estimate_text_line_count(merged_node, text_value) if role == PROMPT_ROLE_TEXT else 0
        estimated_font_size = (
            _estimate_font_size_from_bbox_height(height, estimated_line_count) if role == PROMPT_ROLE_TEXT else 0.0
        )
        text_bucket = _text_length_bucket(text_value)
        path_cmd_count = _path_command_count(merged_node) if tag == "path" or role == PROMPT_ROLE_SIMPLE_DECOR else 0
        category = _categorize_entry(
            role=role,
            prompt_role=prompt_role,
            tag=tag,
            area_ratio=area_ratio,
            aspect_ratio=aspect_ratio,
            path_cmd_count=path_cmd_count,
            order=int(meta.get("order") or (source_index + 1)),
        )
        text_size_bucket = "M"
        decor_size_bucket = "M"
        if role == PROMPT_ROLE_SIMPLE_DECOR and max_decor_area > 0.0:
            rel_a = (width * height) / max_decor_area
            if rel_a >= 0.3:
                decor_size_bucket = "L"
            elif rel_a >= 0.05:
                decor_size_bucket = "M"
            else:
                decor_size_bucket = "S"
        entry = {
            "candidate": candidate,
            "candidate_id": str((candidate or {}).get("candidate_id") or token_id),
            "item": item,
            "meta": meta,
            "source_index": int((candidate or {}).get("source_index", source_index)),
            "canvas_size": canvas_size,
            "token_id": token_id,
            "role": role,
            "prompt_role": prompt_role,
            "tag": tag,
            "category": category,
            "bbox": bbox,
            "width": width,
            "height": height,
            "area_ratio": area_ratio,
            "aspect_ratio": aspect_ratio,
            "order": int(meta.get("order") or (source_index + 1)),
            "font_signature": font_signature or "unknown|normal|normal",
            "text_value": text_value,
            "estimated_line_count": estimated_line_count,
            "estimated_font_size": estimated_font_size,
            "text_length_bucket": text_bucket,
            "text_size_bucket": text_size_bucket,
            "decor_size_bucket": decor_size_bucket,
            "complex_size_bucket": "M",
            "sequence_position_ratio": 0.5,
            "sequence_bucket": SEQUENCE_BUCKET_MID,
            "sequence_head_guard": False,
            "sequence_tail_guard": False,
            "decor_crowding_penalty": 0.0,
            "path_cmd_count": path_cmd_count,
            "quadrants": _quadrants_covered(bbox, canvas_size),
            "det_score": _deterministic_score(case_id, token_id, sampler_version, "base"),
            "local_gate": _deterministic_score(case_id, token_id, sampler_version, "local") < 0.15,
            "elongated_gate": _deterministic_score(case_id, token_id, sampler_version, "elongated") < 0.03,
            "suspect_gate": _deterministic_score(case_id, token_id, sampler_version, "suspect") < 0.01,
            "hard_path_gate": _deterministic_score(case_id, token_id, sampler_version, "hard_path") < 0.02,
        }
        entries.append(entry)
    _assign_text_size_buckets(entries)
    _assign_fg_decor_crowding_penalties(entries)
    _assign_complex_size_buckets(entries)
    _assign_sequence_buckets(entries)
    return entries


def _select_primary_text(entries: list[dict], state: dict) -> None:
    candidates = [entry for entry in entries if entry["category"] == CAT_TEXT and _entry_allowed(entry, state, strict=False)]
    if not candidates:
        return
    entry = max(
        candidates,
        key=lambda item: (
            1 if item["text_size_bucket"] == "L" else 0,
            1 if item["text_size_bucket"] == "M" else 0,
            item["estimated_font_size"],
            item["area_ratio"],
            -item["order"],
            1.0 - item["det_score"],
        ),
    )
    _commit_selection(entry, state)


def _select_simple_bg(entries: list[dict], state: dict) -> None:
    candidates = [entry for entry in entries if entry["category"] == CAT_SIMPLE_BG and _entry_allowed(entry, state, strict=False)]
    if not candidates:
        return
    entry = max(
        candidates,
        key=lambda item: (
            1 if _is_full_canvas_bbox(item["bbox"], item["canvas_size"]) else 0,
            item["area_ratio"],
            -item["order"],
            1.0 - item["det_score"],
        ),
    )
    _commit_selection(entry, state)


def _select_primary_decor(entries: list[dict], state: dict) -> None:
    if len(state["selected_ids"]) >= state["budget"]:
        return
    ordered_categories = (
        CAT_SIMPLE_FG_SHAPE,
        CAT_SIMPLE_FG_PATH_EASY,
        CAT_MAIN_COMPLEX,
        CAT_SIMPLE_FG_PATH_NORMAL,
        CAT_LOCAL_COMPLEX,
        CAT_ELONGATED_COMPLEX,
        CAT_SIMPLE_FG_PATH_HARD,
    )
    for category in ordered_categories:
        candidates = [
            entry
            for entry in entries
            if entry["category"] == category and _entry_allowed(entry, state, strict=False)
        ]
        if not candidates:
            continue
        if category in FG_SIMPLE_DECOR_CATEGORIES:
            entry = max(candidates, key=lambda item: _primary_decor_rank_tuple(item, state))
        else:
            entry = max(candidates, key=lambda item: _decor_rank_tuple(item, state))
        _commit_selection(entry, state)
        return


def _select_main_complex(entries: list[dict], state: dict) -> None:
    if len(state["selected_ids"]) >= state["budget"]:
        return
    candidates = [entry for entry in entries if entry["category"] == CAT_MAIN_COMPLEX and _entry_allowed(entry, state, strict=False)]
    if not candidates:
        return
    entry = max(
        candidates,
        key=lambda item: (
            _quadrant_benefit(item, state),
            item["area_ratio"],
            -item["order"],
            1.0 - item["det_score"],
        ),
    )
    _commit_selection(entry, state)


def _select_text_diversity(entries: list[dict], state: dict) -> None:
    while len(state["selected_ids"]) < state["budget"]:
        selected_text_count = state["selected_categories"].get(CAT_TEXT, 0)
        if selected_text_count >= state["text_cap"]:
            return
        candidate = _choose_text_diversity_candidate(entries, state)
        if candidate is None:
            return
        _commit_selection(candidate, state)


def _choose_text_diversity_candidate(entries: list[dict], state: dict) -> dict | None:
    text_candidates = [entry for entry in entries if entry["category"] == CAT_TEXT and _entry_allowed(entry, state, strict=False)]
    if not text_candidates:
        return None
    return max(text_candidates, key=lambda item: _text_diversity_rank(item, state))


def _choose_fill_candidate(entries: list[dict], state: dict, *, strict: bool) -> dict | None:
    remaining = [entry for entry in entries if _entry_allowed(entry, state, strict=strict)]
    if not remaining:
        return None
    return max(remaining, key=lambda item: _fill_rank_tuple(item, state))


def _fill_rank_tuple(entry: dict, state: dict) -> tuple:
    quadrant_benefit = _quadrant_benefit(entry, state)
    quadrant_priority_score = _quadrant_priority_score(entry, state)
    sequence_spread_bonus = _sequence_spread_bonus(entry, state)
    skeleton_large_bonus = _skeleton_large_bonus(entry, state)
    homogeneity_penalty = _decor_homogeneity_penalty(entry, state)
    bucket_score = _dhondt_bucket_score(entry, state)
    effective_bucket_score = bucket_score
    diversity_bonus = 0.0
    if entry["category"] == CAT_TEXT:
        if entry["font_signature"] not in state["selected_fonts"]:
            diversity_bonus += 2.0
        if entry["text_size_bucket"] not in state["selected_text_sizes"]:
            diversity_bonus += 1.0
    elif entry["category"] in FG_SIMPLE_DECOR_CATEGORIES:
        if entry["decor_size_bucket"] not in state["selected_decor_sizes"]:
            diversity_bonus += 2.0
        effective_bucket_score -= homogeneity_penalty * 0.35
    elif entry["category"] in COMPLEX_CATEGORIES:
        if entry["complex_size_bucket"] not in state["selected_complex_sizes"]:
            diversity_bonus += 1.25
    quality_score = _quality_score(entry, state)
    return (
        quadrant_benefit,
        quadrant_priority_score,
        sequence_spread_bonus,
        skeleton_large_bonus,
        _decor_bucket_preference_score(entry),
        effective_bucket_score,
        diversity_bonus,
        CATEGORY_PRIORITY.get(entry["category"], 0),
        quality_score,
        1.0 - entry["det_score"],
    )


def _quality_score(entry: dict, state: dict) -> float:
    if entry["category"] == CAT_TEXT:
        novelty = 1.0 if entry["text_length_bucket"] not in state["selected_text_buckets"] else 0.0
        return novelty * 2.0 + math.log1p(float(entry["estimated_font_size"])) * 6.0 + float(entry["area_ratio"]) * 4.0
    if entry["category"] == CAT_SIMPLE_BG:
        return float(entry["area_ratio"]) * 100.0 - float(entry["order"]) * 0.01
    if entry["category"] == CAT_SIMPLE_FG_SHAPE:
        return float(entry["area_ratio"]) * 25.0 - float(entry["order"]) * 0.01
    if entry["category"] == CAT_SIMPLE_FG_PATH_EASY:
        return 10.0 + float(entry["area_ratio"]) * 20.0 - float(entry["order"]) * 0.01
    if entry["category"] == CAT_SIMPLE_FG_PATH_NORMAL:
        return float(entry["area_ratio"]) * 18.0 - float(entry["order"]) * 0.01
    if entry["category"] == CAT_SIMPLE_FG_PATH_HARD:
        return float(entry["area_ratio"]) * 5.0 - float(entry["order"]) * 0.01
    if entry["category"] == CAT_MAIN_COMPLEX:
        return float(entry["area_ratio"]) * 50.0 - float(entry["order"]) * 0.01
    if entry["category"] == CAT_LOCAL_COMPLEX:
        return float(entry["area_ratio"]) * 15.0 - float(entry["order"]) * 0.01
    if entry["category"] == CAT_ELONGATED_COMPLEX:
        return float(entry["area_ratio"]) * 6.0 - float(entry["order"]) * 0.01
    if entry["category"] == CAT_SUSPECT_COMPLEX:
        return float(entry["area_ratio"]) * 2.0 - float(entry["order"]) * 0.01
    return 0.0


def _decor_rank_tuple(entry: dict, state: dict) -> tuple:
    return (
        _quadrant_benefit(entry, state),
        _quadrant_priority_score(entry, state),
        _decor_bucket_preference_score(entry),
        CATEGORY_PRIORITY.get(entry["category"], 0),
        -float(entry.get("decor_crowding_penalty") or 0.0),
        _quality_score(entry, state),
        1.0 - entry["det_score"],
    )


def _primary_decor_rank_tuple(entry: dict, state: dict) -> tuple:
    return (
        _quadrant_benefit(entry, state),
        _is_large_primary_decor(entry),
        float(entry.get("area_ratio") or 0.0),
        _quadrant_priority_score(entry, state),
        -float(entry.get("decor_crowding_penalty") or 0.0),
        1.0 - entry["det_score"],
    )


def _text_diversity_rank(entry: dict, state: dict) -> tuple:
    unseen_font = 1 if entry["font_signature"] not in state["selected_fonts"] else 0
    unseen_size = 1 if entry["text_size_bucket"] not in state["selected_text_sizes"] else 0
    unseen_length = 1 if entry["text_length_bucket"] not in state["selected_text_buckets"] else 0
    return (
        unseen_size,
        unseen_font,
        unseen_length,
        math.log1p(float(entry["estimated_font_size"])),
        float(entry["area_ratio"]),
        1.0 - entry["det_score"],
    )


def _entry_allowed(entry: dict, state: dict, *, strict: bool) -> bool:
    if entry["candidate_id"] in state["selected_ids"]:
        return False

    category = entry["category"]
    if category == CAT_TEXT and state["selected_categories"].get(CAT_TEXT, 0) >= state["text_cap"]:
        return False
    if category == CAT_SIMPLE_BG and state["selected_categories"].get(CAT_SIMPLE_BG, 0) >= 1:
        return False
    if category == CAT_MAIN_COMPLEX and state["selected_categories"].get(CAT_MAIN_COMPLEX, 0) >= 1:
        return False
    if category == CAT_LOCAL_COMPLEX and state["selected_categories"].get(CAT_LOCAL_COMPLEX, 0) >= 1:
        return False
    if category == CAT_ELONGATED_COMPLEX and state["selected_categories"].get(CAT_ELONGATED_COMPLEX, 0) >= 1:
        return False
    if category == CAT_SUSPECT_COMPLEX and state["selected_categories"].get(CAT_SUSPECT_COMPLEX, 0) >= 1:
        return False

    if category == CAT_LOCAL_COMPLEX and not (entry["local_gate"] or strict):
        return False
    if category == CAT_ELONGATED_COMPLEX:
        adds_new_quadrant = _quadrant_benefit(entry, state) > 0
        if not (entry["elongated_gate"] or strict or adds_new_quadrant):
            return False
    if category == CAT_SUSPECT_COMPLEX and not (entry["suspect_gate"] and strict):
        return False
    if category == CAT_SIMPLE_FG_PATH_HARD:
        adds_new_quadrant = _quadrant_benefit(entry, state) > 0
        if not (adds_new_quadrant or entry["hard_path_gate"] or strict):
            return False
    if category in FG_SIMPLE_DECOR_CATEGORIES and not strict and _is_near_duplicate_fg_decor(entry, state):
        return False

    return True


def _commit_selection(entry: dict, state: dict) -> None:
    state["selected_ids"].add(entry["candidate_id"])
    state["selected_categories"][entry["category"]] += 1
    state["selected_sequence_buckets"].add(str(entry.get("sequence_bucket") or SEQUENCE_BUCKET_MID))
    if bool(entry.get("sequence_head_guard")):
        state["selected_head_guard_count"] += 1
    if bool(entry.get("sequence_tail_guard")):
        state["selected_tail_guard_count"] += 1
    if _counts_for_local_quadrant_coverage(entry):
        state["covered_quadrants"].update(entry["quadrants"])
    if entry["category"] == CAT_TEXT:
        state["selected_fonts"].add(entry["font_signature"])
        state["selected_text_buckets"].add(entry["text_length_bucket"])
        state["selected_text_sizes"].add(entry["text_size_bucket"])
    elif entry["category"] in FG_SIMPLE_DECOR_CATEGORIES:
        state["selected_decor_sizes"].add(entry["decor_size_bucket"])
        state["selected_fg_decor_entries"].append(
            {
                "area": max(0.0, float(entry["width"]) * float(entry["height"])),
                "family": _decor_family(entry),
                "bucket": str(entry["decor_size_bucket"]),
                "category": str(entry["category"]),
            }
        )
    elif entry["category"] in COMPLEX_CATEGORIES:
        state["selected_complex_sizes"].add(entry["complex_size_bucket"])


def _categorize_entry(
    *,
    role: str,
    prompt_role: str,
    tag: str,
    area_ratio: float,
    aspect_ratio: float,
    path_cmd_count: int,
    order: int,
) -> str:
    if role == PROMPT_ROLE_TEXT:
        return CAT_TEXT
    if prompt_role == PROMPT_ROLE_SIMPLE_DECOR_BACKGROUND:
        return CAT_SIMPLE_BG
    if role == PROMPT_ROLE_COMPLEX_DECOR:
        if area_ratio > 0.6 or (area_ratio >= 0.35 and int(order) <= 3):
            return CAT_MAIN_COMPLEX
        if aspect_ratio > 8.0:
            return CAT_SUSPECT_COMPLEX
        if aspect_ratio > 5.0:
            return CAT_ELONGATED_COMPLEX
        return CAT_LOCAL_COMPLEX
    if tag in SHAPE_TAGS:
        return CAT_SIMPLE_FG_SHAPE
    if tag == "path":
        if path_cmd_count < 5:
            return CAT_SIMPLE_FG_PATH_EASY
        if path_cmd_count <= 36:
            return CAT_SIMPLE_FG_PATH_NORMAL
        return CAT_SIMPLE_FG_PATH_HARD
    return CAT_SIMPLE_FG_SHAPE


def _coarse_role(meta: dict) -> str:
    node_type = str(meta.get("type") or "").strip().lower()
    node_model = str(meta.get("model") or "").strip().lower()
    if node_type == "text":
        return PROMPT_ROLE_TEXT
    if node_model == "complex_raster":
        return PROMPT_ROLE_COMPLEX_DECOR
    return PROMPT_ROLE_SIMPLE_DECOR


def _normalize_bbox(bbox) -> list[float]:
    vals = list(bbox or [])[:4]
    if len(vals) < 4:
        return [0.0, 0.0, 0.0, 0.0]
    x0, y0, x1, y1 = [float(v) for v in vals]
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def _bbox_area(bbox) -> float:
    x0, y0, x1, y1 = _normalize_bbox(bbox)
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _canvas_area(canvas_size) -> float:
    vals = [float(v) for v in list(canvas_size or [])[:2]]
    if len(vals) < 2:
        return 0.0
    return max(0.0, vals[0]) * max(0.0, vals[1])


def _is_full_canvas_bbox(bbox, canvas_size, tol: float = 1.0) -> bool:
    vals = _normalize_bbox(bbox)
    canvas = [float(v) for v in list(canvas_size or [])[:2]]
    if len(canvas) < 2:
        return False
    canvas_w, canvas_h = canvas
    return (
        abs(vals[0]) <= tol
        and abs(vals[1]) <= tol
        and abs(vals[2] - canvas_w) <= tol
        and abs(vals[3] - canvas_h) <= tol
    )


def _aspect_ratio(width: float, height: float) -> float:
    short_side = max(1e-6, min(float(width), float(height)))
    long_side = max(float(width), float(height))
    return long_side / short_side


def _quadrants_covered(bbox, canvas_size) -> set[str]:
    bbox_vals = _normalize_bbox(bbox)
    canvas_w, canvas_h = [float(v) for v in list(canvas_size or [])[:2]]
    if canvas_w <= 0.0 or canvas_h <= 0.0:
        return {"LT"}
    mid_x = canvas_w / 2.0
    mid_y = canvas_h / 2.0
    quadrants = {
        "LT": (0.0, 0.0, mid_x, mid_y),
        "RT": (mid_x, 0.0, canvas_w, mid_y),
        "LB": (0.0, mid_y, mid_x, canvas_h),
        "RB": (mid_x, mid_y, canvas_w, canvas_h),
    }
    covered = set()
    for name, quad in quadrants.items():
        if _rect_overlap_area(bbox_vals, quad) > 1e-6:
            covered.add(name)
    if covered:
        return covered
    center_x = (bbox_vals[0] + bbox_vals[2]) / 2.0
    center_y = (bbox_vals[1] + bbox_vals[3]) / 2.0
    if center_x < mid_x and center_y < mid_y:
        return {"LT"}
    if center_x >= mid_x and center_y < mid_y:
        return {"RT"}
    if center_x < mid_x and center_y >= mid_y:
        return {"LB"}
    return {"RB"}


def _rect_overlap_area(a, b) -> float:
    ax0, ay0, ax1, ay1 = _normalize_bbox(a)
    bx0, by0, bx1, by1 = _normalize_bbox(b)
    overlap_w = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    overlap_h = max(0.0, min(ay1, by1) - max(ay0, by0))
    return overlap_w * overlap_h


def _counts_for_local_quadrant_coverage(entry: dict) -> bool:
    if float(entry.get("area_ratio") or 0.0) > 0.35:
        return False
    return str(entry.get("category") or "") in LOCAL_QUADRANT_CATEGORIES


def _quadrant_benefit(entry: dict, state: dict) -> int:
    if not _counts_for_local_quadrant_coverage(entry):
        return 0
    return len(set(entry.get("quadrants") or set()) - state["covered_quadrants"])


def _quadrant_priority_score(entry: dict, state: dict) -> float:
    if not _counts_for_local_quadrant_coverage(entry):
        return 0.0
    quadrants = set(entry.get("quadrants") or set())
    if not quadrants:
        return 0.0
    uncovered = quadrants - state["covered_quadrants"]
    if not uncovered:
        return 0.0
    uncovered_ratio = float(len(uncovered)) / float(len(quadrants))
    # Soft tie-breaker: slightly prefer candidates that cover uncovered quadrants more efficiently.
    return uncovered_ratio + float(len(uncovered)) * 0.05


def _dhondt_bucket_score(entry: dict, state: dict) -> float:
    category = str(entry.get("category") or "")
    weight = float(CATEGORY_WEIGHTS.get(category, 0.0))
    selected_count = int(state["selected_categories"].get(category, 0))
    return weight / float(1 + selected_count)


def _deterministic_score(case_id: str, token_id: str, sampler_version: str, rule_name: str) -> float:
    raw = f"{case_id}|{token_id}|{sampler_version}|{rule_name}".encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    intval = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return float(intval) / float(2**64)


def _font_signature_from_node(node) -> str:
    if node is None:
        return "unknown|normal|normal"
    family = ""
    weight = ""
    style = ""
    for elem in node.iter():
        if qname_local(elem).lower() not in TEXT_TAGS:
            continue
        style_map = _parse_inline_style(elem.get("style"))
        family = family or _normalize_css_value(elem.get("font-family")) or style_map.get("font-family", "")
        weight = weight or _normalize_css_value(elem.get("font-weight")) or style_map.get("font-weight", "")
        style = style or _normalize_css_value(elem.get("font-style")) or style_map.get("font-style", "")
        if family and weight and style:
            break
    family = family or "unknown"
    weight = weight or "normal"
    style = style or "normal"
    return f"{family}|{weight}|{style}"


def _normalize_css_value(value) -> str:
    text = str(value or "").strip().strip("\"'").lower()
    return text or ""


def _parse_inline_style(style_text) -> dict[str, str]:
    out = {}
    for part in str(style_text or "").split(";"):
        chunk = str(part or "").strip()
        if not chunk or ":" not in chunk:
            continue
        key, value = chunk.split(":", 1)
        out[str(key or "").strip().lower()] = _normalize_css_value(value)
    return out


def _node_text(node) -> str:
    if node is None:
        return ""
    parts = []
    for text in node.itertext():
        cleaned = str(text or "").strip()
        if cleaned:
            parts.append(cleaned)
    return " ".join(parts).strip()


def _text_length_bucket(text: str) -> str:
    cleaned = str(text or "").strip()
    if not cleaned:
        return "short"
    line_count = sum(1 for part in str(text or "").splitlines() if str(part).strip())
    text_len = len(cleaned)
    if line_count > 1 or text_len > 28:
        return "long"
    if text_len <= 12:
        return "short"
    return "medium"


def _estimate_text_line_count(node, text: str) -> int:
    explicit_lines = sum(1 for part in str(text or "").splitlines() if str(part).strip())
    if explicit_lines > 1:
        return explicit_lines
    if node is None:
        return max(1, explicit_lines)
    tspan_lines = 0
    for elem in node.iter():
        if qname_local(elem).lower() != "tspan":
            continue
        line_text = "".join(str(part or "") for part in elem.itertext()).strip()
        if line_text:
            tspan_lines += 1
    if tspan_lines > 1:
        return tspan_lines
    return 1 if str(text or "").strip() else max(1, explicit_lines)


def _estimate_font_size_from_bbox_height(height: float, line_count: int) -> float:
    return max(0.0, float(height)) / float(max(1, int(line_count)))


def _assign_text_size_buckets(entries: list[dict]) -> None:
    text_entries = [entry for entry in entries or [] if str(entry.get("category") or "") == CAT_TEXT]
    if not text_entries:
        return
    ordered = sorted(
        text_entries,
        key=lambda entry: (
            float(entry.get("estimated_font_size") or 0.0),
            float(entry.get("area_ratio") or 0.0),
            int(entry.get("estimated_line_count") or 0),
            int(entry.get("order") or 0),
            str(entry.get("token_id") or ""),
        ),
    )
    count = len(ordered)
    if count == 1:
        ordered[0]["text_size_bucket"] = "L"
        return
    if count == 2:
        ordered[0]["text_size_bucket"] = "M"
        ordered[1]["text_size_bucket"] = "L"
        return
    for idx, entry in enumerate(ordered):
        quantile = float(idx + 0.5) / float(count)
        if quantile < (1.0 / 3.0):
            entry["text_size_bucket"] = "S"
        elif quantile < (2.0 / 3.0):
            entry["text_size_bucket"] = "M"
        else:
            entry["text_size_bucket"] = "L"


def _assign_fg_decor_crowding_penalties(entries: list[dict]) -> None:
    fg_entries = [entry for entry in entries or [] if str(entry.get("category") or "") in FG_SIMPLE_DECOR_CATEGORIES]
    for entry in fg_entries:
        candidate_area = max(0.0, float(entry.get("width") or 0.0) * float(entry.get("height") or 0.0))
        if candidate_area <= 1e-6:
            entry["decor_crowding_penalty"] = 0.0
            continue
        candidate_family = _decor_family(entry)
        candidate_category = str(entry.get("category") or "")
        penalty = 0.0
        for other in fg_entries:
            if other is entry:
                continue
            other_area = max(0.0, float(other.get("width") or 0.0) * float(other.get("height") or 0.0))
            if other_area <= 1e-6:
                continue
            ratio = max(candidate_area, other_area) / max(1e-6, min(candidate_area, other_area))
            current_penalty = 0.0
            if ratio <= 1.05:
                current_penalty = 2.5
            elif ratio <= 1.20:
                current_penalty = 1.5
            elif ratio <= 1.50:
                current_penalty = 0.75
            if not current_penalty:
                continue
            if _decor_family(other) == candidate_family:
                current_penalty += 0.75
            if str(other.get("category") or "") == candidate_category:
                current_penalty += 0.5
            penalty += current_penalty
        entry["decor_crowding_penalty"] = float(round(penalty, 4))


def _assign_complex_size_buckets(entries: list[dict]) -> None:
    complex_entries = [
        entry for entry in entries or []
        if str(entry.get("category") or "") in COMPLEX_CATEGORIES
    ]
    if not complex_entries:
        return
    ordered = sorted(
        complex_entries,
        key=lambda entry: (
            float(entry.get("area_ratio") or 0.0),
            float(entry.get("aspect_ratio") or 0.0),
            int(entry.get("order") or 0),
            str(entry.get("token_id") or ""),
        ),
    )
    count = len(ordered)
    if count == 1:
        ordered[0]["complex_size_bucket"] = "L"
        return
    if count == 2:
        ordered[0]["complex_size_bucket"] = "M"
        ordered[1]["complex_size_bucket"] = "L"
        return
    for idx, entry in enumerate(ordered):
        quantile = float(idx + 0.5) / float(count)
        if quantile < (1.0 / 3.0):
            entry["complex_size_bucket"] = "S"
        elif quantile < (2.0 / 3.0):
            entry["complex_size_bucket"] = "M"
        else:
            entry["complex_size_bucket"] = "L"


def _assign_sequence_buckets(entries: list[dict]) -> None:
    ordered = sorted(entries or [], key=lambda entry: int(entry.get("source_index") or 0))
    count = len(ordered)
    if not ordered:
        return
    head_count = max(1, int(math.ceil(float(count) * 0.10)))
    tail_count = max(1, int(math.ceil(float(count) * 0.10)))
    for idx, entry in enumerate(ordered):
        if count <= 1:
            ratio = 0.5
        else:
            ratio = float(idx) / float(count - 1)
        if ratio <= 0.20:
            bucket = SEQUENCE_BUCKET_EARLY
        elif ratio >= 0.80:
            bucket = SEQUENCE_BUCKET_LATE
        else:
            bucket = SEQUENCE_BUCKET_MID
        entry["sequence_position_ratio"] = float(round(ratio, 6))
        entry["sequence_bucket"] = bucket
        entry["sequence_head_guard"] = idx < head_count
        entry["sequence_tail_guard"] = idx >= max(0, count - tail_count)


def _decor_bucket_preference_score(entry: dict) -> float:
    if entry["category"] not in FG_SIMPLE_DECOR_CATEGORIES:
        return 0.0
    bucket = str(entry.get("decor_size_bucket") or "")
    if bucket == "M":
        return 0.30
    if bucket == "S":
        return 0.10
    return 0.0


def _is_large_primary_decor(entry: dict) -> int:
    if entry["category"] not in FG_SIMPLE_DECOR_CATEGORIES:
        return 0
    if str(entry.get("decor_size_bucket") or "") == "L":
        return 1
    if float(entry.get("area_ratio") or 0.0) > 0.15:
        return 1
    return 0


def _skeleton_large_bonus(entry: dict, state: dict) -> float:
    if entry["category"] not in FG_SIMPLE_DECOR_CATEGORIES:
        return 0.0
    if "L" in state["selected_decor_sizes"]:
        return 0.0
    if str(entry.get("decor_size_bucket") or "") != "L":
        return 0.0
    if float(entry.get("area_ratio") or 0.0) <= 0.15:
        return 0.0
    return 0.40


def _sequence_spread_bonus(entry: dict, state: dict) -> float:
    bucket = str(entry.get("sequence_bucket") or SEQUENCE_BUCKET_MID)
    bonus = 0.0
    if bucket == SEQUENCE_BUCKET_EARLY and SEQUENCE_BUCKET_EARLY not in state["selected_sequence_buckets"]:
        bonus += 0.55
    elif bucket == SEQUENCE_BUCKET_LATE and SEQUENCE_BUCKET_LATE not in state["selected_sequence_buckets"]:
        bonus += 0.55
    if bool(entry.get("sequence_head_guard")) and int(state.get("selected_head_guard_count") or 0) <= 0:
        bonus += 0.35
    if bool(entry.get("sequence_tail_guard")) and int(state.get("selected_tail_guard_count") or 0) <= 0:
        bonus += 0.35
    return bonus


def _path_command_count(node) -> int:
    if node is None:
        return 0
    total = 0
    for elem in node.iter():
        if qname_local(elem).lower() != "path":
            continue
        total += len(PATH_CMD_RE.findall(str(elem.get("d") or "")))
    return total


def _category_counts(entries: list[dict]) -> dict[str, int]:
    counts = Counter(entry["category"] for entry in entries or [])
    return {str(key): int(value) for key, value in sorted(counts.items())}


def _text_size_counts(entries: list[dict]) -> dict[str, int]:
    counts = Counter(
        str(entry.get("text_size_bucket") or "")
        for entry in entries or []
        if str(entry.get("category") or "") == CAT_TEXT
    )
    counts.pop("", None)
    return {str(key): int(value) for key, value in sorted(counts.items())}


def _decor_size_counts(entries: list[dict], *, include_background: bool) -> dict[str, int]:
    categories = ALL_SIMPLE_DECOR_CATEGORIES if include_background else FG_SIMPLE_DECOR_CATEGORIES
    counts = Counter(
        str(entry.get("decor_size_bucket") or "")
        for entry in entries or []
        if str(entry.get("category") or "") in categories
    )
    counts.pop("", None)
    return {str(key): int(value) for key, value in sorted(counts.items())}


def _complex_size_counts(entries: list[dict]) -> dict[str, int]:
    counts = Counter(
        str(entry.get("complex_size_bucket") or "")
        for entry in entries or []
        if str(entry.get("category") or "") in COMPLEX_CATEGORIES
    )
    counts.pop("", None)
    return {str(key): int(value) for key, value in sorted(counts.items())}


def _sequence_bucket_counts(entries: list[dict]) -> dict[str, int]:
    counts = Counter(
        str(entry.get("sequence_bucket") or "")
        for entry in entries or []
    )
    counts.pop("", None)
    return {str(key): int(value) for key, value in sorted(counts.items())}


def _decor_family(entry: dict) -> str:
    category = str(entry.get("category") or "")
    if category == CAT_SIMPLE_FG_SHAPE:
        return "shape"
    if category in {CAT_SIMPLE_FG_PATH_EASY, CAT_SIMPLE_FG_PATH_NORMAL, CAT_SIMPLE_FG_PATH_HARD}:
        return "path"
    return "other"


def _decor_homogeneity_penalty(entry: dict, state: dict) -> float:
    if entry["category"] not in FG_SIMPLE_DECOR_CATEGORIES:
        return 0.0
    candidate_area = max(0.0, float(entry["width"]) * float(entry["height"]))
    if candidate_area <= 1e-6:
        return 0.0
    candidate_family = _decor_family(entry)
    candidate_category = str(entry.get("category") or "")
    penalty = 0.0
    for selected in state.get("selected_fg_decor_entries") or []:
        selected_area = max(0.0, float(selected.get("area") or 0.0))
        if selected_area <= 1e-6:
            continue
        ratio = max(candidate_area, selected_area) / max(1e-6, min(candidate_area, selected_area))
        current_penalty = 0.0
        if ratio <= 1.05:
            current_penalty = 3.0
        elif ratio <= 1.20:
            current_penalty = 2.0
        elif ratio <= 1.50:
            current_penalty = 1.0
        if not current_penalty:
            continue
        if str(selected.get("family") or "") == candidate_family:
            current_penalty += 1.0
        if str(selected.get("bucket") or "") == str(entry.get("decor_size_bucket") or ""):
            current_penalty += 0.75
        if str(selected.get("category") or "") == candidate_category:
            current_penalty += 1.0
        penalty += current_penalty
    return float(round(penalty, 4))


def _is_near_duplicate_fg_decor(entry: dict, state: dict) -> bool:
    if entry["category"] not in FG_SIMPLE_DECOR_CATEGORIES:
        return False
    if _quadrant_benefit(entry, state) > 0:
        return False
    candidate_area = max(0.0, float(entry["width"]) * float(entry["height"]))
    if candidate_area <= 1e-6:
        return False
    candidate_family = _decor_family(entry)
    candidate_bucket = str(entry.get("decor_size_bucket") or "")
    candidate_category = str(entry.get("category") or "")
    for selected in state.get("selected_fg_decor_entries") or []:
        selected_area = max(0.0, float(selected.get("area") or 0.0))
        if selected_area <= 1e-6:
            continue
        ratio = max(candidate_area, selected_area) / max(1e-6, min(candidate_area, selected_area))
        same_family = str(selected.get("family") or "") == candidate_family
        same_bucket = str(selected.get("bucket") or "") == candidate_bucket
        same_category = str(selected.get("category") or "") == candidate_category
        if ratio <= 1.03 and same_category:
            return True
        if ratio <= 1.08 and same_family and same_bucket:
            return True
    return False


def _enforce_sequence_guardrails(entries: list[dict], state: dict) -> None:
    for zone in ("head", "tail", "head", "tail"):
        _enforce_single_sequence_guard(entries, state, zone=zone)


def _enforce_single_sequence_guard(entries: list[dict], state: dict, *, zone: str) -> None:
    if zone == "head":
        already_covered = int(state.get("selected_head_guard_count") or 0) > 0
        zone_key = "sequence_head_guard"
    else:
        already_covered = int(state.get("selected_tail_guard_count") or 0) > 0
        zone_key = "sequence_tail_guard"
    if already_covered:
        return

    candidates = [
        entry for entry in entries or []
        if bool(entry.get(zone_key))
        and entry["candidate_id"] not in state["selected_ids"]
    ]
    if not candidates:
        return
    candidate = max(candidates, key=lambda item: _sequence_guard_candidate_rank(item, state))

    if len(state["selected_ids"]) < state["budget"]:
        _commit_selection(candidate, state)
        return

    selected_entries = [
        entry for entry in entries or []
        if entry["candidate_id"] in state["selected_ids"]
        and entry["candidate_id"] != candidate["candidate_id"]
    ]
    replaceable = _sequence_guard_replaceable_entries(selected_entries, state)
    if not replaceable:
        replaceable = _sequence_guard_relaxed_replaceable_entries(selected_entries, state)
    if not replaceable:
        return
    to_remove = min(replaceable, key=lambda item: _sequence_guard_replacement_rank(item, state))
    updated_selected_ids = set(state["selected_ids"])
    updated_selected_ids.discard(to_remove["candidate_id"])
    updated_selected_ids.add(candidate["candidate_id"])
    _rebuild_sampler_state_from_selected_ids(entries, state, updated_selected_ids)


def _sequence_guard_candidate_rank(entry: dict, state: dict) -> tuple:
    return (
        _sequence_spread_bonus(entry, state),
        _quadrant_benefit(entry, state),
        _quadrant_priority_score(entry, state),
        _decor_bucket_preference_score(entry),
        _dhondt_bucket_score(entry, state),
        CATEGORY_PRIORITY.get(entry["category"], 0),
        _quality_score(entry, state),
        1.0 - entry["det_score"],
    )


def _sequence_guard_replaceable_entries(selected_entries: list[dict], state: dict) -> list[dict]:
    replaceable = []
    for entry in selected_entries or []:
        if _is_sequence_guard_hard_protected(entry, state):
            continue
        replaceable.append(entry)
    return replaceable


def _sequence_guard_relaxed_replaceable_entries(selected_entries: list[dict], state: dict) -> list[dict]:
    return [
        entry for entry in (selected_entries or [])
        if not _is_sequence_guard_hard_protected(entry, state)
    ]


def _is_sequence_guard_hard_protected(entry: dict, state: dict) -> bool:
    if entry["category"] == CAT_SIMPLE_BG:
        return True
    if entry["category"] == CAT_TEXT and state["selected_categories"].get(CAT_TEXT, 0) <= 1:
        return True
    if entry["category"] == CAT_MAIN_COMPLEX and state["selected_categories"].get(CAT_MAIN_COMPLEX, 0) <= 1:
        return True
    if bool(entry.get("sequence_head_guard")) and int(state.get("selected_head_guard_count") or 0) <= 1:
        return True
    if bool(entry.get("sequence_tail_guard")) and int(state.get("selected_tail_guard_count") or 0) <= 1:
        return True
    return False


def _sequence_guard_replacement_rank(entry: dict, state: dict) -> tuple:
    if entry["category"] in FG_SIMPLE_DECOR_CATEGORIES:
        group_rank = 0
    elif entry["category"] == CAT_TEXT:
        group_rank = 1
    elif entry["category"] in COMPLEX_CATEGORIES:
        group_rank = 2
    elif entry["category"] == CAT_SIMPLE_BG:
        group_rank = 3
    else:
        group_rank = 4
    return (
        group_rank,
        _quadrant_benefit(entry, state),
        _sequence_spread_bonus(entry, state),
        CATEGORY_PRIORITY.get(entry["category"], 0),
        _quality_score(entry, state),
        1.0 - entry["det_score"],
    )


def _rebuild_sampler_state_from_selected_ids(entries: list[dict], state: dict, selected_ids: set[str]) -> None:
    budget = int(state["budget"])
    text_cap = int(state["text_cap"])
    state.clear()
    state.update(
        {
            "budget": budget,
            "selected_ids": set(),
            "selected_fonts": set(),
            "selected_text_buckets": set(),
            "selected_text_sizes": set(),
            "selected_decor_sizes": set(),
            "selected_complex_sizes": set(),
            "selected_sequence_buckets": set(),
            "selected_head_guard_count": 0,
            "selected_tail_guard_count": 0,
            "selected_fg_decor_entries": [],
            "selected_categories": Counter(),
            "covered_quadrants": set(),
            "text_cap": text_cap,
        }
    )
    ordered_entries = sorted(entries or [], key=lambda item: int(item.get("source_index") or 0))
    for entry in ordered_entries:
        if entry["candidate_id"] in selected_ids:
            _commit_selection(entry, state)


def _font_signature_counts(entries: list[dict]) -> dict[str, int]:
    counts = Counter(
        str(entry.get("font_signature") or "")
        for entry in entries or []
        if str(entry.get("category") or "") == CAT_TEXT
    )
    counts.pop("", None)
    return {str(key): int(value) for key, value in sorted(counts.items())}


def _entry_summary(entry: dict) -> dict:
    return {
        "token_id": str(entry.get("token_id") or ""),
        "candidate_id": str(entry.get("candidate_id") or ""),
        "category": str(entry.get("category") or ""),
        "tag": str(entry.get("tag") or ""),
        "order": int(entry.get("order") or 0),
        "source_index": int(entry.get("source_index") or 0),
        "bbox": [float(v) for v in list(entry.get("bbox") or [])[:4]],
        "area_ratio": float(entry.get("area_ratio") or 0.0),
        "aspect_ratio": float(entry.get("aspect_ratio") or 0.0),
        "font_signature": str(entry.get("font_signature") or ""),
        "estimated_line_count": int(entry.get("estimated_line_count") or 0),
        "estimated_font_size": float(entry.get("estimated_font_size") or 0.0),
        "text_size_bucket": str(entry.get("text_size_bucket") or ""),
        "decor_size_bucket": str(entry.get("decor_size_bucket") or ""),
        "complex_size_bucket": str(entry.get("complex_size_bucket") or ""),
        "sequence_position_ratio": float(entry.get("sequence_position_ratio") or 0.0),
        "sequence_bucket": str(entry.get("sequence_bucket") or ""),
        "sequence_head_guard": bool(entry.get("sequence_head_guard")),
        "sequence_tail_guard": bool(entry.get("sequence_tail_guard")),
        "decor_crowding_penalty": float(entry.get("decor_crowding_penalty") or 0.0),
        "text_length_bucket": str(entry.get("text_length_bucket") or ""),
        "path_cmd_count": int(entry.get("path_cmd_count") or 0),
        "quadrants": sorted(str(x) for x in (entry.get("quadrants") or [])),
    }
