#!/usr/bin/env python3
import argparse
import json
import os
import re
from dataclasses import dataclass
from typing import Dict, Optional


SEG_IMAGE_RE = re.compile(r'<image\b[^>]*\bhref\s*=\s*["\'](?P<href>[^"\']+)["\']', re.IGNORECASE)


@dataclass
class CaseInfo:
    case_dir: str
    layer_to_mask: Dict[str, str]
    layer_to_feat: Dict[str, str]
    layer_size: Dict[str, tuple[float, float]]
    img_bboxes: Dict[str, tuple[float, float, float, float]]


@dataclass
class SlotInfo:
    role: str
    members: list[str]
    bbox: Optional[tuple[float, float, float, float]]


def _safe_read_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _normalize_path(path: str, case_dir: str) -> str:
    if not path:
        return ""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(case_dir, path))


def _to_bbox4(value: object) -> Optional[tuple[float, float, float, float]]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    try:
        x0, y0, x1, y1 = float(value[0]), float(value[1]), float(value[2]), float(value[3])
        return (x0, y0, x1, y1)
    except Exception:
        return None


def _bbox_wh(bbox: tuple[float, float, float, float]) -> tuple[float, float]:
    return (max(0.0, bbox[2] - bbox[0]), max(0.0, bbox[3] - bbox[1]))


def _bbox_score(
    target: tuple[float, float, float, float],
    candidate: tuple[float, float, float, float],
) -> float:
    # Lower is better.
    return (
        abs(target[0] - candidate[0])
        + abs(target[1] - candidate[1])
        + abs(target[2] - candidate[2])
        + abs(target[3] - candidate[3])
    )


def _get_assistant_text(rec: dict) -> str:
    conversations = rec.get("conversations")
    if not isinstance(conversations, list):
        return ""

    texts: list[str] = []
    for msg in conversations:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("from", msg.get("role", ""))).strip().lower()
        if role not in ("gpt", "assistant"):
            continue
        content = msg.get("value", msg.get("content", ""))
        if isinstance(content, str):
            texts.append(content)

    return "\n".join(texts)


def _is_seg_supervision_sample(rec: dict, seg_href: str) -> bool:
    if "seg_target" in rec and not bool(rec.get("seg_target")):
        return False
    assistant_text = _get_assistant_text(rec)
    if not assistant_text:
        return False

    for m in SEG_IMAGE_RE.finditer(assistant_text):
        href = str(m.group("href")).strip()
        if href == seg_href:
            return True

    return False


def build_case_info(mask_root: str, steps_root: str, case_id: str) -> CaseInfo:
    case_dir = os.path.join(mask_root, case_id)
    layer_to_mask: Dict[str, str] = {}
    layer_to_feat: Dict[str, str] = {}
    layer_size: Dict[str, tuple[float, float]] = {}
    img_bboxes: Dict[str, tuple[float, float, float, float]] = {}

    manifest = _safe_read_json(os.path.join(case_dir, "seg_manifest.json")) or {}
    layers = manifest.get("layers", []) if isinstance(manifest, dict) else []
    for layer in layers:
        if not isinstance(layer, dict):
            continue

        layer_id = str(layer.get("layer_id", "")).strip()
        if not layer_id:
            continue

        mask_png = _normalize_path(str(layer.get("mask_png", "")).strip(), case_dir)
        if (not mask_png) or (not os.path.isfile(mask_png)):
            candidate = os.path.join(case_dir, f"{layer_id}.mask.png")
            if os.path.isfile(candidate):
                mask_png = candidate

        if mask_png and os.path.isfile(mask_png):
            layer_to_mask[layer_id] = mask_png

        sam_feat_path = _normalize_path(str(layer.get("sam_feat_pt", "")).strip(), case_dir)
        if (not sam_feat_path) or (not os.path.isfile(sam_feat_path)):
            candidate_pt = os.path.join(case_dir, f"{layer_id}.sam_feat.pt")
            candidate_npy = os.path.join(case_dir, f"{layer_id}.sam_feat.npy")
            if os.path.isfile(candidate_pt):
                sam_feat_path = candidate_pt
            elif os.path.isfile(candidate_npy):
                sam_feat_path = candidate_npy

        if sam_feat_path and os.path.isfile(sam_feat_path):
            layer_to_feat[layer_id] = sam_feat_path

        size = layer.get("size")
        if isinstance(size, (list, tuple)) and len(size) == 2:
            try:
                layer_size[layer_id] = (float(size[0]), float(size[1]))
            except Exception:
                pass

    # Fallback: scan *.mask.png in case dir.
    if os.path.isdir(case_dir):
        try:
            for name in os.listdir(case_dir):
                if not name.endswith(".mask.png"):
                    if name.endswith(".sam_feat.pt"):
                        layer_id = name[:-len(".sam_feat.pt")]
                        if layer_id not in layer_to_feat:
                            layer_to_feat[layer_id] = os.path.join(case_dir, name)
                    elif name.endswith(".sam_feat.npy"):
                        layer_id = name[:-len(".sam_feat.npy")]
                        if layer_id not in layer_to_feat:
                            layer_to_feat[layer_id] = os.path.join(case_dir, name)
                    continue
                layer_id = name[:-len(".mask.png")]
                if layer_id not in layer_to_mask:
                    layer_to_mask[layer_id] = os.path.join(case_dir, name)
        except Exception:
            pass

    # Optional bbox mapping from global_plan for better disambiguation in bbox matching.
    global_plan = _safe_read_json(os.path.join(steps_root, case_id, "global_plan.json"))
    slots = []
    if isinstance(global_plan, dict):
        slots = global_plan.get("slots", [])

    if isinstance(slots, list):
        for slot in slots:
            if not isinstance(slot, dict):
                continue
            token = str(slot.get("canonical_token_id", "")).strip()
            if not token.startswith("img"):
                continue
            bbox = _to_bbox4(slot.get("bbox"))
            if bbox is not None:
                img_bboxes[token] = bbox
                if token not in layer_size:
                    layer_size[token] = _bbox_wh(bbox)

    return CaseInfo(
        case_dir=case_dir,
        layer_to_mask=layer_to_mask,
        layer_to_feat=layer_to_feat,
        layer_size=layer_size,
        img_bboxes=img_bboxes,
    )


def _resolve_layer_id_by_token_id(case_info: CaseInfo, token_id: str) -> str:
    token = (token_id or "").strip()
    if not token:
        return ""

    if token in case_info.layer_to_mask:
        return token

    token_stem = token.rsplit(".", 1)[0]
    if token_stem in case_info.layer_to_mask:
        return token_stem

    candidate = os.path.join(case_info.case_dir, f"{token}.mask.png")
    if os.path.isfile(candidate):
        return token

    candidate = os.path.join(case_info.case_dir, f"{token_stem}.mask.png")
    if os.path.isfile(candidate):
        return token_stem

    return ""


def _load_slot_info(step_dir: str, cache: Dict[str, Optional[SlotInfo]]) -> Optional[SlotInfo]:
    if step_dir in cache:
        return cache[step_dir]

    if not step_dir:
        cache[step_dir] = None
        return None

    slot_path = os.path.join(step_dir, "slot.json")
    slot = _safe_read_json(slot_path)
    if not isinstance(slot, dict):
        cache[step_dir] = None
        return None

    members = slot.get("members")
    member_list: list[str] = []
    if isinstance(members, list):
        for m in members:
            m_str = str(m).strip()
            if m_str:
                member_list.append(m_str)

    slot_info = SlotInfo(
        role=str(slot.get("role", "")).strip().lower(),
        members=member_list,
        bbox=_to_bbox4(slot.get("bbox")),
    )
    cache[step_dir] = slot_info
    return slot_info


def _resolve_step_crop_artifacts(step_dir: str) -> tuple[str, str]:
    if not step_dir or not os.path.isdir(step_dir):
        return "", ""

    mask_path = os.path.join(step_dir, "crop.mask.png")
    feat_pt_path = os.path.join(step_dir, "crop.sam_feat.pt")
    feat_npy_path = os.path.join(step_dir, "crop.sam_feat.npy")

    mask = mask_path if os.path.isfile(mask_path) else ""
    if os.path.isfile(feat_pt_path):
        feat = feat_pt_path
    elif os.path.isfile(feat_npy_path):
        feat = feat_npy_path
    else:
        feat = ""

    return mask, feat


def _resolve_layer_id_by_bbox(case_info: CaseInfo, slot_bbox: Optional[tuple[float, float, float, float]]) -> tuple[str, str]:
    if slot_bbox is None:
        return "", "bbox_missing"

    img_ids = sorted([layer_id for layer_id in case_info.layer_to_mask.keys() if layer_id.startswith("img")])
    if len(img_ids) == 0:
        return "", "bbox_no_img_candidates"

    slot_w, slot_h = _bbox_wh(slot_bbox)
    scored: list[tuple[float, str]] = []
    for img_id in img_ids:
        size = case_info.layer_size.get(img_id)
        if size is None:
            size_score = 1e9
        else:
            size_score = abs(size[0] - slot_w) + abs(size[1] - slot_h)

        if img_id in case_info.img_bboxes:
            pos_score = _bbox_score(slot_bbox, case_info.img_bboxes[img_id])
            score = size_score + pos_score * 0.05
        else:
            score = size_score

        scored.append((score, img_id))

    scored.sort(key=lambda x: x[0])
    if len(scored) == 1:
        img_id = scored[0][1]
        return img_id, f"bbox_unique:{img_id}"

    best_score, best_id = scored[0]
    second_score, _ = scored[1]
    if best_score < second_score:
        return best_id, f"bbox_unique:{best_id}"

    tied = [img_id for score, img_id in scored if abs(score - best_score) < 1e-9]
    return "", f"bbox_ambiguous:{'|'.join(tied[:6])}"


def _reset_seg_fields(rec: dict, reason: str) -> None:
    rec["seg_mask_path"] = ""
    rec["sam_feat_path"] = ""
    rec["seg_valid"] = False
    rec["seg_source"] = ""
    rec["seg_members"] = []
    rec["seg_invalid_reason"] = reason
    if "seg_target" not in rec:
        rec["seg_target"] = False
    if not str(rec.get("seg_target_reason", "")).strip():
        rec["seg_target_reason"] = reason


def enrich_records(input_path: str, output_path: str, mask_root: str, steps_root: str, seg_href: str) -> None:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected top-level list in {input_path}, got {type(data).__name__}")

    case_cache: Dict[str, CaseInfo] = {}
    slot_cache: Dict[str, Optional[SlotInfo]] = {}

    stats = {
        "total": 0,
        "seg_target": 0,
        "valid": 0,
        "missing_case": 0,
        "missing_mask": 0,
        "missing_sam_feat": 0,
        "non_seg_target": 0,
        "reason_counts": {},
    }

    def add_reason(reason: str) -> None:
        reason_counts = stats["reason_counts"]
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    for idx, rec in enumerate(data):
        stats["total"] += 1
        if not isinstance(rec, dict):
            continue

        case_id = str(rec.get("case_id", "")).strip()
        token_id = str(rec.get("token_id", "")).strip()
        step_dir = str(rec.get("step_dir", "")).strip()

        if not _is_seg_supervision_sample(rec, seg_href=seg_href):
            stats["non_seg_target"] += 1
            reason = str(rec.get("seg_target_reason", "")).strip() or "not_seg_target"
            _reset_seg_fields(rec, reason=reason)
            add_reason(reason)
            continue

        stats["seg_target"] += 1

        if not case_id:
            _reset_seg_fields(rec, reason="missing_case_id")
            stats["missing_case"] += 1
            add_reason("missing_case_id")
            continue

        if case_id not in case_cache:
            case_cache[case_id] = build_case_info(mask_root=mask_root, steps_root=steps_root, case_id=case_id)

        case_info = case_cache[case_id]
        if not os.path.isdir(case_info.case_dir):
            _reset_seg_fields(rec, reason="missing_case_dir")
            stats["missing_case"] += 1
            add_reason("missing_case_dir")
            continue

        layer_id = ""
        seg_source = ""
        seg_members: list[str] = []
        invalid_reason = ""

        # 1) token_id is img* -> direct mapping
        if token_id.startswith("img"):
            layer_id = _resolve_layer_id_by_token_id(case_info, token_id)
            seg_source = "token_id"
            seg_members = [token_id]
            if not layer_id:
                invalid_reason = "token_id_img_not_found"

        # 2) slot.members has img* -> direct mapping by member img token
        if not layer_id:
            slot_info = _load_slot_info(step_dir, slot_cache)
            if slot_info is None:
                invalid_reason = invalid_reason or "slot_missing"
            else:
                img_members = [m for m in slot_info.members if m.startswith("img")]
                if len(img_members) == 1:
                    mapped = _resolve_layer_id_by_token_id(case_info, img_members[0])
                    if mapped:
                        layer_id = mapped
                        seg_source = "slot_members"
                        seg_members = img_members
                    else:
                        invalid_reason = invalid_reason or "slot_member_img_not_found"
                elif len(img_members) > 1:
                    valid_members = [m for m in img_members if _resolve_layer_id_by_token_id(case_info, m)]
                    if len(valid_members) == 1:
                        layer_id = _resolve_layer_id_by_token_id(case_info, valid_members[0])
                        seg_source = "slot_members"
                        seg_members = valid_members
                    elif len(valid_members) > 1:
                        invalid_reason = invalid_reason or "slot_members_img_ambiguous"
                    else:
                        invalid_reason = invalid_reason or "slot_members_img_not_found"
                else:
                    # 3) role=image + bbox unique matching against img*.mask
                    if slot_info.role == "image":
                        mapped, reason = _resolve_layer_id_by_bbox(case_info, slot_info.bbox)
                        if mapped:
                            layer_id = mapped
                            seg_source = reason
                            seg_members = slot_info.members
                        else:
                            invalid_reason = invalid_reason or reason
                    else:
                        invalid_reason = invalid_reason or "slot_role_not_image"

        step_crop_mask_path, step_crop_feat_path = _resolve_step_crop_artifacts(step_dir)
        if step_crop_mask_path or step_crop_feat_path:
            mask_path = step_crop_mask_path
            sam_feat_path = step_crop_feat_path
            if seg_source:
                seg_source = f"{seg_source}+step_crop"
            else:
                seg_source = "step_crop"
        else:
            mask_path = ""
            sam_feat_path = ""
            invalid_reason = invalid_reason or "step_crop_missing"

        has_mask = bool(mask_path and os.path.isfile(mask_path))
        has_feat = bool(sam_feat_path and os.path.isfile(sam_feat_path))
        seg_valid = has_mask and has_feat

        rec["seg_mask_path"] = mask_path if has_mask else ""
        rec["sam_feat_path"] = sam_feat_path if has_feat else ""
        rec["seg_valid"] = bool(seg_valid)
        rec["seg_target"] = True
        rec["seg_source"] = seg_source
        rec["seg_members"] = seg_members

        if seg_valid:
            stats["valid"] += 1
            rec["seg_invalid_reason"] = ""
        else:
            if not has_mask:
                stats["missing_mask"] += 1
            if not has_feat:
                stats["missing_sam_feat"] += 1

            if not invalid_reason and not has_mask:
                invalid_reason = "mask_not_found"
            if not invalid_reason and not has_feat:
                invalid_reason = "sam_feat_missing"
            rec["seg_invalid_reason"] = invalid_reason
            add_reason(invalid_reason or "unknown")

        if (idx + 1) % 10000 == 0:
            print(
                f"processed={idx + 1}/{len(data)} seg_target={stats['seg_target']} "
                f"valid={stats['valid']} missing_mask={stats['missing_mask']}"
            )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)

    summary_path = output_path + ".seg_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print("done")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"wrote: {output_path}")
    print(f"wrote: {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Add seg fields into SFT JSON with SEG_MASK-only supervision.")
    parser.add_argument(
        "--input",
        default="/clzs_test004/lyl/tietie/autodl-tmp/sft_workspace/sft_json/sft2_boxed_new.json",
        help="Input SFT json path (list[dict]).",
    )
    parser.add_argument(
        "--output",
        default="/clzs_test004/lyl/tietie/autodl-tmp/sft_workspace/sft_json/sft2_boxed_new.seg_enriched.json",
        help="Output SFT json path.",
    )
    parser.add_argument(
        "--mask-root",
        default="/clzs_test004/lyl/tietie/autodl-tmp/sft_workspace/mask",
        help="Case root containing <case_id>/seg_manifest.json and sam_feat.pt/.npy.",
    )
    parser.add_argument(
        "--steps-root",
        default="/clzs_test004/lyl/tietie/autodl-tmp/sft_workspace/steps_all",
        help="Root directory that stores <case_id>/global_plan.json and step slot files.",
    )
    parser.add_argument(
        "--seg-href",
        default="__SEG_MASK__",
        help="Only samples whose assistant output <image ... href=SEG_HREF> are treated as seg targets.",
    )
    args = parser.parse_args()

    enrich_records(
        input_path=args.input,
        output_path=args.output,
        mask_root=args.mask_root,
        steps_root=args.steps_root,
        seg_href=args.seg_href,
    )


if __name__ == "__main__":
    main()
