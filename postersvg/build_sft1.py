from __future__ import annotations

import argparse
import json
from pathlib import Path

from sft_stage_utils import (
    IMG_TOKEN,
    build_skeleton_svg_doc,
    coarse_role,
    dataset_entry,
    iter_case_dirs,
    load_case_alignment,
    update_dataset_info,
    validate_multimodal_sample,
)

SYSTEM_PROMPT_STAGE1 = (
    "You are a top-tier Poster Structure Parsing Expert, responsible for reverse engineering the input visual poster into a global SVG skeleton.\n"
    "You need to accurately capture the DOM hierarchy, geometric positions (Bbox), and semantic roles.\n"
    "CRITICAL WARNING: Do NOT overuse `complex_decor`.\n"
    "You MUST actively classify simple geometric shapes (e.g., lines, boxes, pure color blocks, simple buttons) as `simple_decor`. Only use `complex_decor` for "
    "highly complex illustrations, real photos, or rasterized visual effects.\n"
)

PROMPT_STAGE1 = (
    "Generate the empty poster skeleton SVG for the given poster image.\n"
    "The poster resolution is exactly {canvas_w}x{canvas_h} pixels.\n"
    "\n"
    "Critical requirements:\n"
    "1) Absolute coordinates only: every node must use full-poster global pixel coordinates on the {canvas_w}x{canvas_h} canvas.\n"
    "2) BBox-only geometry: every top-level node must use exactly one custom attribute in the form bbox=\"[xmin, ymin, xmax, ymax]\".\n"
    "3) Do not use x, y, width, or height on skeleton nodes.\n"
    "4) BBox values must be integer pixel extrema. Do not output decimals.\n"
    "5) Keep the root as <svg viewBox=\"0 0 {canvas_w} {canvas_h}\">.\n"
    "6) Preserve top-level order and lightweight semantics only, such as data-role=\"text\" or data-role=\"simple_decor\".\n"
    "7) Output only one complete valid <svg>...</svg> document. No Markdown. No explanation.\n"
    "8) Do NOT fragment one visual object into many tiny adjacent nodes. Merge separators, borders, dot-runs, and decorative strips into a single node when they belong to one object.\n"
    "9) Do NOT explode textured or photographic regions into dozens of tiny <path> boxes. Use one image node or one larger simple_decor region when appropriate.\n"
)


def format_stage1_user_prompt(canvas_size: tuple[int, int] | list[int], *, include_image_tokens: bool = True) -> str:
    canvas_w, canvas_h = [int(v) for v in list(canvas_size)[:2]]
    prompt = PROMPT_STAGE1.format(canvas_w=canvas_w, canvas_h=canvas_h).strip()
    if include_image_tokens:
        return f"{IMG_TOKEN}\n{prompt}".strip()
    return prompt


def _build_stage1_prompt(case_record: dict) -> str:
    return format_stage1_user_prompt(case_record["canvas_size"], include_image_tokens=True)


def _build_sample(case_dir: Path, *, compact: bool) -> dict:
    case_record = load_case_alignment(case_dir)
    target_svg_code = build_skeleton_svg_doc(case_record, compact=compact, annotation_mode="minimal")
    sample = {
        "id": case_record["case_id"],
        "images": [case_dir.joinpath("input.png").resolve().as_posix()],
        "conversations": [
            {"from": "system", "value": SYSTEM_PROMPT_STAGE1},
            {"from": "human", "value": _build_stage1_prompt(case_record)},
            {"from": "gpt", "value": target_svg_code},
        ],
        "case_id": case_record["case_id"],
        "canvas_size": case_record["canvas_size"],
        "node_count": len(case_record["nodes"]),
        "roles": [coarse_role(item["meta"]) for item in case_record["nodes"]],
    }
    validate_multimodal_sample(sample)
    return sample


def build_stage1_sft_json(data_root: Path, save_path: Path, *, compact: bool = True) -> int:
    if not data_root.exists():
        print(f"[ERROR] root path not found: {data_root}")
        return 0

    samples = []
    for case_dir in iter_case_dirs(data_root):
        try:
            samples.append(_build_sample(case_dir, compact=compact))
        except Exception as exc:
            print(f"[WARN] skip {case_dir.name}: {exc}")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(samples, ensure_ascii=False, indent=2), encoding="utf-8")
    return len(samples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build stage-1 SFT data: poster image -> full empty skeleton SVG.")
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Directory that contains case folders with input.png, gt_train.svg, gt_merged.svg, and gt_merged_rander.svg.",
    )
    parser.add_argument("--save", type=str, default="sft_stage1.json", help="Output JSON path.")
    parser.add_argument("--no_compact", action="store_true", help="Keep multi-line SVG formatting in targets.")
    parser.add_argument("--dataset_name", type=str, default="", help="Optional LLaMAFactory dataset name.")
    parser.add_argument("--dataset_info", type=str, default="", help="Optional dataset_info.json path.")
    args = parser.parse_args()

    save_path = Path(args.save)
    sample_count = build_stage1_sft_json(Path(args.data_root), save_path, compact=not args.no_compact)
    print(f"[OK] wrote {sample_count} stage-1 samples -> {save_path}")

    if args.dataset_name:
        dataset_info_path = Path(args.dataset_info) if args.dataset_info else save_path.parent / "dataset_info.json"
        update_dataset_info(dataset_info_path, args.dataset_name, dataset_entry(save_path, dataset_info_path))
        print(f"[OK] registered dataset '{args.dataset_name}' -> {dataset_info_path}")


if __name__ == "__main__":
    main()
