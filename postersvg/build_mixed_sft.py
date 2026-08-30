from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

IMG_TOKEN = "<image>"
TASK_TYPE_STAGE1 = "stage1_skeleton"
TASK_TYPE_STAGE2_SVG = "stage2_svg_boxed_full"
TASK_TYPE_STAGE2_SEG = "stage2_seg_mask"


def _read_json_array(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a top-level JSON array")
    return data


def _write_json(path: Path, data: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _copy_sample(sample: dict, task_type: str) -> dict:
    item = dict(sample)
    item.setdefault("task_type", task_type)
    return item


def _sample_id(sample: dict) -> str:
    return str(sample.get("id") or sample.get("case_id") or "")


def _is_seg_sample(sample: dict) -> bool:
    if sample.get("seg_valid") is True:
        return True
    text = json.dumps(sample.get("conversations", []), ensure_ascii=False)
    return "__SEG_MASK__" in text


def _repeat_to_ratio(stage1: list[dict], stage2: list[dict], ratio: float) -> list[dict]:
    if not stage1 or not stage2 or ratio <= 0:
        return list(stage1)
    target = max(len(stage1), int(round(len(stage2) * ratio)))
    out = []
    while len(out) < target:
        out.extend(stage1)
    return out[:target]


def _interleave(non_mask: list[dict], mask: list[dict], non_mask_chunk: int, mask_chunk: int) -> list[dict]:
    if not mask:
        return list(non_mask)
    if non_mask_chunk <= 0 or mask_chunk <= 0:
        return list(non_mask) + list(mask)
    out: list[dict] = []
    i = j = 0
    while i < len(non_mask) or j < len(mask):
        out.extend(non_mask[i : i + non_mask_chunk]); i += non_mask_chunk
        out.extend(mask[j : j + mask_chunk]); j += mask_chunk
    return out


def merge_datasets(
    step1_path: Path,
    step2_path: Path,
    out_path: Path,
    *,
    step2_seg_path: Path | None = None,
    shuffle: bool = True,
    seed: int = 42,
    stage1_ratio: float = 0.15,
    seg_valid_only: bool = True,
    seg_replay: float = 1.75,
    seg_mix_non_mask: int = 7,
    seg_mix_mask: int = 3,
    dry_run: bool = False,
    **_: object,
) -> dict:
    rng = random.Random(int(seed))
    stage1 = [_copy_sample(s, TASK_TYPE_STAGE1) for s in _read_json_array(step1_path)]
    stage2_raw = _read_json_array(step2_path)
    stage2_svg = [_copy_sample(s, TASK_TYPE_STAGE2_SVG) for s in stage2_raw if not _is_seg_sample(s)]

    stage2_seg: list[dict] = []
    if step2_seg_path is not None:
        seg_raw = _read_json_array(step2_seg_path)
        if seg_valid_only:
            seg_raw = [s for s in seg_raw if _is_seg_sample(s)]
        stage2_seg = [_copy_sample(s, TASK_TYPE_STAGE2_SEG) for s in seg_raw]
        svg_ids = {_sample_id(s) for s in stage2_seg if _sample_id(s)}
        if svg_ids:
            stage2_svg = [s for s in stage2_svg if _sample_id(s) not in svg_ids]

    if shuffle:
        rng.shuffle(stage1); rng.shuffle(stage2_svg); rng.shuffle(stage2_seg)

    balanced_stage1 = _repeat_to_ratio(stage1, stage2_svg, float(stage1_ratio))
    if stage2_seg and seg_replay > 1.0:
        target = int(round(len(stage2_seg) * float(seg_replay)))
        replayed = []
        while len(replayed) < target:
            replayed.extend(stage2_seg)
        stage2_seg = replayed[:target]
        if shuffle:
            rng.shuffle(stage2_seg)

    non_mask = balanced_stage1 + stage2_svg
    if shuffle:
        rng.shuffle(non_mask)
    merged = _interleave(non_mask, stage2_seg, int(seg_mix_non_mask), int(seg_mix_mask))
    if not dry_run:
        _write_json(out_path, merged)
    return {
        "stage1_count": len(stage1),
        "balanced_stage1_count": len(balanced_stage1),
        "stage2_svg_count": len(stage2_svg),
        "stage2_seg_count": len(stage2_seg),
        "merged_count": len(merged),
        "output_path": str(out_path),
        "dry_run": bool(dry_run),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mix PosterSVG stage-1, stage-2 SVG, and optional SEG_MASK samples.")
    parser.add_argument("--step1", required=True)
    parser.add_argument("--step2", required=True)
    parser.add_argument("--step2_seg", default="")
    parser.add_argument("--out", default="train.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_shuffle", action="store_true")
    parser.add_argument("--stage1_ratio", type=float, default=0.15)
    parser.add_argument("--seg_valid_only", action="store_true", default=True)
    parser.add_argument("--seg_replay", type=float, default=1.75)
    parser.add_argument("--seg_mix_non_mask", type=int, default=7)
    parser.add_argument("--seg_mix_mask", type=int, default=3)
    parser.add_argument("--dry_run", action="store_true")
    args, _unknown = parser.parse_known_args()
    stats = merge_datasets(
        Path(args.step1),
        Path(args.step2),
        Path(args.out),
        step2_seg_path=Path(args.step2_seg) if args.step2_seg else None,
        shuffle=not args.no_shuffle,
        seed=args.seed,
        stage1_ratio=args.stage1_ratio,
        seg_valid_only=args.seg_valid_only,
        seg_replay=args.seg_replay,
        seg_mix_non_mask=args.seg_mix_non_mask,
        seg_mix_mask=args.seg_mix_mask,
        dry_run=args.dry_run,
    )
    print(
        f"[OK] mixed stage1={stats['stage1_count']}->{stats['balanced_stage1_count']} "
        f"stage2_svg={stats['stage2_svg_count']} stage2_seg={stats['stage2_seg_count']} "
        f"total={stats['merged_count']} -> {stats['output_path']}"
    )


if __name__ == "__main__":
    main()
