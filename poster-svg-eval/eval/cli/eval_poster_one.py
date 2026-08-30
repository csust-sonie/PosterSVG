from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lxml import etree

from eval.adapters.render_svg import render_svg_to_png
from eval.core.io import dump_json, ensure_dir, load_config
from eval.core.render_cache import image_cached, render_svg_cached
from eval.core.schema import EvalConfig, EvalSample
from eval.metrics.text_similarity import compute_char_bag_f1
from eval.metrics.visual import compute_visual_metrics, invalid_visual_metrics


MAIN_METRIC_FIELDS = [
    "valid",
    "lpips",
    "ssim",
    "dino_sim",
    "vis_score",
    "text_occ_f1",
    "cp_ratio",
    "overall",
]

STRICT_PARSER = etree.XMLParser(remove_blank_text=True, recover=False, huge_tree=True)
SVG_DRAWABLE_TAGS = {"rect", "circle", "ellipse", "line", "polyline", "polygon", "path", "text", "image"}
SKIP_TAGS = {"defs", "style", "metadata", "desc", "title"}
NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:e[-+]?\d+)?", flags=re.IGNORECASE)


def _clamp01(value: float | None) -> float | None:
    if value is None:
        return None
    return max(0.0, min(1.0, float(value)))


def _mean_present(values: list[float | None]) -> float | None:
    present = [float(value) for value in values if value is not None]
    return sum(present) / len(present) if present else None


def _local_name(node) -> str:
    tag = getattr(node, "tag", "")
    if not isinstance(tag, str):
        return ""
    return tag.rsplit("}", 1)[-1].lower()


def _read_svg_root(svg_path: str | Path):
    return etree.fromstring(Path(svg_path).read_bytes(), parser=STRICT_PARSER)


def _strict_parse(svg_path: str | Path) -> tuple[bool, str]:
    try:
        _read_svg_root(svg_path)
        return True, ""
    except Exception as exc:
        return False, str(exc)


def _iter_elements(root) -> Iterable[object]:
    for node in root.iter():
        if not isinstance(getattr(node, "tag", None), str):
            continue
        if _local_name(node) in SKIP_TAGS:
            continue
        yield node


def _element_text(node) -> str:
    return "".join(node.itertext()).strip()


def _svg_editable_text(svg_path: str | Path) -> str:
    root = _read_svg_root(svg_path)
    parts = [
        _element_text(node)
        for node in _iter_elements(root)
        if _local_name(node) == "text" and _element_text(node)
    ]
    return " ".join(parts)


def _count_points_attr(raw: str | None) -> int:
    nums = NUM_RE.findall(str(raw or ""))
    return len(nums) // 2


def _count_path_points(raw: str | None) -> int:
    # This intentionally counts coordinate pairs, not path command semantics.
    # It is a transparent complexity diagnostic, not a reward term.
    return max(1, len(NUM_RE.findall(str(raw or ""))) // 2) if str(raw or "").strip() else 0


def _semantic_control_points(svg_path: str | Path) -> int:
    root = _read_svg_root(svg_path)
    total = 0
    for node in _iter_elements(root):
        tag = _local_name(node)
        if tag not in SVG_DRAWABLE_TAGS or tag == "image":
            continue
        if tag == "text":
            if _element_text(node):
                total += 1
            continue
        if tag in {"rect", "circle", "ellipse"}:
            total += 4
        elif tag == "line":
            total += 2
        elif tag in {"polyline", "polygon"}:
            total += _count_points_attr(node.attrib.get("points"))
        elif tag == "path":
            total += _count_path_points(node.attrib.get("d"))
    return int(total)


def _compute_text_occ_f1(gt_svg: Path, pred_svg: Path) -> Dict[str, object]:
    stats = compute_char_bag_f1(_svg_editable_text(gt_svg), _svg_editable_text(pred_svg))
    return {
        "text_occ_f1": float(stats["char_f1"]),
        "char_precision": float(stats["char_precision"]),
        "char_recall": float(stats["char_recall"]),
        "matched_char_total": int(stats["matched_char_total"]),
        "gt_char_total": int(stats["gt_char_total"]),
        "pred_char_total": int(stats["pred_char_total"]),
    }


def _compute_cp_ratio(gt_svg: Path, pred_svg: Path, eps: float) -> Dict[str, object]:
    gt_points = _semantic_control_points(gt_svg)
    pred_points = _semantic_control_points(pred_svg)
    return {
        "cp_ratio": float(pred_points / (gt_points + float(eps))),
        "gt_control_points": gt_points,
        "pred_control_points": pred_points,
    }


def _compute_validity(pred_svg: Path, cache_dir: Path, config: EvalConfig) -> Dict[str, object]:
    parse_success, parse_error = _strict_parse(pred_svg)
    render_success = False
    render_error = ""
    pred_render = None
    if parse_success:
        try:
            pred_render = str(render_svg_to_png(
                pred_svg,
                cache_dir / "validity_render" / "pred.png",
                width=config.width,
                height=config.height,
            ))
            render_success = True
        except Exception as exc:
            render_error = str(exc)
    return {
        "valid": bool(parse_success and render_success),
        "parse_success": bool(parse_success),
        "render_success": bool(render_success),
        "parse_error": parse_error,
        "render_error": render_error,
        "pred_render": pred_render,
    }


def _build_main_metrics(
    *,
    valid: bool,
    visual_metrics: Dict[str, object],
    text_occ_f1: float | None,
    cp_ratio: float | None,
    overall_weight_vis: float,
    overall_weight_text: float,
) -> Dict[str, object]:
    lpips = visual_metrics.get("lpips")
    ssim = visual_metrics.get("ssim")
    dino_sim = visual_metrics.get("dino_cos")
    vis_score = visual_metrics.get("vis_score")
    if vis_score is None:
        vis_score = _mean_present([
            _clamp01(1.0 - float(lpips)) if lpips is not None else None,
            _clamp01(float(ssim)) if ssim is not None else None,
            _clamp01(float(dino_sim)) if dino_sim is not None else None,
        ])

    overall = None
    if valid and vis_score is not None and text_occ_f1 is not None:
        overall = float(overall_weight_vis) * float(vis_score) + float(overall_weight_text) * float(text_occ_f1)

    return {
        "valid": bool(valid),
        "lpips": float(lpips) if lpips is not None and valid else None,
        "ssim": float(ssim) if ssim is not None and valid else None,
        "dino_sim": float(dino_sim) if dino_sim is not None and valid else None,
        "vis_score": float(vis_score) if vis_score is not None and valid else None,
        "text_occ_f1": float(text_occ_f1) if text_occ_f1 is not None and valid else None,
        "cp_ratio": float(cp_ratio) if cp_ratio is not None and valid else None,
        "overall": overall,
    }


def evaluate_poster_sample(sample: EvalSample, cache_dir: Path, config: EvalConfig) -> Dict[str, Any]:
    sample_cache = ensure_dir(cache_dir / sample.sample_id)
    validity = _compute_validity(sample.pred_svg, sample_cache, config)

    gt_png = None
    pred_png = None
    visual_error = ""
    try:
        gt_png = (
            image_cached(sample.gt_image, sample_cache, width=config.width, height=config.height)
            if sample.gt_image
            else render_svg_cached(sample.gt_svg, sample_cache, width=config.width, height=config.height)
        )
        pred_png = (
            image_cached(sample.pred_image, sample_cache, width=config.width, height=config.height)
            if sample.pred_image
            else render_svg_cached(sample.pred_svg, sample_cache, width=config.width, height=config.height)
        )
    except Exception as exc:
        visual_error = str(exc)

    if bool(validity["valid"]) and gt_png is not None and pred_png is not None:
        visual_metrics = compute_visual_metrics(gt_png, pred_png)
    else:
        visual_metrics = invalid_visual_metrics(visual_error or str(validity.get("render_error") or "invalid SVG"))

    try:
        text_metrics = _compute_text_occ_f1(sample.gt_svg, sample.pred_svg)
    except Exception as exc:
        text_metrics = {"text_occ_f1": None, "reason": str(exc)}

    try:
        cp_metrics = _compute_cp_ratio(sample.gt_svg, sample.pred_svg, config.syntax_eps)
    except Exception as exc:
        cp_metrics = {"cp_ratio": None, "reason": str(exc)}

    valid = bool(validity["valid"]) and visual_metrics.get("vis_score") is not None
    main_metrics = _build_main_metrics(
        valid=valid,
        visual_metrics=visual_metrics,
        text_occ_f1=text_metrics.get("text_occ_f1"),  # type: ignore[arg-type]
        cp_ratio=cp_metrics.get("cp_ratio"),  # type: ignore[arg-type]
        overall_weight_vis=config.overall_weight_vfs,
        overall_weight_text=config.overall_weight_es,
    )

    return {
        "sample_id": sample.sample_id,
        **main_metrics,
        "main_metrics": main_metrics,
        "details": {
            "validity": validity,
            "text": text_metrics,
            "complexity": cp_metrics,
            "paths": {
                "gt_svg": str(sample.gt_svg),
                "pred_svg": str(sample.pred_svg),
                "gt_render": str(gt_png) if gt_png else None,
                "pred_render": str(pred_png) if pred_png else None,
            },
        },
    }


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one poster SVG with the final main-table metrics.")
    parser.add_argument("--gt-svg", required=True)
    parser.add_argument("--pred-svg", required=True)
    parser.add_argument("--sample-id", default=None)
    parser.add_argument("--gt-image", default=None)
    parser.add_argument("--pred-image", default=None)
    parser.add_argument("--cache-dir", default="/data1/fangsc/liuzq/metrics/outputs/cache")
    parser.add_argument("--out", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    cfg_data = load_config(args.config)
    if args.width is not None:
        cfg_data["width"] = args.width
    if args.height is not None:
        cfg_data["height"] = args.height
    config = EvalConfig.from_mapping(cfg_data)
    pred_svg = Path(args.pred_svg)
    sample = EvalSample(
        sample_id=args.sample_id or pred_svg.stem,
        gt_svg=Path(args.gt_svg),
        pred_svg=pred_svg,
        gt_image=Path(args.gt_image) if args.gt_image else None,
        pred_image=Path(args.pred_image) if args.pred_image else None,
    )
    result = evaluate_poster_sample(sample, Path(args.cache_dir), config)
    if args.out:
        dump_json(result, args.out)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
