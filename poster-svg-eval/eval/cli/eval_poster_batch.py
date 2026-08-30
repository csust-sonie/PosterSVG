from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.cli.eval_poster_one import evaluate_poster_sample
from eval.core.io import dump_json, ensure_dir, load_config, load_json
from eval.core.schema import EvalConfig, EvalSample
from eval.core.summary import MAIN_METRIC_COLUMNS, main_metric_rows, summarize_main_metrics


CSV_COLUMNS = ["sample_id"] + MAIN_METRIC_COLUMNS


def _sample_from_row(row: Dict[str, str], index: int) -> EvalSample:
    sample_id = row.get("sample_id") or row.get("id") or Path(row["pred_svg"]).stem or f"sample_{index:06d}"
    return EvalSample(
        sample_id=sample_id,
        gt_svg=Path(row["gt_svg"]),
        pred_svg=Path(row["pred_svg"]),
        gt_image=Path(row["gt_image"]) if row.get("gt_image") else None,
        pred_image=Path(row["pred_image"]) if row.get("pred_image") else None,
        gt_mask=Path(row["gt_mask"]) if row.get("gt_mask") else None,
        pred_mask=Path(row["pred_mask"]) if row.get("pred_mask") else None,
        pred_alpha=Path(row["pred_alpha"]) if row.get("pred_alpha") else None,
    )


def iter_samples(manifest: str | Path) -> Iterable[EvalSample]:
    path = Path(manifest)
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as handle:
            for index, line in enumerate(handle, start=1):
                line = line.strip()
                if line:
                    yield _sample_from_row(json.loads(line), index)
        return
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("samples", data) if isinstance(data, dict) else data
        for index, row in enumerate(rows, start=1):
            yield _sample_from_row(row, index)
        return
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader, start=1):
            yield _sample_from_row(row, index)


def write_main_csv(results: List[Dict[str, object]], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    rows = main_metric_rows(results)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate poster SVGs with the final main-table metrics.")
    parser.add_argument("--manifest", required=True, help="CSV/JSON/JSONL with gt_svg and pred_svg columns.")
    parser.add_argument("--out-dir", default="/data1/fangsc/liuzq/metrics/outputs")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-completed", action="store_true", help="Reuse existing per-sample JSON under out-dir/per_sample.")
    parser.add_argument("--continue-on-error", action="store_true", default=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    out_dir = ensure_dir(args.out_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else out_dir / "cache"
    per_sample_dir = ensure_dir(out_dir / "per_sample")
    config = EvalConfig.from_mapping(load_config(args.config))
    results: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []

    for index, sample in enumerate(iter_samples(args.manifest), start=1):
        if args.limit is not None and index > args.limit:
            break
        sample_json = per_sample_dir / f"{sample.sample_id}.json"
        if args.skip_completed and sample_json.exists():
            try:
                existing = load_json(sample_json)
                results.append(existing)
                print(f"[SKIP] {index}: {sample.sample_id}")
                continue
            except Exception as exc:
                print(f"[WARN] {index}: {sample.sample_id}: failed to reuse existing JSON: {exc}", file=sys.stderr)
        try:
            result = evaluate_poster_sample(sample, cache_dir, config)
            results.append(result)
            dump_json(result, sample_json)
            print(f"[OK] {index}: {sample.sample_id} valid={result.get('valid')} overall={result.get('overall')}")
        except Exception as exc:
            errors.append({"sample_id": sample.sample_id, "error": str(exc)})
            print(f"[ERR] {index}: {sample.sample_id}: {exc}", file=sys.stderr)
            if not args.continue_on_error:
                raise

    summary = summarize_main_metrics(results)
    summary["errors"] = errors
    dump_json(summary, out_dir / "summary.json")
    dump_json(summary, out_dir / "main_summary.json")
    dump_json(results, out_dir / "results.json")
    write_main_csv(results, out_dir / "results.csv")
    write_main_csv(results, out_dir / "main_results.csv")
    print(f"[DONE] {len(results)} samples, {len(errors)} errors -> {out_dir}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
