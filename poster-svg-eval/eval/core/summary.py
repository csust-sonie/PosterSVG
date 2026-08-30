from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np


MAIN_METRIC_COLUMNS = [
    "valid",
    "lpips",
    "ssim",
    "dino_sim",
    "vis_score",
    "text_occ_f1",
    "cp_ratio",
    "overall",
]


def _metric_row(sample: Dict[str, Any]) -> Dict[str, Any]:
    metrics = sample.get("main_metrics")
    if isinstance(metrics, dict):
        row = {key: metrics.get(key) for key in MAIN_METRIC_COLUMNS}
    else:
        row = {key: sample.get(key) for key in MAIN_METRIC_COLUMNS}
    row["sample_id"] = sample.get("sample_id", "")
    row["valid"] = bool(row.get("valid"))
    return row


def _mean(rows: List[Dict[str, Any]], key: str) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if row.get(key) is not None and np.isfinite(float(row[key]))
    ]
    return float(np.mean(values)) if values else None


def summarize_main_metrics(samples: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    rows = [_metric_row(sample) for sample in samples]
    valid_rows = [row for row in rows if row["valid"]]
    num_samples = len(rows)
    valid_count = len(valid_rows)
    valid_rate = float(valid_count / num_samples) if num_samples else 0.0
    overall = _mean(valid_rows, "overall")

    return {
        "num_samples": num_samples,
        "valid_count": valid_count,
        "valid_rate": valid_rate,
        "lpips": _mean(valid_rows, "lpips"),
        "ssim": _mean(valid_rows, "ssim"),
        "dino_sim": _mean(valid_rows, "dino_sim"),
        "vis_score": _mean(valid_rows, "vis_score"),
        "text_occ_f1": _mean(valid_rows, "text_occ_f1"),
        "cp_ratio": _mean(valid_rows, "cp_ratio"),
        "overall": overall,
        "eff_overall": valid_rate * overall if overall is not None else None,
    }


def main_metric_rows(samples: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [_metric_row(sample) for sample in samples]


def flatten_numeric(payload: Dict[str, Any], prefix: str = "") -> Dict[str, float]:
    del payload, prefix
    return {}


def summarize_samples(samples: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    return summarize_main_metrics(samples)


def summarize_poster_samples(samples: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    return summarize_main_metrics(samples)
