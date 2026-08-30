from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Dict


def normalize_text_content(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text or ""))
    normalized = normalized.replace("￥", "¥")
    normalized = normalized.casefold()
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def normalize_char_bag_text(text: str) -> str:
    return re.sub(r"\s+", "", normalize_text_content(text))


def compute_char_bag_f1(gt_text: str, pred_text: str) -> Dict[str, float | int | str]:
    gt_norm = normalize_char_bag_text(gt_text)
    pred_norm = normalize_char_bag_text(pred_text)
    gt_counter = Counter(gt_norm)
    pred_counter = Counter(pred_norm)
    matched = int(sum((gt_counter & pred_counter).values()))
    gt_total = int(sum(gt_counter.values()))
    pred_total = int(sum(pred_counter.values()))
    precision = matched / pred_total if pred_total > 0 else (1.0 if gt_total == 0 else 0.0)
    recall = matched / gt_total if gt_total > 0 else (1.0 if pred_total == 0 else 0.0)
    f1 = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
    return {
        "gt_text_normalized": gt_norm,
        "pred_text_normalized": pred_norm,
        "matched_char_total": matched,
        "gt_char_total": gt_total,
        "pred_char_total": pred_total,
        "char_precision": float(precision),
        "char_recall": float(recall),
        "char_f1": float(f1),
    }
