from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class EvalSample:
    sample_id: str
    gt_svg: Path
    pred_svg: Path
    gt_image: Optional[Path] = None
    pred_image: Optional[Path] = None
    gt_mask: Optional[Path] = None
    pred_mask: Optional[Path] = None
    pred_alpha: Optional[Path] = None


@dataclass
class EvalConfig:
    width: int = 1024
    height: int = 1024
    bbox_mode: str = "auto"
    overall_weight_vfs: float = 0.6
    overall_weight_es: float = 0.4
    syntax_eps: float = 1e-6

    @classmethod
    def from_mapping(cls, data: Dict[str, Any]) -> "EvalConfig":
        allowed = {field.name for field in cls.__dataclass_fields__.values()}
        return cls(**{key: value for key, value in data.items() if key in allowed})
