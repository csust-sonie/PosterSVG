from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from PIL import Image

from eval.adapters.render_svg import render_svg_to_png
from eval.core.io import ensure_dir, sha1_file


def render_svg_cached(
    svg_path: str | Path,
    cache_dir: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
    font_files: Iterable[str | Path] | None = None,
) -> Path:
    svg_path = Path(svg_path)
    cache_dir = ensure_dir(cache_dir)
    cache_key = f"{sha1_file(svg_path)}_{width}x{height}"
    out_png = cache_dir / f"{cache_key}.png"
    meta_path = cache_dir / f"{cache_key}.json"
    if out_png.exists():
        return out_png

    render_svg_to_png(svg_path, out_png, width=width, height=height, font_files=font_files)
    meta_path.write_text(
        json.dumps(
            {
                "source": svg_path.resolve().as_posix(),
                "width": width,
                "height": height,
                "renderer": "cairosvg",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return out_png


def image_cached(
    image_path: str | Path,
    cache_dir: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
) -> Path:
    image_path = Path(image_path)
    cache_dir = ensure_dir(cache_dir)
    cache_key = f"{sha1_file(image_path)}_{width}x{height}"
    out_png = cache_dir / f"{cache_key}.png"
    if out_png.exists():
        return out_png
    image = Image.open(image_path).convert("RGB")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BICUBIC)
    image.save(out_png)
    return out_png
