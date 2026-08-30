from __future__ import annotations

import signal
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable


class RenderTimeoutError(TimeoutError):
    pass


@contextmanager
def _render_timeout(seconds: int):
    if seconds <= 0 or not hasattr(signal, "SIGALRM"):
        yield
        return

    def _raise_timeout(signum, frame):
        raise RenderTimeoutError(f"SVG render timed out after {seconds}s")

    previous_handler = signal.signal(signal.SIGALRM, _raise_timeout)
    previous_alarm = signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(previous_alarm)
        signal.signal(signal.SIGALRM, previous_handler)


def render_svg_to_png(
    svg_path: str | Path,
    out_png: str | Path,
    *,
    width: int = 1024,
    height: int = 1024,
    font_files: Iterable[str | Path] | None = None,
    timeout_seconds: int = 30,
) -> Path:
    del font_files
    svg_path = Path(svg_path)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    import cairosvg  # type: ignore

    with _render_timeout(timeout_seconds):
        cairosvg.svg2png(
            bytestring=svg_path.read_bytes(),
            write_to=str(out_png),
            output_width=width,
            output_height=height,
        )
    return out_png
