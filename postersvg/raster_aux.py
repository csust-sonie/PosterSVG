from __future__ import annotations

import asyncio
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image


class BrowserSession:
    """Reusable Playwright/Chromium session for SVG rendering.

    PosterSVG uses browser rendering when converting SVG fragments to PNG masks
    because browser layout/font behavior is closer to the rendered poster output
    than CairoSVG. CairoSVG remains only as a fallback for environments without a
    headless browser.
    """

    def __init__(self, *, headless: bool = True, launch_args: list[str] | None = None):
        self.headless = bool(headless)
        self.launch_args = list(launch_args or ["--no-sandbox", "--disable-dev-shm-usage"])
        self.playwright = None
        self.browser = None

    async def __aenter__(self):
        from playwright.async_api import async_playwright

        self.playwright = await async_playwright().start()
        self.browser = await self.playwright.chromium.launch(headless=self.headless, args=self.launch_args)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        if self.browser is not None:
            await self.browser.close()
            self.browser = None
        if self.playwright is not None:
            await self.playwright.stop()
            self.playwright = None
        return False


def _coerce_svg(svg_str: str | bytes) -> bytes:
    if isinstance(svg_str, bytes):
        return svg_str
    return str(svg_str or "").encode("utf-8")


def _font_url_from_spec(spec: dict[str, str]) -> str:
    url = spec.get("browser_src_url") or spec.get("url") or spec.get("src")
    if url:
        return str(url)
    path = spec.get("path") or spec.get("file")
    if not path:
        return ""
    try:
        return Path(path).expanduser().resolve().as_uri()
    except Exception:
        return Path(path).as_posix()


def _inject_font_css(svg_str: str, font_specs: list[dict[str, str]] | None = None) -> str:
    if not font_specs:
        return svg_str
    css_parts: list[str] = []
    for spec in font_specs:
        family = spec.get("family") or spec.get("font_family")
        src = _font_url_from_spec(spec)
        if not family or not src:
            continue
        fmt = spec.get("format") or "truetype"
        css_parts.append(
            "@font-face{font-family:'%s';src:url('%s') format('%s');}" % (
                str(family).replace("'", "\\'"),
                str(src).replace("'", "%27"),
                str(fmt).replace("'", ""),
            )
        )
    if not css_parts:
        return svg_str
    style = "<style>" + "".join(css_parts) + "</style>"
    idx = svg_str.find(">")
    if idx < 0:
        return svg_str
    return svg_str[: idx + 1] + style + svg_str[idx + 1 :]


def _browser_html(svg_string: str, out_w: int, out_h: int) -> str:
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
html, body {{ margin: 0; padding: 0; width: {out_w}px; height: {out_h}px; background: transparent; overflow: hidden; }}
svg {{ display: block; width: {out_w}px !important; height: {out_h}px !important; }}
</style>
</head>
<body>{svg_string}</body>
</html>"""


async def _render_with_browser(
    svg_string: str,
    out_w: int,
    out_h: int,
    *,
    browser=None,
    remove_background: bool | None = None,
    timeout_ms: int = 30000,
) -> bytes:
    close_browser = False
    playwright = None
    if browser is None:
        from playwright.async_api import async_playwright

        playwright = await async_playwright().start()
        browser = await playwright.chromium.launch(headless=True, args=["--no-sandbox", "--disable-dev-shm-usage"])
        close_browser = True
    page = await browser.new_page(viewport={"width": out_w, "height": out_h}, device_scale_factor=1)
    try:
        page.set_default_timeout(int(timeout_ms))
        await page.set_content(_browser_html(svg_string, out_w, out_h), wait_until="load")
        await page.wait_for_load_state("networkidle")
        return await page.screenshot(
            type="png",
            clip={"x": 0, "y": 0, "width": out_w, "height": out_h},
            omit_background=bool(remove_background) if remove_background is not None else True,
        )
    finally:
        await page.close()
        if close_browser:
            await browser.close()
            if playwright is not None:
                await playwright.stop()


def _render_with_cairosvg(svg_string: str, out_w: int, out_h: int) -> bytes:
    try:
        import cairosvg
    except Exception as exc:  # pragma: no cover - dependency message
        raise RuntimeError("CairoSVG fallback requested but cairosvg is not installed") from exc
    return cairosvg.svg2png(bytestring=_coerce_svg(svg_string), output_width=out_w, output_height=out_h)


def _run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    if loop.is_running():
        raise RuntimeError("render_svg_to_png_bytes cannot be called synchronously from a running event loop; use render_svg_to_png_bytes_async")
    return loop.run_until_complete(coro)


def render_svg_to_png_bytes(
    svg_str: str | bytes | None = None,
    out_w: int | None = None,
    out_h: int | None = None,
    font_files: list[str | Path] | None = None,
    remove_background: bool | None = None,
    *,
    svg_text: str | bytes | None = None,
    width: int | None = None,
    height: int | None = None,
    font_specs: list[dict[str, str]] | None = None,
    browser=None,
    timeout_ms: int = 30000,
    allow_cairosvg_fallback: bool = True,
    **_: Any,
) -> bytes:
    """Render SVG text to PNG bytes using headless Chromium by default."""
    svg = svg_str if svg_str is not None else svg_text
    if svg is None:
        raise ValueError("svg_str/svg_text is required")
    out_w = int(out_w if out_w is not None else width if width is not None else 1024)
    out_h = int(out_h if out_h is not None else height if height is not None else 1024)
    svg_string = svg.decode("utf-8", "replace") if isinstance(svg, bytes) else str(svg)
    svg_string = _inject_font_css(svg_string, font_specs)
    try:
        return _run_async(
            _render_with_browser(
                svg_string,
                out_w,
                out_h,
                browser=browser,
                remove_background=remove_background,
                timeout_ms=timeout_ms,
            )
        )
    except Exception:
        if not allow_cairosvg_fallback:
            raise
        return _render_with_cairosvg(svg_string, out_w, out_h)


async def render_svg_to_png_bytes_async(*args, **kwargs) -> bytes:
    svg = kwargs.get("svg_str", args[0] if args else kwargs.get("svg_text"))
    if svg is None:
        raise ValueError("svg_str/svg_text is required")
    out_w = int(kwargs.get("out_w") or kwargs.get("width") or (args[1] if len(args) > 1 else 1024))
    out_h = int(kwargs.get("out_h") or kwargs.get("height") or (args[2] if len(args) > 2 else 1024))
    svg_string = svg.decode("utf-8", "replace") if isinstance(svg, bytes) else str(svg)
    svg_string = _inject_font_css(svg_string, kwargs.get("font_specs"))
    try:
        return await _render_with_browser(
            svg_string,
            out_w,
            out_h,
            browser=kwargs.get("browser"),
            remove_background=kwargs.get("remove_background"),
            timeout_ms=int(kwargs.get("timeout_ms") or 30000),
        )
    except Exception:
        if not bool(kwargs.get("allow_cairosvg_fallback", True)):
            raise
        return _render_with_cairosvg(svg_string, out_w, out_h)


def png_bytes_to_rgba(png_bytes: bytes) -> Image.Image:
    with Image.open(BytesIO(png_bytes)) as image:
        return image.convert("RGBA")


def rgba_to_binary_mask(rgba: Image.Image, thr: int = 1) -> Image.Image:
    alpha = rgba.convert("RGBA").getchannel("A")
    return alpha.point(lambda v: 255 if v >= int(thr) else 0).convert("L")


def dilate_mask(mask_l: Image.Image, radius: int) -> Image.Image:
    from PIL import ImageFilter

    if int(radius) <= 0:
        return mask_l.convert("L")
    return mask_l.convert("L").filter(ImageFilter.MaxFilter(int(radius) * 2 + 1))
