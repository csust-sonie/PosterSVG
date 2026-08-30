from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

from lxml import etree
from PIL import Image, ImageColor

import font_match


XLINK_NS = "http://www.w3.org/1999/xlink"
HUGE_PARSER = etree.XMLParser(huge_tree=True)

_NUM_UNIT_RE = re.compile(r"^\s*([-+]?\d*\.?\d+)([a-z%]*)\s*$", re.IGNORECASE)
_URL_REF_RE = re.compile(r"^url\(\s*#([^)]+)\s*\)$", re.IGNORECASE)
_XML_DECL_RE = re.compile(r"^\ufeff?\s*<\?xml[^>]*\?>\s*", re.IGNORECASE)
_URL_REF_ANY_RE = re.compile(r"url\(\s*#([^)]+)\s*\)", re.IGNORECASE)
_TEXT_BLOCK_RE = re.compile(r"(<text\b[^>]*>)(.*?)(</text>)", re.IGNORECASE | re.DOTALL)

parse_style_attr = font_match.parse_style_attr
get_all_fonts = font_match.get_all_fonts
build_font_basename_index = font_match.build_font_basename_index
prepare_fonts_for_svg_render = font_match.prepare_fonts_for_svg_render


def read_svg_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def strip_svg_xml_declaration(svg_text: str) -> str:
    return _XML_DECL_RE.sub("", str(svg_text), count=1)


def prune_svg_output_tree(root, *, keep_data_attrs: Iterable[str] = ()):
    keep_data_attrs = {str(x) for x in (keep_data_attrs or ())}

    def _prune(node):
        if not isinstance(getattr(node, "tag", None), str):
            return

        for attr_name in list(node.attrib):
            if str(attr_name).startswith("data-") and attr_name not in keep_data_attrs:
                node.attrib.pop(attr_name, None)

        for child in list(node):
            if not isinstance(getattr(child, "tag", None), str):
                node.remove(child)
                continue
            _prune(child)
            tag_local = qname_local(child).lower()
            has_element_children = any(isinstance(getattr(grand, "tag", None), str) for grand in child)
            has_text = bool((child.text or "").strip())
            if tag_local == "desc":
                node.remove(child)
                continue
            if tag_local in {"g", "defs"} and not has_element_children and not has_text:
                node.remove(child)

    _prune(root)
    return root


def compact_text_tspan_spacing(root):
    for text_node in root.xpath(".//*[local-name()='text']"):
        tspans = [child for child in text_node if qname_local(child) == "tspan"]
        if not tspans:
            continue

        if (text_node.text or "").strip() == "":
            text_node.text = None

        for ts in tspans:
            if (ts.tail or "").strip() == "":
                ts.tail = None
    return root


def _compact_serialized_text_tspans(svg_text: str) -> str:
    def _rewrite(match: re.Match[str]) -> str:
        head, body, tail = match.groups()
        if "<tspan" not in body.lower():
            return match.group(0)
        body = re.sub(r"^\s+", "", body)
        body = re.sub(r"\s+$", "", body)
        body = re.sub(r">\s+(?=<tspan\b)", ">", body, flags=re.IGNORECASE)
        body = re.sub(r"</tspan>\s+<tspan\b", "</tspan><tspan", body, flags=re.IGNORECASE)
        body = re.sub(r"</tspan>\s+$", "</tspan>", body, flags=re.IGNORECASE)
        return f"{head}{body}{tail}"

    return _TEXT_BLOCK_RE.sub(_rewrite, svg_text)


def serialize_svg_root(root, *, pretty_print: bool = True, keep_data_attrs: Iterable[str] = ()) -> str:
    root_copy = etree.fromstring(etree.tostring(root, encoding="utf-8"), parser=HUGE_PARSER)
    prune_svg_output_tree(root_copy, keep_data_attrs=keep_data_attrs)
    compact_text_tspan_spacing(root_copy)
    return _compact_serialized_text_tspans(
        strip_svg_xml_declaration(
            etree.tostring(root_copy, pretty_print=pretty_print, encoding="UTF-8").decode("utf-8")
        )
    )


def write_svg_text(path: str | Path, svg_text: str, *, keep_data_attrs: Iterable[str] = ()) -> None:
    text = strip_svg_xml_declaration(svg_text)
    try:
        root = etree.fromstring(text.encode("utf-8"), parser=HUGE_PARSER)
        text = serialize_svg_root(root, pretty_print=True, keep_data_attrs=keep_data_attrs)
    except Exception:
        pass
    Path(path).write_text(text, encoding="utf-8")


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def save_json_pretty(path: str | Path, obj: Any) -> None:
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def write_jsonl(path: str | Path, records: Iterable[Any]) -> None:
    Path(path).write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in records),
        encoding="utf-8",
    )


def read_png_rgba(path: str | Path) -> Image.Image:
    return Image.open(Path(path)).convert("RGBA")


def write_png(path: str | Path, image: Image.Image) -> None:
    image.save(Path(path))


def parse_px_float(v: str | int | float | None):
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if not s:
        return None
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


def _format_number_f(v: float, nd: int = 0) -> str:
    if v == 0:
        return "0"
    s = f"{float(v):.{int(nd)}f}"
    # 【核心修复】：只有在包含小数点时，才去除尾部的 0
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in {"-0", "+0", ""}:
        return "0"
    return s


def _format_length(v, nd: int = 1) -> str | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return _format_number_f(float(v), nd=nd)

    s = str(v).strip()
    if not s:
        return None
    m = _NUM_UNIT_RE.match(s)
    if not m:
        return s

    num = float(m.group(1))
    unit = (m.group(2) or "").lower()
    num_s = _format_number_f(num, nd=nd)

    if unit and unit != "px":
        return f"{num_s}{unit}"
    return num_s


def qname_local(node) -> str:
    try:
        return etree.QName(node).localname
    except Exception:
        tag = getattr(node, "tag", node)
        tag = str(tag)
        return tag.split("}", 1)[-1]


def is_in_defs(node) -> bool:
    for anc in node.iterancestors():
        if qname_local(anc) == "defs":
            return True
    return False


def get_href(node) -> str | None:
    return node.get("href") or node.get(f"{{{XLINK_NS}}}href")


def dedupe_svg_ids_inplace(root) -> dict[str, int]:
    id_counts: dict[str, int] = {}
    current_ids: dict[str, str] = {}
    renamed = 0

    def _rewrite_ref_value(value: str) -> str:
        if not value:
            return value

        def _replace_url_ref(match: re.Match[str]) -> str:
            raw_id = (match.group(1) or "").strip()
            mapped_id = current_ids.get(raw_id)
            if not mapped_id:
                return match.group(0)
            return f"url(#{mapped_id})"

        out = _URL_REF_ANY_RE.sub(_replace_url_ref, value)
        if out.startswith("#"):
            raw_id = out[1:].strip()
            mapped_id = current_ids.get(raw_id)
            if mapped_id:
                out = f"#{mapped_id}"
        return out

    for node in root.iter():
        if not isinstance(getattr(node, "tag", None), str):
            continue

        node_id = str(node.get("id") or "").strip()
        if node_id:
            count = id_counts.get(node_id, 0) + 1
            id_counts[node_id] = count
            if count == 1:
                current_ids[node_id] = node_id
            else:
                new_id = f"{node_id}__dup{count}"
                while new_id in current_ids.values():
                    count += 1
                    id_counts[node_id] = count
                    new_id = f"{node_id}__dup{count}"
                node.set("id", new_id)
                current_ids[node_id] = new_id
                current_ids[new_id] = new_id
                renamed += 1

        for attr_name in list(node.attrib.keys()):
            value = node.attrib.get(attr_name)
            if not isinstance(value, str) or not value:
                continue
            rewritten = _rewrite_ref_value(value)
            if rewritten != value:
                node.set(attr_name, rewritten)

        if qname_local(node).lower() == "style" and node.text:
            rewritten_text = _rewrite_ref_value(node.text)
            if rewritten_text != node.text:
                node.text = rewritten_text

    duplicate_roots = sum(1 for count in id_counts.values() if count > 1)
    return {
        "num_ids_renamed": renamed,
        "num_duplicate_id_roots": duplicate_roots,
    }


def _parse_color_to_rgba(color: str | None) -> tuple[int, int, int, int] | None:
    if color is None:
        return None
    s = str(color).strip()
    if not s or s.lower() in {"none", "transparent", "currentcolor", "inherit"}:
        return None
    try:
        rgba = ImageColor.getcolor(s, "RGBA")
    except Exception:
        return None
    return int(rgba[0]), int(rgba[1]), int(rgba[2]), int(rgba[3])


def _rgba_to_hex(rgb: tuple[int, int, int] | tuple[int, int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _parse_stop_opacity(node) -> float:
    style = parse_style_attr(node.get("style"))
    raw = node.get("stop-opacity")
    if raw is None:
        raw = style.get("stop-opacity")
    if raw is None:
        return 1.0
    s = str(raw).strip()
    try:
        if s.endswith("%"):
            return max(0.0, min(1.0, float(s[:-1]) / 100.0))
        return max(0.0, min(1.0, float(s)))
    except Exception:
        return 1.0


def _find_node_by_id(root, node_id: str):
    if root is None or not node_id:
        return None
    try:
        res = root.xpath(f".//*[@id='{node_id}']")
        return res[0] if res else None
    except Exception:
        return None


def _pattern_descendant_color(root, node, visited: set[str]) -> str | None:
    for child in node.iterdescendants():
        style = parse_style_attr(child.get("style"))
        for key in ("fill", "stroke"):
            raw = child.get(key)
            if raw is None:
                raw = style.get(key)
            solid = resolve_paint_to_solid(root, raw, visited=visited)
            if solid and solid.lower() not in {"none", "transparent"}:
                return solid
    return None


def _gradient_stop_color(root, node, visited: set[str]) -> str | None:
    stops = node.xpath(".//*[local-name()='stop']")
    rgba_samples = []
    for stop in stops:
        style = parse_style_attr(stop.get("style"))
        raw = stop.get("stop-color")
        if raw is None:
            raw = style.get("stop-color")
        rgba = _parse_color_to_rgba(raw)
        if rgba is None:
            continue
        op = _parse_stop_opacity(stop)
        rgba_samples.append((rgba, op))

    if not rgba_samples:
        href = get_href(node)
        if href and href.startswith("#"):
            ref_id = href[1:]
            if ref_id in visited:
                return None
            visited.add(ref_id)
            ref_node = _find_node_by_id(root, ref_id)
            if ref_node is not None:
                return _paint_server_to_solid(root, ref_node, visited)
        return None

    total_w = sum(max(0.001, op) for _, op in rgba_samples)
    r = sum(rgba[0] * max(0.001, op) for rgba, op in rgba_samples) / total_w
    g = sum(rgba[1] * max(0.001, op) for rgba, op in rgba_samples) / total_w
    b = sum(rgba[2] * max(0.001, op) for rgba, op in rgba_samples) / total_w
    return _rgba_to_hex((round(r), round(g), round(b)))


def _paint_server_to_solid(root, node, visited: set[str]) -> str | None:
    tag = qname_local(node).lower()
    if tag in {"lineargradient", "radialgradient"}:
        return _gradient_stop_color(root, node, visited)
    if tag == "pattern":
        return _pattern_descendant_color(root, node, visited)
    style = parse_style_attr(node.get("style"))
    for key in ("fill", "stroke"):
        raw = node.get(key)
        if raw is None:
            raw = style.get(key)
        solid = resolve_paint_to_solid(root, raw, visited=visited)
        if solid and solid.lower() not in {"none", "transparent"}:
            return solid
    return None


def resolve_paint_to_solid(root, paint: str | None, *, fallback: str | None = "#808080", visited=None) -> str | None:
    if paint is None:
        return None
    s = str(paint).strip()
    if not s:
        return None
    m = _URL_REF_RE.match(s)
    if not m:
        return s

    node_id = m.group(1).strip()
    visited_ids = set(visited or ())
    if not node_id or node_id in visited_ids:
        return fallback
    visited_ids.add(node_id)

    ref_node = _find_node_by_id(root, node_id)
    if ref_node is None:
        return fallback

    solid = _paint_server_to_solid(root, ref_node, visited_ids)
    return solid or fallback


__all__ = [
    "HUGE_PARSER",
    "XLINK_NS",
    "_format_length",
    "_format_number_f",
    "build_font_basename_index",
    "dedupe_svg_ids_inplace",
    "font_match",
    "get_all_fonts",
    "get_href",
    "is_in_defs",
    "parse_px_float",
    "parse_style_attr",
    "prepare_fonts_for_svg_render",
    "qname_local",
    "read_json",
    "read_png_rgba",
    "read_svg_text",
    "resolve_paint_to_solid",
    "save_json_pretty",
    "write_json",
    "write_jsonl",
    "write_png",
    "write_svg_text",
]
