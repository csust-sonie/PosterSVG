from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import List

from fontTools.ttLib import TTFont
from concurrent.futures import ProcessPoolExecutor, as_completed
try:
    from tqdm import tqdm
except ImportError:
    tqdm = lambda x, **kwargs: x

import signal
from pathlib import Path

class TimeoutException(Exception):
    pass

def _timeout_handler(signum, frame):
    raise TimeoutException("解析超时")

def _process_one_font_for_inventory(fp: Path) -> dict:
    # 1. 物理隔离：直接跳过体积大于 30MB 的异常文件
    try:
        if fp.stat().st_size > 30 * 1024 * 1024:
            return {"path": str(fp), "file_name": fp.name, "parse_ok": False, "family": ""}
    except Exception:
        pass

    # 2. 逻辑隔离：设置 8 秒超时炸弹
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(8)

    try:
        meta = read_font_meta(fp)
        inventory_family_name = meta.get("typographic_family") or meta.get("family") or "" if meta else ""
        
        # ⚠️⚠️⚠️【这里是你缺失的核心代码：提取所有别名】⚠️⚠️⚠️
        aliases = set()
        if meta:
            for k in ["family", "typographic_family", "fullname", "postscript"]:
                if meta.get(k):
                    aliases.add(meta[k])
                    
        rec = {
            "path": str(fp),
            "file_name": fp.name,
            "ext": fp.suffix.lower(),
            "sha1": _file_sha1(fp),
            "parse_ok": bool(inventory_family_name),
            "family": inventory_family_name,
            "subfamily": meta.get("subfamily", "") if meta else "",
            "weight": _normalize_inventory_weight(meta.get("weight"), meta.get("subfamily")) if meta else 400,
            "style": _normalize_inventory_style(meta.get("style"), meta.get("subfamily")) if meta else "normal",
            "inventory_family": _normalize_inventory_family(inventory_family_name) if meta else "",
            # ⚠️⚠️⚠️【这里是你缺失的核心代码：把别名存进字典】⚠️⚠️⚠️
            "aliases": list(aliases),  
        }
        return rec
    except TimeoutException:
        print(f"\n[跳过] 字体损坏或解析死循环 (已超时强杀): {fp.name}")
        return {"path": str(fp), "file_name": fp.name, "parse_ok": False, "family": ""}
    except Exception:
        return {"path": str(fp), "file_name": fp.name, "parse_ok": False, "family": ""}
    finally:
        signal.alarm(0)

def scan_font_inventory_parallel(all_fonts: list[Path], max_workers: int = 8) -> list[dict]:
    inventory = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_process_one_font_for_inventory, fp): fp for fp in all_fonts}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Scanning Fonts"):
            try:
                inventory.append(future.result())
            except Exception as e:
                pass
    return inventory

def parse_style_attr(style: str | None) -> dict:
    if not style:
        return {}
    out = {}
    for part in style.split(";"):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip()] = v.strip()
    return out


def get_all_fonts(font_dir: str | Path) -> List[Path]:
    if isinstance(font_dir, str):
        font_dir = Path(font_dir)
    if not font_dir.exists():
        return []
    fonts = []
    for ext in ("*.ttf", "*.otf", "*.woff", "*.woff2", "*.ttc"):
        fonts.extend(list(font_dir.rglob(ext)))
    return fonts


def _pick_name(name_table, name_id, platform_prefer=(3, 1)):
    candidates = []
    for rec in getattr(name_table, "names", []):
        if rec.nameID != name_id:
            continue
        try:
            text = rec.toUnicode()
        except Exception:
            continue
        if text:
            candidates.append((rec.platformID, rec.platEncID, rec.langID, text))

    for pid, eid, _lid, text in candidates:
        if (pid, eid) == platform_prefer:
            return text
    return candidates[0][3] if candidates else None


def _coerce_family_name_candidates(value) -> list[str]:
    if value is None:
        return []
    raw_items = list(value) if isinstance(value, (list, tuple, set)) else [value]

    out = []
    seen = set()
    for item in raw_items:
        if item is None:
            continue
        s = str(item).strip().strip('"').strip("'")
        if not s or s in seen:
            continue
        seen.add(s)
        out.append(s)
    return out


def _contains_cjk_text(s: str) -> bool:
    for ch in str(s):
        o = ord(ch)
        if (
            0x4E00 <= o <= 0x9FFF
            or 0x3400 <= o <= 0x4DBF
            or 0x20000 <= o <= 0x2A6DF
            or 0x2A700 <= o <= 0x2B73F
            or 0x2B740 <= o <= 0x2B81F
            or 0x2B820 <= o <= 0x2CEAF
            or 0xF900 <= o <= 0xFAFF
        ):
            return True
    return False


def _pick_preferred_family_candidate(value, svg_family: str | None = None) -> str | None:
    candidates = _coerce_family_name_candidates(value)
    if not candidates:
        return None

    svg_family = (svg_family or "").strip()
    if svg_family:
        for c in candidates:
            if c == svg_family:
                return c

        norm_svg = _normalize_family_key(svg_family)
        for c in candidates:
            if _normalize_family_key(c) == norm_svg:
                return c

    english = [c for c in candidates if re.search(r"[A-Za-z]", c)]
    if english:
        return english[0]

    non_cjk = [c for c in candidates if not _contains_cjk_text(c)]
    if non_cjk:
        return non_cjk[0]

    return candidates[0]


def choose_match_family(
    svg_family,
    family,
    typographic_family,
    fullname=None,
    postscript=None,
):
    candidates = []

    preferred_typographic = _pick_preferred_family_candidate(typographic_family, svg_family=svg_family)
    if preferred_typographic:
        candidates.append(preferred_typographic)

    preferred_family = _pick_preferred_family_candidate(family, svg_family=svg_family)
    if preferred_family:
        candidates.append(preferred_family)

    seen = set()
    candidates = [c for c in candidates if c and c.strip() and not (c in seen or seen.add(c))]

    svg_family = (svg_family or "").strip()
    if svg_family:
        for c in candidates:
            if c == svg_family:
                return c

        norm_svg = _normalize_family_key(svg_family)
        for c in candidates:
            if _normalize_family_key(c) == norm_svg:
                return c

    if candidates:
        return candidates[0]

    return svg_family or None


def read_font_real_names(font_path: str) -> dict:
    font = TTFont(font_path, lazy=True)
    try:
        name_table = font["name"]
        family = _pick_name(name_table, 1)
        subfamily = _pick_name(name_table, 2)
        fullname = _pick_name(name_table, 4)
        postscript = _pick_name(name_table, 6)
        typo_family = _pick_name(name_table, 16)

        weight = None
        style = "normal"
        try:
            if "OS/2" in font:
                weight = int(font["OS/2"].usWeightClass)
            if "post" in font and getattr(font["post"], "italicAngle", 0) != 0:
                style = "italic"
        except Exception:
            pass

        return {
            "family": family,
            "typographic_family": typo_family,
            "fullname": fullname,
            "postscript": postscript,
            "weight": weight,
            "style": style,
            "subfamily": subfamily,
        }
    finally:
        try:
            font.close()
        except Exception:
            pass


def read_font_meta(font_path: Path | str):
    try:
        return read_font_real_names(str(font_path))
    except Exception as e:
        print(f"[WARN] read_font_meta failed for {font_path}: {e}")
        return None


def _normalize_inventory_family(name: str | None) -> str:
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", str(name))
    s = s.strip().strip("'").strip('"').lower()
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s)
    return s


def _normalize_inventory_weight(weight: int | str | None, subfamily: str | None = None) -> int:
    s = (subfamily or "").strip().lower()
    token_map = [
        (("thin",), 100),
        (("extralight", "extra light", "ultralight", "ultra light"), 200),
        (("light",), 300),
        (("regular", "normal", "book", "roman"), 400),
        (("medium",), 500),
        (("semibold", "semi bold", "demibold", "demi bold"), 600),
        (("bold",), 700),
        (("extrabold", "extra bold", "heavy"), 800),
        (("black",), 900),
    ]
    for tokens, normalized in token_map:
        if any(tok in s for tok in tokens):
            return normalized

    try:
        value = int(float(weight))
    except Exception:
        value = 400

    buckets = [100, 200, 300, 400, 500, 600, 700, 800, 900]
    return min(buckets, key=lambda x: abs(x - value))


def _normalize_inventory_style(style: str | None, subfamily: str | None = None) -> str:
    s = f"{style or ''} {subfamily or ''}".strip().lower()
    if "oblique" in s:
        return "oblique"
    if "italic" in s:
        return "italic"
    return "normal"


def _file_sha1(path: Path) -> str | None:
    try:
        h = hashlib.sha1()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except Exception as e:
        print(f"[WARN] sha1 failed for {path}: {e}")
        return None


_FONT_COPYISH_RE = re.compile(r"(?i)(copy|backup|temp|tmp|final|new|副本|备份|复制)")
_FONT_RANDOM_RE = re.compile(r"(?i)(?:^|[._-])[a-f0-9]{16,}(?:$|[._-])")


def _score_font_inventory_entry(entry: dict) -> tuple:
    path = Path(entry.get("path", ""))
    stem_lower = path.stem.lower()
    ext_rank = {
        ".ttf": 5,
        ".otf": 4,
        ".ttc": 3,
        ".woff2": 2,
        ".woff": 1,
    }.get(path.suffix.lower(), 0)
    parse_ok = 1 if entry.get("parse_ok") else 0
    family_ok = 1 if entry.get("family") else 0
    subfamily_ok = 1 if entry.get("subfamily") else 0
    looks_clean = 0
    if not _FONT_COPYISH_RE.search(stem_lower):
        looks_clean += 1
    if not _FONT_RANDOM_RE.search(stem_lower):
        looks_clean += 1
    style_rank = 1 if entry.get("style") == "normal" else 0
    path_depth = -len(path.parts)
    path_len = -len(str(path))
    return (parse_ok, family_ok, subfamily_ok, looks_clean, ext_rank, style_rank, path_depth, path_len)


def scan_font_inventory(all_fonts: List[Path]) -> list[dict]:
    inventory = []
    for fp in all_fonts:
        meta = read_font_meta(fp)
        inventory_family_name = ""
        if meta:
            inventory_family_name = meta.get("typographic_family") or meta.get("family") or ""
        rec = {
            "path": str(fp),
            "file_name": fp.name,
            "ext": fp.suffix.lower(),
            "sha1": _file_sha1(fp),
            "parse_ok": bool(inventory_family_name),
            "family": "",
            "subfamily": "",
            "weight": 400,
            "style": "normal",
            "inventory_family": "",
        }
        if meta:
            rec["family"] = inventory_family_name
            rec["subfamily"] = meta.get("subfamily", "")
            rec["weight"] = _normalize_inventory_weight(meta.get("weight"), meta.get("subfamily"))
            rec["style"] = _normalize_inventory_style(meta.get("style"), meta.get("subfamily"))
            rec["inventory_family"] = _normalize_inventory_family(inventory_family_name)
        inventory.append(rec)
    return inventory


def _select_best_inventory_entry(entries: list[dict]) -> dict:
    return max(entries, key=lambda x: (_score_font_inventory_entry(x), str(x.get("path", ""))))


def _select_family_face_subset(entries: list[dict], max_keep: int = 3) -> list[dict]:
    if len(entries) <= max_keep:
        return sorted(entries, key=lambda x: (x.get("weight", 400), x.get("style", "normal"), str(x.get("path", ""))))

    remaining = list(entries)
    selected = []
    style_penalty = {"normal": 0, "italic": 1, "oblique": 2}

    for target_weight in (300, 400, 700):
        if not remaining:
            break
        best = min(
            remaining,
            key=lambda x: (
                abs(int(x.get("weight", 400)) - target_weight),
                style_penalty.get(x.get("style", "normal"), 3),
                tuple(-v for v in _score_font_inventory_entry(x)),
                str(x.get("path", "")),
            ),
        )
        selected.append(best)
        remaining.remove(best)

    if len(selected) < max_keep and remaining:
        extras = sorted(
            remaining,
            key=lambda x: (
                style_penalty.get(x.get("style", "normal"), 3),
                tuple(-v for v in _score_font_inventory_entry(x)),
                str(x.get("path", "")),
            ),
        )
        selected.extend(extras[: max_keep - len(selected)])

    return sorted(selected[:max_keep], key=lambda x: (x.get("weight", 400), x.get("style", "normal"), str(x.get("path", ""))))


def dedup_font_inventory(inventory: list[dict]) -> dict:
    by_hash = defaultdict(list)
    for rec in inventory:
        hash_key = rec.get("sha1") or f"path:{rec.get('path')}"
        by_hash[hash_key].append(rec)

    hash_unique = [_select_best_inventory_entry(group) for group in by_hash.values()]

    by_key = defaultdict(list)
    for rec in hash_unique:
        family_key = rec.get("inventory_family", "")
        if not rec.get("parse_ok") or not family_key:
            continue
        key = (family_key, int(rec.get("weight", 400)), rec.get("style", "normal"))
        by_key[key].append(rec)

    face_unique = [_select_best_inventory_entry(group) for group in by_key.values()]

    by_family = defaultdict(list)
    for rec in face_unique:
        by_family[rec["inventory_family"]].append(rec)

    dedup_fonts = []
    for family_key, family_entries in by_family.items():
        canonical_family = _select_best_inventory_entry(family_entries).get("family") or family_entries[0].get("family") or family_key
        for rec in _select_family_face_subset(family_entries, max_keep=3):
            out = dict(rec)
            out["family"] = canonical_family
            dedup_fonts.append(out)

    dedup_fonts.sort(key=lambda x: (x.get("inventory_family", ""), int(x.get("weight", 400)), x.get("style", "normal"), str(x.get("path", ""))))
    return {
        "fonts": dedup_fonts,
        "stats": {
            "scanned": len(inventory),
            "hash_unique": len(hash_unique),
            "family_face_unique": len(face_unique),
            "dedup_selected": len(dedup_fonts),
            "families": len(by_family),
        },
    }


def group_fonts_by_family(font_records):
    families = defaultdict(list)
    for m in font_records:
        families[m["family"]].append(m)
    return families


def build_font_basename_index(font_paths: List[Path]) -> dict[str, list[Path]]:
    index = defaultdict(list)

    def _add(key: str, font_path: Path) -> None:
        key = str(key or "").strip().lower()
        if not key:
            return
        bucket = index[key]
        if font_path not in bucket:
            bucket.append(font_path)

    for font_path in font_paths:
        basename = str(font_path.name or "").strip()
        stem = str(font_path.stem or "").strip()
        if basename:
            _add(basename, font_path)
        if stem:
            _add(stem, font_path)
            _add(_normalize_font_lookup_key(stem), font_path)
    return index


def _normalize_family_key(name: str | None) -> str:
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", str(name)).strip().strip("'").strip('"').lower()
    s = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", s)
    s = re.sub(r"\s+", " ", s)
    return s


_FONT_FAMILY_SUFFIX_RE = re.compile(
    r"(?i)(?:[\s_-]+(?:regular|bold|medium|semibold|demibold|light|extralight|ultralight|thin|black|heavy|"
    r"italic|oblique|normal|book|roman|r|m|b|l|el|ul|sb|db|eb|h))+$"
)

_FAMILY_FOLDED_SUFFIX_RE = re.compile(
    r"(?i)(regular|bold|medium|semibold|demibold|light|extralight|ultralight|thin|black|heavy|"
    r"italic|oblique|normal|book|roman|r|m|b|l|el|ul|sb|db|eb|h)$"
)

_CONTROLLED_FAMILY_ALIASES = {
    "pangmenzhengdao3": ["PangMenZhengDao-3", "PangMenZhengDao"],
    "sourcehansanssc": ["Source Han Sans SC"],
}


def _fold_family_key(name: str | None) -> str:
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", str(name)).lower().strip()
    s = re.sub(r"([a-zA-Z])(\d)", r"\1 \2", s)
    s = re.sub(r"(\d)([a-zA-Z])", r"\1 \2", s)
    s = re.sub(r'["\']', "", s)
    s = _FONT_FAMILY_SUFFIX_RE.sub("", s).strip(" -_")
    s = re.sub(r"[\s\-_]+", "", s)
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", s)
    s = _FAMILY_FOLDED_SUFFIX_RE.sub("", s)
    return s


def _normalize_font_lookup_key(name: str | None) -> str:
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", str(name)).strip().strip("'").strip('"').lower()
    changed = True
    while changed:
        original = s
        s = re.sub(r"\.[a-f0-9]{32}(?=\.|$)", "", s)
        s = re.sub(r"\.[a-f0-9]{24}(?=\.|$)", "", s)
        s = re.sub(r"\.[a-f0-9]{16}(?=\.|$)", "", s)
        s = re.sub(r"\.[a-f0-9]{12}(?=\.|$)", "", s)
        s = re.sub(r"\.[a-f0-9]{8}(?=\.|$)", "", s)
        s = re.sub(r"\.[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}(?=\.|$)", "", s)
        changed = s != original
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", s)
    return s


def _choose_best_family_name(names: list[str], font_families: dict) -> str | None:
    if not names:
        return None
    return min(names, key=lambda name: (-len(font_families.get(name, [])), len(name), name.lower()))


def build_family_matcher(font_families: dict):
    exact_family_map = defaultdict(list)
    folded_family_map = defaultdict(list)
    
    # ⚠️⚠️⚠️【这里是你缺失的核心代码：注意这里的 .items() 和双重循环】⚠️⚠️⚠️
    for fam, faces in font_families.items():
        # 1. 建立主名字的索引
        exact_key = _normalize_family_key(fam)
        folded_key = _fold_family_key(fam)
        if exact_key:
            exact_family_map[exact_key].append(fam)
        if folded_key:
            folded_family_map[folded_key].append(fam)
            
        # 2. ⚠️⚠️⚠️【这里是你缺失的核心代码：读取所有别名并建立倒排索引】⚠️⚠️⚠️
        for face in faces:
            for alias in face.get("aliases", []):
                a_exact = _normalize_family_key(alias)
                a_folded = _fold_family_key(alias)
                if a_exact and fam not in exact_family_map[a_exact]:
                    exact_family_map[a_exact].append(fam)
                if a_folded and fam not in folded_family_map[a_folded]:
                    folded_family_map[a_folded].append(fam)
                    
    return {
        "exact_family_map": exact_family_map,
        "folded_family_map": folded_family_map,
    }

def _resolve_exact_family_from_matcher(fam: str | None, matcher: dict, font_families: dict, kind: str):
    if not fam:
        return None, None

    exact_key = _normalize_family_key(fam)
    exact_names = matcher["exact_family_map"].get(exact_key, [])
    exact_actual = _choose_best_family_name(exact_names, font_families)
    if exact_actual:
        return exact_actual, kind
    return None, None


def _resolve_folded_family_from_matcher(fam: str | None, matcher: dict, font_families: dict, kind: str):
    if not fam:
        return None, None
    folded_key = _fold_family_key(fam)
    folded_names = matcher["folded_family_map"].get(folded_key, [])
    folded_actual = _choose_best_family_name(folded_names, font_families)
    if folded_actual:
        return folded_actual, kind
    return None, None


def _family_base_candidates(name: str | None) -> list[str]:
    if not name:
        return []
    raw = str(name).strip().strip("'").strip('"')
    if not raw:
        return []
    cands = []
    seen = set()

    def add(v: str | None):
        key = _normalize_family_key(v)
        if key and key not in seen:
            seen.add(key)
            cands.append(key)

    add(raw)
    add(raw.replace("-", " "))
    add(raw.replace("_", " "))

    stripped = _FONT_FAMILY_SUFFIX_RE.sub("", raw).strip(" -_")
    if stripped and stripped != raw:
        add(stripped)
        add(stripped.replace("-", " "))
        add(stripped.replace("_", " "))

    return cands


def _lookup_explicit_font_map(fam: str, font_map: dict) -> str | None:
    norm_key = _normalize_family_key(fam)
    folded_key = _fold_family_key(fam)
    return font_map.get(fam) or font_map.get(norm_key) or font_map.get(folded_key)


def _resolve_font_family_request(fam: str, matcher: dict, font_families: dict, font_map: dict):
    actual, kind = _resolve_exact_family_from_matcher(fam, matcher, font_families, "direct")
    if actual:
        return actual, {"kind": kind, "requested": fam, "resolved": actual}

    mapped = _lookup_explicit_font_map(fam, font_map)
    mapped_actual, mapped_kind = _resolve_exact_family_from_matcher(mapped, matcher, font_families, "font_map")
    if mapped_actual:
        return mapped_actual, {"kind": mapped_kind, "requested": fam, "resolved": mapped_actual, "mapped_from": mapped}

    actual, kind = _resolve_folded_family_from_matcher(fam, matcher, font_families, "folded")
    if actual:
        return actual, {"kind": kind, "requested": fam, "resolved": actual}

    if mapped:
        mapped_actual, mapped_kind = _resolve_folded_family_from_matcher(mapped, matcher, font_families, "font_map_folded")
        if mapped_actual:
            return mapped_actual, {"kind": mapped_kind, "requested": fam, "resolved": mapped_actual, "mapped_from": mapped}

    alias_candidates = _CONTROLLED_FAMILY_ALIASES.get(_fold_family_key(fam), [])
    for alias_name in alias_candidates:
        actual, kind = _resolve_exact_family_from_matcher(alias_name, matcher, font_families, "alias")
        if not actual:
            actual, kind = _resolve_folded_family_from_matcher(alias_name, matcher, font_families, "alias_folded")
        if actual:
            return actual, {"kind": kind, "requested": fam, "resolved": actual, "alias_from": alias_name}

    for cand in _family_base_candidates(fam):
        actual = _choose_best_family_name(matcher["exact_family_map"].get(cand, []), font_families)
        if actual:
            return actual, {"kind": "suffix_strip", "requested": fam, "resolved": actual}

        cand_mapped = _lookup_explicit_font_map(cand, font_map)
        mapped_actual, mapped_kind = _resolve_exact_family_from_matcher(cand_mapped, matcher, font_families, "font_map_suffix_strip")
        if not mapped_actual:
            mapped_actual, mapped_kind = _resolve_folded_family_from_matcher(cand_mapped, matcher, font_families, "font_map_suffix_strip_folded")
        if mapped_actual:
            return mapped_actual, {"kind": mapped_kind, "requested": fam, "resolved": mapped_actual, "mapped_from": cand_mapped}

    return None, {"kind": "missing", "requested": fam, "resolved": None}


def normalize_style(v):
    if v is None:
        return "normal"
    s = str(v).strip().lower()
    return "italic" if s in ("italic", "oblique") else "normal"


def _requested_font_style(node) -> str:
    return "italic" if normalize_style(node.get("font-style")) == "italic" else "normal"


def extract_svg_font_families(root) -> list[str]:
    fams = []
    for node in root.xpath(".//*[local-name()='text' or local-name()='tspan']"):
        fam = node.get("font-family")
        if fam:
            fam = fam.strip().strip("'\"")
            if fam:
                fams.append(fam)
    for style in root.xpath(".//*[local-name()='style']"):
        txt = style.text or ""
        if not txt:
            continue
        for m in re.findall(r"font-family\s*:\s*['\"]([^'\"]+)['\"]", txt):
            m = m.strip()
            if m:
                fams.append(m)
    out = []
    seen = set()
    for x in fams:
        k = _normalize_family_key(x)
        if k and k not in seen:
            seen.add(k)
            out.append(x)
    return out


def extract_svg_text_for_font_matching(root) -> str:
    chunks = []
    for node in root.xpath(".//*[local-name()='text' or local-name()='tspan']"):
        txt = "".join(node.itertext())
        if txt and txt.strip():
            chunks.append(txt)
    return "".join(chunks)


def _parse_css_declaration_block(block_text: str) -> dict:
    out = {}
    for part in str(block_text or "").split(";"):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip().lower()] = v.strip()
    return out


def _iter_font_face_blocks(css_text: str):
    txt = css_text or ""
    i = 0
    while i < len(txt):
        match = re.search(r"@font-face\s*\{", txt[i:], flags=re.I)
        if not match:
            break
        brace_start = i + match.end() - 1
        brace_count = 1
        j = brace_start + 1
        while j < len(txt) and brace_count > 0:
            if txt[j] == "{":
                brace_count += 1
            elif txt[j] == "}":
                brace_count -= 1
            j += 1
        if brace_count == 0:
            yield txt[brace_start + 1 : j - 1]
        i = j


def _pick_local_font_face_src_info(src_value: str | None) -> tuple[str | None, str | None]:
    if not src_value:
        return None, None

    for m in re.finditer(r"url\(([^)]+)\)\s*(?:format\(([^)]+)\))?", src_value, flags=re.I):
        raw = m.group(1).strip().strip("'\"")
        if not raw:
            continue
        lower = raw.lower()
        if lower.startswith("data:") or lower.startswith("http:") or lower.startswith("https:"):
            continue
        format_hint = m.group(2).strip().strip("'\"") if m.group(2) else None
        return raw, format_hint
    return None, None


def _parse_font_face_weight(v):
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except Exception:
        return s


def _parse_font_face_style(v: str | None) -> str | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    return s or None


def parse_svg_font_faces(root) -> list[dict]:
    out = []
    for style_node in root.xpath(".//*[local-name()='style']"):
        txt = style_node.text or ""
        if not txt:
            continue
        for block in _iter_font_face_blocks(txt):
            decl = _parse_css_declaration_block(block)
            family_raw = decl.get("font-family")
            family = str(family_raw).strip().strip("'\"") if family_raw else ""
            src_url, format_hint = _pick_local_font_face_src_info(decl.get("src"))
            out.append(
                {
                    "svg_family": family,
                    "src_url": src_url,
                    "font_weight": _parse_font_face_weight(decl.get("font-weight")),
                    "font_style": _parse_font_face_style(decl.get("font-style")),
                    "format_hint": format_hint,
                }
            )
    return out


def _path_suffix_similarity(a: Path, b: Path) -> int:
    a_parts = [p.lower() for p in a.parts]
    b_parts = [p.lower() for p in b.parts]
    score = 0
    ia = len(a_parts) - 1
    ib = len(b_parts) - 1
    while ia >= 0 and ib >= 0 and a_parts[ia] == b_parts[ib]:
            score += 1
            ia -= 1
            ib -= 1
    return score


def resolve_fontface_src_to_path(
    src_url: str,
    svg_path: str,
    basename_index: dict[str, list[Path]],
) -> Path | None:
    if not src_url:
        return None

    src_clean = src_url.split("?", 1)[0].split("#", 1)[0].strip()
    if not src_clean:
        return None

    svg_dir = Path(svg_path).resolve().parent
    direct_path = Path(src_clean)
    if not direct_path.is_absolute():
        direct_path = (svg_dir / direct_path).resolve()
    if direct_path.exists() and direct_path.is_file():
        return direct_path

    basename = Path(src_clean).name
    stem = Path(src_clean).stem
    lookup_keys = []
    for key in (
        str(basename or "").strip().lower(),
        str(stem or "").strip().lower(),
        _normalize_font_lookup_key(stem),
    ):
        if key and key not in lookup_keys:
            lookup_keys.append(key)

    candidates = []
    seen = set()
    for key in lookup_keys:
        for candidate in basename_index.get(key, []):
            cand_key = str(candidate)
            if cand_key in seen:
                continue
            seen.add(cand_key)
            candidates.append(candidate)
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    svg_anchor = svg_dir.resolve()
    ranked = sorted(
        candidates,
        key=lambda p: (-_path_suffix_similarity(p.resolve().parent, svg_anchor), len(str(p)), str(p).lower()),
    )
    return ranked[0]

def resolve_svg_fontface_aliases(
    fontfaces: list[dict],
    svg_path: str,
    basename_index: dict[str, list[Path]],
    font_families: dict | None = None,   # [新增参数]
    family_matcher: dict | None = None,  # [新增参数]
) -> tuple[list[dict], list[dict]]:
    resolved_faces = []
    warnings = []

    for decl in fontfaces:
        svg_family = (decl.get("svg_family") or "").strip()
        src_url = decl.get("src_url")
        
        font_path = None
        resolved_via = None
        if src_url:
            font_path = resolve_fontface_src_to_path(src_url, svg_path, basename_index)
            if font_path is not None:
                resolved_via = "src_lookup"

        # [核心兜底逻辑]：若 src_url 为空或按文件名未找到，查全局字典
        if not font_path and family_matcher and font_families and svg_family:
            actual, _ = _resolve_font_family_request(svg_family, family_matcher, font_families, {})
            if actual and font_families.get(actual):
                best_face = pick_best_face(
                    font_families[actual],
                    decl.get("font_weight"),
                    decl.get("font_style"),
                )
                if best_face and best_face.get("path"):
                    font_path = Path(best_face["path"])
                    resolved_via = "family_fallback"

        if not font_path:
            warnings.append(
                {
                    "svg_family": svg_family,
                    "src_url": src_url,
                    "reason": (
                        "font_src_unresolved_and_family_fallback_missed"
                        if src_url
                        else "font_face_missing_src_and_family_fallback_missed"
                    ),
                }
            )
            continue

        try:
            real_names = read_font_real_names(str(font_path))
        except Exception as e:
            warnings.append({"svg_family": svg_family, "src_url": src_url, "font_path": str(font_path), "reason": "read_real_name_failed", "error": str(e)})
            continue

        family = real_names.get("family")
        typo_family = real_names.get("typographic_family")
        fullname = real_names.get("fullname")
        postscript = real_names.get("postscript")
        match_family = choose_match_family(svg_family=svg_family, family=family, typographic_family=typo_family, fullname=fullname, postscript=postscript)
        
        if not match_family:
            warnings.append({"svg_family": svg_family, "src_url": src_url, "font_path": str(font_path), "reason": "missing_match_family", "font_info": real_names})
            continue

        resolved_faces.append({
            "svg_family": svg_family, "real_family": match_family, "match_family": match_family, "real_fullname": fullname, "real_postscript": postscript,
            "src_url": src_url, "resolved_path": str(font_path), "font_path": str(font_path), "font_weight": decl.get("font_weight"), "font_style": decl.get("font_style"), "format_hint": decl.get("format_hint"), "font_info": real_names, "resolved_via": resolved_via,
        })

    return resolved_faces, warnings


def build_svg_family_alias_map(resolved_faces: list[dict]) -> dict[str, str]:
    alias_map = {}
    for face in resolved_faces:
        svg_family = (face.get("svg_family") or "").strip()
        real_family = (face.get("real_family") or "").strip()
        if svg_family and real_family and svg_family not in alias_map:
            alias_map[svg_family] = real_family
    return alias_map


def rewrite_svg_fontface_declarations_to_real(svg_root, alias_map: dict[str, str]) -> None:
    normalized_map = _normalize_family_remap(alias_map)
    if not normalized_map:
        return
    for style_node in svg_root.xpath(".//*[local-name()='style']"):
        txt = style_node.text or ""
        rewritten = _rewrite_font_family_declarations(txt, normalized_map)
        if rewritten != txt:
            style_node.text = rewritten


def rewrite_svg_font_families_to_real(svg_root, alias_map: dict[str, str]) -> None:
    normalized_map = _normalize_family_remap(alias_map)
    if not normalized_map:
        return

    rewrite_svg_fontface_declarations_to_real(svg_root, alias_map)

    for node in svg_root.xpath(".//*[@font-family]"):
        fam = node.get("font-family")
        rewritten = _rewrite_css_font_family_value(fam, normalized_map)
        if rewritten != fam:
            node.set("font-family", rewritten)

    for node in svg_root.xpath(".//*[@style]"):
        style_attr = node.get("style") or ""
        rewritten = _rewrite_font_family_declarations(style_attr, normalized_map)
        if rewritten != style_attr:
            node.set("style", rewritten)


def collect_render_font_files(resolved_faces: list[dict]) -> list[Path]:
    out = []
    seen = set()
    for face in resolved_faces:
        font_path = face.get("font_path")
        if not font_path:
            continue
        p = Path(font_path)
        sp = str(p)
        if sp not in seen:
            seen.add(sp)
            out.append(p)
    return out


def prepare_fonts_for_svg_render(
    root,
    svg_path: str | Path,
    basename_to_fonts: dict[str, list[Path]] | None = None,
    verbose: bool = False,
    font_families: dict | None = None,
    family_matcher: dict | None = None,
):
    basename_to_fonts = basename_to_fonts or {}
    fontfaces = parse_svg_font_faces(root)
    
    resolved_faces, warnings = resolve_svg_fontface_aliases(
        fontfaces, str(svg_path), basename_to_fonts, font_families, family_matcher
    )
    
    alias_map = build_svg_family_alias_map(resolved_faces)
    
    # 1. 优先只收集通过 @font-face 成功解析到的、属于该 SVG 专用的字体文件
    font_files_set = {str(f) for f in collect_render_font_files(resolved_faces)}
    
    # 2. 【核心修复】只有当 SVG 里用到了某个字体，但根本没写 @font-face，或者彻底解析失败时，才去全局缓存里拿备用字体
    if family_matcher and font_families:
        requested_fams = extract_svg_font_families(root)
        for fam in requested_fams:
            if fam not in alias_map:
                actual, _ = _resolve_font_family_request(fam, family_matcher, font_families, {})
                if actual:
                    alias_map[fam] = actual
                    # 把添加全局字体的逻辑移到这里：只有发生缺失时才注入
                    if actual in font_families:
                        for face in font_families[actual]:
                            font_files_set.add(face["path"])

    if alias_map:
        rewrite_svg_font_families_to_real(root, alias_map)

    font_files = [Path(p) for p in font_files_set]

    return {
        "font_files": font_files,
        "resolved_faces": resolved_faces,
        "alias_map": alias_map,
        "svg_fontface_declarations": fontfaces,
        "svg_fontface_warnings": warnings,
    }

def normalize_weight(v):
    if v is None:
        return 400
    s = str(v).strip().lower()
    mapping = {
        "normal": 400,
        "bold": 700,
        "black": 900,
        "heavy": 900,
        "medium": 500,
        "light": 300,
    }
    if s in mapping:
        return mapping[s]
    try:
        return int(float(s))
    except Exception:
        return 400


def pick_best_face(faces, req_weight, req_style):
    if not faces:
        return None

    req_weight = normalize_weight(req_weight)
    req_style = normalize_style(req_style)

    same_style = [f for f in faces if f.get("style", "normal") == req_style]
    if same_style:
        return min(same_style, key=lambda f: abs(int(f.get("weight", 400)) - req_weight))

    normal_style = [f for f in faces if f.get("style", "normal") == "normal"]
    if normal_style:
        return min(normal_style, key=lambda f: abs(int(f.get("weight", 400)) - req_weight))

    return min(faces, key=lambda f: abs(int(f.get("weight", 400)) - req_weight))


def _remove_font_face_rules_from_style_text(txt: str) -> str:
    if not txt:
        return txt

    cleaned = []
    i = 0
    while i < len(txt):
        match = re.search(r"@font-face\s*\{", txt[i:])
        if not match:
            cleaned.append(txt[i:])
            break

        cleaned.append(txt[i : i + match.start()])

        brace_start = i + match.end() - 1
        brace_count = 1
        j = brace_start + 1
        while j < len(txt) and brace_count > 0:
            if txt[j] == "{":
                brace_count += 1
            elif txt[j] == "}":
                brace_count -= 1
            j += 1
        i = j

    return "".join(cleaned)


_FONT_FAMILY_DECL_RE = re.compile(r"(?i)(font-family\s*:\s*)([^;}{]+)")


def _normalize_family_remap(font_map: dict | None) -> dict[str, str]:
    normalized = {}
    for src, dst in (font_map or {}).items():
        src_key = _normalize_family_key(src)
        dst_name = str(dst).strip().strip("'\"") if dst is not None else ""
        if src_key and dst_name:
            normalized[src_key] = dst_name
    return normalized


def _split_css_font_family_value(value: str) -> list[str]:
    parts = []
    start = 0
    quote = None
    for idx, ch in enumerate(value):
        if quote:
            if ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            continue
        if ch == ",":
            parts.append(value[start:idx])
            start = idx + 1
    parts.append(value[start:])
    return parts


def quote_font_family_for_css(family: str) -> str:
    escaped = str(family).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _rewrite_css_font_family_value(value: str, normalized_map: dict[str, str], default_family: str | None = None, force_all: bool = False) -> str:
    if force_all and default_family:
        return quote_font_family_for_css(default_family)
    if not normalized_map:
        return value

    changed = False
    rewritten = []
    for part in _split_css_font_family_value(value):
        raw = part.strip()
        if not raw:
            rewritten.append(raw)
            continue
        mapped = normalized_map.get(_normalize_family_key(raw))
        if not mapped:
            rewritten.append(raw)
            continue
        changed = True
        rewritten.append(quote_font_family_for_css(mapped))

    return ", ".join(rewritten) if changed else value


def _rewrite_font_family_declarations(txt: str, normalized_map: dict[str, str], default_family: str | None = None, force_all: bool = False) -> str:
    if not txt:
        return txt

    def repl(match):
        prefix = match.group(1)
        value = match.group(2)
        rewritten = _rewrite_css_font_family_value(
            value,
            normalized_map,
            default_family=default_family,
            force_all=force_all,
        )
        return f"{prefix}{rewritten}"

    return _FONT_FAMILY_DECL_RE.sub(repl, txt)


def _extract_inline_font_family(style_attr: str | None) -> str | None:
    if not style_attr:
        return None
    m = re.search(r"(?i)font-family\s*:\s*([^;]+)", style_attr)
    if not m:
        return None
    first = _split_css_font_family_value(m.group(1))[0].strip()
    if not first:
        return None
    return first.strip("'\"")


def apply_font_map_to_render_root(
    root,
    font_map: dict,
    default_family: str | None = None,
    force_all: bool = False,
    font_families: dict | None = None,
    basename_to_fonts: dict[str, list[dict]] | None = None,
):
    normalized_map = _normalize_family_remap(font_map)
    used_font_files = []
    used_font_faces = []
    seen_used_font_files = set()

    for st in root.xpath(".//*[local-name()='style']"):
        txt = _remove_font_face_rules_from_style_text(st.text or "")
        st.text = _rewrite_font_family_declarations(
            txt,
            normalized_map,
            default_family=default_family,
            force_all=force_all,
        )

    for node in root.xpath(".//*[@style]"):
        style_attr = node.get("style") or ""
        rewritten = _rewrite_font_family_declarations(
            style_attr,
            normalized_map,
            default_family=default_family,
            force_all=force_all,
        )
        if rewritten != style_attr:
            node.set("style", rewritten)

    for t in root.xpath(".//*[local-name()='text' or local-name()='tspan']"):
        req_weight = normalize_weight(t.get("font-weight"))
        req_style = _requested_font_style(t)
        final_family = None
        if force_all and default_family:
            t.set("font-family", default_family)
            final_family = default_family
        else:
            fam = t.get("font-family")
            mapped = normalized_map.get(_normalize_family_key(fam)) if fam else None
            if mapped:
                t.set("font-family", mapped)
                final_family = mapped
            elif fam:
                final_family = fam.strip().strip("'\"")
            else:
                final_family = _extract_inline_font_family(t.get("style"))

        if final_family is None and default_family:
            final_family = default_family

        if final_family and font_families and final_family in font_families:
            best_face = pick_best_face(font_families[final_family], req_weight, req_style)
            t.set("font-weight", str(best_face["weight"] if best_face else req_weight))
            if best_face:
                face_path = best_face.get("path")
                if face_path and face_path not in seen_used_font_files:
                    seen_used_font_files.add(face_path)
                    used_font_files.append(face_path)
                if face_path:
                    used_font_faces.append(
                        {
                            "family": final_family,
                            "weight": int(best_face.get("weight", req_weight)),
                            "style": best_face.get("style", req_style),
                            "path": face_path,
                        }
                    )
        elif t.get("font-weight") is None:
            t.set("font-weight", "400")
        t.set("font-style", req_style)

    return {
        "family_map": normalized_map,
        "used_font_files": used_font_files,
        "used_font_faces": used_font_faces,
    }


def get_font_family_name_from_path(font_path: Path) -> str:
    if not font_path:
        return "CustomFont"

    meta = read_font_meta(font_path)
    if meta and meta.get("family"):
        return meta["family"]

    try:
        stem = font_path.stem
        cleaned = stem
        changed = True
        while changed:
            original = cleaned
            cleaned = re.sub(r"\.[a-fA-F0-9]{32}(?=\.)", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{32}$", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{24}(?=\.)", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{24}$", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{22}(?=\.)", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{22}$", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{8}(-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}$", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{16}(?=\.)", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{16}$", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{12}(?=\.)", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{12}$", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{8}(?=\.)", "", cleaned)
            cleaned = re.sub(r"\.[a-fA-F0-9]{8}$", "", cleaned)
            changed = cleaned != original
        cleaned = cleaned.replace("-", " ").replace("_", " ")
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned if cleaned else "CustomFont"
    except Exception:
        return "CustomFont"


__all__ = [
    "apply_font_map_to_render_root",
    "build_font_basename_index",
    "build_family_matcher",
    "build_svg_family_alias_map",
    "choose_match_family",
    "collect_render_font_files",
    "dedup_font_inventory",
    "extract_svg_font_families",
    "extract_svg_text_for_font_matching",
    "get_all_fonts",
    "get_font_family_name_from_path",
    "group_fonts_by_family",
    "normalize_style",
    "normalize_weight",
    "parse_svg_font_faces",
    "pick_best_face",
    "prepare_fonts_for_svg_render",
    "read_font_meta",
    "read_font_real_names",
    "resolve_fontface_src_to_path",
    "resolve_svg_fontface_aliases",
    "rewrite_svg_font_families_to_real",
    "rewrite_svg_fontface_declarations_to_real",
    "scan_font_inventory",
    "scan_font_inventory_parallel",
]
