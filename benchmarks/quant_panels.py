"""Frozen public data selections for the local quantization screen. See docs/quantization.md."""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import threading
import urllib.request
from xml.etree import ElementTree
from pathlib import Path

VERSION = "openllms-paired/5"
# Original source files only. Do not publish the generated manifests or raw answers.
SOURCES = {
    "finqa": (
        "https://raw.githubusercontent.com/czyssrs/FinQA/0f16e2867befa6840783e58be38c9efb9229d742/dataset/test.json",
        "831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc",
    ),
    "crux": (
        "https://huggingface.co/datasets/cruxeval-org/cruxeval/resolve/b96af0450242eb4da433032b90998f25588a5d0f/test.jsonl",
        "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96",
    ),
    "science": (
        "https://huggingface.co/datasets/m-a-p/SuperGPQA/resolve/4430d4458112c7d4497fdcf94d7cc223313d6acf/SuperGPQA-all.jsonl",
        "28b998e70205ee95e540317b5adc06a06552a3961fb50b153df126b833f7a910",
    ),
    "bbeh": (
        "https://raw.githubusercontent.com/google-deepmind/bbeh/80d12ca916b7158f22293fcf3144f4d3d854d4be/bbeh/mini/data.json",
        "14e77b3d6be68faa008d268abf53b1f8d2420ffdd762504a304dafc3f8d43026",
    ),
}
PANELS = {"screen": (0, 16), "holdout": (16, 80)}
SVG_BRIEFS = {
    "pelican": "A pelican riding a bicycle.",
    "tandem": "Two kiwis riding a tandem bicycle uphill to the right. Two wheels, two saddles, "
              "two cranksets, one connected frame. Both birds' feet touch pedals.",
    "clock": "A station clock at 10:08:30, seen straight on. Draw all 12 numerals, 60 tick marks, "
             "three distinct hands and a brass winding crown. Do not print the digital time.",
    "map": "Draw a transit diagram. Red visits A, B, C, D in order. Blue visits E, B, F, G. "
           "Green visits C, F, H. Each letter appears exactly once. Ring only transfer stations.",
    "cutaway": "Isometric cutaway of a two-storey lighthouse with a continuous spiral stair, "
               "one door at sea level, a keeper on the landing and a lantern casting a beam through fog.",
    "plot": "Plot a grouped bar chart of completed jobs for April, May and June. "
            "North has 8, 3, 6. South has 4, 7, 6. Include a zero baseline, values, "
            "an accurate legend and a callout on the only tie.",
    "knot": "Draw three interlocking rings in a triangular arrangement. Each pair crosses twice. "
            "Alternate over and under at the crossings using clean gaps. Use three distinct colors.",
    "reflection": "A red sailboat with one striped triangular sail and a small flag pointing left, "
                  "its vertically mirrored reflection broken by ripples, and a moon behind the mast.",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def source(name: str, cache: Path):
    if name not in SOURCES:
        raise ValueError(f"Unknown panel source {name!r}")
    url, checksum = SOURCES[name]
    path = cache / checksum
    if path.is_file():
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            path.unlink(missing_ok=True)
            data = b""
    else:
        data = b""
    if not data:
        cache.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.part.{os.getpid()}.{threading.get_ident()}")
        try:
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != checksum:
                raise ValueError(f"Source checksum mismatch for {name} at {path}")
            tmp.write_bytes(data)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if url.endswith("jsonl"):
        return [json.loads(line) for line in data.splitlines() if line.strip()]
    return json.loads(data)


def examples(name: str, data):
    if name == "finqa":
        # One multi-step percentage question per filing. Require agreement between
        # the annotated percentage and program result to within 0.0505 pp.
        seen = set()
        for x in data:
            qa = x["qa"]
            value, label = qa["exe_ans"], qa["answer"].strip()
            filing = x["id"].rsplit("/", 1)[0]
            if (filing in seen or "#" not in qa["program"] or type(value) is not float
                    or re.search("decline|highest|differ|decrease|lost|depreciat|reduce", qa["question"].lower())
                    or not re.fullmatch(r"-?\d+(\.\d+)?%", label)
                    or abs(value - float(label[:-1]) / 100) > 0.000505):
                continue
            seen.add(filing)
            table = [" | ".join(row) for row in x["table"]]
            context = "\n".join(x["pre_text"] + table + x["post_text"])
            yield x["id"], (context + "\n\n" + qa["question"] +
                            "\nGive a signed decimal fraction to five decimal places (12% is 0.12000). "
                            "For change use (new minus old) divided by old."), value
    elif name == "crux":
        for x in data:
            # Only parse the checksum-pinned answer key. Never execute the supplied code.
            answer = ast.literal_eval(x["output"])
            if (len(x["code"]) < 140 or "set(" in x["code"]
                    or type(answer) not in (int, str, list, bool)
                    or json.loads(json.dumps(answer)) != answer):
                continue
            yield x["id"], (x["code"] + "\n\nWhat does f(" + x["input"] +
                            ") return in Python 3? Encode the value as JSON. Quote strings."), answer
    elif name == "science":
        for x in data:
            if x["difficulty"] != "hard" or x["field"] not in {"Physics", "Mechanics"}:
                continue
            choices = dict(zip("ABCDEFGHIJ", x["options"]))
            if len(choices) != 10 or choices.get(x["answer_letter"]) != x["answer"]:
                continue
            opts = "\n".join(f"{k}. {v}" for k, v in choices.items())
            yield x["uuid"], x["question"] + "\n" + opts + "\nGive one letter A-J.", x["answer_letter"]
    elif name == "bbeh":
        for i, x in enumerate(data["examples"]):
            if re.fullmatch(r"-?\d+", str(x["target"])):
                yield str(i), x["input"] + "\nGive one integer.", int(x["target"])


def science_selection(rows):
    # Preserve all unaffected slots, including the historical screen/holdout boundary.
    # These exclusions were made from the questions alone, before running any model.
    excluded = {
        "8c441a1defab44da92772d014eed6124",  # truncated sentence
        "14c53632e26545909ec2b43c0e24cc81",  # missing geometry defining P and alpha
        "e7ed8b4f392140368530a851521d82e0",  # mutually inconsistent trajectory constraints
        "a9aac90193c44b5c87ea3a9058a5d02e",  # reserve with missing question
        "b79bf9d0614f4efa839160f5bd831583",  # incorrect exponent in the speed of light
        "42432d79d0af4c2fa1612e6ca53f2882",  # missing geometry defining lever arms
    }

    def usable(row):
        return row[0] not in excluded and not re.search(r"(?i)\b(?:as shown|figure|diagram)\b", row[1])

    reserve = (r for r in rows[80:] if usable(r))
    selected = [row if usable(row) else next(reserve) for row in rows[:80]]
    # Slot-preserving replacement for provably wrong upstream physics key:
    # 86d96737b48b4892968a6b049b394bfc stores 7e-5 (3+4) instead of 5e-5 (sqrt(3^2+4^2))
    # for perpendicular concentric coils. Replace with verified photoelectric item.
    by_id = {r[0]: r for r in rows[80:]}
    sci_replacements = {
        "86d96737b48b4892968a6b049b394bfc": "833a17ffc4334e8495501d678669aae8",
        # OCR/unit corruption: prompt has '30 em'/'50 em'/'60 ern' and key '760/3 m' (100x off vs cm).
        "dd1e79c55b12477092044e5b18d165d4": "839d24c8b61e4f1dbf8c2c4fb107a4c7",
    }
    return [by_id[sci_replacements[r[0]]] if r[0] in sci_replacements else r for r in selected]


def prepare(panel: str, cache: Path):
    if panel == "svg":
        return [{"id": f"svg/{k}", "area": "svg", "prompt": brief +
                 "\nReturn only one standalone static SVG. Use a 960 by 720 viewBox, "
                 "no external assets, scripts, embedded HTML or animation.", "target": None}
                for k, brief in SVG_BRIEFS.items()]
    start, end = PANELS[panel]
    groups = []
    for name in SOURCES:
        rows = sorted(examples(name, source(name, cache)), key=lambda x: digest([name, x[0]]))
        if name == "science":
            rows = science_selection(rows)
        elif name == "finqa":
            # Replace two garbled/missing-year screen/holdout prompts and two tax-rate
            # items whose upstream program divides by the after-tax figure instead of pretax.
            reserve = {r[0]: r for r in rows[80:]}
            fin_replacements = {
                "AMT/2016/page_125.pdf-2": "AWK/2017/page_148.pdf-2",
                "C/2009/page_197.pdf-1": "JKHY/2017/page_26.pdf-1",
                "DVN/2015/page_79.pdf-3": "GIS/2019/page_68.pdf-2",
                "DVN/2018/page_35.pdf-4": "STT/2007/page_111.pdf-3",
                "FBHS/2017/page_83.pdf-2": "MRO/2013/page_39.pdf-3",
            }
            rows = [reserve[fin_replacements[r[0]]] if r[0] in fin_replacements else r for r in rows[:80]]
        elif name == "bbeh":
            # Preserve family counts and every other slot. In 118 spacing alone
            # triggers the key. In 273 and 309 the flagged letters are correct.
            reserve = {r[0]: r for r in rows[80:]}
            # Five position puzzles use an identical clue for two properties
            # (biking as hobby and sport, Honda as car and motorbike).
            replacements = {"118": "207", "273": "163", "309": "147",
                            "190": "25", "120": "205", "403": "1", "44": "216", "225": "441"}
            rows = [reserve[replacements[r[0]]] if r[0] in replacements else r for r in rows[:80]]
        if len(rows) < end:
            raise ValueError(f"Insufficient {name} items")
        groups.append([{"id": f"{name}/{key}", "area": name, "target": answer,
                        "prompt": prompt + "\nEnd with a single line FINAL: <answer>."}
                       for key, prompt, answer in rows[start:end]])
    return [item for block in zip(*groups, strict=True) for item in block]


def visible_candidate(root, ns):
    """Find at least one plausible drawing primitive outside unreferenced definitions."""
    ids = {e.get("id"): e for e in root.iter() if e.get("id")}
    seen = set()
    pending = [root]
    while pending:
        node = pending.pop()
        if node in seen or not node.tag.startswith(ns):
            continue
        seen.add(node)
        tag = node.tag[len(ns):]
        style = {k.lower(): v for k, v in node.attrib.items()}
        for pair in node.get("style", "").split(";"):
            if ":" in pair:
                key, value = pair.split(":", 1)
                style[key.strip().lower()] = value.strip()

        def style_val(k, default=""):
            return re.sub(r"\s*!important\s*$", "", style.get(k, default), flags=re.I).strip().lower()

        if (style_val("display") == "none" or style_val("visibility") == "hidden"
                or re.fullmatch(r"(?:0+(?:\.0+)?|\.0+)%?", style_val("opacity", "1"))):
            continue
        if tag == "use":
            link = node.get("href") or node.get("{http://www.w3.org/1999/xlink}href", "")
            if link.startswith("#") and link[1:] in ids:
                pending.append(ids[link[1:]])
        elif tag in ("svg", "g", "a", "switch", "symbol"):
            pending.extend(c for c in node if c.tag != ns + "symbol")
        elif tag == "text" and "".join(node.itertext()).strip():
            return True
        elif tag == "path":
            d_attr = style.get("d", "")
            # Detect explicit draw commands OR implicit lineto coordinate pairs after M/m (requires >=4 numbers).
            has_cmd = bool(re.search(r"[lhvcsqta]", d_attr, re.I))
            nums = re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", d_attr)
            if has_cmd or (re.search(r"[m]", d_attr, re.I) and len(nums) >= 4):
                return True
        elif tag in ("polygon", "polyline"):
            pts_toks = re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", node.get("points", ""))
            if len(pts_toks) >= 4:
                return True
        elif tag == "line":
            try:
                x1, x2 = float(node.get("x1", "0")), float(node.get("x2", "0"))
                y1, y2 = float(node.get("y1", "0")), float(node.get("y2", "0"))
                if math.isfinite(x1) and math.isfinite(x2) and math.isfinite(y1) and math.isfinite(y2) and (x1 != x2 or y1 != y2):
                    return True
            except ValueError:
                pass
        elif tag in ("rect", "circle", "ellipse"):
            sizes = {"rect": ("width", "height"), "circle": ("r",), "ellipse": ("rx", "ry")}[tag]
            values = [re.match(r"\+?(?:\d+\.?\d*|\.\d+)", style.get(k, "").strip()) for k in sizes]
            if all(v and float(v[0]) > 0 for v in values):
                return True
    return False


def _normalize_css(css, *, strip_comments=True):
    """Strip CSS comments, unwrap line continuations, and decode CSS hex/char escapes."""
    text = css.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n")
    if strip_comments:
        text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"\\\n", "", text)

    def _decode_hex(match):
        code = int(match.group(1), 16)
        if code == 0 or code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
            return "\ufffd"
        return chr(code)

    text = re.sub(r"\\([0-9a-fA-F]{1,6})[ \t\n]?", _decode_hex, text)
    return re.sub(r"\\(.)", r"\1", text)


_BAD_CSS_RE = re.compile(r"@import|@keyframes|\banimation(?:-name)?\s*:|url\s*\((?!\s*['\"]?#)", re.I)
_SVG_DOC_RE = re.compile(r"<svg\b[\s\S]*?</svg>", re.I)


def extract_svg_markup(answer):
    """Extract a standalone <svg ...>...</svg> block (handles markdown ```svg fences or 1-line intros)."""
    if not isinstance(answer, str):
        return ""
    raw = answer.strip()
    if not raw:
        return ""
    # Reject XML DOCTYPE/ENTITY/stylesheet anywhere in the raw response before slicing.
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b|<\?xml-stylesheet", raw, re.I):
        return ""
    if raw.startswith("<svg") or raw.startswith("<?xml"):
        return raw
    m = _SVG_DOC_RE.search(raw)
    return m.group(0).strip() if m else raw


def svg_status(answer):
    """Structural screen only. A human still has to check visibility and quality."""
    if not isinstance(answer, str):
        return "invalid_svg"
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b|<\?xml-stylesheet", answer, re.I):
        return "invalid_svg"
    extracted = extract_svg_markup(answer)
    if not extracted:
        return "invalid_svg"
    try:
        root = ElementTree.fromstring(extracted)
    except (ElementTree.ParseError, ValueError):
        return "invalid_svg"
    ns = "{http://www.w3.org/2000/svg}"
    if root.tag != ns + "svg":
        return "invalid_svg"
    for node in root.iter():
        if not node.tag.startswith(ns):
            return "invalid_svg"
        tag = node.tag[len(ns):].lower()
        if tag.startswith("animate") or tag in {"script", "set", "foreignobject", "discard"}:
            return "invalid_svg"
        for key, value in node.attrib.items():
            name = key.split("}")[-1].lower()
            if (name.startswith("on") or name in {"src", "data", "http-equiv"}
                    or (name == "href" and not value.strip().startswith("#"))):
                return "invalid_svg"
        css_fields = [v for k, v in node.attrib.items() if k.split("}")[-1].lower() in {"style", "fill", "stroke", "filter", "clip-path", "mask", "marker-start", "marker-mid", "marker-end", "background", "background-image"}]
        if tag == "style":
            css_fields.append("".join(node.itertext()))
        for css in css_fields:
            if (_BAD_CSS_RE.search(css)
                    or _BAD_CSS_RE.search(_normalize_css(css, strip_comments=True))
                    or _BAD_CSS_RE.search(_normalize_css(css, strip_comments=False))):
                return "invalid_svg"
    return "review" if visible_candidate(root, ns) else "invalid_svg"


def grade(item, text):
    """Grade one unambiguous final line. Keep formatting failures visible."""
    area, target = item["area"], item["target"]
    answer = text.strip()
    if not answer:
        return "empty"
    if area == "svg":
        return svg_status(answer)
    lines = answer.splitlines()
    last = lines[-1].strip()
    if len(lines) > 1 and not last.startswith("FINAL:"):
        return "format"
    if sum(line.strip().startswith("FINAL:") for line in lines) > 1:
        return "format"
    answer = last.removeprefix("FINAL:").strip()
    if area == "science":
        if not re.fullmatch("[A-Ja-j]", answer):
            return "format"
        passed = answer.upper() == target
    elif area == "finqa":
        if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", answer, re.ASCII):
            return "format"
        value = float(answer)
        if not math.isfinite(value):
            return "format"
        passed = abs(value - target) <= 0.00001000001
    elif area == "bbeh":
        if not re.fullmatch(r"[+-]?\d{1,50}", answer, re.ASCII):
            return "format"
        passed = int(answer) == target
    elif area == "crux":
        try:
            # Compare canonical JSON to preserve string whitespace and distinguish true from 1.
            passed = digest(json.loads(answer)) == digest(target)
        except (ValueError, RecursionError):
            return "format"
    else:
        raise ValueError(f"Unknown grader {area}")
    return "pass" if passed else "wrong"
