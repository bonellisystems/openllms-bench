"""Offline side-by-side SVG review. Keep all model content in an image context."""
from __future__ import annotations

import base64
import html
import secrets
from pathlib import Path


def figure(result, row, side, role):
    if row["status"] == "review":
        try:
            from quant_panels import extract_svg_markup
        except ImportError:
            from benchmarks.quant_panels import extract_svg_markup
        markup = extract_svg_markup(row["answer"]) or row["answer"].strip()
        data = base64.b64encode(markup.encode()).decode("ascii")
        picture = f'<img src="data:image/svg+xml;base64,{data}" alt="Invalid SVG">'
    else:
        picture = f'<strong>{html.escape(row["status"])}</strong>'
    cost = f'{row["output"]:,} tokens' if row.get("output") is not None else "tokens unknown"
    label = f'{role} · {result["pack"]} · {cost} · {row["seconds"]:.1f}s'
    return (f'<figure data-role="{role}"><div>{picture}</div><figcaption>{side}'
            f'<small hidden>{html.escape(label)}</small></figcaption></figure>')


def gallery(ref, cand, path: Path):
    sections = []
    for i, item in enumerate(ref["items"]):
        pair = [(ref, "Reference"), (cand, "Candidate")]
        if secrets.randbelow(2):
            pair.reverse()
        images = "".join(figure(run, run["rows"][i], side, role)
                         for (run, role), side in zip(pair, "AB"))
        brief = html.escape(item["prompt"].splitlines()[0])
        options = "".join(
            f'<label><input type="radio" name="v{i}" value="{v}"><span>{v}</span></label>'
            for v in ("A", "Tie", "B", "Both failed")
        )
        sections.append(f'<section><h2><b>{i+1:02d}</b> {brief}</h2><div class="pair">{images}</div>'
                        f'<fieldset aria-label="Pick for scene {i+1}">{options}</fieldset></section>')
    page = Path(__file__).with_name("quant_gallery.html").read_text("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        out.write(page.replace("<!-- pairs -->", "\n".join(sections)))
