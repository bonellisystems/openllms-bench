"""Offline dashboard with image-only visual previews and aggregate text scores."""
import base64
from html import escape

STYLE = """
body{margin:0;background:#eff2f6;color:#17274a;font:16px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main,header{width:min(95%,1350px);margin:auto}
nav{background:#17274a;color:white;padding:26px 0}
h1,h2{letter-spacing:-.025em;margin:0} h2{margin:1.6em 0 .5em}
header p{margin:6px 0 0;color:#c6d6ec} section{overflow:auto;background:white;border-radius:9px}
table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}
th,td{padding:11px 14px;border-bottom:1px solid #e1e8ef;text-align:right}
th{font-size:14px;color:#52617a}th:first-child,td:first-child{text-align:left}
td:first-child{max-width:300px;white-space:normal;overflow-wrap:anywhere}
tr:last-child td{border:0}tr:hover{background:#f6fbff} strong{color:#14665e}
small{display:block;color:#52617a}a{color:#175a9a}p{max-width:90ch}
meter{width:96px;vertical-align:middle;accent-color:#147568;margin-right:10px}
.loss{color:#a13c25}.gain{color:#086653}
details{margin:1em 0} summary{cursor:pointer}footer{margin:2em auto}
.parts{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:18px}
figure{background:#fff;padding:10px;border-radius:8px;margin:0;width:min(340px,100%);box-sizing:border-box}
img{width:100%;height:216px;object-fit:contain}figcaption{font-weight:600;overflow-wrap:anywhere}
"""


def num(value):
    return "—" if value is None else f"{value:,.2f}" if isinstance(value, float) else f"{value:,}"


def table(headings, rows):
    headers = "".join(f"<th>{h}</th>" for h in headings)
    body = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row) + "</tr>" for row in rows)
    return f"<section><table><thead><tr>{headers}</tr></thead><tbody>{body}</tbody></table></section>"


def preview(data, title, caption):
    picture = f'<img loading="lazy" src="data:image/svg+xml;base64,{escape(data)}" alt="Invalid drawing">' if data else ""
    return f"<figure>{picture}<figcaption>{title}</figcaption><small>{caption}</small></figure>"


def drawings(runs, labels):
    if runs[0]["panel"] in ("svg", "svg-load"):
        if len(runs) > 1:
            return ""
        try:
            from quant_panels import extract_svg_markup
        except ImportError:
            from benchmarks.quant_panels import extract_svg_markup
        items = []
        for row in runs[0]["rows"]:
            markup = extract_svg_markup(row["answer"]) if row["status"] == "review" else ""
            data = base64.b64encode(markup.encode()).decode() if markup else None
            items.append(preview(data, escape(row["id"]), escape(row["status"])))
        return '<div class="parts">' + "".join(items) + "</div>"
    parts = ['<details open><summary>Geometry · target and generated parts</summary>']
    for sample in zip(*(run["rows"] for run in runs), strict=True):
        ref = sample[0]
        base_val = ref.get("baseline")
        base_txt = f"Original IoU {base_val:.3f}" if isinstance(base_val, (int, float)) else "Original IoU —"
        parts.append(f'<p>{escape(ref.get("instruction", ""))}</p><div class="parts">')
        parts.append(preview(ref.get("target_svg"), "Target", base_txt))
        for row, name in zip(sample, labels, strict=True):
            iou_val = row.get("iou")
            imp_val = row.get("improvement")
            iou_txt = f"{iou_val:.3f}" if isinstance(iou_val, (int, float)) else "—"
            imp_txt = f"{imp_val:.1%}" if isinstance(imp_val, (int, float)) else "—"
            caption = f'{escape(row["status"])} · IoU {iou_txt} · improvement {imp_txt}'
            parts.append(preview(row.get("predicted_svg"), name, caption))
        parts.append("</div>")
    return "".join(parts) + "</details>"


def render(batches, diffs, cross, path):
    title = "System comparison" if cross else "Matched runs" if diffs else "Model results"
    first = next(iter(batches[0].values()))
    if first["config"]["smoke"]:
        title = "Smoke test · pipeline checks only"
    if first["panel"] == "svg-load":
        title = "Visual load comparison" if not cross else "Visual load · different systems"
    html = ['<!doctype html><html lang="en"><meta charset="utf-8">',
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; img-src data:; '
            'style-src \'unsafe-inline\'; base-uri \'none\'; form-action \'none\'">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            f'<title>OpenLLMs · {title}</title><style>{STYLE}</style>',
            f'<nav><header><h1>OpenLLMs · {title}</h1>',
            '<p>Quality, delivery time and output volume on identical prompts</p></header></nav><main>']
    labels = []
    for i, batch in enumerate(batches):
        run = next(iter(batch.values()))
        config = run["config"]
        label = f"{i+1} · {escape(run['pack'])}"
        labels.append(label)
        html.append(f"<p><b>{label}</b> · {escape(run['model'])}<small>"
                    f"{escape(config['machine'])} · {escape(config['engine'])} · "
                    f"{escape(config['base_revision'])} · {escape(config['settings'])}</small></p>")
    for panel in batches[0]:
        runs = [b[panel] for b in batches]
        n = len(runs[0]["rows"])
        config = runs[0]["config"]
        req = config["request"]
        concurrency = "See batch sizes below" if panel == "svg-load" else f"Concurrency cap {int(config['concurrency'])}"
        tasks = f"{n} fixed briefs · timings and usage for all streams" if panel == "svg-load" else f"{n} tasks"
        max_tok = req.get("max_tokens") if req.get("max_tokens") is not None else req.get("max_completion_tokens")
        max_tok_txt = f"{int(max_tok):,}" if isinstance(max_tok, int) and not isinstance(max_tok, bool) else "default"
        temp_val = req.get("temperature")
        temp_txt = f"{float(temp_val)}" if isinstance(temp_val, (int, float)) and not isinstance(temp_val, bool) else "default"
        top_p_val = req.get("top_p")
        top_p_txt = f"{float(top_p_val)}" if isinstance(top_p_val, (int, float)) and not isinstance(top_p_val, bool) else "default"
        html.append(f"<h2>{escape(panel)} · {tasks}</h2><p>{concurrency} · "
                    f"{max_tok_txt} tokens per request · {escape(str(req.get('reasoning_effort','default')))}"
                    f" effort · temperature {temp_txt} · top p {top_p_txt} · "
                    f"{int(config['timeout_s'])}s limit</p>")
        if "judge" in runs[0]:
            judge = runs[0]["judge"]
            html.append(f'<p>Judge {escape(judge["model"])} · {escape(judge["revision"])}</p>')
        if any(r["summary"]["budget_misses"] for r in runs):
            html.append('<p class="loss">Some attempts hit a limit. The pass rate includes these misses. '
                        'Inspect the failure counts before attributing differences to the weights.</p>')
        if panel.startswith("omniscience") and "judge" in runs[0] and any(
                "net_pct" not in r["summary"] for r in runs):
            html.append('<p>Net score withheld where some attempts have no judge label.</p>')
        rows = []
        for i, result in enumerate(runs):
            m = result["summary"]
            score = "Awaiting review"
            if "pass_pct" in m:
                score = (f'<meter min="0" max="100" value="{m["pass_pct"]}"></meter>'
                         f'<b>{m["solved"]}/{n}</b> · {m["pass_pct"]:.2f}%')
                for metric, name in (("strict_pct", "strict"), ("mean_ratio_pct", "magnitude ratio"),
                                     ("net_pct", "net"), ("hallucination_pct", "hallucination"),
                                     ("non_hallucination_pct", "non-hallucination"),
                                     ("verifier_pass_pct", "SQL checks"),
                                     ("mean_improvement_pct", "mean normalized IoU")):
                    if metric in m:
                        score += f"<small>{m[metric]:.2f}% {name}</small>"
            grading = num(result["grade_s"] + result.get("judge_wall_s", 0))
            rows.append([labels[i], score, num(m["wall_s"]), num(m["p95_s"]), num(m.get("solved_per_hour")),
                         num(m["output_tokens"]), num(m.get("output_per_solve")), grading])
        html.append(table(["Pack", "Pass", "Wall s", "p95 s", "Solved/h", "Output tokens", "Tokens/solve", "Grading s"], rows))
        for i, run in enumerate(runs):
            stats = run["summary"]["outcomes"]
            html.append(f'<small>{i+1} · ' + " · ".join(f"{escape(k)} {v}" for k, v in sorted(stats.items())) + "</small>")
        if panel == "svg-load":
            html.append("<p>The eight fixed briefs above share a batch with color variants. "
                        "The following measures cover every stream. Peak is client-side overlap. "
                        "A timing pass still needs visual review.</p>")
            loads = []
            for i, run in enumerate(runs):
                m = run["summary"]["load"]
                loads.append([labels[i], m["streams"], m["peak_client_requests"], m["incomplete"],
                              num(m["batch_output_tokens"]), num(m["p95_ttft_s"]),
                              num(m.get("mean_stream_tps")), num(m["per_stream_wall_tps"]),
                              "Pass" if m["slo_pass"] else "Fail"])
            html.append(table(["Pack", "Requested", "Peak", "Incomplete", "Batch tokens", "p95 TTFT s",
                               "Stream tok/s", "Batch tok/s/stream", "SLO"], loads))
        if panel in ("svg", "svg-load"):
            for i in range(1, len(runs)):
                html.append(f'<p><a href="blind-{i}.html">Review eight drawing pairs · 1 vs {i+1}</a></p>')
        if panel in ("codeedit", "svg", "svg-load"):
            html.append(drawings(runs, labels))
        comparison = []
        for i, diff in enumerate(diffs, 1):
            d = diff[panel]
            if d.get("state") == "clustered":
                html.append(f'<p>{i+1} vs 1 · Pass {d["delta_pp"]:+.2f} pp · '
                            f'Magnitude ratio {d["mean_ratio_delta_pp"]:+.2f} pp. '
                            'Several questions share a part. Paired significance tests withheld.</p>')
            if "overall" not in d:
                continue
            p, shared = d["overall"], d["both_solved"]
            delta = f'{p["delta_pp"]:+.2f} pp'
            if "delta_ci95_pp" in p:
                ci = p["delta_ci95_pp"]
                delta += f'<small>95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]</small>'
            if p.get("floor_saturated"):
                delta += '<small class="loss">Ref floor (0 solved)</small>'
            for field, label in (("net_delta_pp", "Net"), ("hallucination_delta_pp", "Hallucination"),
                                 ("verifier_pass_delta_pp", "SQL checks"), ("strict_delta_pp", "Strict"),
                                 ("mean_ratio_delta_pp", "Magnitude ratio"),
                                 ("mean_improvement_delta_pp", "Normalized IoU")):
                if field in d:
                    delta += f'<small>{label} {d[field]:+.2f} pp</small>'
            comparison.append([f"{i+1} vs 1", delta, f'<span class="gain">{p["gains"]}</span>',
                               f'<span class="loss">{p["losses"]}</span>', p["both_pass"], f'{p["exact_mcnemar_p"]:.4g}',
                               f'{p["holm_p"]:.4g}',
                               f'{p["loss_rate_upper95_pct_iid"]:.2f}%', num(shared["reference"]["output_tokens"]),
                               num(shared["candidate"]["output_tokens"]),
                               num(shared["reference"]["median_s"]), num(shared["candidate"]["median_s"])])
        if comparison:
            html.append(table(["Pair", "Pass delta", "Gained", "Lost", "Both", "Exact p", "Holm p", "Loss upper 95%",
                               "Shared output 1", "Shared output other", "Shared med s 1", "Shared med s other"],
                              comparison))
        if len(set(runs[0]["areas"])) > 1:
            groups = []
            for group in sorted(set(runs[0]["areas"])):
                row = [escape(group)]
                for run in runs:
                    sample = [r for r, area in zip(run["rows"], run["areas"]) if area == group]
                    row.append(f"{sum(r['status']=='pass' for r in sample)}/{len(sample)}"
                               if run["summary"]["state"] == "scored" else "Review")
                groups.append(row)
            html.append("<details open><summary>Results by area</summary>" +
                        table(["Area", *labels], groups) + "</details>")
    html.append("<footer>Wall time excludes offline grading and agent verification (reported in Grading s). "
                "A dash means unavailable. Shared output covers mutual solves. The loss bound assumes independent "
                "tasks. Holm adjusts the overall pass tests in this report. Per-area tests are exploratory. "
                "<a href='comparison.json'>Download paired details</a></footer></main></html>")
    path.write_text("\n".join(html), encoding="utf-8")
