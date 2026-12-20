# Comparing quantized packs on OpenLLMs

Use this when choosing between packs of the **same checkpoint**. Start with the screen, confirm a shortlist on new prompts, then spend the expensive agent and visual runs on the shortlist. The [45-entry benchmark crosswalk](open-evaluations.md) lists public sources, private splits and grading requirements.

## The first experiment

Use fresh `openllms-paired/5` manifests and run files. Version 5 preserves the 64/256 split, replaces the OCR/unit-corrupted holdout SuperGPQA physics item `dd1e79c55b12477092044e5b18d165d4` with `839d24c8b61e4f1dbf8c2c4fb107a4c7`, blocks non-SVG XML namespaces and CSS hex-escape/comment bypasses in `svg_status()`, handles case-insensitive `!important` style hiding in `visible_candidate()`, enforces `re.ASCII` and finite float checks in `finqa`/`bbeh`, and retains Bonett–Price paired 95% confidence intervals, conditional loss rate (`losses / reference_passes`), floor-saturation flags, overflow-safe binomial upper bounds, and conservative nearest-rank percentiles. The runner checks saved timings and answers against a checksum and rejects a comparison of a run with its own copy.

Start on **one machine that fits both packs**, using one server build. For Qwen, first compare a single stock-depth reference against one candidate on a Spark or the Mac. For DeepSeek, keep the 1214 revision fixed on the four Sparks or the Mac. Establish reference-versus-reference variability first. Repeat the reference after testing the candidate to catch drift. When machines or engines change, label the result as a system comparison.

| Stage | What to run per pack | Question answered |
|---|---|---|
| 0 · setup | Existing [tool audit](../benchmarks/tool_audit.py), a short fixed-prefix logit check where available and the same warm-up | Is the server honoring the requested template, sampling, tools and token accounting? |
| 1 · screen | 64 paired items, thinking off, c=8, 1,024 output tokens each | Are there large regressions or obvious format, time or token problems? |
| 2 · confirm | 256 disjoint items, same conditions. Run a second matched pair at production effort if that is how you serve. | Does the effect hold up on fresh items and the way the machine is used? |
| 3 · application | A fixed set of IFBench, LiveCodeBench, stateful tools and scientific computing tasks below | Can the pack do real work within budget? |
| 4 · load and visuals | Fixed c=1 and c=8, then the shared SLO limit, then each pack's own limit | How many acceptable results can this deployment actually deliver? |

For stages 1–3, blind SVG voting and rendered CAD comparisons, use the [Mac Studio workflow](mac-studio.md). The lightweight runner below supports stages 1–2 and the drawings with HTTPX alone. The counts, caps and decision margins are suggested starting values. Keep pilot, confirmation, production and saturation results separate.

### Prepare once

From the repo root on Linux or macOS, use the existing Python 3.12 environment. The new runner needs only HTTPX from [requirements.txt](../requirements.txt) beyond the standard library. For a lightweight environment, run `uv venv --python 3.12 .venv-quant` then `uv pip install --python .venv-quant/bin/python 'httpx>=0.27'` and use that interpreter below.

```bash
PY=.venv/bin/python
Q=benchmarks/quant_compare.py
D=results/quant
"$PY" "$Q" prepare screen  --out "$D/screen.json"
"$PY" "$Q" prepare holdout --out "$D/holdout.json"
"$PY" "$Q" prepare svg     --out "$D/svg.json"
```

The first text preparation downloads about 40 MB of revision-pinned data and verifies file hashes. The generator also checks a fixed digest covering the full ordered panel, prompts and answers. Subsequent preparation uses the local cache. Copy the manifests to the benchmark client for fully offline inference. Keep them, raw answers and judge logs under ignored `results/`. Only the prompt is sent to the server.

### Measure a pair

The example uses Bash. Replace the stack identifiers with actual revisions and settings, and set `OPENLLMS_API_KEY` only if the local endpoint requires it. Keep tokens and secrets out of labels. Use a fresh directory or filenames for each repeat. The runner refuses overwrites.

```bash
URL=http://127.0.0.1:8080/v1
STACK=(--machine spark4 --engine 'engine@build-sha' --base-revision 'model@weights-sha'
       --settings 'template@sha tokenizer@sha KV=fp16 routing=exact DP=1 MTP=off prefix=off')
MODE=(--concurrency 8 --effort off --temperature 0 --top-p 1 --timeout 120)

# Load the reference, verify the served model and warm up on unrelated prompts.
"$PY" "$Q" run "$D/screen.json" --url "$URL" --model reference-served-id \
  --pack 'native@hash' "${STACK[@]}" "${MODE[@]}" --max-tokens 1024 --out "$D/ref.json"

# Load the candidate and repeat the same warm-up.
"$PY" "$Q" run "$D/screen.json" --url "$URL" --model candidate-served-id \
  --pack 'quant@hash' "${STACK[@]}" "${MODE[@]}" --max-tokens 1024 --out "$D/quant.json"

"$PY" "$Q" compare "$D/ref.json" "$D/quant.json" --out "$D/paired.json"
```

Use `holdout.json` and new output names for the independent confirmation. Keep its answers and prompts out of tuning. If a pack cannot fit on the same hardware as its reference, compare on a larger machine first. Report speed on the intended deployment separately.

- Put the format, measured bits per weight, quantizer revision, calibration set, skipped tensors and file hash in the pack record. Log resident memory, swap, power/thermal state and engine flags alongside the run. Treat weight quantization, KV precision, routing and test-time scaling as separate experimental factors. Test the interaction only after testing each alone.
- The controlled fields are **operator declarations**. The runner checks their equality, the exact panel and response scores. It cannot inspect server internals. Verify a real request in the server log. `--effort off` sends both `reasoning_effort=none` and `enable_thinking=false` inside chat template options. `low` requests thinking. `default` omits both controls for servers configured at launch.
- The screen requests at most 65,536 completion tokens per pack. At a measured 400 aggregate output tok/s that is about 164 seconds of decode at the cap, plus prefill, scheduling and tail latency. This is a planning example. Measure the actual wall. For low effort, pilot the cap and timeout on **both** systems, freeze them, then start fresh. A cap that mostly measures truncated reasoning cannot answer the intelligence question.
- Each run is a bounded, nonstreaming pool with one request per item and no retry. Wall time measures the whole batch, including the slowest request. Latency starts at dispatch. Use [bench_concurrency.py](../benchmarks/bench_concurrency.py) for streaming TTFT. Do not add concurrent request durations together. A timed-out client may leave server work running. Drain the queue before the next run.

## What the pilot measures

These are **custom subsets** with short answers. None produces its upstream leaderboard score. The design tests different failure modes without an LLM judge, code execution or Docker. Each area gets 16 screen and 64 confirmation items. Stable hash order within sources, interleaved across areas. The [source filters and graders](../benchmarks/quant_panels.py) are versioned.

| Area | Source and selection | Local check |
|---|---|---|
| Financial tables | [FinQA](https://github.com/czyssrs/FinQA), multi-step percentages with program/label agreement, one per filing, some ambiguous sign wording excluded | Signed decimal fraction, absolute tolerance 0.00001 against the executable key. Inspect source ambiguity on flips. |
| Code tracing | [CRUXEval](https://huggingface.co/datasets/cruxeval-org/cruxeval), longer Python functions with JSON-compatible results | Predict output as a JSON value. Preserve types and whitespace inside strings. No generated program runs. This tests tracing only. |
| Science | [SuperGPQA](https://huggingface.co/datasets/m-a-p/SuperGPQA), hard physics and mechanics with ten options | Single letter and fixed option order. This tests selection, with a 10% random baseline. |
| Reasoning | [Google DeepMind BBEH mini](https://github.com/google-deepmind/bbeh), integer answers | Exact signed integer. This subset can overlap historical IQ runs. |

Data credits and terms are at each link. SuperGPQA is ODC-By and the BBEH data is CC BY 4.0. FinQA and the CRUXEval dataset link to MIT terms. Keep upstream licenses separate from this repo's license.

A lone answer or a single final line beginning `FINAL:` is accepted. Formatting failures, empty answers, filtering, token cuts and timeouts receive zero on the fixed-budget run. Review them separately from wrong answers. Any infrastructure/response errors invalidate comparison. Never silently drop missing rows or substitute another metric. If a grader is wrong, version the fix and regrade both sides. Retain the originals.

### Reading the result

1. **Count flips.** A loss is an item the reference passed and the candidate missed. A gain is the reverse. Delta in percentage points is 100 × (gains − losses) / all items. Check `changes` and `by_area` even on a tie. A 16-item area moves 6.25 points per flip.
2. **Separate capability and deadlines.** A timeout is a missed delivery. It does not establish that the model lacked the answer. If `budget_failures` is true, keep that result and rerun a matched pair with a generous budget. A targeted replay diagnoses causes. Only a complete matched run replaces a headline result.
3. **Check uncertainty.** Exact two-sided McNemar tests the direction of discordant outcomes. A large p-value cannot certify parity. The one-sided 95% Clopper–Pearson `loss_rate_upper95_pct_iid` bounds the probability of losing an item from all attempts under independent representative sampling, before gains. With zero losses it is 4.57% for 64 and 1.16% for 256. This is a diagnostic model. The fixed stratified panels, related prompts and public training overlap limit generalization. Never count repeats of one prompt as new independent tasks.
4. **Decide in advance.** For example, a conservative policy might tolerate at most 2% lost tasks on the target mix, with no repeatable failures on critical tool calls. A clean screen alone cannot pass that bar. Qualify on fresh representative work with the upper bound below the chosen tolerance. If uncertainty spans the tolerance, report inconclusive. When comparing many packs, preselect a single finalist on the screen or adjust the family of tests, e.g. Holm for the McNemar p-values. The script reports unadjusted values.
5. **Rank acceptable packs by delivery.** Compare solves/hour, total wall, p95 latency, all generated tokens per solve including failures, and peak memory. Compare output and median time on the intersection of solved tasks too. This isolates verbosity from solving a different mix. Missing usage stays null. Reasoning is reported separately when available and never added to completion counts. Verify the server includes it. Use the same tokenizer for token comparisons.
6. **Quantify repeatability.** Compare A/A before A/B, alternate order across repetitions and test production sampling with independent repeats. Report mean pass@1, all-repeats success, and per-item flip rates. For inference with repeats, resample whole tasks within area or whole repos for related patches. A single lucky sample cannot sign off a pack.

For a cheap diagnostic where logits are available, cache reference distributions on a held-out mix of prose, code, structured tool calls and long prefixes. Use the same prefix tokens on both sides at every position. Report mean and tail KL(reference ‖ candidate), top-1 changes and answer-boundary changes. [llama.cpp perplexity](https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity) is one GGUF option. Truncated top-k values cannot recover full-vocabulary KL. Compare only within the same tokenizer and reference, and avoid a universal KL threshold.

## What the five hardware repos change

These observations come from the linked READMEs. Each wave reflects its published configuration.

| Report | Implication |
|---|---|
| [DeepSeek Pico 4× Spark W4](https://github.com/bonellisystems/DeepSeek-V4.1-1214-Flash-Pico-4x-DGX-Spark) | The stock checkpoint can run with different runtime FP4 and expert routing settings. Hold the pure mode fixed for the weight test. Its reported low-effort T=1 ceiling of 64 versus 104 in speed mode illustrates why matched load and maximum capacity need separate rows. |
| [Qwen 4× Spark W25](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark) | The 106/212/424 ceilings track 1×/2×/4× DP scaling. Keep FP16 versus INT8 KV separate. The reported 21/23 → 22/23 Vulcan result also changed compaction. |
| [DeepSeek Mac W3](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-1214-Mac-Studio-M5-Ultra) | The fast gate took 7,007 s. The 92-world run built 92 but reported 78 WebGL. Low-effort SLO was 40 versus 92 off. Use the matching mode and disclose cache warmth and NVMe traffic. |
| [Qwen Mac W20](https://github.com/bonellisystems/Qwen4-35B-A3B-Mac-Studio-M5-Ultra) | Separate PLAIN8, AF8 and any best-of or depth ensemble. The 576-slot off result uses DP=2. Avoid carrying it over to low effort or a different DP setting. |
| [Qwen RTX 3090 W2.5](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-RTX3090) | Eight slots passed, ten queued. This makes c=8 a practical first shared rung if both endpoints pass. Keep Strata, UD-IQ4_XS and speculative decoding explicit. |

The stock file, compute precision and cache format can all differ. Use “native checkpoint” plus a precision breakdown. A pack that preserves shipped low-precision tensors can be lossless relative to that checkpoint.

## What to run on finalists

Freeze task IDs, upstream commits, cached data hashes, runtime images, seeds, verifier versions and timeouts before comparing. Avoid selecting items by which model wins. Calibrate difficulty on other packs and retire saturated tasks only at version changes.

| Proposed first slice | How to check it |
|---|---|
| 32 [IFBench](https://github.com/allenai/IFBench) prompts across constraint types | Official loose and strict prompt-level accuracy. Distinguishes formatting and multi-constraint failures. |
| 12 recent medium/hard [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) problems | Generate once, run all hidden tests in isolation and replay cleanly. Report compile, wrong answer, timeout and verifier failure separately. |
| 12 [EnterpriseOps-Gym](https://github.com/ServiceNow/EnterpriseOps-Gym) workflows across calendar, email, drive and hybrid | Compare final database state and forbidden side effects. Reset every run. A well-formed tool call can still do the wrong thing. |
| 5 [Terminal-Bench-Science](https://github.com/harbor-framework/terminal-bench-science/tree/v0.1.0) tasks plus 3 [Terminal-Bench](https://github.com/harbor-framework/terminal-bench/tree/v4.1.0) tasks | Select by domain and reference-solution runtime. Check oracle and no-op before use. Reserve multi-hour sweeps for a release. |
| 30 [AA-Omniscience public](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1) items, five per domain | Blind-review factual errors versus abstentions. Freeze the matcher and audit disagreements before publishing a rate. |

Report this as a profile with sample counts. Eight terminal tasks can find concrete failures but cannot establish fine ordering. For greater sensitivity, accumulate independent tasks over releases and rerun the reference on newly added items. Keep fully automated and human-reviewed results distinct.

Existing IQ v1/v2 results stay historical. In [iq_standard.py](../benchmarks/iq_standard.py), code-execution tasks now default to `--sandbox docker` (requiring explicit `--allow-unsafe-local-sandbox` for `--sandbox local`), multi-scorer metrics no longer clobber bare keys, `--effort` records `effort_sent` explicitly, and incomplete runs withhold `composite_index` and exit non-zero. Save `--log-dir` per run, verify actual scorer names and denominators, and never reconstruct matched accuracy from aggregate percentages.

## Blind drawings and visual stress

Run the same stack and mode as above. At 8,192 tokens allow a longer deadline than the text pilot. Run the appropriate line when each pack is loaded.

```bash
DRAW=(--concurrency 8 --effort off --temperature 0 --top-p 1 --timeout 600 --max-tokens 8192)
"$PY" "$Q" run "$D/svg.json" --url "$URL" --model reference-served-id \
  --pack 'native@hash' "${STACK[@]}" "${DRAW[@]}" --out "$D/ref-svg.json"
"$PY" "$Q" run "$D/svg.json" --url "$URL" --model candidate-served-id \
  --pack 'quant@hash' "${STACK[@]}" "${DRAW[@]}" --out "$D/quant-svg.json"
"$PY" "$Q" compare "$D/ref-svg.json" "$D/quant-svg.json" --gallery "$D/review.html"
```

Open the offline review page. Model SVG is embedded as image data, never inline HTML. The viewer shuffles sides per brief and hides labels, token counts and timings until all votes are in. Treat invalid or blank drawings as failures. Record wins, ties, losses and mutual failures. Print after revealing to retain votes. Reloading discards selections. This is casual blinding, since the answer key lives in the file.

The pack starts with [Simon Willison's pelican](https://github.com/simonw/pelican-bicycle), then tests a tandem bicycle, analog clock, transit graph, lighthouse cutaway, data chart, interlocking rings and reflection. Inspect the clock hands, graph connectivity, bar heights and occlusion before considering style. The review is subjective and separate from text accuracy.

| Next visual test | What would distinguish the packs? |
|---|---|
| [BenchCAD](https://github.com/BenchCAD/BenchCAD-main) | The [Mac workflow](mac-studio.md) runs Code-QA and ten CodeEdit tasks on text endpoints. It shows the target and generated part from the same angle, voxel overlap and failed geometry counts. Vision2Code needs a separate vision endpoint. |
| [AA-3D public briefs](https://artificialanalysis.ai/evaluations/aa-3d) plus [Voxel Race](https://github.com/ciru-ai/voxel-race) | Replay the same camera and inputs. Count builds, nonblank frames, functional interactions and blind preferences separately. The [AA protocol](https://artificialanalysis.ai/methodology/aa-3d) also checks render errors and minimum frame progress. |
| [WebGen-Bench](https://github.com/mnluzimu/WebGen-Bench) | Compare a web app before and after scripted actions. Verify state change, keyboard flow and mobile overflow. Use local assertions where upstream grading needs a model. |
| [HyperFrames](https://github.com/heygen-com/hyperframes) | Render a short product animation on a fixed clock. Compare frames at specified beats for clipping, correct data, motion continuity and legible text. |

For MAX SLO, run the existing ladder separately for each effort and pack. Start at the lower passing concurrency. The [visual load panel](mac-studio.md#test-drawings-under-load) places the eight scored briefs among a fixed background workload. Then measure each system at its own ceiling. Report requested/achieved concurrency, p95 TTFT, errors and quality loss versus c=8. A short burst pass does not guarantee long-session capacity. Use a separate fixed renderer so rendering hundreds of scenes never steals inference memory. Interactive 3D checks require a separate driver.
