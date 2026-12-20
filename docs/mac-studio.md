# Mac Studio quantization runs

Use the same serving process, base checkpoint, prompt template and budget for each pack. The [runner](../benchmarks/mac_bench.py) talks to an already loaded OpenAI-compatible endpoint. It leaves model loading, cache policy and server settings under your control. Keep results under the ignored `results/` directory.

**Use fresh results for scoring version 5 (`openllms-mac/5` / `openllms-paired/5`).** Audit 4 replaced the OCR/unit-corrupted holdout SuperGPQA physics item `dd1e79c55b12477092044e5b18d165d4` with `839d24c8b61e4f1dbf8c2c4fb107a4c7`, enforced SVG re-grading and judge isolation/metadata checks in `mac_bench.validate()`, hardened LiveCodeBench/CAD/Terminal Docker isolation and verifier timeout handling, hardened EnterpriseOps MCP/JSON-RPC/schema validation, fixed streaming EOS usage bumps and barrier-synced per-stream SLO checks (`openllms-concurrency-slo/2.4`), and corrected `mac_report.py` footer timing and `non-hallucination` rendering. Regenerate both sides on the same checkout. Keep earlier results for history.

## Start with ten requests

From this repo on the Mac, with Git and [uv](https://docs.astral.sh/uv/) installed, run **one** command for the model currently loaded. These shortcuts use the [DeepSeek server](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-1214-Mac-Studio-M5-Ultra) on port 8080 or the [Qwen router](https://github.com/bonellisystems/Qwen4-35B-A3B-Mac-Studio-M5-Ultra/blob/main/router/qwen4_m5_router.py) on port 8895 at stock depth.

```bash
bash scripts/setup_mac.sh --smoke deepseek
# Or, with the Qwen router running
bash scripts/setup_mac.sh --smoke qwen
```

Setup installs Python 3.12 dependencies into `.venv-mac`, downloads public data and NLTK resources, checks local graders, then prints the report path. Plain `bash scripts/setup_mac.sh` does setup and checks without contacting a model. Docker is optional for all steps through the first comparison. Set `OPENLLMS_API_KEY` in your shell only if the endpoint requires it.

Smoke uses four reasoning, two instruction, two CAD and two factual questions. It checks connectivity and answer handling. Inspect errors, missing usage, empty answers, truncations and timeouts before interpreting any score. Smoke metadata is deliberately marked unverified.

## Compare two packs

Run the following blocks in the same zsh or Bash session. Substitute the actual revisions, pack IDs and controls in the array and labels. Use a fresh output directory for each experiment. DeepSeek auto-selects the served ID if the server lists exactly one. Pass `--model` explicitly otherwise.

```bash
PY=.venv-mac/bin/python
BENCH=benchmarks/mac_bench.py
D=results/mac/pair-01
SERVER=(--url http://127.0.0.1:8080/v1)
# For Qwen, use this instead
# SERVER=(--url http://127.0.0.1:8895/v1 --model qwen4-35b-a3b)
STACK=(--engine 'engine@build' --base-revision 'model@base-sha'
       --settings 'template@sha tokenizer@sha KV=fp16 depth=1 DP=1 routing=exact MTP=off prefix=off'
       --effort off --concurrency 8 --temperature 0 --top-p 1)
REF='reference@pack-sha'
QUANT='candidate@pack-sha'

# For custom URLs or model IDs, run the ten requests this way
"$PY" "$BENCH" run --suite smoke "${SERVER[@]}" "${STACK[@]}" --pack "$REF" --out "$D/smoke"

# Keep the reference loaded for both passes
"$PY" "$BENCH" run --suite core,svg --repeat 2 "${SERVER[@]}" "${STACK[@]}" \
  --pack "$REF" --out "$D/ref"
open "$D/ref/report/index.html"
```

Use the first two passes to measure repeatability. Check which answers flip, how many outputs hit limits and whether the second pass benefits from a warm cache. If the server caches identical prompts, disable caching or reset it between separate runs. Record the actual cache policy. Repeat the warm-up after changing packs.

```bash
# Load the candidate from the same base revision first
"$PY" "$BENCH" run --suite core,svg "${SERVER[@]}" "${STACK[@]}" \
  --pack "$QUANT" --out "$D/quant"
"$PY" "$BENCH" report "$D/ref/run-1" "$D/quant" --out "$D/comparison"
open "$D/comparison/index.html"
```

The report links to a blind drawing ballot. Vote on all eight pairs before revealing labels, then print or save the result before closing the page. A single-run report previews its own images. Omniscience stays in review until graded below.

For several candidates, append additional run directories before `--out`. Every comparison uses the first run as reference. Mismatched panels, budgets, worker images and judges stop the comparison. Use `--cross-model` to explicitly allow a different machine, engine, base revision or settings, for example Qwen versus DeepSeek. This measures complete systems. The runner records the labels you give it and cannot verify the weights behind an alias.

## Choose how much to run

| Suite or panel | Tasks | What is measured |
|---|---:|---|
| `smoke` | 10 | Short subset of core for setup |
| `screen` | 64 | 16 each of FinQA calculations, CRUXEval output prediction, hard SuperGPQA physics and mechanics, and integer BBEH Mini problems |
| `holdout` | 256 | 64 new items in each screen area |
| `ifbench` / `ifbench-all` | 32 / 300 | [IFBench](https://github.com/allenai/IFBench/tree/36e538d6c7fd293a810c662db36f2e359f87855d) loose prompt pass and separate strict rate. The short panel varies the first constraint. This release contains 300 cases. |
| `benchcad` / `benchcad-all` | 24 / 2,400 | [BenchCAD Code-QA](https://github.com/BenchCAD/BenchCAD-main) numeric magnitude ratio plus signed correctness within half a unit in the fourth decimal place. A zero key requires absolute error below 0.000001. The short panel has one L3 or L4 question per part. Full QA clusters multiple questions per part, so the report omits independent-trial tests. |
| `omniscience` / `omniscience-all` | 30 / 300 | [AA-Omniscience Public v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1), five per domain or the full public release |
| `core` | 150 | Screen, short IFBench, Code-QA and Omniscience. 120 automatically scored, 30 requiring a fixed judge. |
| `confirm` | 880 | Holdout, full IFBench, full public Omniscience and short Code-QA. Only the holdout is intentionally disjoint from core. |
| `svg` | 8 | Pelican bicycle, tandem, clock, transit map, lighthouse, bar chart, interlocking rings and reflection |
| `livecode` | 12 | [LiveCodeBench](https://huggingface.co/datasets/livecodebench/code_generation_lite) test6 AtCoder subset. Python 3.12 stdin programs, public and private cases, four seconds per case. |
| `codeedit` | 10 | [BenchCAD CodeEdit](https://github.com/BenchCAD/BenchCAD-main/tree/83883c84424389e3f83bdb6c422286335f813088/CodeEdit), two edits per category across ten families, with target and output views |
| `enterprise` | 12 | [EnterpriseOps-Gym](https://github.com/ServiceNow/EnterpriseOps-Gym) oracle tool sets, three each for calendar, email, drive and hybrid calendar/CSM. Pass requires all selected SQL state checks. |
| `science-one` / `science` | 1 / 5 | [Terminal-Bench-Science 0.1](https://github.com/harbor-framework/terminal-bench-science/tree/v0.1.0) symbolic regression alone or with lake ice phenology, structural modes from video, foraging behavior and variable-star classification |
| `terminal` | 3 | [Terminal-Bench 4.1](https://github.com/harbor-framework/terminal-bench/tree/v4.1.0) cargo dispatch, musical harmony and production planning |
| `all` | 456 | Core, holdout, SVG and all five Docker panels using the five-task science selection. One answer per prompt or one agent trial per task. |

Comma-separated names combine panels. Use the same order for every pack. The runner rejects overlapping selections such as `core,ifbench-all` and `science-one,science`. The public tasks, custom budgets and local graders yield an OpenLLMs profile. Artificial Analysis scores use other splits and protocols. See the [crosswalk](open-evaluations.md) for coverage and access limits.

## Judge factual answers

Load a separate, fixed local grading model once both packs have answered. Replace the example matcher ID, revision and port. Each call writes one scored panel to a separate folder and preserves candidate generations. For `confirm` use `omniscience-all.json`.

```bash
JUDGE=(--url http://127.0.0.1:8081/v1 --judge-model 'matcher-id' --judge-revision 'matcher@sha')
"$PY" "$BENCH" judge "$D/ref/run-1/omniscience.json" "${JUDGE[@]}" --out "$D/judged-ref"
"$PY" "$BENCH" judge "$D/quant/omniscience.json" "${JUDGE[@]}" --out "$D/judged-quant"
"$PY" "$BENCH" report "$D/judged-ref" "$D/judged-quant" --out "$D/factual"
open "$D/factual/index.html"
```

The public grader prompt requests one label. Correct earns +1, wrong −1, partial or abstained 0. The report displays Accuracy, AA-Omniscience Net Score, Hallucination Rate (`wrong / (wrong + partial + abstain)`), and Non-Hallucination Rate (`100 − Hallucination Rate`). The net and hallucination rates require a label for every attempt. Cuts, empty, filtered or timed-out replies count as misses on the fixed-budget pass rate and suppress the net score. Malformed matcher replies block publication of that panel. `judge` defaults to `--judge-effort default` (omitting vendor-specific `chat_template_kwargs`) and preserves `expected_panels`, so judged Omniscience folders can be reported standalone or merged back into a multi-panel `core` directory. Review changed labels against the answer key before citing a close result.

Every judging batch includes four additional prompts with known labels, one per category. They count toward judge time only. A failed control stops grading and preserves the original answers. Check the matcher, template and reasoning mode before retrying. Use the same fixed matcher on both packs. Two grading passes over one set of answers share a batch ID and cannot stand in for two generations.

## Run code, tools and scientific tasks

Use Docker Desktop with Linux containers and amd64 emulation for the four EnterpriseOps images. The other panels build or pull Linux images. Budget several GB for images and datasets, including 1.31 GB of video for one science task. Downloads and builds use the network. Model-generated Python and shell commands run inside restricted, network-disabled containers without host mounts. The EnterpriseOps services bind to random loopback ports and use disposable synthetic databases. Run on an isolated Docker installation without sensitive credentials.

Run the checks before measuring each new host or image build. They use **zero model requests**. The science and terminal controls may take a long time.

```bash
"$PY" "$BENCH" check --suite livecode,codeedit,enterprise,science-one
"$PY" "$BENCH" check --suite terminal,science

# With the reference loaded
JOBS=livecode,codeedit,enterprise,science-one
"$PY" "$BENCH" run --suite "$JOBS" "${SERVER[@]}" "${STACK[@]}" --pack "$REF" --out "$D/work-ref"
# With the candidate loaded
"$PY" "$BENCH" run --suite "$JOBS" "${SERVER[@]}" "${STACK[@]}" --pack "$QUANT" --out "$D/work-quant"
"$PY" "$BENCH" report "$D/work-ref" "$D/work-quant" --out "$D/work"
open "$D/work/index.html"
```

- LiveCodeBench checks a known solution, a wrong program and a syntax error. Expected answers stay outside the worker. A single wrong case fails the task.
- CodeEdit exports the submitted program to STEP, then opens the solid in a second container with the hidden target. It uses the [upstream voxel grader](https://github.com/BenchCAD/BenchCAD-main/blob/83883c84424389e3f83bdb6c422286335f813088/benchcad_core/scoring/iou.py) and CadQuery 2.8.0. The runner builds the unchanged program with the same image to measure baseline overlap and retains the dataset value for inspection. The main continuous score is mean normalized improvement in voxel overlap. The local binary pass threshold is 95% improvement. Invalid geometry scores zero. Each of ten tasks must pass with the reference program and earn zero improvement without changes.
- EnterpriseOps checks tool discovery and rejects a passing initial database on each task. Preflight performs [known writes](../benchmarks/mac_ops_controls.py) on all 12 disposable databases and requires all 44 SQL checks to pass. For task `3906a767` the local verifier formats two timestamps using the database's space separator and six fractional digits. The state checks cannot establish the absence of every possible side effect.
- Terminal tasks require both an unchanged workspace scoring 0 and the supplied solution scoring 1 in `check`. The agent sees the offline workspace. A separate verifier receives only declared files. The music task has two Python packages preinstalled for offline use.
- The server must support native tool calls for agent panels. Agents run serially, up to 24 model turns and 900 seconds per task by default. Each shell command has up to 60 seconds on Terminal-Bench and 300 seconds on the science panel, subject to the remaining task budget. For compute-heavy science, compare a separate pair with `--suite science --timeout 3600 --max-tokens 4096`. Record any limit hits.

For a complete standard run, first use `check --suite all`, then run the command below for each pack with distinct output paths. Use the shorter blocks above while screening many variants.

```bash
"$PY" "$BENCH" run --suite all "${SERVER[@]}" "${STACK[@]}" --pack "$REF" --out "$D/all-ref"
```

## Replay saved answers

Recheck deterministic panels without calling the model. The original files remain unchanged. The replay verifies the task selection, regrades every answer and exits with the IDs of any mismatching rows.

```bash
"$PY" "$BENCH" replay "$D/quant/screen.json" "$D/quant/ifbench.json" "$D/quant/benchcad.json"
"$PY" "$BENCH" replay "$D/work-quant/livecode.json" "$D/work-quant/codeedit.json"
```

LiveCodeBench and CodeEdit launch fresh Docker containers for the saved submissions. Replaying draws, semantic judgments or actions in mutable services is outside this command. Regrading is a check of scorer repeatability. A separate generation run is needed to measure model repeatability.

## Read the result

- Look first at the number solved and which tasks changed. Use the 256 fresh questions to check whether losses repeat. The report displays exact two-sided McNemar p-values for binary pass and Holm-adjusted values across the overall tests in that report. Area-level results remain exploratory. The one-sided 95% loss bound assumes independent questions. Small samples can expose failures while leaving the ranking uncertain.
- Compare wall time, p95 request time, solved tasks per hour and output tokens per solve. The tokens-per-solve numerator includes failed attempts. The shared-output columns restrict both packs to the same successful tasks. Missing usage displays a dash. Panel wall time excludes setup, image builds and offline grading. Agent time includes tool execution and excludes offline verifier grading (recorded separately in Grading s). Grading and judge times are recorded separately where applicable.
- Text defaults use 1,024 output tokens, IFBench 2,048, Omniscience 512, LiveCodeBench 4,096 and drawing or CAD editing 8,192. A thinking run uses at least 4,096 by default. `--effort off` requests no thinking. `--effort default` omits both controls. Check what your server actually honors. Apply any override to both sides.
- For full Artificial Analysis-aligned runs using upstream open harnesses (`harbor` + `mini-swe-agent` with `-k`, `--base-url`, and nested `--agent-kwarg 'config={"agent":{"step_limit":500|1000}}'`; `ArtificialAnalysis/Stirrup` Python SDK notes for EnterpriseOps-Gym and 4-task AA-Briefcase-Lite; `agentperf-local run` for multi-turn serving speed), see [`benchmarks/aa_harness.py`](../benchmarks/aa_harness.py) (`matrix`, `check`, `plan`, `normalize`).
- Each output contains per-panel JSON, generation snapshots, and an offline `report/index.html`. The paired `comparison.json` lists changed IDs and shared-task efficiency. Save raw data locally. Answers, code, drawings and tool transcripts can contain sensitive or untrusted content. Inspect the aggregate report before sharing it.

## Test drawings under load

First find the passing concurrency for each pack with the [concurrency ladder](../benchmarks/bench_concurrency.py). Check `cliff_concurrency` for the first failing level. If `passed_above_failure` contains later passes, repeat the disputed levels before treating the maximum as stable. Use the lower confirmed passing value for a controlled comparison. Repeat at each pack's own ceiling for capacity planning. Monitor the [Apple thermal checks](../thermal/macos_apple_silicon/) separately.

The standalone `svg-load` panel places eight fixed visual briefs at evenly spaced positions within one concurrent batch. Other streams draw color variants of those briefs. The ballot compares just the eight fixed prompts. The load table includes **every** stream. A large batch can consume substantial memory and time. Use 16 as a pipeline check, then replace it with the measured level. Each batch must have at least eight streams.

```bash
LEVEL=16
for N in 8 "$LEVEL"; do
  "$PY" "$BENCH" run --suite svg-load "${SERVER[@]}" "${STACK[@]}" --pack "$REF" \
    --concurrency "$N" --out "$D/ref-c$N"
done
"$PY" "$BENCH" report "$D/ref-c8" "$D/ref-c$LEVEL" --load-sweep --out "$D/ref-sweep"
open "$D/ref-sweep/index.html"
```

Use the same two levels on the candidate with new labels and paths. Compare the two packs at the same concurrency without `--load-sweep`. This switch permits only changed concurrency on `svg-load`. A batch passes the local timing gate when all client requests overlap, zero streams fail or time out, every stream returns a parseable SVG with a graphical element, valid usage and a normal stop, p95 time to first generated content or reasoning is below two seconds, and active per-stream output rate (`mean_stream_tps`, with `median_stream_tps`, `min_stream_tps`, and `per_stream_wall_tps` also recorded) is at least 15 tokens/s/stream. Client overlap cannot measure simultaneous GPU execution. Check actual drawing visibility and quality separately. This is a burst test and does not establish sustained throughput.
