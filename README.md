# OpenLLMs Benchmark Suite (`openllms-bench`)

Reproducible, `$0`-grading local and cloud LLM benchmarking harness and **Apples-to-Apples Retina Card Standard (`openllms-card/v2`)** used to produce every number on **[openllms.bonellisystems.com](https://openllms.bonellisystems.com/)** — covering **Intelligence (`1,108` items + `23` VulcanBench v4 repos)**, **Single-User 5-Workload Speed**, **Long-Context Prefill (`4K → 1M`) & Goodput SLO Cliff Ladders**, **Voxel Race (`8w` + `MAX-SLO Mega`)**, **Tool/API Conformance**, **SearchEvo / Opt-In Context Compaction**, and **Apple Silicon Thermal Telemetry**.

Works against **any OpenAI-compatible `/v1` endpoint** (Basalt, Splash, TensorFold, Pico, MLX / `mlx-lm` / `vllm-mlx`, `llama.cpp`, vLLM, SGLang, Ollama, LM Studio, or cloud APIs).

---

## Comparing quantized weights

**[Mac Studio benchmark runbook](docs/mac-studio.md)** · With Git and uv installed, run one of these from the repo on the Mac while the corresponding server is loaded.

```bash
bash scripts/setup_mac.sh --smoke deepseek  # localhost port 8080
bash scripts/setup_mac.sh --smoke qwen      # stock depth on the router at port 8895
```

Each shortcut checks the graders and sends ten requests. The [Mac runner](benchmarks/mac_bench.py) then supports a 150-prompt core, 256 fresh confirmation questions, blind SVG voting, rendered BenchCAD edits and optional Docker tasks for coding, enterprise tools and terminal work. The offline HTML report shows paired changes, wall time and tokens spent on the same solved tasks.

Start with the [paired quantization guide](docs/quantization.md) and the [public alternatives to 45 Artificial Analysis evaluations](docs/open-evaluations.md). The optional [comparison runner](benchmarks/quant_compare.py) uses 64 screening items, a separate 256-item confirmation panel and eight blind SVG comparisons. It reports per-area gains and losses, solved tasks/hour, output per solve and matched-task latency. These custom panels have separate scores from IQ v1/v2.

## Included Benchmarks & Standards

| Component | What It Measures / Provides | Key Metrics |
|---|---|---|
| [`benchmarks/iq_standard.py`](benchmarks/iq_standard.py) | **OpenLLMs Intelligence Index v1 & v2** (UK AISI `inspect_ai` + `inspect_evals`, `$0` local deterministic grading, zero Docker required by default (`sandbox=local`, optional `--sandbox docker`), zero LLM judge — `--tier 0` sanity `228`, `--tier fast` gate `443`, `--tier 1` IQ v1 `1,108`, `--tier 2` Frontier IQ v2 `1,638` VulcanBench replacement; supports `--provider` for Cloud API, Vertex ADC OAuth, and official CLI headless targets) | Composite IQ (`0–100`, withheld if incomplete), **BBEH Extra Hard** (`115`/`230`), **LiveBench** (`100`/`150`), **MuSR Deductive** (`150`), HumanEval-164 Rush, APPS-Competition, AIME 25+26, GPQA Diamond, MMLU-Pro, BFCL v3, IFEval, leaks/empty/cuts/errors |
| [`benchmarks/frontier_scorecard.py`](benchmarks/frontier_scorecard.py) | **Frontier IQ v3.1 Unified Scorecard** (`openllms-frontier-scorecard/3.1`) promoting **`IFBench (300)`**, **`AA-Omniscience-Public (300)`**, and **`Paired Holdout (256)`** alongside Continuity IQ v2 + Full Gambit family composites | **6-Pillar Headroom v3**, **5-Pillar Deterministic Headroom v3**, Continuity IQ v2, separate **Upstream Avg** vs **Open-RE Avg**, family scores, AA Omniscience index, paired McNemar `p` & Bonett-Price 95% CI |
| [`benchmarks/full_gambit.py`](benchmarks/full_gambit.py) + [`benchmarks/suites/`](benchmarks/suites/) | **Zero-Docker Full Gambit Suite (`28` additional stages — `50+` selectable in Dashboard)** spanning `upstream_public` (`MATH-500`, `Global-MMLU-Lite`, `AA-LCR`, gated `HLE-Diamond`, `MMMU-Pro`, `VIALS-AA`), `local_sandbox_public` (`LiveCodeBench`, `SciCode`, in-process SQLite `EnterpriseOps-Gym`), and `open_reconstructed` clean-room AA-mapped suites (`FrontierCode RE`, `Terminal-Bench RE`, `Terminal-Science RE`, `FrontierPhysics RE`, `CritPt RE`, `TinkerBench RE`, `τ³-Banking RE`, `AutomationBench RE`, `CalendarBench RE`, `Briefcase RE`, `AnalystAgent RE`, `ITBench RE`, `APEX-Agents RE`, `Harvey Legal RE`, `ATLAS Finance RE`, `HealthBench & MLCR RE`, `GDP.pdf RE`, `Personality & Sycophancy RE`, `AA-3D & Code2Video RE`) | Per-suite `openllms-gambit/1.0` receipts with explicit provenance badges (`UPSTREAM` / `LOCAL-SBX` / `OPEN-RE`), positive oracle + negative control self-checks (`--check`), and zero Docker |
| [`benchmarks/provider_router.py`](benchmarks/provider_router.py) + [`benchmarks/cli_provider_bridge.py`](benchmarks/cli_provider_bridge.py) | **Multi-Provider Router & Loopback CLI/API Bridge** (`127.0.0.1`-only, bearer-token protected, stdin-only CLI invocation) | Direct APIs (`openai`, `anthropic`, `google`, `xai`, `openrouter`, `openai-compat`), Google Vertex ADC OAuth (`--auth-mode oauth_adc`), official headless CLIs (`cli-claude`, `cli-gemini`, `cli-codex`, `cli-custom`), explicit transport provenance (`http-v1`, `api-native`, `oauth-adc`, `oauth-bearer`, `cli-headless`) |
| [`dashboard/server.py`](dashboard/server.py) | **Visual Live Progress Dashboard & 5-Rig HTTP `/v1` Orchestrator** (`python -m dashboard.server`, Python stdlib HTTP + SQLite WAL + SSE, zero extra dependencies, zero SSH / zero Docker) | Parallel multi-rig launch across 4× Spark + Mac Studio, automatic cluster member locking, live progress bars & logs, Frontier Baseline leaderboard + SVG scatter plot, OpSec-verified Wave Markdown & Retina Card v3.1 (`openllms-card/v3.1`) JSON export |
| [`benchmarks/aa_harness.py`](benchmarks/aa_harness.py) | **Artificial Analysis Open-Harness Planner & Normalizer** (`matrix`, `check`, `plan`, `normalize` for Harbor + `mini-swe-agent`, `ArtificialAnalysis/Stirrup` Python SDK, `mac_bench.py`, and `agentperf-local`) | Exact AA Intelligence Index v5.1 public/private weight matrix, Harbor `--n-samples`/`--base-url`/nested `step_limit` commands, `mac_bench.py` v5 commands, `agentperf-local run`, real Harbor `JobResult`/`TrialResult` normalization without fake AA composite claims |
| [`benchmarks/bench_concurrency.py`](benchmarks/bench_concurrency.py) | **Goodput SLO & Concurrency Cliff Ladder** (`openllms-concurrency-slo/2.4`, simultaneous barrier-synced burst streams `c=1..384+`) | Max Goodput SLO (`0 err`, `p95 TTFT < 2.0s`, mean per-stream wall `>= 15.0 tok/s/stream`), `batch_agg_per_stream_tok_s`, peak aggregate `tok/s`, exact cliff concurrency, early-stop (`end=stop`) count |
| [`benchmarks/standard_bench.py`](benchmarks/standard_bench.py) | **Long-Context Prefill (`4K → 1M`), Warm TTFT, Concurrency, RULER Multi-Needle, JSON/Tools & 4K Stability** | Cold/warm prefill (`0K–1M`), cache hit %, decode at depth, key-verified RULER Multi-Needle/AGG/QA, prefix-aligned top-k KL, `12/12` JSON, `8/8` Tools, 4K `rep16` degeneration, peak VRAM & swap delta |
| [`benchmarks/c1_five_workloads.py`](benchmarks/c1_five_workloads.py) | **Single-User (`c=1`) 5-Workload Real-World Decode & TTFT** (frozen deterministic ~7K-token agentic fixture, 3-rep median across Thinking OFF / `low` / `max`) | `JSON`, `CODE`, `AGENTIC`, `THINK`, `PROSE` decode (`tok/s`), median TTFT (`ms`), leak & validity counts |
| [`benchmarks/tool_audit.py`](benchmarks/tool_audit.py) | **OpenAI `/v1/chat/completions` & Anthropic `/v1/messages` Conformance Audit** (`7/7` checks, Thinking OFF & ON) | Argument-verified multi-turn tool chains, parallel tool calls, SSE streaming tool deltas, strict JSON Schema / value adherence, zero XML/DSML leaks |
| [`benchmarks/vulcan_proxy.py`](benchmarks/vulcan_proxy.py) + [`benchmarks/context_compaction.py`](benchmarks/context_compaction.py) | **VulcanBench Frontier v4 (`cii-v4`) Reasoning & Opt-In Agent Harness Proxy** | Preserves `reasoning_content` across multi-turn coding turns, preserves `temperature=0` by default (`--strip-zero-temp` opt-in), transparent SSE pass-through, session reset on fresh runs; strictly opt-in sticky epoch-watermark compaction (`--compact-context`), `L3` Evidence Pin (`--evidence-pin`), `L2` Anti-Thrash (`--anti-thrash`), and usage-summing `--verify-before-exit` (all **OFF by default**) |
| [`cards/render_retina_card.py`](cards/render_retina_card.py) + [`cards/RETINA_CARD_SPEC.md`](cards/RETINA_CARD_SPEC.md) + [`cards/README_TABLE_SPEC.md`](cards/README_TABLE_SPEC.md) | **Canonical Apples-to-Apples Retina Card (`openllms-card/v2` & `v3`) + Mandatory README Table Standard** | Schema-validated `2400×1200` (2:1, `< 1 MiB`) PNG (`v3` retires VulcanBench for `BBEH Extra Hard` + `LiveBench` + `MuSR`) plus mandatory Markdown comparison table directly underneath every repo's Retina Card (`OFF` & `low`, `c=1..128`, `4K→1M` prefill + `1M` decode, IQ v1/v2, `8w` + `MAX SLO` Voxel) |
| [`thermal/macos_apple_silicon/`](thermal/macos_apple_silicon/) | **Read-Only Apple Silicon GPU Power & Thermal-Cap Telemetry** (`sensors.c`, `report.py`, `check.sh` — no `sudo`) | `NOT CAPPED` vs `CAPPED` (`GPU_CLTM`), `GPUPH` busy %, GPU watts (mean / p50 / p90), HID die / TVS1 / TVDG temps, fan RPM |

---

## Quick Start

### 1. Clone & Create the Benchmark Python Venv (Python 3.12+)

```bash
git clone https://github.com/bonellisystems/openllms-bench.git
cd openllms-bench
./scripts/setup.sh
```

Or manually with `uv`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

### 2. Run OpenLLMs Intelligence Index (UK AISI `inspect_ai` — `$0` Local Grading, Zero Docker Required by Default)

**Fast Wave Iteration Gate (`--tier fast`: `443` items — HumanEval-164 + BFCL-64 + BBEH Extra Hard 115 + LiveBench 100).** Runtime depends on the serving stack, generated tokens and concurrency. Code execution defaults to `--sandbox local` (zero Docker required, matching baseline Rush timing; pass `--sandbox docker` for Docker-isolated code tasks). Preserve `--log-dir` for audits.

```bash
.venv/bin/python benchmarks/iq_standard.py \
  --url http://127.0.0.1:8080/v1 \
  --model YOUR_MODEL_ID \
  --machine my-machine \
  --label my-model-fast \
  --effort low --send-effort \
  --concurrency 48 --max-tokens 16384 --tier fast \
  --log-dir results/iq-fast-logs \
  --out results/iq-fast.json
```

**Full Frontier IQ v2 — VulcanBench Replacement (`--tier 2`: `1,638` items across 10 pillars — IQ v1 + BBEH 230 + LiveBench 150 + MuSR 150):**

```bash
.venv/bin/python benchmarks/iq_standard.py \
  --url http://127.0.0.1:8080/v1 \
  --model YOUR_MODEL_ID \
  --machine my-machine \
  --label my-model-frontier-v2 \
  --pack "Your Quant / Pack" \
  --engine "Your Engine @ SHA" \
  --effort low --send-effort \
  --concurrency 48 --max-tokens 16384 --apps-token-limit 32768 --tier 2 \
  --out results/iq-frontier-v2.json
```

**Dry-run (verify all tasks, datasets, and scorers without sending any requests):**

```bash
.venv/bin/python benchmarks/iq_standard.py --model dry --machine test --label dry --tier 2 --dry-run
```

**Legacy Kernel Sanity (`--tier 0`: `228` items) & IQ v1 (`--tier 1`: `1,108` exact items, 7 pillars):**

```bash
.venv/bin/python benchmarks/iq_standard.py \
  --url http://127.0.0.1:8080/v1 \
  --model YOUR_MODEL_ID \
  --machine my-machine \
  --label my-model-sanity \
  --effort low --send-effort \
  --concurrency 32 --tier 0 \
  --out results/iq-sanity.json
```

**Full 7-Pillar Intelligence Index (`--tier 1`, `1,108` exact items, `--apps-token-limit 65536` for frontier thinking models):**

```bash
# Low effort (8K completion cap)
.venv/bin/python benchmarks/iq_standard.py \
  --url http://127.0.0.1:8080/v1 \
  --model YOUR_MODEL_ID \
  --machine my-machine \
  --label my-model-low \
  --pack "Your Quant / Pack" \
  --engine "Your Engine @ SHA" \
  --effort low --send-effort \
  --concurrency 32 --max-tokens 8192 --apps-token-limit 32768 --tier 1 \
  --out results/iq-low.json

# Max / xhigh effort (64K APPS cap)
.venv/bin/python benchmarks/iq_standard.py \
  --url http://127.0.0.1:8080/v1 \
  --model YOUR_MODEL_ID \
  --machine my-machine \
  --label my-model-xhigh \
  --pack "Your Quant / Pack" \
  --engine "Your Engine @ SHA" \
  --effort xhigh --send-effort \
  --concurrency 32 --max-tokens 20480 --apps-token-limit 65536 --tier 1 \
  --out results/iq-xhigh.json
```

> **Note:** Leave `--temperature` and `--top-p` unset to test your server's production card defaults, or pass explicit values to override. Always report pure `d=1` separately from any opt-in looped (`T=3`) or test-time scaling (`-best4`/`-r5`/`-auto`) ceiling.

### 3. Run Goodput SLO & Concurrency Cliff Ladder (`bench_concurrency.py`)

```bash
.venv/bin/python benchmarks/bench_concurrency.py \
  --url http://127.0.0.1:8080 \
  --model YOUR_MODEL_ID \
  --levels 1,8,16,32,64,96,128,192,256,312,348,360,368,384 \
  --max-tokens 256 --thinking off \
  --out results/concurrency-slo.json
```

### 4. Run Single-User (`c=1`) 5-Workload Real-World Decode

```bash
.venv/bin/python benchmarks/c1_five_workloads.py \
  --url http://127.0.0.1:8080/v1 \
  --model YOUR_MODEL_ID \
  --reps 3 \
  --out results/c1-5workloads.json
```

### 5. Run Long-Context Prefill (`4K → 1M`), Warm TTFT & RULER Multi-Needle (`standard_bench.py`)

```bash
.venv/bin/python benchmarks/standard_bench.py \
  --url http://127.0.0.1:8080 \
  --model YOUR_MODEL_ID \
  --label my-model-full \
  --prefix-cache --modes off,on --sections 1,2,4,5 \
  --conc 1,4,8,16,32,64,128 \
  --depths 0,4096,8192,16384,32768,65536,131072,262144,524288,1024000 \
  --depths-on 0,4096,8192,16384,32768,65536 \
  --max-context 0 --ruler-depths 16384,32768,65536,131072 \
  --no-dashboard \
  --out results/standard-full.json
```

### 6. Run OpenAI & Anthropic Tool-Calling Conformance Audit (`7/7`)

```bash
.venv/bin/python benchmarks/tool_audit.py \
  --url http://127.0.0.1:8080 \
  --model YOUR_MODEL_ID \
  --thinking-both \
  --out results/tool-audit.json
```

### 7. Run Real-World Parallel Coding Agents: Voxel Race (`ciru-ai/voxel-race`)

For apples-to-apples real-world multi-agent code generation + 1080p60 WebGL video proof:
- **Standard 8-World Race (`--thinking low`, `8` parallel 3D worlds):** report wall time, peak aggregate `tok/s`, end-to-end avg `tok/s`, peak single-lane `tok/s`, total output tokens, worlds OK (`8/8`), `1080p60` MP4 (`45s` finished 3D showcase hold + `12s` final scorecard hold), and `2560×1440` `4×2` Contact Sheet PNG.
- **MAX-SLO Mega-World Race (optional stress test):** run `N = max_slo_concurrency` simultaneous worlds (e.g., `90w` `10×9` / `180w` `15×12` / `360w` `20×18` / `368w`) on a zero-empty-cell 16:9 matrix with `4K`/`5K` Contact Sheet PNG.

### 8. Run VulcanBench Frontier v4 (`cii-v4`, 23 Real Coding-Agent Repos)

Install [VulcanBench](https://github.com/Vulcan-AI/VulcanBench) into its own venv, launch our reasoning proxy, and run `cii-v4`:

```bash
# Terminal 1: Baseline reasoning proxy (all opt-in harness flags OFF by default)
.venv/bin/python benchmarks/vulcan_proxy.py \
  --port 8896 --upstream http://127.0.0.1:8080 --reasoning-effort xhigh

# Optional: Opt-in SearchEvo / SIM task-agnostic agent harness flags (explicitly disclose in results!)
.venv/bin/python benchmarks/vulcan_proxy.py \
  --port 8896 --upstream http://127.0.0.1:8080 --reasoning-effort xhigh \
  --compact-context --evidence-pin --anti-thrash --verify-before-exit

# Terminal 2: Run VulcanBench Frontier v4 (local sandbox, $0 deterministic test suites)
export PATH="$HOME/tools/VulcanBench/.venv/bin:$PATH"
OLLAMA_BASE_URL=http://127.0.0.1:8896/v1 vulcanbench run \
  --suite cii-v4 --model ollama:YOUR_MODEL_ID --effort xhigh \
  --sandbox local --no-judges --max-concurrency 2 --timeout 10800 --max-infra-retries 0
```

### 9. Render Canonical Apples-to-Apples Retina Card (`openllms-card/v2`)

Every machine repo **MUST** generate its headline `2400×1200` (`< 1 MiB`) Retina Card using [`cards/render_retina_card.py`](cards/render_retina_card.py) per [`cards/RETINA_CARD_SPEC.md`](cards/RETINA_CARD_SPEC.md) so Intelligence and Speed are 100% comparable side-by-side across Mac Studio M5 Ultra, DGX Spark (`1×`/`2×`/`4×`), and desktop GPUs:

```bash
# Validate strict schema (all 4 Top KPIs + all 9 Intelligence pillars + SLO/Prefill/Solo ladders)
.venv/bin/python cards/render_retina_card.py --validate-only cards/examples/qwen4_mac_studio_m5_ultra_w19.json

# Render crisp 2400x1200 (< 1 MiB) PNG
.venv/bin/python cards/render_retina_card.py \
  cards/examples/qwen4_mac_studio_m5_ultra_w19.json \
  --out assets/my-model-retina-card.png
```

### 10. Optional: Read-Only Apple Silicon GPU Power & Thermal-Cap Telemetry (macOS)

```bash
./thermal/macos_apple_silicon/check.sh 600 results/thermal.jsonl results/thermal-summary.json
python3 thermal/macos_apple_silicon/report.py --jsonl results/thermal.jsonl --summary-json results/thermal-summary.json
```

---

## Methodology & Fairness Guarantees

- **Zero paid judge models & 100% stock weights:** All 7 OpenLLMs Intelligence Index pillars and VulcanBench Frontier v4 functional/security tests execute deterministically locally (`$0.00` grading cost). Any opt-in harness flags (`--compact-context`, `--evidence-pin`, `--anti-thrash`, `--verify-before-exit`, `-best4`, `-r5`, or Looped `T=3`) must be strictly task-agnostic and explicitly disclosed alongside pure `d=1` baselines.
- **Fixed stratified sampling seed (`20261202`):** Every machine and quant sees the exact same `1,108` questions across HumanEval (`164`), APPS-Competition (`30`), AIME 2025 (`30`), AIME 2026 (`30`), GPQA Diamond (`198`), MMLU-Pro (`200`), BFCL v3 (`256`), and IFEval (`200`).
- **Strict integrity reporting:** Every IQ run counts raw DSML/tool-tag markup leaks, empty replies, length truncations, token-limit kills, and sample errors alongside raw accuracy and aggregate completion `tok/s`.
- **Goodput SLO:** A concurrency tier only passes Goodput SLO when **all three** hold: `0 errors`, `p95 TTFT < 2.0 s`, **and** per-stream throughput `>= 15.0 tok/s/stream` (`per_stream_wall_tps` on uniform-length burst ladders; active-stream `mean_stream_tps` on heterogeneous `svg-load` batches).
- **Apples-to-Apples Retina Cards (`openllms-card/v2`):** Never omit Intelligence pillars on a speed wave or Speed ladders on an intelligence wave. Lossless/bit-exact waves carry forward verified IQ with explicit wave tags (`0-BIT DIFF`).

---

## Live Results & Hardware Recipes

- **Live Multi-Machine Dashboard:** [openllms.bonellisystems.com](https://openllms.bonellisystems.com/)
- **Qwen4-35B-A3B · Mac Studio M5 Ultra (512 GiB):** [github.com/bonellisystems/Qwen4-35B-A3B-Mac-Studio-M5-Ultra](https://github.com/bonellisystems/Qwen4-35B-A3B-Mac-Studio-M5-Ultra)
- **Qwen4-35B-A3B · 4× / 2× / 1× DGX Spark:** [4× DGX Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark) · [2× DGX Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark) · [1× DGX Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark)
- **DeepSeek-V4.1-Flash · Mac Studio M5 Ultra (512 GiB):** [github.com/bonellisystems/DeepSeek-V4.1-Flash-TensorFold-Mac-Studio-M5-Ultra](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-TensorFold-Mac-Studio-M5-Ultra)
- **DeepSeek-V4.1-Flash · 4× DGX Spark:** [github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark)
- **Qwen4-35B-A3B · RTX 5090 24 GB & RTX 3090 24 GB:** [RTX 5090](https://github.com/bonellisystems/Qwen4-35B-A3B-RTX5090-24GB) · [RTX 3090](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-RTX3090)

---

## License

MIT + No Claude (MITNC-1.0). See [`LICENSE`](LICENSE).
