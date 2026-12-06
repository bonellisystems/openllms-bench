# OpenLLMs Benchmark Suite (`openllms-bench`)

Reproducible, $0-grading local and cloud LLM benchmarking harness used to produce every number on **[openllms.bonellisystems.com](https://openllms.bonellisystems.com/)** — covering **Intelligence**, **Single-User Real-World Speed**, **Long-Context Prefill & Concurrency Goodput**, **Tool/API Conformance**, **VulcanBench Frontier v4**, and **Apple Silicon Thermal Telemetry**.

Works against **any OpenAI-compatible `/v1` endpoint** (TensorFold, MLX / `mlx-lm` / `vllm-mlx`, `llama.cpp`, vLLM, SGLang, Ollama, LM Studio, or cloud APIs).

---

## Included Benchmarks

| Script | What It Measures | Key Metrics |
|---|---|---|
| [`benchmarks/iq_standard.py`](benchmarks/iq_standard.py) | **OpenLLMs Intelligence Index v1** (`1,108` items across 7 pillars, fixed seed `20261202`, powered by UK AISI `inspect_ai` + `inspect_evals`, $0 local deterministic grading) | Composite IQ (`0–100`), HumanEval-164 Rush (score + speed), APPS-Competition (`30`), AIME 25+26 (`60`), GPQA Diamond (`198`), MMLU-Pro (`200`), BFCL v3 (`256`), IFEval (`200`), DSML/tool-tag leaks, empty replies, truncations, errors |
| [`benchmarks/standard_bench.py`](benchmarks/standard_bench.py) | **Long-Context Prefill, Warm TTFT, Concurrency & Goodput SLO, RULER, Structured JSON, Tool Calling, Spot Checks & 4K Long-Output Stability** | Cold/warm prefill (`0K–1M`), cache hit %, decode at depth, concurrency (`1u..128u+`), Goodput SLO (`p95 TTFT < 2.0s` AND `> 15 tok/s/stream`), RULER Multi-Needle/AGG/QA, `12/12` JSON, `8/8` Tools, 4K `rep16` degeneration, peak VRAM & swap delta |
| [`benchmarks/c1_five_workloads.py`](benchmarks/c1_five_workloads.py) | **Single-User (`c=1`) 5-Workload Decode & TTFT** (3-rep median across Thinking OFF / `low` / `max`) | Prose, Code, Multi-turn Chat, Strict JSON, Cached Agentic Repo+Tools decode (`tok/s`), median TTFT (`ms`), leak & validity counts |
| [`benchmarks/tool_audit.py`](benchmarks/tool_audit.py) | **OpenAI `/v1/chat/completions` & Anthropic `/v1/messages` Conformance Audit** (`7/7` checks, Thinking OFF & ON) | Multi-turn tool chains, parallel tool calls, SSE streaming tool deltas, strict JSON Schema / grammar adherence, zero markup/DSML leak checks |
| [`benchmarks/vulcan_proxy.py`](benchmarks/vulcan_proxy.py) | **VulcanBench Frontier v4 (`cii-v4`) Reasoning & Card Proxy** | Preserves `reasoning_content` across multi-turn coding-agent turns, injects `reasoning_effort`, prevents greedy `temp=0` loops on thinking models |
| [`thermal/macos_apple_silicon/`](thermal/macos_apple_silicon/) | **Read-Only Apple Silicon GPU Power & Thermal-Cap Telemetry** (`sensors.c`, `report.py`, `check.sh` — no `sudo`, changes nothing) | `NOT CAPPED` vs `CAPPED` (`GPU_CLTM`), `GPUPH` busy %, GPU watts (mean / p50 / p90), HID die / TVS1 / TVDG temps, fan RPM |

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

### 2. Run OpenLLMs Intelligence Index v1 (`1,108` Items, 7 Pillars)

**Fast 60–90s Kernel Sanity (`--tier 0`: HumanEval-164 Rush + BFCL-64):**

```bash
.venv/bin/python benchmarks/iq_standard.py \
  --url http://127.0.0.1:8895/v1 \
  --model YOUR_MODEL_ID \
  --machine my-machine \
  --label my-model-sanity \
  --effort low --send-effort \
  --concurrency 32 --tier 0 \
  --out results/iq-sanity.json
```

**Full 7-Pillar Intelligence Index (`--tier 1`, `1,108` exact items, `--apps-token-limit 32768`):**

```bash
# Low effort (8K completion cap)
.venv/bin/python benchmarks/iq_standard.py \
  --url http://127.0.0.1:8895/v1 \
  --model YOUR_MODEL_ID \
  --machine my-machine \
  --label my-model-low \
  --pack "Your Quant / Pack" \
  --engine "Your Engine" \
  --effort low --send-effort \
  --concurrency 32 --max-tokens 8192 --apps-token-limit 32768 --tier 1 \
  --out results/iq-low.json

# Max effort (20K completion cap)
.venv/bin/python benchmarks/iq_standard.py \
  --url http://127.0.0.1:8895/v1 \
  --model YOUR_MODEL_ID \
  --machine my-machine \
  --label my-model-max \
  --pack "Your Quant / Pack" \
  --engine "Your Engine" \
  --effort max --send-effort \
  --concurrency 32 --max-tokens 20480 --apps-token-limit 32768 --tier 1 \
  --out results/iq-max.json
```

> **Note:** Leave `--temperature` and `--top-p` unset to test your server's production card defaults (e.g., `temperature=1.0, top_p=1.0` for DeepSeek-V4.1), or pass explicit values to override.

### 3. Run Single-User (`c=1`) 5-Workload Real-World Decode

```bash
.venv/bin/python benchmarks/c1_five_workloads.py \
  --url http://127.0.0.1:8895/v1 \
  --model YOUR_MODEL_ID \
  --reps 3 \
  --out results/c1-5workloads.json
```

### 4. Run Long-Context Prefill, Warm TTFT, Concurrency & Goodput SLO (`standard_bench.py`)

```bash
# Standard full sweep (0K–524K prefill/warm TTFT + 1u..128u concurrency OFF & ON + RULER + JSON/Tools + 4K stability)
.venv/bin/python benchmarks/standard_bench.py \
  --url http://127.0.0.1:8895 \
  --model YOUR_MODEL_ID \
  --label my-model-full \
  --prefix-cache --modes off,on --sections 1,2,4,5 \
  --conc 1,2,4,8,16,32,64,80,96,128 \
  --depths 0,16384,32768,65536,131072,262144,524288 \
  --depths-on 0,16384,32768,65536 \
  --max-context 0 --ruler-depths 16384,32768,65536,131072 \
  --no-dashboard \
  --out results/standard-full.json

# Production sampled Thinking ON concurrency sweep (temperature=1.0, top_p=1.0)
.venv/bin/python benchmarks/standard_bench.py \
  --url http://127.0.0.1:8895 \
  --model YOUR_MODEL_ID \
  --label my-model-sampled-on \
  --prefix-cache --modes on --sections 1,2 \
  --temperature 1.0 --top-p 1.0 \
  --conc 1,4,8,16,32,64,128 --depths-on 0 \
  --no-dashboard \
  --out results/standard-sampled-on.json
```

### 5. Run OpenAI & Anthropic Tool-Calling Conformance Audit (`7/7`)

```bash
.venv/bin/python benchmarks/tool_audit.py \
  --url http://127.0.0.1:8895 \
  --model YOUR_MODEL_ID \
  --thinking-both \
  --out results/tool-audit.json
```

### 6. Run VulcanBench Frontier v4 (`cii-v4`, 23 Real Coding-Agent Repos)

Install [VulcanBench](https://github.com/Vulcan-AI/VulcanBench) into its own venv, launch our clean reasoning proxy (preserves `reasoning_content`, sets effort, avoids greedy `temp=0` loops on thinking models), and run `cii-v4`:

```bash
# Terminal 1: Clean reasoning proxy on :8896 -> your inference server on :8895
.venv/bin/python benchmarks/vulcan_proxy.py \
  --port 8896 --upstream http://127.0.0.1:8895 --reasoning-effort max

# Terminal 2: Run VulcanBench Frontier v4 (local sandbox, $0 deterministic test suites)
export PATH="$HOME/tools/VulcanBench/.venv/bin:$PATH"
OLLAMA_BASE_URL=http://127.0.0.1:8896/v1 vulcanbench run \
  --suite cii-v4 --model ollama:YOUR_MODEL_ID --effort max \
  --sandbox local --no-judges --max-concurrency 2 --timeout 10800 --max-infra-retries 0
```

### 7. Optional: Read-Only Apple Silicon GPU Power & Thermal-Cap Telemetry (macOS)

No `sudo` required, changes zero system settings — compiles `sensors.c` against `IOReport` + `IOKit` automatically:

```bash
# Live 10-minute capture + JSON summary (run alongside any benchmark)
./thermal/macos_apple_silicon/check.sh 600 results/thermal.jsonl results/thermal-summary.json

# Or summarize an existing JSONL capture
python3 thermal/macos_apple_silicon/report.py \
  --jsonl results/thermal.jsonl \
  --summary-json results/thermal-summary.json
```

---

## Methodology & Fairness Guarantees

- **Zero paid judge models:** All 7 OpenLLMs Intelligence Index pillars and VulcanBench Frontier v4 functional/security tests execute deterministically locally (`$0.00` grading cost).
- **Fixed stratified sampling seed (`20261202`):** Every machine and quant sees the exact same `1,108` questions across HumanEval (`164`), APPS-Competition (`30`), AIME 2025 (`30`), AIME 2026 (`30`), GPQA Diamond (`198`), MMLU-Pro (`200`), BFCL v3 (`256`), and IFEval (`200`).
- **Strict integrity reporting:** Every IQ run counts raw DSML/tool-tag markup leaks, empty replies, length truncations, token-limit kills, and sample errors alongside raw accuracy and aggregate completion `tok/s`.
- **Goodput SLO:** A concurrency tier only passes Goodput SLO when **both** `p95 TTFT < 2.0 s` **and** mean per-stream throughput `> 15.0 tok/s/stream` across 100% succeeded streams.

---

## Live Results & Hardware Recipes

- **Live Multi-Machine Dashboard:** [openllms.bonellisystems.com](https://openllms.bonellisystems.com/)
- **Mac Studio M5 Ultra (512 GiB) DeepSeek-V4.1-Flash Recipe:** [github.com/bonellisystems/DeepSeek-V4.1-Flash-TensorFold-Mac-Studio-M5-Ultra](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-TensorFold-Mac-Studio-M5-Ultra)
- **4× NVIDIA DGX Spark DeepSeek-V4.1-Flash Recipe:** [github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark)

---

## License

Apache License 2.0 — see [`LICENSE`](LICENSE).
