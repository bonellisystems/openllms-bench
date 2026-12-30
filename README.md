<p align="center">
  <img src="docs/images/banner.svg" alt="openllms-bench banner" width="100%">
</p>

<p align="center">
  <a href="https://openllms.bonellisystems.com/"><img src="https://img.shields.io/badge/Live_Dashboard-openllms.bonellisystems.com-38bdf8?style=flat-square" alt="Live Dashboard"></a>
  <img src="https://img.shields.io/badge/Stages-47_Atomic_(0_Overlap)-34d399?style=flat-square" alt="47 Atomic Stages">
  <img src="https://img.shields.io/badge/Items-5%2C101_Verified-818cf8?style=flat-square" alt="5,101 Verified Items">
  <img src="https://img.shields.io/badge/Self--Checks-16%2F16_Oracles-22d3ee?style=flat-square" alt="16/16 Oracles">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-fbbf24?style=flat-square" alt="License MITNC-1.0"></a>
</p>

**`openllms-bench`** is the reproducible local, cloud, and CLI LLM evaluation harness behind **[openllms.bonellisystems.com](https://openllms.bonellisystems.com/)**. It grades any OpenAI-compatible `/v1` server (`MLX`, `vLLM`, `SGLang`, `llama.cpp`, `Ollama`, `LM Studio`, `Pico`, `TensorFold`, `Basalt`, `Splash`), native cloud API (`Anthropic`, `OpenAI`, `Google Gemini`, `xAI`, `OpenRouter`), Google Vertex OAuth ADC, or official headless CLI (`claude`, `gemini`, `codex`) under **one uniform orchestrator** with a strict **provenance firewall**.

---

## Published Results: 4× NVIDIA DGX Spark vs. Frontier LLMs (2026-12-30)

Live interactive matrix comparator, per-pillar win highlighting, and playable WebGL 3D / SVG gallery: **[openllms.bonellisystems.com](https://openllms.bonellisystems.com/)** · Full OpSec-verified snapshot: [`docs/results/2026-12-30-4x-spark-vs-frontier/`](docs/results/2026-12-30-4x-spark-vs-frontier/README.md).

> **Highlight:** Running 100% unmodified stock `deepseek-ai/DeepSeek-V4.1-Flash-1214` weights on **4× NVIDIA DGX Spark (Pico v2 Wave 6 Native)**, **`Native-high` (`38/38`)** leads every evaluated model on **Frontier Headroom v3 Deterministic 5-Pillar (`83.81`)** — ahead of `Claude Opus 5.5` (`83.10`), `Claude Opus 5.6` (`83.04`), `GPT-6.3 Astra (high)` (`82.82`), and `GPT-6.2 Astra` (`81.56`) — while sustaining **`1,265.7 tok/s` MAX Goodput SLO (`c=64`)** and **`1,758.8 tok/s` Peak** locally with **`0` DSML leaks** and **`6/6` Tool Audit**. *(Mac Studio M5 Ultra is temporarily omitted pending a clean Stock-only re-run.)*

| Model / Effort | Type | Stages | IQ v2 (10p) | Headroom Det5 | Headroom Full6 | Gambit Up | Gambit RE | AIME 25+26 | GPQA | HLE-Diamond | LiveCode | MAX SLO (tok/s) | Peak (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash-1214-Native-high** | **4× Spark** | 38/38 | 89.67 | **83.81** | 75.72 | 58.56 | 87.20 | 98.34% | 90.91% | 27.50% | 85.00% | `c=64` @ **1,265.7** | **1,758.8** |
| **DeepSeek-V4.1-Flash-1214-Native-medium** | **4× Spark** | 38/38 | 87.68 | 82.83 | 74.78 | 58.96 | 88.39 | 98.34% | 90.91% | 22.50% | 89.00% | `c=64` @ 1,248.2 | 1,748.3 |
| **DeepSeek-V4.1-Flash-1214-Native-low** *(partial)* | **4× Spark** | 35/38 | 87.76 | 79.49 | 72.42 | 59.20 | 84.65 | 98.34% | 89.39% | — | — | `c=128` @ 1,849.3 | 1,849.3 |
| **DeepSeek-V4.1-Flash-1214-Native-off** *(partial)* | **4× Spark** | 37/38 | 74.76 | — | — | 45.19 | 78.10 | 81.66% | 74.75% | 5.00% | 53.00% | `c=128` @ **2,078.1** | **2,078.1** |
| **DeepSeek-V4.1-Flash-1214-Native-max** *(partial)* | **4× Spark** | 30/38 | 87.81¹ | — | — | 63.33 | 84.00 | 98.34% | 92.42% | — | 84.00% | `c=64` @ 1,077.1 | 1,494.5 |
| **Claude-Opus-5.5-med-full** | Frontier | 35/35 | **91.02** | 83.10 | 77.64 | 66.90 | 78.57 | **100.00%** | 89.90% | 42.50% | 87.00% | — | — |
| **Claude-Opus-5.6-med-full** | Frontier | 35/35 | 85.24 | 83.04 | 80.36 | **74.71** | 94.35 | **100.00%** | 89.90% | 62.00% | 91.00% | — | — |
| **Claude-Sonnet-5.6-med-full** | Frontier | 35/35 | 80.33 | 79.12 | 76.28 | 70.36 | **97.14** | **100.00%** | 91.41% | 49.00% | 91.00% | — | — |
| **Claude-Sonnet-5.5-med-full** | Frontier | 35/35 | 82.74 | 73.56 | — | 66.37 | 93.33 | 96.66% | 89.39% | 26.50% | 80.00% | — | — |
| **Claude-Haiku-5.5-med-full** | Frontier | 35/35 | 81.49 | 68.70 | 64.02 | 53.60 | 73.51 | 93.33% | 84.34% | 17.50% | 80.00% | — | — |
| **SubQ-Savant-1.5-med-full** | Frontier | 35/35 | 85.17 | 76.32 | 70.28 | 55.41 | 56.72 | 96.67% | 86.87% | 12.00% | 80.00% | — | — |
| **GPT-6.2-Astra-med-full** | Frontier | 27/27 | — | 81.56 | 80.19 | 69.81 | 83.33 | 96.67% | 94.44% | **73.00%** | 92.00% | — | — |
| **GPT-6.2-Sol-med-full** | Frontier | 27/27 | — | 79.85 | 78.89 | 70.59 | 94.44 | 98.34% | 95.45% | 71.00% | 90.00% | — | — |
| **GPT-6.3-Astra-high-full** *(partial)* | Frontier | 25/27 | — | 82.82 | **81.99** | 73.00 | 84.03 | **100.00%** | **96.46%** | — | **93.00%** | — | — |
| **GPT-6.3-Astra-med-full** *(partial)* | Frontier | 26/27 | — | 81.65 | 80.52 | 71.18 | 81.25 | **100.00%** | 95.96% | — | 91.00% | — | — |
| **Grok-4.7-med-full** *(partial)* | Frontier | 28/35 | 78.09 | — | — | 62.70 | 73.15 | 50.00% | 91.41% | — | — | — | — |

<sub>¹ `Native-max` (`30/38`) scored all 10 IQ v2 pillars cleanly (`87.81` equal-weight mean across `iq_v2.json` + `iq_subset.json`); 8 heavy stages hit strict-gate timeout stragglers under `max` thinking effort. Hard refusals and model fallbacks on Claude 5.6 are graded strictly as `0` credit (`FAIL`) and annotated in the live matrix cliffnotes.</sub>

---

## Why `openllms-bench`? What We Test & Why It Matters

Most popular leaderboards saturate near `95–100%` on frontier models, hide runtime errors behind headline averages, or grade code and 3D tasks with regexes that rubber-stamp broken output. `openllms-bench` is built to keep **granular signal** across frontier models, small models, and quantized weight packs:

- **Anti-Saturation Headroom (`Frontier Headroom v3`):** Pairs `BBEH Extra Hard` (`230`), `LiveBench` (`150`), and `MuSR Deductive` (`150`) with `IFBench` (`300` verifiable constraints), a `256`-item **Paired Quant Holdout** (exact McNemar + Bonett-Price 95% CI), and judged `AA-Omniscience` (`300`, accuracy + non-hallucination penalty).
- **Real Computer Use & GUI Grounding:** Measures both **single-shot visual coordinate grounding** on 4K professional software screenshots (`ScreenSpot-Pro`, `180` items across Dev/CAD/Creative/Scientific/Office/OS) and **closed-loop screenshot-only Playwright execution** (`Browser CUA Gym`, `60` tasks across 6 interactive web app families — including pointer drag-and-drop, scrolling, modals, calendars, and invoice editing).
- **Real Rendered 3D Verification (Not Just Regexes):** Boots generated Three.js pages inside **headless Chromium with WebGL**, enforces zero `pageerror`/`console.error`, zero unauthorized external requests, active `requestAnimationFrame` FPS, non-blank Shannon RGB entropy, and real mouse-drag orbit + wheel-zoom pixel deltas — saving `Hero`, `Orbit`, and `Zoom` PNG angles to the gallery (`voxel_worlds_re`, `aa_3d_re`). Pairs with **Docker 3D CAD IoU** (`mac_codeedit`).
- **Real Multi-File Repository & Sandbox Engineering:** Runs `SWE-bench Verified` (`50` stratified real GitHub issues in offline official `swebench` containers with tamper-proof test restoration), `Terminal-Bench` (`3`), `Terminal-Bench-Science` (`5`), `EnterpriseOps-Gym` (`12`), `GDPval-AA` (`60`), `AA-Briefcase-Lite` (`4`), and `ATLAS-Finance` (`25`).
- **Serving Speed, Long Context & Reliability:** Measures solo `c=1` 5-workload real-world decode (`JSON`, `CODE`, `AGENTIC`, `CHAT`, `PROSE`), barrier-synced **Goodput SLO cliff ladders** (`0` err, `p95 TTFT < 2.0s`, `>= 15.0 tok/s/stream`), cold/warm prefill from **`4K → 1M` tokens** with RULER multi-needle recall, OpenAI/Anthropic **tool-calling conformance**, DSML/tool-tag leak counts, and optional Apple Silicon GPU power/thermal-cap telemetry.

---

## Visual Previews

### Multi-Rig Dashboard & Parallel Assessment Launcher
Launch multiple assessments simultaneously across single nodes, multi-node clusters (with automatic recursive member locking), cloud APIs, and headless CLIs — with live SSE progress, logs, token/wall telemetry, and an interactive visual gallery.

<p align="center">
  <img src="docs/images/dashboard-preview.png" alt="OpenLLMs Multi-Rig Dashboard Preview" width="100%">
</p>

### Live Headless Chromium WebGL 3D Gate & Playwright Computer Use Gym
Every 3D scene and GUI task is executed and graded inside real Chromium — zero syntax-only rubber stamps.

<p align="center">
  <img src="docs/images/visual-3d-cua-preview.png" alt="Headless Chromium WebGL 3D Gate and Browser CUA Gym Preview" width="100%">
</p>

---

## Architecture & Provenance Firewall

<p align="center">
  <img src="docs/images/architecture.svg" alt="openllms-bench architecture and provenance firewall" width="100%">
</p>

```mermaid
flowchart LR
  T["Targets: Local /v1 · Cloud APIs · Vertex ADC · CLIs"] --> O["Dashboard Orchestrator<br/>SQLite WAL · SSE · Cluster Locks"]
  O --> U["Upstream Public (24) + Local Sandbox (1)"]
  O --> D["Offline Docker Sandboxes (8)"]
  O --> R["Open-RE & Chromium Gyms (10)"]
  O --> S["Serving, SLO & Tool Audit (4)"]
  U --> UC["Upstream Composites:<br/>IQ v2 · Headroom v3 · Gambit Upstream Avg"]
  D --> UC
  R --> RC["Separate Open-RE Avg<br/>& Diagnostic Traits (Excluded)"]
  S --> OUT["Scorecard v3.1 · Retina Card v3.1 · OpSec MD"]
  UC --> OUT
  RC --> OUT
```

### Headline Composite Formulas & Gates

| Composite / Gate | Composition & Rule |
|---|---|
| **Continuity IQ v2** | Mean of all **10** `iq_standard.py --tier 2` pillars (**`1,638` items**). Withheld (`null`) if any pillar is incomplete, fast-tier, or error-tainted. |
| **Frontier Headroom v3 (5P Det.)** | Zero-judge mean of `bbeh_extra_hard` (`230`), `livebench` (`150`), `musr_deductive` (`150`), `ifbench_all` (`300`), and `quant_holdout` (`256`). |
| **Frontier Headroom v3 (6P Full)** | The 5 deterministic headroom pillars **+** separately judged `omniscience_all` (`300`, self-judging strictly forbidden). |
| **AA-Omniscience Index (`0–100`)** | $\frac{2}{3}\cdot\text{accuracy\%} + \frac{1}{3}\cdot(100 - \text{hallucination\%})$ — rewards abstaining over confident fabrication. |
| **Gambit Upstream vs. Open-RE Avg** | Clean-room `open_reconstructed` suites (`Open-RE Avg`) and `diagnostic_trait` suites (`PersonalityBench`) are **strictly firewalled** from `Upstream Avg`, `IQ v2`, and `Headroom v3`. |
| **Paired Quant Holdout** | Exact two-sided McNemar `p`-value + Bonett-Price 95% confidence interval on matched `256`-item IDs (`smoke`/`invalid`/`error` rows rejected). |
| **Goodput SLO Gate** | A concurrency rung passes **only** when `0` errors, `p95 TTFT < 2.0 s`, **and** per-stream wall throughput `>= 15.0 tok/s/stream`. |

---

## Complete Benchmark Catalog (`47` Atomic Zero-Overlap Stages · `5,101` Items)

Breakdown by provenance: **`24`** `upstream_public` · **`8`** `docker_sandbox_public` · **`1`** `local_sandbox_public` · **`10`** `open_reconstructed` · **`4`** `serving` (**`4,932`** zero-Docker items + **`169`** offline Docker items = **`5,101`** total).

> **Provenance tags:** `UPSTREAM` = public benchmark dataset · `LOCAL-SBX` = public dataset in scrubbed local Python subprocess · `DOCKER` = public dataset inside offline `--network=none` container · `OPEN-RE` = clean-room zero-Docker reconstructed evaluation (firewalled from upstream averages) · `SERVING` = live endpoint speed/SLO/conformance probe.

### 1. Coding & Terminal (`5` stages)

| Stage ID | Benchmark | Items (Full / Fast) | Provenance | Requirements | What It Tests & Why |
|---|---|---:|---|---|---|
| `iq_humaneval` | HumanEval-164 Rush | `164` | `UPSTREAM` | Zero-Docker | Classic function synthesis + execution speed (`wall s`, `comp tok/s`) for baseline coding sanity. |
| `iq_apps` | APPS-Competition | `30` | `UPSTREAM` | Zero-Docker | Hard competitive programming (algorithm design, edge cases, exact stdin/stdout grading via file-backed verifier). |
| `livecode_local` | LiveCodeBench | `100` / `40` | `LOCAL-SBX` | Zero-Docker | Contamination-resistant stdin/stdout problems stratified by difficulty; isolated subprocess with per-case temp dir. |
| `mac_terminal` | Terminal-Bench | `3` | `DOCKER` | Docker, Tools | Real bash/CLI task execution inside isolated Linux containers (`pass@1` test suite). |
| `swebench_verified_docker` | SWE-bench Verified | `50` / `10` | `DOCKER` | Docker, Tools | Real multi-file GitHub issues across 12 repos in official offline `swebench` images; tamper-proof test restoration; strict `FAIL_TO_PASS` + `PASS_TO_PASS` grading. |

### 2. Math & Science (`6` stages)

| Stage ID | Benchmark | Items (Full / Fast) | Provenance | Requirements | What It Tests & Why |
|---|---|---:|---|---|---|
| `iq_aime` | AIME 2025 + 2026 | `60` | `UPSTREAM` | Zero-Docker | Combined 30+30 olympiad math problems demanding exact multi-step numeric deduction. |
| `iq_gpqa` | GPQA Diamond | `198` | `UPSTREAM` | Zero-Docker | PhD-level physics, chemistry, and biology MCQ resistant to surface guessing. |
| `math_500` | MATH-500 | `500` / `100` | `UPSTREAM` | Zero-Docker | Standard competition math with tuple-safe `\boxed{}`, fraction, numeric, and `\sqrt{}` grading. |
| `mac_science` | Terminal-Bench-Science | `5` | `DOCKER` | Docker, Tools | Scientific computing and simulation workflows executed in Linux containers. |
| `healthbench` | HealthBench Hard | `100` / `40` | `UPSTREAM` | Separate Judge | OpenAI clinical conversations graded against weighted positive and negative-avoidance rubrics. |
| `analyst_agent_re` | AA-AnalystAgent RE | `60` / `18` | `OPEN-RE` | Tools | Messy multi-table CSV/JSON/JSONL quantitative analysis (dedup, joins, FX, splits, BOM, CUPED) with isolated Python tool loop. |

### 3. General Reasoning (`12` stages)

| Stage ID | Benchmark | Items (Full / Fast) | Provenance | Requirements | What It Tests & Why |
|---|---|---:|---|---|---|
| `iq_mmlu_pro` | MMLU-Pro | `200` | `UPSTREAM` | Zero-Docker | Stratified 10-option cross-domain knowledge and reasoning (harder than legacy 4-option MMLU). |
| `iq_ifeval` | IFEval Strict | `200` | `UPSTREAM` | Zero-Docker | Verifiable instruction-following rules (`prompt-strict` & `inst-strict` compliance). |
| `iq_bbeh` | BBEH Extra Hard | `230` / `115` | `UPSTREAM` | Zero-Docker | BIG-Bench Extra Hard anti-saturation reasoning across 10 diverse hard task families. |
| `iq_livebench` | LiveBench | `150` / `100` | `UPSTREAM` | Zero-Docker | Rolling contamination-resistant evaluation stratified across 5 domains. |
| `iq_musr` | MuSR Deductive | `150` | `UPSTREAM` | Zero-Docker | Long-narrative multi-step deductive reasoning (murder mysteries, object placements, team allocation). |
| `ifbench_all` | IFBench | `300` | `UPSTREAM` | Zero-Docker | Out-of-distribution strict/loose constraint following with major headroom over IFEval. |
| `omniscience_all` | AA-Omniscience v1.1 | `300` | `UPSTREAM` | Optional Judge | Public knowledge & hallucination sample scoring accuracy vs. fabrication penalty (`AA` index formula). |
| `global_mmlu_lite` | Global-MMLU-Lite | `300` / `150` | `UPSTREAM` | Zero-Docker | Multilingual MMLU stratified evenly across 15 verified languages. |
| `aa_lcr` | AA-LCR v1.1 | `100` / `50` | `UPSTREAM` | Optional Judge | `~100K`-token multi-document reasoning across real extracted documents. |
| `mlcr_aa` | MLCR-AA | `100` / `40` | `UPSTREAM` | Separate Judge | Multi-visit clinical long-context reasoning (`30K–65K` tok) stratified across difficulty Tiers 1–3. |
| `hle_diamond` | HLE-Diamond | `200` / `50` | `UPSTREAM` | `HF_TOKEN`, Opt. Judge | Gated CAIS Humanity's Last Exam Diamond text slice, stratified across `partition::category`. |
| `personality_bench_re` | PersonalityBench RE | `60` / `20` | `OPEN-RE` | Separate Judge | **Diagnostic trait only** (anti-sycophancy, conciseness, calibration, tone). Excluded from IQ averages. |

### 4. Agentic & Enterprise (`7` stages)

| Stage ID | Benchmark | Items (Full / Fast) | Provenance | Requirements | What It Tests & Why |
|---|---|---:|---|---|---|
| `iq_bfcl` | BFCL v3 Tools | `256` / `64` | `UPSTREAM` | Tools | Berkeley Function Calling Leaderboard v3 accuracy + raw DSML/tool-tag leak auditing. |
| `mac_enterprise` | EnterpriseOps-Gym | `12` | `DOCKER` | Docker, Tools | Enterprise MCP tool workflows executed inside isolated containers. |
| `gdpval_docker` | GDPval-AA | `60` / `12` | `DOCKER` | Docker, Tools, Judge | Real-world office deliverables (`.xlsx`/`.pptx`/`.docx`/`.pdf`) built in offline Docker & rubric-graded. |
| `aa_briefcase_lite` | AA-Briefcase-Lite | `4` / `2` | `DOCKER` | Docker, Tools, Judge | Private-equity due-diligence tasks graded against official binary `checks.jsonl` criteria. |
| `atlas_finance_docker` | ATLAS-Finance | `25` / `8` | `DOCKER` | Docker, Tools, Judge | Investment-banking Excel/memo deliverables graded via section-gated weighted rubrics. |
| `automation_bench_re` | AutomationBench RE | `60` / `20` | `OPEN-RE` | Tools | Multi-step SaaS policy-discovery, refunds, prompt-injection, security IR & proration with hard safety guards. |
| `calendar_bench_re` | AA-CalendarBench RE | `60` / `20` | `OPEN-RE` | Tools | IANA-timezone, DST, buffer, room-equipment & rescheduling tasks with **no UTC given in prompts**. |

### 5. Quant & General (`2` stages)

| Stage ID | Benchmark | Items | Provenance | Requirements | What It Tests & Why |
|---|---|---:|---|---|---|
| `quant_screen` | Paired Screen | `64` | `UPSTREAM` | Zero-Docker | Fast paired screening panel for rapid quant/flag A/B iteration. |
| `quant_holdout` | Paired Holdout | `256` | `UPSTREAM` | Zero-Docker | Confirmation holdout panel computing exact McNemar `p` & Bonett-Price 95% CI between two packs/models. |

### 6. Visual Coding & 3D (`9` stages)

| Stage ID | Benchmark | Items (Full / Fast) | Provenance | Requirements | What It Tests & Why |
|---|---|---:|---|---|---|
| `benchcad` | BenchCAD QA | `24` | `UPSTREAM` | Zero-Docker | Parametric 3D CAD geometry and engineering tolerance QA. |
| `mac_codeedit` | BenchCAD Edit-Bench | `10` | `DOCKER` | Docker | Real 3D CAD editing scored by rendered **3D IoU** inside an isolated container. |
| `mmmu_pro` | MMMU-Pro | `200` / `60` | `UPSTREAM` | Vision | College-level multimodal 10-option image reasoning across both parquet shards (auto-fitted for payload caps). |
| `vials_vision` | VIALS-AA | `161` / `60` | `UPSTREAM` | Vision, Opt. Judge | Multi-image scientific figure reasoning with strict numeric/unit/percent range grading. |
| `svg_visual` | Pelican & SVG Visual | `8` | `OPEN-RE` | Zero-Docker | Vector SVG drawing challenges rendered cleanly for visual inspection (e.g. pelican on a bicycle). |
| `voxel_worlds_re` | Voxel Worlds 3D | `8` / `8` | `OPEN-RE` | Chromium WebGL | 8 standalone Three.js voxel worlds verified by HTML/JS lexer + `node --check` + **headless Chromium WebGL render, FPS, RGB entropy & orbit/zoom gate**. |
| `aa_3d_re` | AA-3D Scenes RE | `12` / `8` | `OPEN-RE` | Chromium WebGL, Opt. Judge | 12 interactive Three.js 3D briefs (7-line AA-3D v2 format: *Form, Animation, Simulation, Behavior, Look, Interaction, Grounding*) with WebGL render/orbit gate + optional VLM screenshot judge. |
| `cyan_spaceport_3d` | Cyan Orbital Spaceport | `1` / `1` | `OPEN-RE` | Chromium WebGL | **Ungraded visual stress check** (progressive reveal + one-shot cinematic flythrough in pure-code Three.js). Always saves HTML & 3 Chromium renders for inspection; excluded from IQ composites. |
| `code2video_re` | Code2Video RE | `12` / `8` | `OPEN-RE` | Zero-Docker | Interactive `1280×720` HTML5 animated explainer compositions (`24K` cap) with strict JS/security lexer checks. |

### 7. Computer Use & GUI (`2` stages)

| Stage ID | Benchmark | Items (Full / Fast) | Provenance | Requirements | What It Tests & Why |
|---|---|---:|---|---|---|
| `screenspot_pro` | ScreenSpot-Pro | `180` / `60` | `UPSTREAM` | Vision | High-res OS/IDE/CAD/Creative/Scientific/Office screenshots (`likaixin/ScreenSpot-Pro`); strict normalized `[0..1000]` click coordinate grading inside exact ground-truth bounding boxes. |
| `browser_cua_re` | Browser CUA Gym RE | `60` / `24` | `OPEN-RE` | Vision, Tools, Chromium | 60 closed-loop `1280×720` screenshot-only Playwright tasks across 6 GUI app families (admin tabs, scrollable table + confirm code, Kanban pointer drag-and-drop, calendar slot picker, invoice grid, occluded file manager). |

### 8. Speed & Serving (`4` stages — local HTTP `/v1` only)

| Stage ID | Benchmark | Items | Provenance | Requirements | What It Tests & Why |
|---|---|---:|---|---|---|
| `c1_5w` | Solo `c=1` 5-Workloads | `45` | `SERVING` | Local `/v1` | 3-rep median decode `tok/s` & TTFT (`ms`) across `PROSE`, `CODE`, `CHAT`, `JSON`, and `~7K`-token `AGENTIC` in Thinking OFF / `low` / `max`. |
| `concurrency_slo` | Concurrency SLO Ladder | `8` rungs | `SERVING` | Local `/v1` | Barrier-synced burst streams (`c=1..128+`) pinning `MAX GOODPUT SLO`, `PEAK AGGREGATE`, and exact cliff concurrency. |
| `tool_audit` | Tool-Calling Audit | `6` checks | `SERVING` | Local `/v1` | Multi-turn tool chains, parallel calls, streaming deltas, strict JSON Schema, and DSML leak audit (Thinking OFF & ON). |
| `standard_prefill` | Prefill & Quality Bench | `9` depths | `SERVING` | Local `/v1` | Cold/warm prefill (`4K→1M`), cache hit %, decode at depth, RULER multi-needle recall, KL divergence, 4K degeneration, peak VRAM & swap delta. |

---

## 12 Built-In Dashboard Presets

| Preset ID | Stages | Label | Best For |
|---|---:|---|---|
| `full_gambit_all` | `37` | Full Gambit · Zero-Docker (All Verified) | Complete ungated zero-Docker run across intelligence, 3D, CUA, and speed. |
| `full_gambit_with_docker` | `45` | Full Gambit · WITH Docker Containers | Everything above **plus** all 8 isolated Docker benchmarks. |
| `docker_agentic_aa` | `8` | Docker · Agentic, Coding & Sandbox Suite | `SWE-bench Verified`, `Terminal-Bench`, `Science`, `EnterpriseOps`, `CodeEdit`, `GDPval`, `Briefcase-Lite`, `ATLAS`. |
| `computer_use_and_3d` | `8` | Computer Use & 3D Showcase | Directly tests GUI grounding, live CUA, WebGL 3D, Cyan Spaceport visual check, CAD QA, SVG, and Code2Video. |
| `full_gambit_text` | `29` | Full Gambit · Text Only | Text-only cloud or local models (excludes vision, Docker, and local serving probes). |
| `tier1_fast_quant` | `7` | Tier 1 · Fast Quant Gate | Fast wave iteration (`IQ Fast` + `Screen 64` + `IFBench 300` + `Tool Audit`). |
| `tier2_iq_v2` | `10` | Tier 2 · Continuity IQ v2 | Coalesced `1,638`-item 10-pillar `inspect_ai` run. |
| `tier3_frontier_v3` | `13` | Tier 3 · Full Frontier IQ v3 | Headline release run (`IQ v2` + `Holdout 256` + `IFBench 300` + `Omniscience 300`). |
| `headroom_only` | `6` | Headroom Anti-Saturation Suite | Just the high-headroom non-saturated pillars. |
| `quant_paired` | `3` | Paired Quant Comparison | `Screen 64` + `Holdout 256` + `IFBench 300` for McNemar A/B pack checks. |
| `visual_coding` | `5` | Visual Coding Showcase | `Pelican SVG` + `Voxel Worlds` + `AA-3D` + `Cyan Spaceport` + `Code2Video`. |
| `speed_wave` | `3` | Speed, SLO & Tool Audit | Local serving speed (`c1_5w` + `concurrency_slo` + `tool_audit`). |

---

## Quick Start

### 1. Install Dependencies (Python 3.12+)

```bash
git clone https://github.com/bonellisystems/openllms-bench.git
cd openllms-bench
./scripts/setup.sh
```

Or manually with `uv`:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m playwright install chromium   # required for WebGL 3D gate & Browser CUA Gym
```

*(Optional extras: start **Docker Desktop** for the 8 container suites; add **`HF_TOKEN`** in Dashboard → API Keys for gated `hle_diamond`.)*

### 2. Launch the Visual Multi-Rig Dashboard (Recommended)

```bash
.venv/bin/python -m dashboard.server --host 127.0.0.1 --port 8765
```

1. Open `http://127.0.0.1:8765` in your browser.
2. Copy [`dashboard/rigs.example.json`](dashboard/rigs.example.json) to gitignored `dashboard/local_rigs.json` (or click **Configure Rigs → Quick Fleet Setup**) to configure your local nodes, clusters, cloud keys, or CLI targets.
3. Click **+ Launch Assessment**, select one or more rigs to run in parallel, pick any of the **12 presets** or custom stages, and monitor live progress, logs, leaderboard scatter plots, and the **Visual Gallery** (Pelican SVG, Voxel/AA-3D with `Hero`/`Orbit`/`Zoom` switcher + `FPS`/`orbit Δ` badges, and CUA screenshots).

### 3. CLI Recipes

```bash
# List all 22 Full Gambit suites and run all 15 oracle + negative-control self-checks
.venv/bin/python benchmarks/full_gambit.py --list
.venv/bin/python benchmarks/full_gambit.py --check

# Run ScreenSpot-Pro + Browser CUA Gym + AA-3D directly
.venv/bin/python benchmarks/full_gambit.py \
  --suite screenspot_pro,browser_cua_re,aa_3d_re \
  --url http://127.0.0.1:8080/v1 --model YOUR_MODEL_ID \
  --fast --out-dir results/cua-3d-fast

# Run Continuity IQ v2 (--tier fast = 443 items, --tier 2 = 1,638 items, --dry-run = verify only)
.venv/bin/python benchmarks/iq_standard.py \
  --url http://127.0.0.1:8080/v1 --model YOUR_MODEL_ID \
  --machine my-rig --label my-model-v2 --effort low --send-effort \
  --concurrency 48 --max-tokens 16384 --tier 2 --out results/iq-v2.json

# Aggregate unified Frontier IQ v3.1 Scorecard
.venv/bin/python benchmarks/frontier_scorecard.py --help

# Local serving speed, SLO cliff ladder, long-context prefill (4K→1M), & tool audit
.venv/bin/python benchmarks/c1_five_workloads.py --url http://127.0.0.1:8080/v1 --model YOUR_MODEL_ID --reps 3 --out results/c1.json
.venv/bin/python benchmarks/bench_concurrency.py --backends http://127.0.0.1:8080/v1 --model YOUR_MODEL_ID --levels 1,4,8,16,32,64,128 --out results/slo.json
.venv/bin/python benchmarks/standard_bench.py --url http://127.0.0.1:8080 --model YOUR_MODEL_ID --label full --sections 1,2,4,5 --no-dashboard --out results/std.json
.venv/bin/python benchmarks/tool_audit.py --url http://127.0.0.1:8080 --model YOUR_MODEL_ID --thinking-both --out results/tools.json

# Validate & render canonical 2400×1200 Retina Card
.venv/bin/python cards/render_retina_card.py --validate-only cards/examples/qwen4_mac_studio_m5_ultra_w19.json
.venv/bin/python cards/render_retina_card.py cards/examples/qwen4_mac_studio_m5_ultra_w19.json --out assets/card.png
```

---

## Integrity, Security & Anti-Gaming Guarantees

- **16/16 Self-Check Oracles & Negative Controls:** `benchmarks/full_gambit.py --check` validates every grader — including booting **real headless Chromium** to run oracle GUI actions across all 6 `browser_cua_re` families and real WebGL 3D rendering against black-screen, JS-error, and static-canvas negative controls.
- **282 Automated Unit Tests:** Covers parsers, graders, provenance firewalls, Docker archive safety, secret redaction, CLI bridges, dashboard state/locking, and regression cases (`python -m unittest discover -s tests`).
- **Fixed Stratified Seeds (`20261202` / `20261223`):** Every model and quant receives the exact same stratified item subsets.
- **Strict Self-Judge Ban & Error Honesty:** `judge_model == model` is blocked across all runners and the dashboard. Incomplete, smoke, cut, refused, error-tainted, or DSML-leaking receipts are surfaced explicitly rather than silently folded into headline scores.
- **Hardened Offline Sandboxes:** Docker tasks run `--network=none`, `--cap-drop=ALL`, `--security-opt=no-new-privileges`, and inspect pulled deliverables in memory (blocking symlinks, traversal, and zip bombs). `SWE-bench Verified` restores all `test_patch` paths to `HEAD` before grading. Chromium 3D verification caches only whitelisted Three.js CDNs and fails on any other external request.
- **Secret & OpSec Hygiene:** Logs, receipts, and exports redact bearer tokens/API keys/URL userinfo. `dashboard/.env` and `dashboard/local_rigs.json` are gitignored.

---

## Documentation, Live Results & License

- **Guides:** [Mac Studio runbook](docs/mac-studio.md) · [Paired quantization guide](docs/quantization.md) · [Public alternatives to Artificial Analysis](docs/open-evaluations.md) · [Retina Card spec](cards/RETINA_CARD_SPEC.md) · [README Table spec](cards/README_TABLE_SPEC.md) · [Apple Silicon thermal telemetry](thermal/macos_apple_silicon/)
- **Key Modules:** [`benchmarks/full_gambit.py`](benchmarks/full_gambit.py) · [`benchmarks/suites/`](benchmarks/suites/) · [`benchmarks/provider_router.py`](benchmarks/provider_router.py) · [`benchmarks/cli_provider_bridge.py`](benchmarks/cli_provider_bridge.py) · [`benchmarks/aa_harness.py`](benchmarks/aa_harness.py) · [`benchmarks/mac_bench.py`](benchmarks/mac_bench.py) · [`benchmarks/quant_compare.py`](benchmarks/quant_compare.py) · [`benchmarks/vulcan_proxy.py`](benchmarks/vulcan_proxy.py) · [`benchmarks/context_compaction.py`](benchmarks/context_compaction.py) · [`dashboard/server.py`](dashboard/server.py)
- **Live Results:** [openllms.bonellisystems.com](https://openllms.bonellisystems.com/) · [Qwen4-35B-A3B Mac Studio M5 Ultra](https://github.com/bonellisystems/Qwen4-35B-A3B-Mac-Studio-M5-Ultra) · [4× DGX Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark) · [2× DGX Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark) · [1× DGX Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark) · [DeepSeek-V4.1-Flash Mac Studio M5 Ultra](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-TensorFold-Mac-Studio-M5-Ultra) · [DeepSeek-V4.1-Flash 4× DGX Spark](https://github.com/bonellisystems/DeepSeek-V4.1-Flash-Pico-4x-DGX-Spark) · [RTX 5090](https://github.com/bonellisystems/Qwen4-35B-A3B-RTX5090-24GB) · [RTX 3090](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-RTX3090)

## License

MIT + No Claude (MITNC-1.0). See [`LICENSE`](LICENSE).
