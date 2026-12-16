# OpenLLMs Apples-to-Apples Retina Card Standard (`openllms-card/v2`)

Every machine, cluster, and model repo in the OpenLLMs suite (Mac Studio M5 Ultra, 1×/2×/4× NVIDIA DGX Spark, RTX 5090, RTX 3090, etc.) **MUST** render its headline repository / X / blog Retina card using **`cards/render_retina_card.py`** from a validated **`openllms-card/v2`** JSON file.

This guarantees **strict apples-to-apples comparison** across platforms on both **Intelligence** and **Speed**, while still giving each rig clean, labeled space for platform-specific strengths (e.g., Apple Silicon CLTM thermal proof & 36-turn cold JSON on M5 Ultra; switchless 400G ConnectX-7 RDMA 1P3D disaggregation & DP=1/2/4 scaling on DGX Spark).

> **Mandatory README Companion Table:** Immediately underneath the Retina Card hero image in every repository `README.md`, include the standardized apples-to-apples Markdown table defined in [`cards/README_TABLE_SPEC.md`](README_TABLE_SPEC.md) (covering `c=1` 5-workloads, `c=1..128`/max concurrency, `16K → 1M` cold prefill + `1M` decode, UK AISI IQ v1/v2, and `8w` + `MAX SLO` Voxel Race for both Thinking `OFF` and Effort `low`).

---

## Non-Negotiable Standard Rules

1. **Exact Geometry & Size:** `2400 × 1200 px` (2:1 GitHub Social Preview & X Retina aspect ratio), crisp dark-glass UI, **`< 1.0 MiB` PNG** (auto-quantized/optimized by `render_retina_card.py`).
2. **NEVER Drop Intelligence on Speed Waves (and Vice Versa):**
   - Every card **MUST** populate **all 4 Top KPI Tiles** AND **all 9 Intelligence Pillar Bars** in the Center Column.
   - If a wave ships strictly **bit-exact / lossless** kernel/serving optimizations (`0-bit diff` vs. prior verified IQ wave), carry forward the verified `OpenLLMs IQ v1` & `VulcanBench v4` scores and explicitly tag the badge with the verified wave/mode (e.g., `W4 VERIFIED · 0-BIT DIFF` or `W23 -BEST4`).
   - If a wave modifies precision, quantization, sampling, or harness logic, **re-run** the affected IQ / VulcanBench pillars before updating the card.
3. **Transparent `d=1` vs. Orchestrated / Looped Separation:**
   - The Top KPI #4 headline number **MUST** show pure `d=1` / primary stock composite IQ alongside any optional best-of-N / `-auto` / `-r5` / looped ceiling clearly labeled (never blended silently).
4. **Canonical 4 Top KPI Tiles (Exact Fixed Order):**
   1. **`MAX GOODPUT SLO`** — Highest concurrency `c` passing `0 errors`, `p95 TTFT < 2.0s`, AND `>= 15.0 tok/s/stream` wall goodput, plus aggregate `tok/s`, per-stream `tok/s`, `p95 TTFT`, KV precision, and peak aggregate at cliff.
   2. **`COLD PREFILL (4K → 1M)`** — Live HTTP end-to-end peak cold prefill `tok/s` (engine-only rate shown only as secondary sub-metric if reported), plus `4K / 32K / 128K / 1M` cold rates, multi-needle recall, and warm prefix-cache TTFT.
   3. **`SOLO DECODE (C=1 · 5-WORKLOAD)`** — Primary single-user decode rate (`tok/s`) plus `JSON / Code / Agentic / Think / Prose` breakdown and `1M` context decode rate.
   4. **`OPENLLMS IQ v1 & VULCAN V4`** — Composite IQ (`0–100` across `1,108` fixed-seed items) + `VulcanBench cii-v4` (`X / 23` pass@1) + zero-leak/zero-error status.
5. **Canonical 3-Column Body (Exact Fixed Slots):**
   - **Left Column (`SPEED, GOODPUT SLO & PREFILL`):**
     - Goodput SLO Ladder table (`Conc | Agg t/s | Per-Str | p95 TTFT | Mem/KV | Status`)
     - Cold Prefill Ladder (`4K`, `16K/32K`, `64K/128K`, `1M`)
     - Solo `c=1` 5-Workload Strip (`JSON`, `CODE`, `AGENTIC`, `THINK`, `PROSE`)
     - Hardware Roofline Strip (Memory BW, Power/Thermals, Swap Delta)
   - **Center Column (`INTELLIGENCE CEILINGS`):**
     - **`openllms-card/v3` (Recommended — Frontier IQ v2, VulcanBench Retired) — 9 Non-Saturated Bars in EXACT Fixed Order:**
       1. `BBEH Extra Hard` (230 stratified, 23 BIG-Bench Extra Hard tasks)
       2. `LiveBench` (150 stratified, contamination-free 5-domain)
       3. `MuSR Deductive` (150 stratified, 3 long-narrative domains)
       4. `AIME 25+26` (60 competition math)
       5. `GPQA Diamond` (198 PhD STEM)
       6. `APPS-Competition` (30–50 hard algorithmic coding)
       7. `IFEval Strict` (200 instruction following)
       8. `MMLU-Pro` (200 14-subject broad reasoning)
       9. `BFCL v3 Tools` (256 tool calling + DSML leak guard)
     - **`openllms-card/v2` (Legacy IQ v1 + VulcanBench v4) — 9 Canonical Bars in EXACT Fixed Order:**
       1. `VulcanBench v4` (23 repos)
       2. `HumanEval-164` (164 items)
       3. `AIME 2025` (30 items)
       4. `AIME 2026` (30 items)
       5. `IFEval Strict` (200 items)
       6. `GPQA Diamond` (198 items)
       7. `MMLU-Pro` (200 items)
       8. `BFCL v3 Tools` (256 items)
       9. `APPS-Competition` (30 items)
     - Pack / Mode Showdown Strip (3–4 tiles comparing packs/modes transparently, e.g., `d=1` vs `Q8/Hybrid` vs `Looped T=3` vs `Test-Time -auto/-best`)
     - Voxel Race Strip (`8-World` standard `--thinking low` + optional `MAX-SLO Mega-World`)
   - **Right Column (`ENGINE STACK, VERIFICATION & PLATFORM SPECIFICS`):**
     - 4 Engine / Kernel Win Cards (`2×2` grid)
     - Zero-Compromise Verification Gate Table (`tool_audit 7/7`, bit-exact parity, multi-needle `4K→1M`, thermal/power/swap, and any platform-specific metric such as `CX-7 RDMA 1P3D` or `36-Turn Cold Strict JSON`)
     - 4 Bottom Summary Badges (`MAX SLO`, `COLD PREFILL`, `OPENLLMS IQ`, `VULCAN V4`)

---

## Usage

```bash
# Validate a card JSON against the strict openllms-card/v2 schema
python3 cards/render_retina_card.py --validate-only cards/examples/qwen4_4x_dgx_spark_w24.json

# Render crisp 2400x1200 (< 1 MiB) Retina PNG
python3 cards/render_retina_card.py \
  cards/examples/qwen4_4x_dgx_spark_w24.json \
  --out assets/qwen4-4x-spark-retina-card.png
```
