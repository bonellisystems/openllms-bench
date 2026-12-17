# OpenLLMs Canonical README Benchmark Table Standard

Every model/rig repository in the OpenLLMs suite **MUST** place the following standardized benchmark table **immediately underneath the Retina Card hero banner** in `README.md`. This ensures strict apples-to-apples scanning across `DeepSeek-V4.1-Flash-1214`, `DeepSeek-V4.1-Flash-1017`, `Qwen4-35B-A3B`, 4× DGX Spark, and Apple Mac Studio M5 Ultra.

---

## Mandatory Sections & Exact Row Order

All throughput rows **MUST** report **both Thinking OFF (`reasoning_effort=none` / disabled) and Effort `low` (`reasoning_effort=low`)** side-by-side (never silently hide one mode or mix greedy `T=0` with sampled `T=1.0` without explicit labels).

### 1. Single-User (`c=1`) 5-Workload Decode (`tok/s` · 3-rep median)
- `Prose`
- `Code`
- `Chat`
- `JSON`
- `Agentic`

### 2. Concurrency Ladder (`Aggregate tok/s` · `Per-Stream` · `p95 TTFT`)
- `c=1`
- `c=4`
- `c=8`
- `c=16`
- `c=32`
- `c=64`
- `c=96`
- `c=128` *(or max active slots on the engine, e.g., `c=126` on Pico v2)*
- **`Peak Aggregate`** *(highest aggregate `tok/s` across all tested `c`)*
- **`Max Goodput SLO`** *(highest `c` passing `0` errors, `p95 TTFT < 2.0s`, and `>= 15.0 tok/s/stream`)*

### 3. Long-Context Cold Prefill (`4K → 1M`, `tok/s`) & 1M Depth Decode
- `4K` cold prefill (`tok/s`)
- `8K` cold prefill (`tok/s`)
- `16K` cold prefill (`tok/s`)
- `32K` cold prefill (`tok/s`)
- `64K` cold prefill (`tok/s`)
- `128K` (`131K`) cold prefill (`tok/s`)
- `256K` (`262K`) cold prefill (`tok/s`)
- `512K` (`524K`) cold prefill (`tok/s`)
- `1M` cold prefill (`tok/s` + warm `1M` TTFT `ms`)
- **`Decode @ 1M Depth`** (`tok/s` for `OFF` & `low` at `~1.00M` context)

### 4. Intelligence Benchmarks (UK AISI `inspect_ai` · `$0` Local Grading · VulcanBench Retired)
- **OpenLLMs IQ v1 (`--tier 1`, `1,108` items):** Composite (`0–100`), `AIME 2025`, `AIME 2026`, `HumanEval-164`, `IFEval Strict`, `GPQA Diamond`, `APPS-Competition`, `MMLU-Pro`, `BFCL v3`, Integrity (`leaks / empty / cut / err`)
- **OpenLLMs Fast Gate (`--tier fast`, `443` items) & Frontier IQ v2 (`--tier 2`, `1,638` items — VulcanBench Replacement):** `BBEH Extra Hard` (`115`/`230`), `LiveBench` (`100`/`150` contamination-free), `MuSR Deductive` (`150`) — mark `Pending` until run, never omit the rows.

### 5. Voxel World Building Benchmark (`ciru-ai/voxel-race`)
- **`8 Worlds`** (built/WebGL pass count, wall time, peak & avg aggregate `tok/s`, output tokens)
- **`MAX SLO Worlds`** (world count = Max Goodput SLO concurrency, pass count, wall time, peak & avg aggregate `tok/s`)

---

## Copy-Paste Template (Place Directly Under Retina Card Image)

```markdown
## Canonical Benchmark Table (Thinking OFF & Effort `low`)

### Speed, Concurrency & Long-Context (`4K → 1M`)

| Metric | Thinking OFF | Effort `low` | Notes / Comparison |
|---|---:|---:|---|
| **`c=1` Prose** (`tok/s`) | — | — | 3-rep median |
| **`c=1` Code** (`tok/s`) | — | — | 3-rep median |
| **`c=1` Chat** (`tok/s`) | — | — | 3-rep median |
| **`c=1` JSON** (`tok/s`) | — | — | `9/9` valid JSON |
| **`c=1` Agentic** (`tok/s`) | — | — | `9/9` valid tools, `0` leaks |
| **`c=1` Concurrency** (agg `tok/s`) | — | — | `p95` TTFT |
| **`c=4` Concurrency** (agg `tok/s`) | — | — | `p95` TTFT |
| **`c=8` Concurrency** (agg `tok/s`) | — | — | `p95` TTFT |
| **`c=16` Concurrency** (agg `tok/s`) | — | — | `p95` TTFT |
| **`c=32` Concurrency** (agg `tok/s`) | — | — | `p95` TTFT |
| **`c=64` Concurrency** (agg `tok/s`) | — | — | `p95` TTFT |
| **`c=96` Concurrency** (agg `tok/s`) | — | — | `p95` TTFT |
| **`c=128` / Max Slots** (agg `tok/s`) | — | — | `p95` TTFT |
| **Peak Aggregate** (`tok/s`) | — | — | Concurrency & `p95` |
| **Max Goodput SLO** (`<2s` p95 & `≥15/u`) | — | — | Max passing `c`, agg & per-stream |
| **Cold Prefill `4K`** (`tok/s`) | — | — | Exact depth + warm `4K` TTFT |
| **Cold Prefill `8K`** (`tok/s`) | — | — | Exact depth + warm `8K` TTFT |
| **Cold Prefill `16K`** (`tok/s`) | — | — | — |
| **Cold Prefill `32K`** (`tok/s`) | — | — | — |
| **Cold Prefill `64K`** (`tok/s`) | — | — | — |
| **Cold Prefill `128K`** (`tok/s`) | — | — | Warm TTFT |
| **Cold Prefill `256K`** (`tok/s`) | — | — | — |
| **Cold Prefill `512K`** (`tok/s`) | — | — | — |
| **Cold Prefill `1M`** (`tok/s`) | — | — | Exact depth + warm `1M` TTFT |
| **Decode @ `1M` Depth** (`tok/s`) | — | — | `128` out tok @ `~1.00M` prompt |

### Intelligence (UK AISI `inspect_ai`) & Voxel World Building

| Benchmark | Result (`low` / `d=1`) | Notes |
|---|---:|---|
| **OpenLLMs IQ v1 Composite** (`1,108` items) | — | `0/0/0/0/0` leaks/empty/cut/kill/err |
| **AIME 2025 / AIME 2026** (`30 + 30`) | — | Combined `X/60` |
| **HumanEval-164 Rush** (`164`) | — | Wall time & comp `tok/s` |
| **IFEval Strict** (`200`) | — | Prompt-strict / loose |
| **GPQA Diamond** (`198`) | — | Graduate STEM |
| **APPS-Competition** (`30`) | — | Hard algorithmic coding |
| **MMLU-Pro** (`200` stratified) | — | 14 subjects |
| **BFCL v3 Tools** (`256` stratified) | — | `0` DSML leaks |
| **BBEH Extra Hard** (`115` fast / `230` v2) | — | Frontier IQ v2 (zero saturation) |
| **LiveBench** (`100` fast / `150` v2) | — | Contamination-free 5-domain |
| **MuSR Deductive** (`150` v2) | — | Long-narrative multi-step |
| **Voxel Race — 8 Worlds** (`ciru-ai/voxel-race`) | — | Built/WebGL, wall, peak & avg `tok/s` |
| **Voxel Race — MAX SLO Worlds** | — | Max SLO `c` worlds, pass rate, peak `tok/s` |
```
