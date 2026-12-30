# 4× NVIDIA DGX Spark vs. Frontier LLMs — Public Benchmark Results (2026-12-30 08:36 UTC)

Reproducible evaluation produced by [`openllms-bench`](https://github.com/bonellisystems/openllms-bench) and published live at **[openllms.bonellisystems.com](https://openllms.bonellisystems.com/)**.

- **Local Cluster:** `4× NVIDIA DGX Spark` (`GB10 / SM121a`, `512 GiB` aggregate unified memory, switchless ConnectX-7 RoCEv2 ring) running **Pico v2 (Wave 6 Native, 100% unmodified stock `deepseek-ai/DeepSeek-V4.1-Flash-1214` weights, zero abliteration, zero LoRAs)**.
- **Frontier Baselines:** Evaluated under the exact same scoring scripts, containers, headless Chromium WebGL 3D gates, Playwright CUA gym, and provenance firewall (`Claude Opus 5.5/5.6`, `Claude Sonnet 5.5/5.6`, `Claude Haiku 5.5`, `SubQ Savant 1.5`, `GPT-6.2 Astra/Sol`, `GPT-6.3 Astra`, `Grok 4.7`).
- **Mac Studio M5 Ultra:** Intentionally omitted from this publication (pending a clean Stock-only re-run) and will be added in a follow-up update.

## Headline Scorecard (4× DGX Spark Native vs. Frontier)

| Model / Effort | Type | Stages | IQ v2 (10p) | Headroom Det5 | Headroom Full6 | Gambit Up | Gambit RE | AIME 25+26 | GPQA | HLE-Diamond | LiveCode | MAX SLO (tok/s) | Peak (tok/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **DeepSeek-V4.1-Flash-1214-Native-high** | **4× Spark** | 38/38 | 89.67 | 83.81 | 75.72 | 58.56 | 87.20 | 98.34% | 90.91% | 27.50% | 85.00% | `c=64` @ 1,265.7 | 1,758.8 |
| **DeepSeek-V4.1-Flash-1214-Native-medium** | **4× Spark** | 38/38 | 87.68 | 82.83 | 74.78 | 58.96 | 88.39 | 98.34% | 90.91% | 22.50% | 89.00% | `c=64` @ 1,248.2 | 1,748.3 |
| **DeepSeek-V4.1-Flash-1214-Native-low** *(partial)* | **4× Spark** | 35/38 | 87.76 | 79.49 | 72.42 | 59.20 | 84.65 | 98.34% | 89.39% | — | — | `c=128` @ 1,849.3 | 1,849.3 |
| **DeepSeek-V4.1-Flash-1214-Native-off** *(partial)* | **4× Spark** | 37/38 | 74.76 | — | — | 45.19 | 78.10 | 81.66% | 74.75% | 5.00% | 53.00% | `c=128` @ 2,078.1 | 2,078.1 |
| **DeepSeek-V4.1-Flash-1214-Native-max** *(partial)* | **4× Spark** | 30/38 | 87.81¹ | — | — | 63.33 | 84.00 | 98.34% | 92.42% | — | 84.00% | `c=64` @ 1,077.1 | 1,494.5 |
| **Claude-Opus-5.5-med-full** | Frontier | 35/35 | 91.02 | 83.10 | 77.64 | 66.90 | 78.57 | 100.00% | 89.90% | 42.50% | 87.00% | — | — |
| **Claude-Opus-5.6-med-full** | Frontier | 35/35 | 85.24 | 83.04 | 80.36 | 74.71 | 94.35 | 100.00% | 89.90% | 62.00% | 91.00% | — | — |
| **Claude-Sonnet-5.6-med-full** | Frontier | 35/35 | 80.33 | 79.12 | 76.28 | 70.36 | 97.14 | 100.00% | 91.41% | 49.00% | 91.00% | — | — |
| **Claude-Sonnet-5.5-med-full** | Frontier | 35/35 | 82.74 | 73.56 | — | 66.37 | 93.33 | 96.66% | 89.39% | 26.50% | 80.00% | — | — |
| **Claude-Haiku-5.5-med-full** | Frontier | 35/35 | 81.49 | 68.70 | 64.02 | 53.60 | 73.51 | 93.33% | 84.34% | 17.50% | 80.00% | — | — |
| **SubQ-Savant-1.5-med-full** | Frontier | 35/35 | 85.17 | 76.32 | 70.28 | 55.41 | 56.72 | 96.67% | 86.87% | 12.00% | 80.00% | — | — |
| **GPT-6.2-Astra-med-full** | Frontier | 27/27 | — | 81.56 | 80.19 | 69.81 | 83.33 | 96.67% | 94.44% | 73.00% | 92.00% | — | — |
| **GPT-6.2-Sol-med-full** | Frontier | 27/27 | — | 79.85 | 78.89 | 70.59 | 94.44 | 98.34% | 95.45% | 71.00% | 90.00% | — | — |
| **GPT-6.3-Astra-high-full** *(partial)* | Frontier | 25/27 | — | 82.82 | 81.99 | 73.00 | 84.03 | 100.00% | 96.46% | — | 93.00% | — | — |
| **GPT-6.3-Astra-med-full** *(partial)* | Frontier | 26/27 | — | 81.65 | 80.52 | 71.18 | 81.25 | 100.00% | 95.96% | — | 91.00% | — | — |
| **Grok-4.7-med-full** *(partial)* | Frontier | 28/35 | 78.09 | — | — | 62.70 | 73.15 | 50.00% | 91.41% | — | — | — | — |

### Notes & Integrity Disclosures
- **`DeepSeek-V4.1-Flash-1214-Native-high` (`38/38`)** leads every evaluated model on **Frontier Headroom v3 Deterministic 5-Pillar (`83.81`)**, beating `Claude Opus 5.5` (`83.10`), `Claude Opus 5.6` (`83.04`), `GPT-6.3 Astra (high)` (`82.82`), `GPT-6.3 Astra (med)` (`81.65`), `GPT-6.2 Astra` (`81.56`), and `Claude Sonnet 5.6` (`79.12`), while sustaining **`1,265.7 tok/s` MAX Goodput SLO (`c=64`)** and **`1,758.8 tok/s` Peak** locally with **`0` DSML leaks** and **`6/6` Tool Audit**.
- **`Claude Opus 5.6` & `Claude Sonnet 5.6` refusal/fallback grading:** Prompts hard-refused (`stop_reason=refusal`, `0` output tokens) or silently fallen back to another model are graded strictly as `0` credit (`FAIL`) and annotated in the interactive Matrix cliffnotes.
- **`GPT-6.2` / `GPT-6.3` (`codex` CLI headless):** Evaluated on the `27`-stage suite (`IQ v2` 10-pillar text harness skipped on Codex CLI, so `IQ v2` is `—` while `Headroom Det5/Full6`, `Gambit Upstream`, `Open-RE`, and `3D/CUA` are scored identically).
- `¹` **`Native-max` (`30/38`)** scored all 10 IQ v2 pillars cleanly across `iq_v2.json` + `iq_subset.json` (`87.81` equal-weight mean); 8 heavy stages hit strict-gate timeout stragglers under `max` thinking effort.
