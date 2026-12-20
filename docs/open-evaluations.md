# Which Artificial Analysis evaluations can we run locally?

Research snapshot, 19 December 2026 · [Evaluation directory](https://artificialanalysis.ai/evaluations) · [Published protocol](https://artificialanalysis.ai/methodology/intelligence-benchmarking) · [DeepSeek 1214 model page](https://artificialanalysis.ai/models/deepseek-v4-1-flash)

For a pack decision, start with the [paired quantization screen](quantization.md). Spend agent time on the finalists. **The strongest additions to the existing IQ suite are IFBench, fresh LiveCodeBench problems, EnterpriseOps-Gym and a pinned slice of Terminal-Bench-Science.** Each adds a different test of the model. Keep HumanEval for historical continuity and speed. A score near 164/164 has little room to separate two good packs.

## What can be reconstructed

Each row below traces Artificial Analysis's published methodology to its upstream dataset, open harness, and grader. The published methodology supplies the weighting arithmetic (`4 × 25%` categories across **nine evaluations** in [Intelligence Index v5.1](https://artificialanalysis.ai/evaluations/artificial-analysis-intelligence-index)); all other current rows below are separate diagnostics. Run `python benchmarks/aa_harness.py matrix`, `check`, `plan`, or `normalize` to inspect exact public/private coverage (`25%` full public, `15%` partial public, `15%` gated/private-judge, `45%` private) and emit reproducible Harbor + `mini-swe-agent` (`-k`, `--base-url`, nested `step_limit`), `Stirrup` Python SDK notes, `mac_bench.py` v5, and `agentperf-local run` commands.

The weights below are points out of 100. Each component is a fraction from 0 to 1. The count after × is independent attempts per task. Average first-attempt outcomes over repeats for pass@1. A best-of-three score and the proportion passing all three attempts answer different questions.

| Domain · points | AA task × runs | Best public starting point | What changes locally |
|---|---|---|---|
| Work · 15 | [Briefcase v1.1](https://artificialanalysis.ai/evaluations/aa-briefcase) 91 × 1 | [AA-Briefcase-Lite](https://huggingface.co/datasets/ArtificialAnalysis/AA-Briefcase-Lite) | One week of a different scenario, four deliverables. Files, prompts and checks are available. Grade formulas and facts first, then blind presentation comparisons. AA freezes its panel Elo and clips (Elo − 500) / 2000 to [0,1]. A local win rate has a different scale. |
| Work · 5 | AutomationBench 1.5, 100 × 3 | [Zapier AutomationBench](https://github.com/zapier/AutomationBench) | 30 public tasks use assertions and guardrails. Zapier explicitly calls them easier and differently distributed than the private set. For more depth use EnterpriseOps below. |
| Work · 5 | [GDP.pdf v1.1](https://artificialanalysis.ai/evaluations/gdp-pdf) 100 × 5 | [Surge harness](https://github.com/surge-ai/gdp-pdf) | Two bundled Harbor examples. Verify access to further tasks. PDF tools and agentic judges are required for the original all-criteria pass. Budget for grading separately. |
| Coding · 15 | [FrontierCode 2.0](https://artificialanalysis.ai/evaluations/frontiercode-2-0) 132 × 3 | [SWE-bench Pro public](https://github.com/scaleapi/SWE-bench_Pro-os) or [SWE-bench Verified](https://github.com/SWE-bench/SWE-bench) | Private maintainer acceptance tasks. Public bug-fix tests cover part of this. Replay each patch on a clean checkout with held-out tests. |
| Coding · 10 | [Terminal-Bench 4.1](https://www.tbench.ai/news/terminal-bench-4-1) 66 × 3 | [Tagged tasks and verifiers](https://github.com/harbor-framework/terminal-bench/tree/v4.1.0) | Strong direct match. AA uses mini-swe-agent with up to 500 steps. The 4.0 tasks stayed fixed but verifiers changed. Record verifier version even on replay. |
| Science · 15 | [Terminal-Bench-Science 0.1](https://artificialanalysis.ai/evaluations/terminal-bench-science) 70 × 3 | [Tagged science tasks](https://github.com/harbor-framework/terminal-bench-science/tree/v0.1.0) | Strong direct match. AA allows 1,000 steps. Use the release, since main has more tasks. Start with one short oracle-verified task per discipline. |
| Science · 10 | [FrontierPhysics](https://artificialanalysis.ai/evaluations/frontierphysics) 54 × 3 | [SciCode](https://github.com/scicode-bench/SciCode) plus additional physical-science tasks held out of the previous slice | Private research problems with manuscript judges. Test numerical results and tolerances locally. This misses the publication-quality review. |
| General · 15 | [Omniscience v1.1](https://artificialanalysis.ai/evaluations/omniscience) 3,000 × 1 | [AA-Omniscience-Public-v1.1](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public-v1.1) | 300 questions, six domains, published grading prompt. Keep correct, wrong, partial and abstention separate. AA uses 10 × accuracy + 5 × (1 − hallucination rate) in the index. Its standalone net score is different. Calibrate a frozen local matcher against blind human labels. |
| General · 10 | HLE-Diamond 1,000 × 1 | [CAIS HLE-Diamond](https://huggingface.co/datasets/cais/hle-diamond) | Access agreement required. Keep items private. Split knowledge/reasoning and text/image. Exact extraction works for a subset, the remainder need semantic matching. |

The private tasks, judge configurations and reference population prevent an exact local reconstruction. A local total should carry its own name and version. Publish all denominators, suppress the total for missing components, and never compare it numerically to AA's index. A four-domain summary is only useful after all four domains have credible coverage.

## Other current evaluations

**Availability** refers to the source linked in that row. Public code, downloadable data and a self-contained grader are three separate things. Check the upstream data terms before reuse or redistribution. Keep inputs and raw logs outside public result repos.

| AA evaluation | Local source | Coverage and grading |
|---|---|---|
| AA-3D v2 | [Briefs](https://artificialanalysis.ai/evaluations/aa-3d) · [Protocol](https://artificialanalysis.ai/methodology/aa-3d) | 15 public briefs plus private tasks. Check scene health before blind interaction votes. Requires a consistent GPU renderer. |
| APEX-Agents | [Mercor data](https://huggingface.co/datasets/mercor/apex-agents) · [Archipelago](https://github.com/Mercor-Intelligence/archipelago) | Public task worlds and grading code. Rubrics can still call judges. Isolate and reset file state. |
| AA-AnalystAgent | [BIRD Mini-Dev](https://github.com/bird-bench/mini_dev) plus [FinQA](https://github.com/czyssrs/FinQA) | Private. SQL execution and table arithmetic are inexpensive, narrower substitutes for open-ended Python analysis. |
| Harvey LAB v1.1 | [Harvey examples](https://github.com/harveyai/harvey-labs) | Examples only. The 120-task set and its panel are private. Check citations independently. |
| EnterpriseOps-Gym | [ServiceNow](https://github.com/ServiceNow/EnterpriseOps-Gym) | Strong candidate. Resettable MCP services and SQL final-state verifiers. Pin the oracle subset and exclude setup failures. Use synthetic accounts only. |
| PersonalityBench | [Anthropic model-written evals](https://github.com/anthropics/evals) | Proxy for traits such as sycophancy. AA's full prompt set is private. Keep tone out of correctness. |
| GPQA Diamond | [GPQA](https://huggingface.co/datasets/Idavidrein/gpqa) | Already in IQ. Access conditions apply. Freeze answer order, extract one choice, publish no questions. |
| ITBench | [ITBench-AA](https://huggingface.co/datasets/ArtificialAnalysis/ITBench-AA) | 40 public of 59. Use offline incident snapshots. Entity alias matching can change results. |
| MMMU-Pro | [MMMU](https://github.com/MMMU-Benchmark/MMMU) · [data](https://huggingface.co/datasets/MMMU/MMMU_Pro) | Visual input, choice scoring. Lock image resizing, input mode and parser. Skip on text-only endpoints. |
| IFBench | [AllenAI](https://github.com/allenai/IFBench) | Rule-based. AA uses 294 single-turn prompts × 5 and prompt-level loose accuracy. Save strict alongside it. Distinct from IQ's IFEval. |
| MLCR | [Wisedocs](https://github.com/Wisedocs-AI/medical-long-context-reasoning) | Public alternative. AA's 60 hardest-tier cases are held out. Requires rubric review. |
| Code2Video | [HeyGen briefs](https://www.heygen.com/research/introducing-code2video-benchmark) · [HyperFrames](https://github.com/heygen-com/hyperframes) | 39 public briefs in AA's 114. Render HTML on a fixed clock and inspect keyframes. Preference judges cost extra. |
| HealthBench | [OpenAI simple-evals](https://github.com/openai/simple-evals) | Public reference harness and rubric grading. Keep the Professional subset, judge and length adjustment explicit. |
| CritPt v2 | [CritPt](https://github.com/CritPt-Benchmark/CritPt) | Official grading service required. Use SciCode tests for fully offline grading. |
| VIALS | [Handshake](https://github.com/Handshake-AI-Research/VIALS) | 161 scientific-image tasks. Record image-tool availability and answer matcher. |
| Multimodal Knowledge Agent | [Google public split](https://huggingface.co/datasets/google/multimodal-knowledge-agent) | Private AA set. Public file tasks still need a rubric judge and often external tools. |
| AA-CalendarBench | [EnterpriseOps-Gym calendar/email](https://github.com/ServiceNow/EnterpriseOps-Gym) | Private. Check time zones, attendee state, cancellations and forbidden edits in the simulator. Report all-five reliability separately. |
| ATLAS-Finance | [ATLAS-Finance](https://huggingface.co/datasets/handshake-ai-research/ATLAS-Finance) | AA combines 50 public and 50 private. Recalculate formulas and perturb inputs before reviewing presentation. |
| TinkerBench | [Thinking Machines](https://github.com/thinking-machines-lab/tinkerbench) | Ten public of twenty. Training service, budget and hidden grading make this unsuitable for frequent local screens. |

## Legacy crosswalk

| Legacy evaluation | What can be run |
|---|---|
| GDPval v2.1 | [OpenAI GDPval](https://huggingface.co/datasets/openai/gdpval) public deliverables. AA's historical Elo requires its comparison pool. |
| τ³-Banking · τ²-Telecom | [Sierra τ-bench](https://github.com/sierra-research/tau2-bench), banking_knowledge and telecom. Pin the simulator and grader. Banking had a grading fix in v1.0.1. |
| Terminal-Bench 2.1 · 4.0 · Hard | [Registry](https://www.tbench.ai/registry) and [4.0 tag](https://github.com/harbor-framework/terminal-bench/tree/v4.0.0). Historical Hard was a filtered subset. Prefer 4.1 for new results. |
| FrontierCode 1.1 | Private. Same SWE-bench alternatives as 2.0. |
| AA-LCR v1.1 | [AA-LCR](https://huggingface.co/datasets/ArtificialAnalysis/AA-LCR). Under review in the reference. Keep as diagnostic alongside the existing RULER depth ladder. |
| SciCode | [Code and tests](https://github.com/scicode-bench/SciCode). Pin numerical dependencies and distinguish subproblem from whole-problem passes. |
| Humanity's Last Exam | [CAIS HLE](https://huggingface.co/datasets/cais/hle). Gated, mixed modalities and semantic grading. Avoid double-counting overlapping Diamond questions. |
| CritPt | [Original challenges](https://huggingface.co/datasets/CritPt-Benchmark/CritPt). External verifier and version-specific answers. |
| MMLU-Pro | [TIGER-Lab](https://github.com/TIGER-AI-Lab/MMLU-Pro). IQ already samples 200. |
| LiveCodeBench | [Harness](https://github.com/LiveCodeBench/LiveCodeBench). Select unseen dated medium/hard problems, freeze tests and isolate execution. Do not assume a release date proves absence of training overlap. |
| MATH-500 · AIME 2025 | [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) plus existing IQ AIME. Symbolic equivalence versus integer answers. Check for ceiling effects. |
| Global-MMLU-Lite | [Cohere](https://huggingface.co/datasets/CohereLabs/Global-MMLU-Lite). Report macro by language and choice order. |

## Choose a harness by what it measures

- Use [`benchmarks/aa_harness.py`](../benchmarks/aa_harness.py) (`check`, `plan`, `normalize`) to verify local prerequisites and emit AA-aligned command plans for Harbor (`--n-samples`/`-k`, `--base-url`, nested `--agent-kwarg 'config={"agent":{"step_limit":...}}'`), `Stirrup` (Python SDK only), `mac_bench.py` v5, and `agentperf-local run` without fabricating a composite AA v5.1 index when private evaluations are absent.
- Keep [Inspect](https://inspect.aisi.org.uk/) and [Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals) for established single-turn tasks. Preserve sample logs and scorer names. The current IQ script deletes temporary logs unless passed `--log-dir`.
- Use [Harbor](https://github.com/harbor-framework/harbor) with pinned tasks, agent and separate verifier environments for terminal work. Run the reference solution repeatedly and a no-op negative control on each host architecture before accepting a task. Check image manifests for ARM64 on Spark and Apple Silicon. If a task needs x86, run the same isolated x86 worker for both servers and disclose the network hop.
- [Stirrup](https://github.com/ArtificialAnalysis/Stirrup) is AA's open agent framework for many work tasks. It doesn't supply the hidden tasks or turn a judge-based test into an offline verifier.
- [AA agentperf-local](https://github.com/ArtificialAnalysis/aa-agentperf-local) replays eight recorded tasks, 168 turns, with fixed output lengths in the default profile. It measures serving speed. Its six-turn mini replay is a setup check. Verify that a custom server honors exact lengths and reports context capacity. For end-to-end efficiency, let the same model stop naturally on scored work.
