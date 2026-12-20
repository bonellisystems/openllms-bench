# Independent audit of OpenLLMs Bench

## Assignment for a fresh session

Audit [bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench) from first principles. Find reproducible bugs, inaccurate measurements and limitations that matter when choosing between local models. Work through the review and return findings with evidence. Leave the implementation unchanged during this assignment. Keep new probes, fixtures and notes in a fresh ignored directory under `results/`.

**The decision to support** is whether a quantized pack retains enough capability relative to the full-weight reference and completes useful work more efficiently. A second question is how complete deployments compare across models or machines. Distinguish those two claims. We care about task quality across domains, elapsed time to a correct result, total generated tokens, responsiveness under load and the quality of visual outputs. There is no expected winner, score gap or required number of findings.

The intended deployments include a 512 GB Mac Studio M5 Ultra and one, two or four DGX Sparks. Model families of interest include Qwen4-35B-A3B and DeepSeek-V4.1-Flash-1214. The project uses public tasks and local protocols. Artificial Analysis provides context for coverage. Treat each claim of comparability as something to establish independently.

**Keep live inference paused.** Do not contact a running model, router, cloud inference API or real user service, even on localhost. Do not load weights, use real credentials or start a hardware benchmark. Local calculations, synthetic fixtures, test servers you create on ephemeral loopback ports, public dependency and data downloads, and isolated Docker controls are in scope. Never execute model submissions or dataset-provided code directly on the host.

## 1. Start without prior conclusions

Use a new chat with no previous transcript or review summary. Honor applicable repository and user instructions. Before opening the implementation, tests, project narratives or prior results, write down what would justify each decision above. Define the comparison unit, what must stay fixed, the measurements and their denominators, and what evidence would make you withhold a conclusion.

The existing Windows workspace is `D:\BUILT-TOOLS\openllms-bench`. Start in its root. For a clean checkout on another host, use an empty parent directory and run

```sh
git clone --depth 1 --branch main https://github.com/bonellisystems/openllms-bench.git
cd openllms-bench
```

Record the actual checkout and working tree before investigating.

```sh
git status --short --branch
git rev-parse HEAD
git remote get-url origin
git ls-files benchmarks scripts cards thermal
```

Review the current checkout. The code baseline when this brief was written was `21ac2f326f084dceb5cb63b0e23234ea4e4ecdb2`. Later commits may exist. Record material differences without resetting the user's checkout. Preserve untracked files, including the owner's `Artificial-Analysis-Benchmarks-Reference-2026-12-19.md` if present.

Defer Git history, old review documents, prior logs, issue discussions and existing regression tests until you have recorded your own hypotheses and first results. Read the implementation and primary dataset specifications independently. Treat comments as claims to check. If earlier findings were already visible, disclose that exposure. Do not spend the review trying to recreate a historical bug list.

## 2. Trace the system

Follow a task from source data through selection, request construction, generation, grading, persistence, comparison and the output a person actually sees. Cover the Mac and paired workflows first, then follow the other measurement paths across the repo. Keep a coverage ledger by component and platform.

| Area | Entry points relative to the repository root |
|---|---|
| Mac workflow | `benchmarks/mac_bench.py` implements `prepare`, `check`, `run`, `judge`, `replay` and `report` |
| Sources, task selection and grading | `benchmarks/mac_panels.py`, `benchmarks/quant_panels.py`, `benchmarks/mac_grading.py` |
| Standalone paired measurements and statistics | `benchmarks/quant_compare.py` |
| Code, CAD and stateful tasks | `benchmarks/mac_cad.py`, `benchmarks/mac_enterprise.py`, `benchmarks/mac_ops_controls.py`, `benchmarks/mac_terminal.py` |
| Visual output, comparison and load | `benchmarks/mac_load.py`, `benchmarks/bench_concurrency.py`, `benchmarks/mac_report.py`, `benchmarks/quant_gallery.py` and its HTML template |
| IQ, long context, tools and single-user workloads | `benchmarks/iq_standard.py`, `benchmarks/_macos_fork_site/`, `benchmarks/standard_bench.py`, `benchmarks/tool_audit.py`, `benchmarks/c1_five_workloads.py` |
| Proxy, context handling, published metrics and setup | `benchmarks/vulcan_proxy.py`, `benchmarks/context_compaction.py`, `cards/`, `thermal/`, `scripts/`, `requirements.txt` |

For each material claim, derive an expected result independently before running the production path. Use hand-verifiable cases, independent implementations or the exact upstream release. A second call to the production scorer cannot establish its correctness. For sampled data, choose and record your sampling rule before inspecting the keys. Solve the selected tasks with keys hidden, then reconcile disagreements against the source.

Use neutral labels such as A and B. Construct complete synthetic runs whose true outcomes, token counts and timing relationships you control. Include valid cases and counterexamples. Change one factor at a time and predict the result before executing. Trace the same evidence into JSON, HTML, galleries or cards where applicable. Quantify any effect on an actual decision. Distinguish implementation defects, source-data issues, experimental design limits and environmental failures.

## 3. Reproduce locally

Use Python 3.12, Git and `uv`. Run commands from the repo root. Use a unique folder if `results/independent` already exists. Existing local environments and caches are optional. Treat their contents as unverified inputs.

**Windows PowerShell** can create an isolated review environment with

```powershell
$env:PYTHONUTF8 = "1"
uv venv --python 3.12 results/independent/venv
$py = "results/independent/venv/Scripts/python.exe"
uv pip install --python $py -r scripts/mac-requirements.txt
& $py -m nltk.downloader -q -e punkt punkt_tab stopwords averaged_perceptron_tagger_eng
& $py benchmarks/mac_bench.py --help
```

**macOS or Linux** can use the same dependency set with

```bash
uv venv --python 3.12 results/independent/venv
py=results/independent/venv/bin/python
uv pip install --python "$py" -r scripts/mac-requirements.txt
"$py" -m nltk.downloader -q -e punkt punkt_tab stopwords averaged_perceptron_tagger_eng
"$py" benchmarks/mac_bench.py --help
```

The following examples use PowerShell. In Bash replace the leading `& $py` with `"$py"`. Inspect the entry points before running them. These commands prepare public data and exercise local checks without a model.

```powershell
& $py benchmarks/mac_bench.py prepare --suite core,holdout,svg
& $py benchmarks/mac_bench.py check --suite core,holdout,svg
& $py benchmarks/mac_bench.py check --suite ifbench-all,benchcad-all,omniscience-all
& $py benchmarks/mac_bench.py check --suite svg-load
```

The default data cache is `results/quant-cache`. Some data-dependent tests look there specifically. For an independent download or a separate terminal checkout, use `--cache results/independent/cache`. A local `results/local-test-cache` may also exist. Verify pinned revisions and checksums. Keep raw answers, hidden tests and downloaded data local.

For the container checks use an isolated Linux Docker engine with no sensitive host access. Some images need amd64 emulation on Apple Silicon. Allow several GB for data and images, Git LFS where requested and substantial CPU time. Record which checks finish and restore any service you started to its initial state.

```powershell
& $py benchmarks/mac_bench.py check --suite livecode,codeedit,enterprise --cache results/independent/cache
& $py benchmarks/mac_bench.py check --suite science,terminal --cache results/independent/cache
```

`run`, `judge`, the concurrency ladder and `scripts/setup_mac.sh --smoke` can send inference requests. For end-to-end probes supply your own temporary HTTP fixture explicitly, with dummy authentication and no forwarding. Avoid all default server URLs. Use separate output directories for each trial. Replay only your own fixtures after reviewing what their graders execute.

## 4. Reconcile after the independent pass

Freeze your preliminary findings before opening existing tests or previous audit material. Now compare against `README.md`, `docs/mac-studio.md`, `docs/quantization.md`, `docs/open-evaluations.md`, the tests and the source releases. Read `docs/mac-audit*.md` and commit history last. Label any additional leads learned there separately and reproduce them on the reviewed revision.

The documented standard Mac suite has 456 tasks. Its core has 150, including a 64-item screen. A separate holdout has 256. There are eight fixed SVG briefs and five container panels. Expanded panels, connectivity smoke tests, visual load and the IQ tiers have their own purposes. Verify those counts, relationships and scoring rules against actual manifests.

Use the review environment for the Mac and paired regression suites.

```powershell
& $py -m unittest discover -s tests -p "test_mac_*.py" -v
& $py -m unittest discover -s tests -p "test_quant_*.py" -v
& $py -m unittest discover -s tests -p "test_audit*.py" -v
& $py -m unittest discover -s tests -p "test_vulcan*.py" -v
```

The IQ runner uses a separate dependency set including Inspect and LiveBench. Inspect `scripts/setup.sh` before using it in a disposable checkout on a compatible host. It creates `.venv` and configures macOS process behavior. In that environment use `.venv/bin/python -m unittest discover -s tests -p 'test_iq_*.py' -v`. With both dependency sets present, full discovery is `python -m unittest discover -s tests -v` using that environment's interpreter. Record skips, missing optional logs, downloads and platform restrictions. A Windows run cannot establish native Apple Silicon or DGX behavior.

## 5. Return an evidence-based review

Lead with which decisions the evidence supports, which to withhold and why. Rank verified findings by their impact. For each give the reviewed SHA, file and line, triggering conditions, smallest reproduction, independent expected result, observed result, effect on score or ranking, suggested correction and a regression test. Include concrete numbers where possible.

Separate confirmed findings from hypotheses. Report counterevidence, checks that passed, skipped or untested areas, and the smallest remaining hardware experiments. Include exact reproduction commands and local artifact paths. Keep secrets, raw benchmark material and private logs out of the report. If no material defect reproduces, say so and explain what evidence would change that conclusion.
