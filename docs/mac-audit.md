# Mac benchmark audit · December 19, 2026

Historical version 2 findings. The [second audit](mac-audit-2.md) supersedes this decision and describes the current scoring version.

**Decision — ready for a local calibration run.** Keep production comparisons on hold until a reference-versus-reference run shows how much the actual server varies. All inference during this audit used synthetic replies on loopback. No model weights, Mac or DGX endpoints were exercised. The controls used Python 3.12 on Windows and local Linux Docker workers.

Use [the Mac runbook](mac-studio.md) with `openllms-mac/2`, `openllms-paired/2` and concurrency ladder 2.1. Regenerate both sides from the same revision. The original 456-task count is preserved. Exact prompts, keys, thresholds and timing conventions changed.

## Failures reproduced and corrected

| Finding | Effect on a decision | Version 2 behavior |
|---|---|---|
| A saved 64-row screen shortened to one passing row with a refreshed summary was accepted as 100%. Changing an answer alone also went undetected. | A broken export could appear to win. | Verify the expected ordered IDs, areas and full panel digest offline. Check the run checksum and reject duplicate files, missing panels, mixed batches and earlier schemas. Checksums detect accidental edits. Anyone who can rewrite a file can also recalculate its checksum. |
| Six selected physics questions referred to absent illustrations. One more lacked geometry, another was truncated, and a projectile question had inconsistent constraints. | Text models could be penalized for unavailable information. | Replace two screen slots and seven holdout slots from a deterministic reserve. Keep every other slot in place. All 320 IDs and prompts are distinct. Selection happened before any model results. |
| A flange with diameters 22 and 6 has ratio 3.666666…, while the stored key is 3.6667. The strict grader rejected the more precise answer. | Correct spatial reasoning could score zero. | Accept the signed result within half a unit at four decimal places. Keep the upstream unsigned magnitude score separate. Zero uses the upstream threshold. |
| One supplied spline hub program failed in CadQuery 2.8. Two unchanged parts earned small positive improvement because their local overlap differed from the published baseline. | A no-op could earn credit or start from invalid geometry. | Use the next eligible edit in the same category. Measure the unchanged program in the same Docker image. Preserve the published baseline separately. Check both controls on each part. |
| The speed ladder accepted token counts on an error, a missing finish reason, empty output or premature length cutoff. It reconstructed TTFT from the end of a request. | An incomplete stream could make a load level appear viable. | Require generated content or reasoning, plausible usage, a stop or actual exhaustion of the requested cap, and client overlap. A single timestamp cannot support a separate decode rate. |
| Impossible completion counts could produce zero apparent cost or misleading speed. Enterprise seed time entered wall time while individual timings missed SQL verification. | Pack rankings could change because of accounting errors. | Mark invalid token measurements unavailable. Time EnterpriseOps from inference through validation, excluding database initialization. Include offline judge time in the grading column. |
| Timeouts counted like abstentions in the factual net metric. Agent turn limits and individual coding test timeouts were absent from budget indicators. | Unfinished work could look like factual restraint. | Suppress net scores without complete labels. Keep fixed-budget misses in the pass denominator. All-timeout text panels are invalid. Show limits and causes. |
| An agent could dispatch calls included in a filtered completion. Multiple returned choices could be silently reduced to the first. | A failed turn could mutate the simulated state. | Require one choice and reject filtered, truncated and unsupported finishes before dispatch. |
| Plain text or an empty SVG counted as a drawing ready for review. | A visually empty batch could satisfy the timing gate. | Require a well-formed SVG with a graphical element. Human review still decides visibility, instruction following and quality. |
| A report with several packs and panels exposed only raw significance tests. | Repeated comparisons increase the chance of a spurious finding. | Include Holm-adjusted values across the overall binary pass tests within the report. Per-area tests and separate reports remain exploratory. |

## Evidence and limits

- All 47 repository unit tests passed, including [the adversarial cases](../tests/test_audit.py). A separate synthetic run exercised 412 model and judge requests, paired HTML reports, tool loops and fresh scoring of 120 deterministic text answers. The blind gallery displayed 16 fixture images and accepted eight votes.
- All 12 deliberately incorrect Python programs failed. All ten revised CAD reference programs received full normalized improvement. All ten unchanged programs received zero. These controls do not establish that every possible valid solution passes.
- The 80 selected financial keys agreed with arithmetic evaluated from their supplied programs at five-decimal precision. This checks internal consistency. It cannot prove the source tables and questions are unambiguous.
- The IFBench comparison checked 300 prompts in strict and loose modes against the pinned evaluator. It used 293 matching published responses and seven fallback strings. The 600 matching decisions measure implementation agreement only.
- The earlier terminal controls established that the eight unchanged workspaces failed and the eight reference solutions passed. This audit exercised the symbolic-regression path with a synthetic tool client. It did not repeat all eight reference solutions. The earlier EnterpriseOps replay verified one full calendar workflow. The other state checkers still need positive-path review before making strong claims about small differences.
- No test here certifies Metal performance, actual GPU concurrency, the precision of loaded weights, or the behavior of a particular server's thinking controls. There is no measured model ranking or guarantee that the panels separate two particular packs. Public benchmark contamination, unreliable judge labels and high variance on small samples remain possible.

## Before using a ranking

1. Verify the actual model, tokenizer, template, engine, routing, KV format, effort, caching and usage counters. Run the same reference twice under identical conditions. Investigate any pass flips and budget differences.
2. Measure one candidate on the same prompts. Use the first reference as the preselected comparator. Repeat the reference after the candidate to detect drift.
3. Review the changed IDs and replay deterministic responses. Confirm large effects on the 256 reserved tasks. Keep timeouts, format failures and substantive wrong answers visible. A large p-value cannot establish equivalence.
4. For agent results, inspect tool transcripts and changed database or verifier results. For factual results, audit judge disagreements against the source. For drawings, review visible renders. Keep those decisions separate from client-side SLO measurements.
