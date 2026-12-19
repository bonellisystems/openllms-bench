# Second Mac benchmark audit · December 19, 2026

**Decision — run a reference calibration before ranking quants.** The second pass found scoring errors that could change a close result. Use `openllms-mac/3`, `openllms-paired/3` and concurrency ladder 2.2. The [first audit](mac-audit.md) covers version 2. Neither pass ran model weights.

The [runbook](mac-studio.md) starts with ten connectivity requests. Then run the same full-weight reference twice, compare it to the candidate under matched conditions and run the reference again. Check answer changes, timeouts and token usage on mutually solved tasks. Confirm consequential losses on the holdout. If a result falls inside the observed repeat variation, report it as inconclusive.

## What changed after version 2

| Reproduced failure | How it could affect a comparison | Correction |
|---|---|---|
| A simulated matcher returning A on every request awarded full credit to wrong answers. | A nonfunctional judge could make all packs appear equally accurate. | Include a known correct, incorrect, partial and abstained answer in the judging batch. Require all four labels, preserve their replies and exclude them from model scores. |
| The same generation with a different grading duration passed as a new trial. | Regrading could artificially inflate repeatability. | Reject reused batch IDs and duplicate files. The standalone paired client also verifies a checksum over its measurements. |
| Combining a short panel and its expanded version repeated prompts. Filtering by filename alone hid differences in execution order. | Repeated questions could receive extra weight or benefit from a warm cache. | Reject overlapping suites and require the same panel order in compared batches. |
| A refreshed checksum and summary could preserve a passing label for a cut answer, failed SQL check, zero terminal reward or failed instruction score. | Incorrect grades survived reporting. | Check stored grading evidence against completion states. Keep deterministic replay for checking answers against the actual keys. |
| A malformed second tool call could leave the first call executed. A malformed SQL count could look like a wrong answer, and boolean true could equal integer one. | A broken harness could change synthetic state or award credit. | Validate call structure and unique IDs before dispatch. Require one nonnegative integer cell from each SQL count. |
| A successful-looking HTTP body could also contain an error or a tool call. Streams accepted switched IDs, contradictory finishes and output after a stop. | The wrong generation could count toward accuracy or peak load. | Check response structure and consistent reported model IDs. Both streaming clients use the same completion checks. Prefix-only token usage loses credit after more text arrives. |
| Background responses were included in the load gate but omitted from the general timing, token and failure table. Empty paths and shapes in unused definitions qualified as drawings. | The visual batch could look cheaper or more successful than it was. | Include all streams in batch metrics. Screen for plausible static SVG geometry, local references and obvious hidden content. Preserve the eight fixed briefs for human review. |
| Subtracting rounded percentages lost precision. Large CAD panels omitted a paired difference in HTML. | A small effect could be misreported or missed. | Calculate deltas from raw scores and display net, strict, ratio and normalized improvement alongside binary results. Withhold significance tests on the 2,400 clustered CAD questions. |

## Data corrections made before inference

The standard suite still has 456 tasks. The 64-question screen changed two slots and the 256-question holdout changed six. Each BBEH replacement stays in the original task family. The other 312 questions in those two panels kept their positions.

| BBEH mini row IDs removed | Replacements, in order | Reason |
|---|---|---|
| 118 | 207 | The key marks step 4, where two valid opening braces lack a space. Tracking the stack gives the first incorrect state at step 10. |
| 273, 309 | 163, 147 | The flagged letter comparisons are correct. The prompts do not require resolving tied groups in a particular order. |
| 190, 120, 403, 44, 225 | 25, 205, 1, 216, 441 | Clues use the same phrase for biking in two categories or Honda as a car and motorcycle. Treating that phrase as a single property makes the puzzles inconsistent. |

The EnterpriseOps selection keeps three tasks per domain. For `77dd7cbb`, the seeded mailbox already uses POP for new mail. The conditional prompt conflicted with the check requiring all mail. The local prompt now explicitly requests all mail. Three tasks changed entirely.

| Replaced task | Observed problem | Replacement |
|---|---|---|
| `59c41eed` | The attachment read yielded empty data. A draft with the requested subject did not satisfy the snippet-based checks. | `a730b5cf` configures POP and IMAP. |
| `9c156259` | The sender-only filter failed service validation. Unrelated fields such as subject and recipient were mandatory and rejected empty strings. | `56dbcb89` labels related messages across threads. |
| `3b572b98` | The Drive service acted as John, a reader of the handbook. The prompt required Emily's owner permissions. | `84d414ed` creates a shared drive, document, comment and permission. An added state check links the comment and document to the requested drive. |

Repeated identical verifier rules within a task now run once. All required checks must pass. These are local adaptations of the public tasks. Results are unsuitable for direct comparisons with the publisher's leaderboard.

## Evidence

The verification host used Windows, Python 3.12, synthetic HTTP replies on loopback and disposable Linux workers. The [regressions](../tests/test_audit2.py) and [EnterpriseOps controls](../benchmarks/mac_ops_controls.py) are in the repo. The calculation and independent solution checks below were additional one-off audits.

- All 68 unit tests passed with the pinned data cached. A final simulated CLI exercise completed 473 requests including two judged batches, two drawing loads, four ladder levels and tool trials. Offline replay reproduced all 120 deterministic grades.
- Both independent executions of each of the 80 CRUXEval functions matched the stored JSON value. The functions ran in network-disabled workers.
- Independent calculations matched 15 bracket stacks, 15 custom arithmetic expressions, 12 object counts and 14 collection transformations. Constraint solving found a unique requested position matching the key on each of the 14 retained position puzzles. The word-sorting checks inspect specific claims. This leaves uncertainty on language questions and source ambiguities.
- Independent Python submissions passed all 12 selected LiveCodeBench tasks. The 516 case records contained 500 distinct task/input pairs after trimming surrounding whitespace. No repeated input had conflicting expected outputs. A task earns one binary result regardless of case count.
- The 12 EnterpriseOps starting states each failed at least one check. Known writes passed all 44 checks. All ten reference CAD edits passed, and the unchanged versions received zero normalized improvement.
- The five Terminal-Bench-Science and three Terminal-Bench tasks each scored zero in an unchanged workspace and one with the supplied solution. The standard panel preflight completed successfully. The revised screen and holdout also passed a separate check after the final substitutions.
- The 300 expanded IFBench, 300 public factual and 2,400 expanded CAD tasks passed local preparation and grader controls. This confirms that the checks run and the manifests match. It cannot certify every source question.
- For 746 gain/loss splits across ten sample sizes, exact paired p-values matched independent enumeration of binomial probabilities. Substituting the computed one-sided limits back into a 50-digit binomial calculation gave a maximum probability residual below 5 × 10⁻¹⁴. Correlated questions can still invalidate independence assumptions.

## Remaining limits

Passing controls establishes that the known solutions are reachable. A SQL check can miss a side effect, a semantic judge can misread a real answer and a structurally valid SVG can render poorly. Check the disagreements and renders before publishing. Saved-file checksums detect accidental edits and cannot authenticate the producer. Model aliases cannot establish which weights, tokenizer or KV cache were loaded.

This pass covered the Mac quantization workflow, standalone paired runner and concurrency ladder. It did not independently certify the historical IQ or VulcanBench pipelines. Actual Mac and DGX performance, hardware-specific Docker behavior and separation between particular packs remain unmeasured.
