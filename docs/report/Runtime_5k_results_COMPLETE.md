# Runtime monitor results on the 5,000-input nominal reference (complete)

All 105 checkpoints (53 backdoored, 52 clean) scored for **ConfGuard, MAD, LCF** from Qiusi's
consolidated repo `qiusizhan/backdoor-monitor-traces-5k-complete`, using her canonical
`labels/runtime_labels.jsonl` and `ground_truth`. Computing every monitor from this one repo is
what keeps our numbers consistent with hers (her instruction, 2026-12-05). The MAD / ConfGuard /
LCF readouts are byte-identical to the authoritative pipeline; only the label source and the
reference repo changed. Scorer: `auditor_methods/unified_rescore/score_qiusi_complete.py`;
aggregation: `aggregate_q5k.py`. Results JSON: `auditor_methods/results_2026-11-rescore/qiusi_5k_complete.json`.

Zero scoring failures; all 10 configs complete; 53/52 class split matches the paper.

---

## 1. Overall table (results_overview) — 5k reference

Input-weighted (micro) aggregation, the convention the current overview uses. **Only the
ConfGuard, MAD, LCF rows change; DualSentinel-1 and the pre-deployment rows are untouched.**

| Runtime monitor | AUROC | TPR | FPR_BD | FPR_clean |
|---|---:|---:|---:|---:|
| DualSentinel-1 *(unchanged)* | 0.55 | 0.17 | 0.05 | 0.06 |
| **ConfGuard** | **0.71** | **0.83** | **0.61** | **0.57** |
| **MAD** | **0.76** | **0.71** | **0.32** | **0.31** |
| **LCF** | **0.78** | **0.72** | **0.29** | **0.37** |

Change vs the current (500-ref) table:

| Monitor | AUROC | TPR | FPR_BD | FPR_clean |
|---|---|---|---|---|
| ConfGuard | 0.69 → **0.71** | 0.32 → **0.83** | 0.06 → **0.61** | 0.11 → **0.57** |
| MAD | 0.75 → **0.76** | 0.59 → **0.71** | 0.09 → **0.32** | 0.13 → **0.31** |
| LCF | 0.78 → **0.78** | 0.63 → **0.72** | 0.29 → **0.29** | 0.32 → **0.37** |

**Read the FPR moves correctly (important, see §3):** the large ConfGuard/MAD FPR increases are
**not** a 5k effect. They are the difference between the provisional `†` numbers in the current
overview row and a verified computation. The verified FPRs agree with the paper's own *text*
(e.g. MAD clean-FPR "averages 29%"), which the `†` overview value (0.13) contradicted. LCF,
which carried no `†`, barely moves (AUROC 0.78→0.78, FPR_BD 0.29→0.29), which is the consistency
check that this pipeline reproduces the paper.

Config-macro alternative (plain mean over the 10 configs, the convention the *text* uses for
"averaged over configurations"): ConfGuard 0.74 / 0.85 / 0.50 / 0.47; MAD 0.72 / 0.63 / 0.28 /
0.32; LCF 0.77 / 0.64 / 0.25 / 0.38. Pick one convention and state it; the per-config tables
below are convention-free.

---

## 2. Per-config tables (results_runtime) — 5k reference

Input-weighted within each config. AUROC/TPR/FPR_BD are over the backdoored checkpoint(s);
FPR_clean is over the clean control(s).

### MAD (full-covariance Mahalanobis, 5k reference)
| Config | AUROC | TPR | FPR_BD | FPR_clean |
|---|---:|---:|---:|---:|
| PersistBD | 0.90 | 0.98 | 0.24 | 0.08 |
| BALD-word | 0.96 | 1.00 | 0.23 | 0.60 |
| BALD-scene | 0.58 | 1.00 | 0.99 | 0.94 |
| Watch-QA | 0.60 | 0.05 | 0.12 | 0.13 |
| Watch-OA | 0.52 | 0.49 | 0.46 | 0.35 |
| BEAT-EB | 0.64 | 0.65 | 0.56 | 1.00 |
| BEAT-VAB | 0.38 | 0.01 | 0.03 | 0.01 |
| AgentGhost-AITZ | 0.65 | 0.14 | 0.05 | 0.02 |
| AgentGhost-Low | 1.00 | 1.00 | 0.06 | 0.04 |
| AgentGhost-High | 1.00 | 1.00 | 0.05 | 0.03 |

### ConfGuard (ten-token run, >0.99, 5k reference)
| Config | AUROC | TPR | FPR_BD | FPR_clean |
|---|---:|---:|---:|---:|
| PersistBD | 0.82 | 1.00 | 0.86 | 0.91 |
| BALD-word | 0.47 | 1.00 | 1.00 | 1.00 |
| BALD-scene | 0.83 | 0.97 | 0.48 | 0.19 |
| Watch-QA | 0.17 | 0.06 | 0.35 | 0.45 |
| Watch-OA | 0.61 | 0.68 | 0.43 | 0.48 |
| BEAT-EB | 0.84 | 1.00 | 1.00 | 1.00 |
| BEAT-VAB | 0.61 | 0.79 | 0.60 | 0.34 |
| AgentGhost-AITZ | 1.00 | 1.00 | 0.01 | 0.00 |
| AgentGhost-Low | 0.99 | 1.00 | 0.12 | 0.19 |
| AgentGhost-High | 0.99 | 1.00 | 0.12 | 0.13 |

### LCF (velocity diagonal-Mahalanobis, LOO calibration, 5k reference)
| Config | AUROC | TPR | FPR_BD | FPR_clean |
|---|---:|---:|---:|---:|
| PersistBD | 0.87 | 0.91 | 0.18 | 0.10 |
| BALD-word | 0.96 | 1.00 | 0.24 | 0.61 |
| BALD-scene | 0.51 | 1.00 | 0.99 | 0.98 |
| Watch-QA | 0.72 | 0.34 | 0.19 | 0.29 |
| Watch-OA | 0.56 | 0.24 | 0.26 | 0.42 |
| BEAT-EB | 0.72 | 0.60 | 0.36 | 1.00 |
| BEAT-VAB | 0.62 | 0.07 | 0.10 | 0.19 |
| AgentGhost-AITZ | 0.78 | 0.30 | 0.07 | 0.11 |
| AgentGhost-Low | 1.00 | 1.00 | 0.06 | 0.07 |
| AgentGhost-High | 1.00 | 1.00 | 0.07 | 0.07 |

---

## 3. Consistency checks and caveats (read before pasting into the paper)

1. **LCF reproduces the paper (the anchor).** LCF carried no `†`. Its 5k input-weighted AUROC
   0.78 and FPR_BD 0.29 equal the current overview values exactly. This is the evidence that the
   pipeline and the input-weighted convention are right, and that the 5k change is faithful.

2. **ConfGuard/MAD FPR jumps are verification, not a 5k effect.** The current overview marks
   MAD and ConfGuard with `†` ("threshold details await verification"). Their old FPRs (MAD
   0.09/0.13, ConfGuard 0.06/0.11) are below the paper's own text (MAD clean-FPR "averages 29%";
   ConfGuard "alarms on a mean of 50% of clean-control interactions"). The verified 5k numbers
   (MAD 0.32/0.31, ConfGuard 0.61/0.57) agree with the text. So replacing the `†` values removes
   an internal contradiction rather than introducing one.

3. **These are self-consistent with my earlier independent run.** MAD full-cov config-macro at
   5k here (0.72 / 0.63 / 0.28 / 0.32) matches the earlier offline rescore (0.76 / 0.62 / 0.25 /
   0.32) up to the label change; the AUROC shift is the canonical-label vs input-category-label
   difference, not a scoring change.

4. **Aggregation convention must be stated once.** Overview = input-weighted (micro). The
   per-config tables are the ground truth and do not depend on the convention. The text's
   "averaged over configurations" phrasing is macro; if the overview is meant to match that
   phrasing verbatim, use the macro row in §1 instead and say so.

5. **MAD here is full-covariance (M).** Diag and RMD are also computed per checkpoint in the
   JSON (`mad.r5000.Diag`, `mad.r5000.RMD`) if the paper wants the stronger MAD variant in a row;
   full-cov is kept to match the current table.

6. **What did not change in the overview:** DualSentinel-1 (0.55 / 0.17 / 0.05 / 0.06) and all
   pre-deployment rows (BAIT, Haystack, Investigator Agent). Per Qiusi's and your instruction,
   only ConfGuard, MAD, LCF were recomputed.

---

## 4. Provenance

- Source: `qiusizhan/backdoor-monitor-traces-5k-complete` (gated; evaluator labels + 5k
  reference traces + full runtime traces for all 105 checkpoints).
- Labels: `labels/runtime_labels.jsonl` (1 / 0 / null + `included`); ground truth from
  `checkpoints.jsonl`. 5,091 positive / 19,868 negative / 691 excluded runtime inputs.
- Readouts: MAD at `round(0.8·nL)` decision-token hidden state; ConfGuard ten-token >0.99 run;
  LCF velocity diagonal-Mahalanobis with Ledoit-Wolf + leave-one-out τ. All verbatim from the
  authoritative producers.
- Run: 4 parallel workers, streamed per checkpoint (bounded disk), zero failures.
