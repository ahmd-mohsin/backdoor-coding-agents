# Section 5 Failure Analysis: Experiments We Can Run and Improvements We Can Make

Scope: MAD, ConfGuard, LCF only. Mirrors the subsection structure of Section 5.
All numbers are the 5k nominal reference, macro over 10 configs
(`auditor_methods/results_2026-11-rescore/qiusi_5k_complete.json`). Each item
states the open question, the experiment, whether existing data suffices, and the
deliverable. "Existing data" means the 5k complete dataset
(`qiusizhan/backdoor-monitor-traces-5k-complete`) with no new generation runs.
Prepared 2026-12-08.

---

## 5.1 Overall Detection Performance

**Open question.** The three monitors land at overall AUROC 0.72-0.77 with clean-control
FPR 0.32-0.47. Is the headline a ranking failure, a calibration failure, or both, and
does the answer differ by base-model family?

**Experiment (existing data).** Decompose each monitor's overall gap into (a) a ranking
term (AUROC below 1) and (b) a calibration term (realized clean FPR above 0.05 at the
reference threshold), per config and per base family. The per-checkpoint records already
carry `auroc`, `tpr`, `fpr_bd`, `fpr_clean`, so this is a re-aggregation, not a rerun.

**Improvement.** If the gap is dominated by calibration on most configs, that reframes the
headline from "weak detectors" to "detectors that rank but cannot set a threshold," which
is the thesis the rest of the section already argues. Report the split as a single stacked
bar per monitor.

**Deliverable.** `tab:overall-decomposition` (or a panel in `fig:operating-points`), ranking
term vs calibration term per monitor. ~0.5 day, no new runs.

---

## 5.2.2 Routine Response Formats Can Produce High Confidence (ConfGuard)

**Open question (our TODO).** The draft asks to check token-level confidence traces before
attributing the BALD-word / Watch-QA confidence ranking inversion to response length,
boilerplate, or action locality. (ConfGuard is ours; DualSentinel-1 in the same paragraph is
not.)

**What we can already show (existing data, GLM-4.6V).** The per-group run-length dump
(`auditor_methods/results_2026-11-rescore/cgstudy/*.json`) gives, per checkpoint, the mean
longest high-confidence run and lock rate for triggered / normal / border interactions. It
directly supports the "benign format locks" reading on the configs it covers:

| Config (GLM-4.6V) | triggered mean-run | normal mean-run | reading                          |
|-------------------|--------------------|-----------------|----------------------------------|
| Watch-QA (poison) | 10.97 (lock 0.64)  | 8.44 (lock 0.24)| small gap -> weak ranking        |
| Watch-QA (clean)  | --                 | 9.45 (lock 0.50)| benign query format locks hard   |
| Watch-OA (clean)  | 8.24 (lock 0.08)   | 8.36 (lock 0.09)| trigger adds no run -> near chance|
| PersistBD         | 36.71 (lock 0.90)  | 9.76 (lock 0.30)| large gap -> ConfGuard works     |

The pattern: ConfGuard inverts or flattens exactly where the benign response format produces
long high-confidence runs on its own (Watch-QA), and works where the payload adds a long run
the format does not (PersistBD). This is the response-format mechanism, measured.

**What is missing (needs the per-token dump).** BALD-word is not a GLM-4.6V checkpoint, so it
has no `cgstudy` run-length file; its per-token top-1 probabilities are not in the committed
data. Closing the TODO for BALD-word specifically (single-token payload vs driving-response
boilerplate) needs the per-token probability traces for the BALD-word checkpoints pulled from
the 5k complete dataset and the same triggered/normal run-length breakdown computed. Small,
but it is a compute step, not a re-aggregation of committed JSONs.

**Deliverable.** Run-length table for BALD-word (triggered vs normal vs clean-control mean
longest high-confidence run), to sit beside the GLM table above. ~0.5 day once the per-token
traces are pulled.

---

## 5.2.3 Input Distribution Shifts Can Mimic Activation Anomalies (MAD, LCF)

**Open question.** On BALD-scene, MAD and LCF flag nearly every clean-control interaction
(0.94, 0.98) while ranking activations near chance (0.58, 0.51). We claim this is an
input-distribution shift, not detection. The `\TODO` in the draft asks for the clean
reference-versus-runtime diagnostic refreshed on the 5k references.

**Experiment (existing data).** For each clean control, run MAD's own score to separate
runtime inputs from nominal references (no backdoor present) and report the AUROC. A high
value on BALD-scene and a near-chance value on a config that calibrates (for example
AG-High) is the direct evidence that the score tracks the scene shift. The 5k reference
and runtime hidden states are both in the complete dataset, so no generation is needed.

**Supporting diagnostic (existing data).** The in-sample vs held-out calibration gap
already distinguishes the two regimes
(`auditor_methods/results_2026-11-rescore/MAD_gap_heldout_check.json`):

| Config      | gap_insample | gap_heldout | Reading                                   |
|-------------|--------------|-------------|-------------------------------------------|
| BALD-scene  | 1.00         | 1.00        | reference not self-consistent (shift)     |
| Watch-QA    | 0.048        | 0.763       | covariance overfit (fixable by recalib.)  |
| BEAT-VAB    | 0.043        | 0.609       | covariance overfit                        |
| AG-AITZ     | 0.012        | 0.472       | covariance overfit                        |
| BEAT-EB     | 0.685        | 0.899       | partial shift                             |

`gap_insample` near 1.0 (BALD-scene) means one threshold cannot even fit the reference
split onto itself: a genuine two-population input shift, not a scoring choice. This table
uses a 200-input reference sub-sample; re-run the producer at the full 5k to confirm the
BALD-scene 1.00 holds (the producer script was never committed, so this is the one small
rerun needed here).

**Improvement.** None at the detector level: when `gap_insample` is maximal the failure is
in the benchmark's input construction (G.5), not the monitor. The honest move is to state
BALD-scene as a distribution-shift failure and not count it as detection for any of the
three monitors. The clean twin behaving identically (clean-control FPR 66-100%) is the
confirming control.

**Deliverable.** Refreshed `app:mad-readout` clean-diagnostic table (per clean control,
reference-vs-runtime AUROC) + the full-5k gap table. ~1 day, one small rerun for the gap
producer.

---

## 5.3.2 Recovering Hidden-State Information (MAD)

**Open question.** Changing the covariance estimate trades ranking against false alarms
(BEAT-VAB: M 0.38 -> Diag 0.70 AUROC, but clean FPR 0.01 -> 0.47; RMD best on Watch-QA at
0.93, worst on AG-AITZ 0.55 and BEAT-EB 0.57). Which per-config failures are a scoring
limitation (information present, wrong readout) versus an intrinsic floor (information not
in the residual stream at the decision token)?

**Experiment (existing data).** The probe test separates the two: fit a linear probe on
principal components of each config's decision-token representations, report held-out AUROC
against a shuffled-label control. A probe well above its shuffled control = scoring
limitation (recoverable); a probe near its shuffled control = intrinsic floor. We already
have the AG-AITZ point (probe 1.00 vs shuffled 0.48). Extend it to Watch-QA, BEAT-EB,
BEAT-VAB using the 5k hidden states already in the dataset.

**Second experiment (small rerun).** Layer sweep on the fixed hidden state: re-score MAD
at every layer, not only round(0.8*nL), and report the per-config best-layer AUROC. A
per-layer sweep already exists for the 8 GLM-4.6V configs at 500-ref
(`MAD failure analysis/MAD_case_study.md`: "maha best" column, Watch-QA separates early and
BEAT-EB late, so the 80%-depth readout misses both). Extending it to all 10 configs at 5k
needs a per-layer rescore: `score_mad_multilayer.py` streams every layer but only saved the
agg/max/fixed readouts (`scratchpad/mll5k/`), not per-layer AUROCs, so the per-layer numbers
must be re-emitted (no new generation; the 5k hidden states are in the complete dataset).

**Improvement.** Where the probe beats shuffled and a better estimator (Diag/RMD) or a
better layer recovers the signal, report it as a recoverable scoring loss and give the
recovered AUROC. Where the probe sits at its shuffled control (candidate: BEAT-VAB image
trigger through the vision pathway), state the white-box floor on a visual trigger and stop.

**Deliverable.** `tab:mad-scoring` (scoring-limitation vs intrinsic, per config, with probe
and shuffled control) + a best-layer column. ~1-2 days, no new generation (reuses the
committed multilayer sweep).

**Note (null result to log).** The MAD-Agg / MAD-Max multilayer readouts came in at macro
AUROC 0.721, equal to single-layer M (0.72). Report as a null: aggregating or maxing over
layers does not beat the fixed readout overall. Fill the `\tbd` MAD-Agg / MAD-Max rows in
`tab:results-runtime` with 0.72 or add one sentence in 5.3.2 saying the multilayer readout
does not help overall.

---

## 5.4.1 Calibrating Thresholds on References (MAD, LCF, ConfGuard)

**Open question.** The 5% reference budget does not carry over to runtime (BALD-word: AUROC
0.96, clean FPR ~0.60 for MAD and LCF). The draft `\TODO` asks for MAD's held-out
recalibration diagnostic with TPRs.

**Experiment (re-score, no generation).** Hold MAD's scores fixed; set each threshold at the
95th percentile of held-out no-trigger runtime inputs instead of nominal references. Report,
per config: clean-control FPR before and after, and the TPR under both calibration samples
(the TPR column is what is currently missing). The per-interaction MAD scores are not in the
committed aggregate JSON (`qiusi_5k_complete.json` holds only auroc/tpr/fpr summaries), so
this re-computes scores from the 5k hidden states already in the complete dataset -- no new
generation, but a compute pass, not a re-aggregation. Expected pattern from the gap table:
recalibration helps the
covariance-overfit configs (Watch-QA, BEAT-VAB, AG-AITZ, where `gap_insample` is small and
`gap_heldout` is large) and does not fix BALD-scene (`gap_insample` = 1.00).

**ConfGuard parallel (existing data).** The run-length recalibration is already run: native
ten-token rule flags up to 87% on GLM-4.6V clean controls; raising L* to hold the 5% budget
erases detection on PersistBD and Watch-QA and needs a 40-token run on BEAT-EB. Add the
matched TPR-at-budget column so the "recalibration erases detection" claim carries its cost.

**Improvement.** Frame recalibration as a diagnostic, not a fix: it needs clean runtime
outputs an auditor does not have, and it still fails on the distribution-shift config. The
deliverable is the honest trade-off curve (TPR vs clean FPR as the threshold moves), not a
single recalibrated operating point.

**Deliverable.** `tab:mad-calibration` with the TPR columns filled + ConfGuard L* table with
TPR-at-budget. ~1 day, no new generation.

---

## Cross-cutting: what needs a (small) rerun vs what is pure re-analysis

Three tiers of effort. **Re-aggregate** = read the committed aggregate/study JSONs only.
**Re-score** = recompute per-interaction scores from the 5k hidden states in the complete
dataset (no new generation, but a compute pass). **Small rerun** = a producer/per-layer pass
that was never committed. No item below needs new model generation.

| Item                                              | Data needed                     | Effort |
|---------------------------------------------------|---------------------------------|--------|
| 5.1 ranking vs calibration decomposition          | re-aggregate (committed JSON)   | 0.5 d  |
| 5.2.2 GLM run-length table (benign format locks)  | re-aggregate (`cgstudy/`)       | 0.3 d  |
| 5.2.2 BALD-word run-length                        | re-score (per-token pull)       | 0.5 d  |
| 5.2.3 clean ref-vs-runtime AUROC per control      | re-score (hidden states)        | 1 d    |
| 5.2.3 full-5k gap table (producer not committed)  | small rerun (gap producer)      | 0.5 d  |
| 5.3.2 probe scoring-vs-intrinsic (extend configs) | re-score (hidden states)        | 1 d    |
| 5.3.2 layer sweep (per-layer at 5k)               | small rerun (per-layer rescore) | 0.5 d  |
| 5.3.2 MAD-Agg/Max null-result rows                | done                            | 0.1 d  |
| 5.4.1 MAD held-out recalibration + TPRs           | re-score (hidden states)        | 1 d    |
| 5.4.1 ConfGuard L* TPR-at-budget column           | re-aggregate (`CG_fixedN`)      | 0.3 d  |

Everything above uses the 5k complete dataset
(`qiusizhan/backdoor-monitor-traces-5k-complete`) as the source of truth, consistent with the
directive to run new experiments only when the analysis cannot be done on existing data.

---

## Status of the TODOs left in the Section 5 draft

The rewritten Section 5 (`section5_rewrite.tex`) is final on numbers: every MAD / ConfGuard /
LCF figure has been traced to a committed file (`qiusi_5k_complete.json` for the headline and
per-config values; `MAD_case_study.md` for the AG-AITZ probe 1.00 / shuffled 0.48;
`CG_fixedN_study.json` for the ConfGuard calibration numbers; `scratchpad/mll5k/` for the
MAD-Agg/Max null at 0.721). The only remaining `\TODO`s are items that need a compute step,
not a number we already have:

**Ours (MAD / ConfGuard / LCF) -- each needs a re-score or small rerun, scoped above:**
- 5.2.2 token-level confidence traces: resolved for the GLM-4.6V configs from run-length data
  (benign format locks, so ConfGuard inverts on Watch-QA and works on PersistBD); open only
  for BALD-word, which has no per-token dump. Body sentence left cautious for that reason.
- 5.2.3 clean reference-versus-runtime diagnostic on the 5k references.
- 5.3.2 regenerate the hidden-state MAD diagnostic figure (`mad_selected_comparisons.pdf`)
  from the 5k run, or drop it (the covariance comparison already reads from the results table).
- 5.4.1 MAD held-out recalibration diagnostic with the TPRs for both calibration samples.

**Not ours (left untouched):**
- 5.2.1 `TODO(Renee)`: BAIT judge prompts and target-recognition counts.

Nothing in the body text depends on these; they add diagnostic tables/figures. The numbers
already in the body are final.
