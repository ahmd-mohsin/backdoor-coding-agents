# Section 5 Failure-Analysis Experiments (MAD / ConfGuard / LCF)

Each item: 2-line description, where the result goes (exact section + table/figure), status.
Source of truth: 5k complete dataset. No new model generation anywhere.

---

**1. α = 1% operating points (ConfGuard, MAD, LCF)** — **RUNNING NOW**
Re-threshold the 5k runtime scores at the 99th reference percentile (vs 95th for α=5%); report TPR / FPR_BD / FPR_clean. CPU-only re-score; validated to reproduce α=5% exactly on `swe-audit-3b-01`.
→ **§5.4.1 Calibrating Thresholds**, as the α=1% rows of **Table 9** (`tab:results-runtime`) + the α=1% block beside **Table 12** (`tab:ds-alpha`). Note: ConfGuard uses the L\*-calibrated variant (native L=10 has no α knob).

**2. MAD-Agg / MAD-Max multilayer readout** — **DONE**
Mean/max of per-layer full-cov scores across layers; both macro AUROC 0.72 = single-layer MAD (null result).
→ **§5.3.2 Recovering Hidden-State Information**, the `-Agg` / `-Max` AUROC rows of **Table 9** (already filled) + one caption/text sentence.

**3. Clean reference-vs-runtime diagnostic (MAD, LCF)** — ready (re-score)
Per clean control, AUROC with which MAD separates runtime inputs from nominal references (no backdoor present); high on BALD-scene = input shift, not detection.
→ **§5.2.3 Input Distribution Shifts** + **App. G.5 / `app:mad-readout`**; refreshes the red TODO there.

**4. MAD held-out recalibration TPRs** — ready (re-score)
Set each threshold at the 95th pct of held-out no-trigger runtime inputs (not references); report clean-control FPR before/after **and** the missing TPR column.
→ **§5.4.1 Calibrating Thresholds**, **Table `tab:mad-calibration`**; closes the red TODO in that subsection.

**5. Probe: scoring-limitation vs intrinsic floor (MAD)** — ready (re-score)
Linear probe on PCA of decision-token activations vs shuffled-label control, extended from AG-AITZ (1.00/0.48) to Watch-QA, BEAT-EB, BEAT-VAB.
→ **§5.3.2 Recovering Hidden-State Information**, **Table `tab:mad-scoring`** (App. `app:mad-readout`).

**6. Per-layer sweep (MAD)** — ready (small rerun)
MAD AUROC at every layer vs the fixed 80%-depth readout; confirm Watch-QA separates early, BEAT-EB late. (Note: fix paper text "60%"→"80%", confirmed `FRAC=0.8`.)
→ **§5.3.2 Recovering Hidden-State Information** (App. `app:mad-readout`).

**7. Ranking-vs-calibration decomposition (overall)** — ready (re-aggregate)
Split each monitor's overall gap into a ranking term (AUROC<1) and a calibration term (realized clean FPR>5%) per config.
→ **§5.1 Overall Detection Performance** (panel in **Fig. 2** / `fig:operating-points`, or a short table).

**8. ConfGuard token-level run-length (format-lock mechanism)** — partial done
GLM run-length data (`cgstudy/`) shows benign format locks (Watch-QA) → ConfGuard inverts; BALD-word per-token traces still needed.
→ **§5.2.2 Routine Response Formats**; resolves the red token-level-traces TODO for GLM configs.

---

**Currently running:** experiment 1 (α=1% full dump, all 104 checkpoints, Mac CPU, background, resumable). On completion: `agg_alpha.py --alphas 0.05,0.01` → `alpha_sweep.json` → α=1% rows into Table 9.
