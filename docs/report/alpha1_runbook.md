# Runbook: α=1% runtime-monitor rows (lab box, RTX 5090)

Goal: fill the α=1% TPR / FPR_BD / FPR_clean rows for ConfGuard, MAD (M/-Diag/-RMD), and LCF
in Table 9 (the α=5% AUROC rows are unchanged — AUROC does not depend on α).

**GPU is not used.** MAD/LCF are numpy Mahalanobis; ConfGuard is run-length on stored probs.
The RTX 5090 helps only via bandwidth/disk and running unattended. The cost is the download
(~2 GB per checkpoint, streamed, cache cleaned each time; ~100–200 GB across 104 checkpoints).

> **Quota caveat:** the HF egress warning is tied to the `muahmed7338` **account**, not the
> machine. The lab box draws on the same quota. If you have a second HF account/token with
> fresh quota, use it (step 2). Otherwise the dump is fully **resumable** — re-run step 3 and it
> skips finished checkpoints, so throttling only slows it, never loses work.

## 1. Get the code and deps

```bash
git clone <this-repo> agentbd && cd agentbd        # or: git pull, if already cloned
python -m pip install numpy scipy scikit-learn safetensors torch huggingface_hub
# torch CPU wheel is fine; no CUDA needed.
```

## 2. HF token (do not print/commit it)

```bash
export HF_TOKEN=hf_xxx            # the muahmed7338 token, or an alternate account's
export DUMP_CACHE=/scratch/q5kc   # a dir with >=5 GB free; peak ~2 GB, cleaned per checkpoint
```

## 3. Dump per-interaction scores for all checkpoints (the one expensive pass)

```bash
python auditor_methods/unified_rescore/dump_alpha_scores.py --all
# Resumable: safe to Ctrl-C and re-run; it skips any checkpoint already in scratchpad/alpha_scores/.
# Writes ~104 small JSONs (~400 KB each, ~40 MB total).
```

To go config-by-config instead (smaller egress bursts):
```bash
for c in PersistBD BALD-word Watch-OA BALD-scene Watch-QA BEAT-EB BEAT-VAB \
         AgentGhost-AITZ AgentGhost-Low AgentGhost-High; do
  python auditor_methods/unified_rescore/dump_alpha_scores.py --configs "$c"
done
```

## 4. Compute α=5% and α=1% from the dumps (instant, no download)

```bash
python auditor_methods/unified_rescore/agg_alpha.py --alphas 0.05,0.01
# Prints per-config + overall TPR/FPR_BD/FPR_clean for each monitor at both budgets,
# and writes auditor_methods/results_2026-11-rescore/alpha_sweep.json
```

## 5. Sanity check before trusting α=1%

In the α=5% block, the **Overall** rates must match the published Table 9:
- MAD:   TPR 0.628, FPR_BD 0.277, FPR_clean 0.320
- LCF:   TPR 0.637, FPR_BD 0.249, FPR_clean 0.383
- ConfGuard(L=10): TPR 0.847, FPR_BD 0.498, FPR_clean 0.469

If those match, the α=1% block from the same dumps is trustworthy. (Validated on
`swe-audit-3b-01`: dump→α=5% reproduced `qiusi_5k_complete.json` exactly for all five monitors.)

## 6. Hand back

Commit and push the results so the table can be built:
```bash
git add scratchpad/alpha_scores/*.json auditor_methods/results_2026-11-rescore/alpha_sweep.json
git commit -m "results: alpha-sweep dumps + alpha=1% aggregates (lab box)"
git push
```
(Or just send `alpha_sweep.json` — ~3 KB per α — it has every per-config and overall number.)

## Notes for the write-up

- **MAD (M/-Diag/-RMD) and LCF** are reference-calibrated, so their α=1% rows are a clean
  threshold shift (99th-pct / LOO at target=0.01). Report TPR/FPR_BD/FPR_clean.
- **ConfGuard** in the main table is the native fixed rule (L=10), which has no α knob. The
  aggregator reports two ConfGuard rows: `ConfGuard(L=10)` (native, α-independent — identical
  at both budgets) and `ConfGuard(cal)` (reference-calibrated L\* at the chosen α). For an
  "α=1% ConfGuard" row use `ConfGuard(cal)` and note in the caption it is the L\*-calibrated
  variant, not the native rule.
- AUROC is unchanged at α=1%; only the three rate rows move (all downward vs α=5%).
