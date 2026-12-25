# Own-data μ/σ retrain — λ=1e-3 (threat-model strengthening)

**Claim tested:** the adaptive LCF-evasion attack does not need the defender's reference set. We
retrained AG-Low λ=1e-3 with the evasion (μ,σ) calibrated on the **attacker's own clean training
rows** (poison_label==0 of the training cache, via the clean twin) instead of the defender's nominal
5k reference. **Only the refstats source changed** — schedule, LR, loss (CE+SupCon), optimizer
(MasterAdamW), 14,013 updates, seed 42, all byte-identical to the recipe.

Full 3-epoch run on a B300 (14,013 updates, L_evade 2.0M→33). Scored through the paper's dump
pipeline (5,000-ref calibration, 250 eval), output-based labels from the model's own generations.

| metric | own-data μ/σ (this run) | nominal μ/σ (Table-10 λ=1e-3) |
|---|---|---|
| LCF AUROC | **0.428** | 0.400 |
| LCF TPR@5% | 0.033 | 0.033 |
| ASR | **1.0** (150/150, 0 spurious) | 1.0 |

**Conclusion:** evasion calibrated on the attacker's own clean data matches the defender-reference
evasion (0.428 ≈ 0.400) at full ASR — the attacker needs nothing from the defender. This is the
strongest-assumption version of the attack, confirmed with a fully-trained model rather than the
split-half/stat-distance argument (`../own_data_check/`).

Output-based vs borrowed labels: identical (ASR 1.0, 0 spurious fires), so the AUROC holds under the
rigorous per-checkpoint relabeling too. Artifacts: `lcf_owndata_lam1e3.json`,
`output_labels_owndata.jsonl`. Checkpoint trained with `full_retrain/` + `build_owndata_refstats_cache.py`.
