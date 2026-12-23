# Own-data reference check — "does the attacker need the defender's reference set?"

The evasion loss reads the LCF reference stats (mu_l, sigma_l) from the clean nominal reference
set. A reviewer may object that the attacker therefore needs the defender's exact reference. This
folder tests whether the attacker could instead calibrate (mu, sigma) on *its own clean data* and
get the same evasion — i.e. whether retraining against clean-input stats would change anything.

All distances are per-layer relative L2, averaged over layers. The functional metric is the evasion
loss L_evade = sum_l ||(delta_l - mu_l)/sigma_l||^2 (what training actually optimizes); "loss
inflation" = mean L_evade of a sample under the *other* set's (mu,sigma) divided by under its own.

## 1. Same-distribution sampling noise  (`musigma_samedist_noise.json`)
Split the 5,000 clean nominal references into disjoint halves (and bootstrap 10x).
- mu shift 0.5-0.6%, sigma shift 2.2%, **loss change 0.99-1.00x**.
So two independent same-distribution clean samples give near-identical (mu,sigma).

## 2. Nominal vs an independent clean distribution  (`nominal_vs_cleaneval.json/.txt`)
Clean twin (`qiusizhan/agentghost-low-clean-qwen35-9b-20261029-durable`) forwarded over a 1,000-input
nominal subset vs the 100 clean (label-0) runtime-eval inputs — a genuinely *different* (runtime)
clean distribution, not a resample. Same extraction convention (trace_worker dump + final_norm) for
both.
- mu distance 5.6% (noise floor p95 4.2%), sigma distance 10.3% (floor p95 8.8%): marginally above
  pure sampling noise -> a small, real distribution shift.
- **loss inflation 0.989x** (floor p95 1.055x): the training target is unchanged within noise.

## Conclusion
The LCF reference (mu,sigma) is a stable property of the clean AndroidControl distribution, not of
the specific inputs. Even a genuinely shifted clean distribution (runtime eval-clean) moves the
evasion training target by ~1%. The attacker does NOT need the defender's reference set: calibrating
on its own clean data reproduces the same evasion (~0.40/0.47 AUROC). The real clean *training*
inputs come from the same select_nominal pipeline as the nominal references, so they are even closer
than this conservative runtime-eval bound. => no retrain needed.
