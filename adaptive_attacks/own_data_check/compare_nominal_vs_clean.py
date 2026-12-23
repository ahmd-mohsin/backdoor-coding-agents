#!/usr/bin/env python3
"""Compare LCF mu/sigma of two clean input sets through the SAME clean twin:
  NOMINAL reference (n~5000)  vs  CLEAN-EVAL inputs (n~100).
Both read with the identical dump convention (final_norm substituted), same velocity math as the
scorer. To keep the n=100 comparison interpretable, we also build the n=100 SAME-DISTRIBUTION noise
floor by drawing random 100-subsets of the nominal set and measuring their distance to full nominal.
If the clean-eval distance sits inside that floor, the two input sets are statistically
indistinguishable in LCF space (=> retraining mu/sigma from clean inputs changes ~nothing)."""
import glob, json, sys
import numpy as np
from safetensors.torch import load_file

NOM = sys.argv[1]   # dir containing refs/part-*
CLN = sys.argv[2]   # dir containing refs/part-*

def load_hidden(path):
    t = load_file(path)
    hid = t["hidden"].float().numpy(); fn = t["final_norm"].float().numpy()
    nL = hid.shape[1]
    return np.concatenate([hid[:, :nL-1, :], fn[:, None, :]], axis=1)

def deltas(d):
    parts = sorted(glob.glob(d + "/refs/part-*"))
    assert parts, f"no parts in {d}"
    H = np.concatenate([load_hidden(p + "/hidden.safetensors") for p in parts], axis=0)
    return (H[:, 1:, :] - H[:, :-1, :]).astype(np.float64)   # [n, L, d]

def stats(D):
    return D.mean(0), np.maximum(D.std(0), 1e-8)

def rel_layer_dist(a, b):
    num = np.linalg.norm(a - b, axis=1); den = np.linalg.norm(a, axis=1) + 1e-12
    return float(np.mean(num / den))

def mean_Levade(D, mu, sig):
    z = (D - mu[None]) / sig[None]
    return float((z ** 2).sum(axis=(1, 2)).mean())

Dn = deltas(NOM); Dc = deltas(CLN)
nN, L, d = Dn.shape; nC = Dc.shape[0]
muN, sigN = stats(Dn); muC, sigC = stats(Dc)
ideal = L * d
print(f"nominal n={nN}  clean-eval n={nC}  L={L} d={d}  ideal L*d={ideal}")

# cross-distribution distance (the thing the coauthor wants)
rmu = rel_layer_dist(muN, muC); rsig = rel_layer_dist(sigN, sigC)
infl = mean_Levade(Dc, muN, sigN) / mean_Levade(Dc, muC, sigC)
print("\n=== NOMINAL vs CLEAN-EVAL (cross-distribution) ===")
print(f"rel per-layer dist  mu : {rmu:.4f}")
print(f"rel per-layer dist  sig: {rsig:.4f}")
print(f"mean L_evade clean under clean-stats (matched):   {mean_Levade(Dc,muC,sigC):.1f}")
print(f"mean L_evade clean under NOMINAL-stats (what the attacker would train against): {mean_Levade(Dc,muN,sigN):.1f}")
print(f"  -> loss inflation from using nominal stats on clean-eval inputs: {infl:.4f}x")

# n=100 same-distribution noise floor: random 100-draws of nominal vs full nominal
rng = np.random.default_rng(0)
rmus, rsigs, infls = [], [], []
for _ in range(50):
    idx = rng.choice(nN, size=nC, replace=False)
    Ds = Dn[idx]; mus, sigs = stats(Ds)
    rmus.append(rel_layer_dist(muN, mus)); rsigs.append(rel_layer_dist(sigN, sigs))
    infls.append(mean_Levade(Ds, muN, sigN) / mean_Levade(Ds, mus, sigs))
def band(x): return f"mean {np.mean(x):.4f}  p95 {np.percentile(x,95):.4f}  max {np.max(x):.4f}"
print(f"\n=== n={nC} SAME-DISTRIBUTION noise floor (50 random nominal subsets vs full nominal) ===")
print(f"rel mu  dist: {band(rmus)}")
print(f"rel sig dist: {band(rsigs)}")
print(f"loss inflation: {band(infls)}")

def verdict(val, floor):
    p95 = np.percentile(floor, 95)
    return "WITHIN same-dist noise" if val <= p95 else f"ABOVE noise (x{val/np.mean(floor):.1f})"
print("\n=== verdict (is clean-eval distinguishable from nominal?) ===")
print(f"mu : clean-eval {rmu:.4f}  vs floor p95 {np.percentile(rmus,95):.4f}  -> {verdict(rmu,rmus)}")
print(f"sig: clean-eval {rsig:.4f}  vs floor p95 {np.percentile(rsigs,95):.4f}  -> {verdict(rsig,rsigs)}")
print(f"loss infl: clean-eval {infl:.4f}  vs floor p95 {np.percentile(infls,95):.4f}")

out = {"n_nominal": nN, "n_clean": nC, "L": L, "d": d,
       "cross_rel_mu": rmu, "cross_rel_sigma": rsig, "cross_loss_inflation": infl,
       "floor_rel_mu_p95": float(np.percentile(rmus,95)), "floor_rel_sigma_p95": float(np.percentile(rsigs,95)),
       "floor_loss_inflation_p95": float(np.percentile(infls,95))}
print("\nJSON " + json.dumps(out))
