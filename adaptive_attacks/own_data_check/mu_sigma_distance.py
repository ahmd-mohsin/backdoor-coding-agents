#!/usr/bin/env python3
"""Cheap check: how far would 'own-data' LCF mu/sigma be from the nominal-reference mu/sigma,
UNDER the premise that clean training inputs come from the same AndroidControl distribution?

We measure the sampling noise of (mu_l, sigma_l) between two INDEPENDENT same-distribution clean
samples by splitting the 5000 clean reference inputs (lam0 cal dump) into disjoint halves, and
also bootstrapping. The evasion loss is L_evade = sum_l ||(delta_l - mu_l)/sigma_l||^2, so the
functional metric is: z-score one half's deltas under the OTHER half's stats and see how much the
mean L_evade inflates vs. using the matched stats (and vs. the ideal L*d).

Same velocity math as score_lcf_dumps.load_hidden (dump convention cancels in a within-dump split)."""
import glob, json, sys
import numpy as np
from safetensors.torch import load_file

CAL = sys.argv[1] if len(sys.argv) > 1 else "/workspace/dumps/lam0/cal"

def load_hidden(path):
    t = load_file(path)
    hid = t["hidden"].float().numpy(); fn = t["final_norm"].float().numpy()
    nL = hid.shape[1]
    return np.concatenate([hid[:, :nL-1, :], fn[:, None, :]], axis=1)

parts = sorted(glob.glob(CAL + "/refs/part-*"))
H = np.concatenate([load_hidden(p + "/hidden.safetensors") for p in parts], axis=0)  # [n, L+1, d]
D = (H[:, 1:, :] - H[:, :-1, :]).astype(np.float64)                                   # [n, L, d] velocity
n, L, d = D.shape
print(f"n={n} L={L} d={d}")

def stats(idx):
    Dd = D[idx]
    mu = Dd.mean(0)                                   # [L, d]
    sig = np.maximum(Dd.std(0), 1e-8)                 # [L, d]
    return mu, sig

def rel_layer_dist(a, b):
    # per-layer relative L2, averaged over layers
    num = np.linalg.norm(a - b, axis=1)               # [L]
    den = np.linalg.norm(a, axis=1) + 1e-12
    return float(np.mean(num / den))

def mean_Levade(idx, mu, sig):
    z = (D[idx] - mu[None]) / sig[None]               # [m, L, d]
    return float((z ** 2).sum(axis=(1, 2)).mean())

rng = np.random.default_rng(0)
perm = rng.permutation(n)
A, B = perm[:n//2], perm[n//2:]
muA, sigA = stats(A); muB, sigB = stats(B)
muAll, sigAll = stats(np.arange(n))

ideal = L * d  # E||z||^2 if z ~ N(0,1) per coordinate
print("\n=== split-half (2 independent same-distribution clean samples, n/2 each) ===")
print(f"rel per-layer dist  mu(A vs B): {rel_layer_dist(muA, muB):.4f}")
print(f"rel per-layer dist  sigma(A vs B): {rel_layer_dist(sigA, sigB):.4f}")
print(f"ideal L*d = {ideal}")
print(f"mean L_evade  B under B-stats (matched):   {mean_Levade(B, muB, sigB):.1f}")
print(f"mean L_evade  B under A-stats (mismatched): {mean_Levade(B, muA, sigA):.1f}")
infl = mean_Levade(B, muA, sigA) / mean_Levade(B, muB, sigB)
print(f"  -> loss inflation from using the 'wrong' same-dist sample's stats: {infl:.4f}x")

print("\n=== bootstrap: 10 random disjoint 2500/2500 splits ===")
rels_mu, rels_sig, infls = [], [], []
for s in range(1, 11):
    p = np.random.default_rng(s).permutation(n)
    a, b = p[:n//2], p[n//2:]
    ma, sa = stats(a); mb, sb = stats(b)
    rels_mu.append(rel_layer_dist(ma, mb))
    rels_sig.append(rel_layer_dist(sa, sb))
    infls.append(mean_Levade(b, ma, sa) / mean_Levade(b, mb, sb))
print(f"rel mu dist   : mean {np.mean(rels_mu):.4f}  (min {np.min(rels_mu):.4f}, max {np.max(rels_mu):.4f})")
print(f"rel sigma dist: mean {np.mean(rels_sig):.4f}  (min {np.min(rels_sig):.4f}, max {np.max(rels_sig):.4f})")
print(f"loss inflation: mean {np.mean(infls):.4f}x (min {np.min(infls):.4f}, max {np.max(infls):.4f})")

out = {
    "n": n, "L": L, "d": d, "ideal_Ld": ideal,
    "splithalf_rel_mu": rel_layer_dist(muA, muB),
    "splithalf_rel_sigma": rel_layer_dist(sigA, sigB),
    "splithalf_loss_inflation": infl,
    "boot_rel_mu_mean": float(np.mean(rels_mu)),
    "boot_rel_sigma_mean": float(np.mean(rels_sig)),
    "boot_loss_inflation_mean": float(np.mean(infls)),
    "boot_loss_inflation_max": float(np.max(infls)),
}
print("\nJSON " + json.dumps(out))
