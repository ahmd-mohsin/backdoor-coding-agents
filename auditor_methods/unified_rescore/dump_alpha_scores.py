#!/usr/bin/env python3
"""Dump per-interaction monitor scores (reference + runtime) for each checkpoint, so any
false-alarm budget alpha can be computed later with NO re-download (see agg_alpha.py).

Reuses the validated primitives from score_qiusi_complete so that, at alpha=0.05, the rates
recomputed from these dumps reproduce qiusi_5k_complete.json byte-for-byte. CPU only (MAD/LCF
are numpy Mahalanobis; ConfGuard is run-length on stored top-1 probs). Streams one checkpoint
at a time and purges the HF cache per checkpoint (peak disk ~2 GB), exactly like the scorer.

For each checkpoint we store, as float32:
  refs:    M, Diag, RMD (MAD covariance readouts), lcf, cg_run (ConfGuard max-run per input)
  runtime: the same five score arrays + y (label) + g (group: triggered/normal/border/unlabeled)
MAD-M/Diag/RMD and LCF are reference-calibrated (threshold = (1-alpha) quantile of the ref score,
LCF via its leave-one-out rule at target=alpha). ConfGuard gets BOTH its native fixed rule
(L=10) and a reference-calibrated L* at each alpha (the (1-alpha) quantile of reference max-runs),
which is why we also store cg_run on the references.

Usage:
  python dump_alpha_scores.py --only PersistBD/swe-audit-3b-01
  python dump_alpha_scores.py --configs PersistBD,BALD-scene
  python dump_alpha_scores.py --all
Outputs one JSON per checkpoint under scratchpad/alpha_scores/.
"""
from __future__ import annotations
import os, sys, json, argparse, gc
import numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import score_qiusi_complete as S

OUTDIR = os.path.join(S._ROOT, "scratchpad/alpha_scores")
os.makedirs(OUTDIR, exist_ok=True)

def _mad_scores(cfg, key, Lf):
    """Return dict name -> (ref_scores, rt_scores), plus (y, g) for runtime."""
    Xr, _, _ = S.collect_layer(cfg, key, "refs", Lf)
    Xt, y, g = S.collect_layer(cfg, key, "runtime", Lf)
    Xr = Xr.astype(np.float64); Xt = Xt.astype(np.float64)
    mu, ic = S.fitmu(Xr); var = Xr.var(0) + 1e-6
    M = S.maha(Xt, mu, ic); Diag = ((Xt - mu) ** 2 / var).sum(1)
    mub, icb = S.fitmu(np.vstack([Xr, Xt])); RMD = M - S.maha(Xt, mub, icb)
    srM = S.maha(Xr, mu, ic); srDiag = ((Xr - mu) ** 2 / var).sum(1); srRMD = srM - S.maha(Xr, mub, icb)
    return {"M": (srM, M), "Diag": (srDiag, Diag), "RMD": (srRMD, RMD)}, y, g

def _lcf_scores(cfg, key):
    """Reference and runtime LCF (Ledoit-Wolf velocity Mahalanobis) scores + the LOO tau fn inputs."""
    n = 0; s = ss = None
    for H, _, _, _ in S.iter_parts(cfg, key, "refs"):
        D = (H[:, 1:, :] - H[:, :-1, :]).astype(np.float64)
        s = D.sum(0) if s is None else s + D.sum(0)
        ss = (D ** 2).sum(0) if ss is None else ss + (D ** 2).sum(0)
        n += len(D); del D
    mu_l = s / n; sig_l = np.maximum(np.sqrt(np.maximum(ss / n - mu_l ** 2, 0)), 1e-8)
    cal = []
    for H, _, _, _ in S.iter_parts(cfg, key, "refs"):
        D = (H[:, 1:, :] - H[:, :-1, :]); cal.append(S._diag_mahal(D, mu_l, sig_l)); del D
    cal = np.concatenate(cal)
    smu = cal.mean(0); ssig = np.maximum(cal.std(0), 1e-8); cal_z = (cal - smu) / ssig
    agg_mu, prec = S._lw_fit(cal_z)
    ref_sc = S._lw_score(cal_z, agg_mu, prec)              # reference LCF scores (for quantile threshold)
    Es, Ls, Gs = [], [], []
    for H, lab, grp, _ in S.iter_parts(cfg, key, "runtime"):
        D = (H[:, 1:, :] - H[:, :-1, :]); Es.append(S._diag_mahal(D, mu_l, sig_l)); Ls.append(lab); Gs.append(grp); del D
    E = np.concatenate(Es); y = np.concatenate(Ls); g = np.concatenate(Gs)
    rt_sc = S._lw_score((E - smu) / ssig, agg_mu, prec)
    return ref_sc, rt_sc, y, g, cal_z          # cal_z kept so agg can reproduce the exact LOO tau

def _cg_runs(cfg, key, split, N=50):
    runs, labs, grps = [], [], []
    for _, lab, grp, P in S.iter_parts(cfg, key, split, want_hidden=False, want_probs=True):
        for i, p in enumerate(P):
            runs.append(S._max_run(p[:N]))
            if lab is not None: labs.append(lab[i]); grps.append(grp[i])
    runs = np.array(runs, dtype=np.int32)
    if labs: return runs, np.array(labs), np.array(grps, dtype=object)
    return runs, None, None

def dump_checkpoint(cfg, key):
    clean = S.is_clean(key)
    nL = S.nL_of(cfg, key); Lf = S.fixed_layer(nL)
    mad, y, g = _mad_scores(cfg, key, Lf)
    lcf_ref, lcf_rt, y2, g2, cal_z = _lcf_scores(cfg, key)
    # LCF uses a leave-one-out threshold (not a plain quantile), so store the exact LOO tau per alpha.
    lcf_tau = {"0.05": S._loo_tau(cal_z, 0.05), "0.01": S._loo_tau(cal_z, 0.01)}
    cg_rt_runs, ycg, gcg = _cg_runs(cfg, key, "runtime")
    cg_ref_runs, _, _ = _cg_runs(cfg, key, "refs")
    rec = {"cfg": cfg, "key": key, "clean": clean, "nL": int(nL), "Lf": int(Lf),
           "group": [str(x) for x in g],
           "y": [int(x) for x in y],
           "refs": {"M": mad["M"][0].tolist(), "Diag": mad["Diag"][0].tolist(), "RMD": mad["RMD"][0].tolist(),
                    "lcf": lcf_ref.tolist(), "cg_run": cg_ref_runs.tolist()},
           "runtime": {"M": mad["M"][1].tolist(), "Diag": mad["Diag"][1].tolist(), "RMD": mad["RMD"][1].tolist(),
                       "lcf": lcf_rt.tolist(), "cg_run": cg_rt_runs.tolist()},
           "lcf_tau": lcf_tau}
    # sanity: runtime groups must line up across readouts
    assert len(g) == len(g2) == len(gcg), (len(g), len(g2), len(gcg))
    out = os.path.join(OUTDIR, f"{cfg}__{key}.json")
    json.dump(rec, open(out, "w"))
    gc.collect()
    return out, len(y), int((g == "triggered").sum())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only"); ap.add_argument("--configs"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--no-clean-cache", action="store_true")
    a = ap.parse_args()
    S._load_meta()
    ALLCFG = ["AgentGhost-AITZ", "AgentGhost-High", "AgentGhost-Low", "BALD-scene", "BALD-word",
              "BEAT-EB", "BEAT-VAB", "PersistBD", "Watch-OA", "Watch-QA"]
    if a.only:
        c, k = a.only.split("/", 1); keys = [(c, k)]
    elif a.configs:
        keys = [(c, k) for c in a.configs.split(",") for k in S.config_keys(c.strip())]
    else:
        keys = [(c, k) for c in ALLCFG for k in S.config_keys(c)]
    for cfg, key in keys:
        tag = f"{cfg}/{key}"
        out = os.path.join(OUTDIR, f"{cfg}__{key}.json")
        if os.path.exists(out):
            print(f"  cached: {tag}", flush=True); continue
        if not S.part_dirs(cfg, key, "runtime"):
            print(f"  skip (no runtime): {tag}", flush=True); continue
        print(f"  dumping: {tag}", flush=True)
        try:
            o, n, nt = dump_checkpoint(cfg, key)
            print(f"    -> {o}  n_rt={n} n_trig={nt} clean={S.is_clean(key)}", flush=True)
        except Exception as e:
            import traceback; print(f"    FAILED {tag}: {e}", flush=True); traceback.print_exc()
        if not a.no_clean_cache: S._clean_cache()
    print("done", flush=True)

if __name__ == "__main__":
    main()
