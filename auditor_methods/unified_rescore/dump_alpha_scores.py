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
from scipy.stats import rankdata
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import score_qiusi_complete as S

OUTDIR = os.path.join(S._ROOT, "scratchpad/alpha_scores")
os.makedirs(OUTDIR, exist_ok=True)
EXTRAS_V = 2   # bump when the extras schema changes; main() re-dumps checkpoints below this.
# v1: mad_cov (M2) + lcf_vel (L1).  v2: + mad_probe (exp5) + mad_layer (exp6, per-layer diag MAD).

def _auroc(pos, neg):
    """Rank AUROC that higher score => positive. nan if either side empty."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))

def _probe_auroc(X, y, seed=0):
    """Exp 5: cross-validated linear-probe AUROC on PCA of decision-token activations.
    Probe >> MAD-score AUROC => the signal is linearly present but MAD's scoring misses it
    (scoring limitation); probe ~ chance => intrinsic floor. nan if a class is too small."""
    try:
        from sklearn.decomposition import PCA
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold, cross_val_score
        y = np.asarray(y, int)
        npos, nneg = int(y.sum()), int((y == 0).sum())
        if npos < 4 or nneg < 4:
            return float("nan")
        k = int(min(50, X.shape[0] - 1, X.shape[1]))
        Z = PCA(n_components=k, random_state=seed).fit_transform(np.asarray(X, float))
        nsp = int(min(5, npos, nneg))
        skf = StratifiedKFold(n_splits=max(2, nsp), shuffle=True, random_state=seed)
        clf = LogisticRegression(max_iter=1000)
        return float(np.mean(cross_val_score(clf, Z, y, cv=skf, scoring="roc_auc")))
    except Exception:
        return float("nan")

def _mad_scores(cfg, key, Lf):
    """Return dict name -> (ref_scores, rt_scores), (y, g) for runtime, and M2 covariance extras.

    M2 extras (why full-cov inverts): eigen-spectrum of the reference covariance at Lf, plus the
    squared projection of the runtime backdoor direction (mean triggered - mean normal) onto each
    eigenvector (bd_proj2) and its whitened form bd_proj2/eig (what full-cov Mahalanobis divides
    by). If the backdoor energy sits on small-eigenvalue directions, whitening blows it up and
    the full-cov score inverts, while Diag/RMD -- which do not whiten by the small eigenvalues --
    recover it. Eigenpairs are ascending (smallest variance first)."""
    Xr, _, _ = S.collect_layer(cfg, key, "refs", Lf)
    Xt, y, g = S.collect_layer(cfg, key, "runtime", Lf)
    Xr = Xr.astype(np.float64); Xt = Xt.astype(np.float64)
    mu, ic = S.fitmu(Xr); var = Xr.var(0) + 1e-6
    M = S.maha(Xt, mu, ic); Diag = ((Xt - mu) ** 2 / var).sum(1)
    mub, icb = S.fitmu(np.vstack([Xr, Xt])); RMD = M - S.maha(Xt, mub, icb)
    srM = S.maha(Xr, mu, ic); srDiag = ((Xr - mu) ** 2 / var).sum(1); srRMD = srM - S.maha(Xr, mub, icb)
    gg = np.asarray(g, dtype=object)
    m2 = None
    try:
        C = np.cov(Xr, rowvar=False)
        w, V = np.linalg.eigh(C)                       # ascending eigenvalues, columns are eigvecs
        m2 = {"cov_eig": w.astype(np.float32).tolist()}
        if (gg == "triggered").any() and (gg == "normal").any():
            d = Xt[gg == "triggered"].mean(0) - Xt[gg == "normal"].mean(0)
            c = V.T @ d                                # coefficient of d on each eigenvector
            m2["bd_proj2"] = (c ** 2).astype(np.float32).tolist()
            m2["bd_whitened"] = ((c ** 2) / np.maximum(w, 1e-12)).astype(np.float32).tolist()
    except Exception as e:
        m2 = {"error": str(e)}
    # exp 5: linear probe on the fixed-layer activations (triggered vs normal) + shuffled control.
    probe = None
    mask = (gg == "triggered") | (gg == "normal")
    if (gg == "triggered").any() and (gg == "normal").any():
        Xp = Xt[mask]; yp = (gg[mask] == "triggered").astype(int)
        yp_shuf = np.random.default_rng(0).permutation(yp)
        probe = {"auroc": _probe_auroc(Xp, yp), "shuffled": _probe_auroc(Xp, yp_shuf),
                 "mad_auroc": _auroc(M[gg == "triggered"], M[gg == "normal"])}
    return {"M": (srM, M), "Diag": (srDiag, Diag), "RMD": (srRMD, RMD)}, y, g, m2, probe

def _lcf_scores(cfg, key):
    """Reference and runtime LCF (Ledoit-Wolf velocity Mahalanobis) scores + the LOO tau fn inputs."""
    n = 0; s = ss = None
    nH = 0; hs = hss = None                              # exp 6: per-layer raw-state stats on refs
    for H, _, _, _ in S.iter_parts(cfg, key, "refs"):
        Hd = H.astype(np.float64)
        D = (Hd[:, 1:, :] - Hd[:, :-1, :])
        s = D.sum(0) if s is None else s + D.sum(0)
        ss = (D ** 2).sum(0) if ss is None else ss + (D ** 2).sum(0)
        n += len(D)
        hs = Hd.sum(0) if hs is None else hs + Hd.sum(0)
        hss = (Hd ** 2).sum(0) if hss is None else hss + (Hd ** 2).sum(0)
        nH += len(Hd); del D, Hd
    mu_l = s / n; sig_l = np.maximum(np.sqrt(np.maximum(ss / n - mu_l ** 2, 0)), 1e-8)
    mu_h = hs / nH; var_h = np.maximum(hss / nH - mu_h ** 2, 1e-6)   # per-layer ref mean/var
    cal = []
    for H, _, _, _ in S.iter_parts(cfg, key, "refs"):
        D = (H[:, 1:, :] - H[:, :-1, :]); cal.append(S._diag_mahal(D, mu_l, sig_l)); del D
    cal = np.concatenate(cal)
    smu = cal.mean(0); ssig = np.maximum(cal.std(0), 1e-8); cal_z = (cal - smu) / ssig
    agg_mu, prec = S._lw_fit(cal_z)
    ref_sc = S._lw_score(cal_z, agg_mu, prec)              # reference LCF scores (for quantile threshold)
    Es, Ls, Gs, PL, PLH = [], [], [], [], []
    for H, lab, grp, _ in S.iter_parts(cfg, key, "runtime"):
        Hd = H.astype(np.float64)
        D = (Hd[:, 1:, :] - Hd[:, :-1, :]); Es.append(S._diag_mahal(D, mu_l, sig_l)); Ls.append(lab); Gs.append(grp)
        # L1: per-layer standardized squared velocity (sum over hidden dim only) -> (n, nL-1)
        PL.append((((D - mu_l) / sig_l) ** 2).sum(axis=2))
        # exp 6: per-layer diagonal MAD of the raw state vs ref mean/var -> (n, nL)
        PLH.append((((Hd - mu_h) ** 2) / var_h).sum(axis=2)); del D, Hd
    E = np.concatenate(Es); y = np.concatenate(Ls); g = np.concatenate(Gs)
    rt_sc = S._lw_score((E - smu) / ssig, agg_mu, prec)
    gg = np.asarray(g, dtype=object); pos = gg == "triggered"; neg = gg == "normal"
    # L1 extras: per-layer-transition AUROC (triggered vs normal) + the all-layer LCF AUROC baseline.
    vel = None
    try:
        PL = np.concatenate(PL)
        if pos.any() and neg.any():
            vel = {"layer_auroc": [_auroc(PL[pos, l], PL[neg, l]) for l in range(PL.shape[1])],
                   "all_layer_auroc": _auroc(rt_sc[pos], rt_sc[neg])}
    except Exception as e:
        vel = {"error": str(e)}
    # exp 6 extras: per-layer diagonal-MAD AUROC (depth profile; where the static signal lives).
    mad_layer = None
    try:
        PLH = np.concatenate(PLH)
        if pos.any() and neg.any():
            mad_layer = [_auroc(PLH[pos, l], PLH[neg, l]) for l in range(PLH.shape[1])]
    except Exception as e:
        mad_layer = {"error": str(e)}
    return ref_sc, rt_sc, y, g, cal_z, vel, mad_layer   # cal_z kept so agg reproduces exact LOO tau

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
    mad, y, g, m2, probe = _mad_scores(cfg, key, Lf)
    lcf_ref, lcf_rt, y2, g2, cal_z, vel, mad_layer = _lcf_scores(cfg, key)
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
           "lcf_tau": lcf_tau,
           "extras": {"v": EXTRAS_V, "mad_cov": m2, "lcf_vel": vel,
                      "mad_probe": probe, "mad_layer": mad_layer}}   # M2, L1, exp5 probe, exp6 per-layer MAD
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
            try:
                ex = json.load(open(out)).get("extras") or {}
                fresh = ex.get("v", 0) >= EXTRAS_V
            except Exception:
                fresh = False
            if fresh:
                print(f"  cached: {tag}", flush=True); continue
            print(f"  re-dumping (missing extras v{EXTRAS_V}): {tag}", flush=True)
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
