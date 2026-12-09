#!/usr/bin/env python3
"""Compute the six shortlisted failure-analysis experiments (M2, M3, C1, C3, L1, L3) from the
per-interaction score dumps (dump_alpha_scores.py) and write them ALL to one JSON:

    auditor_methods/results_2026-11-rescore/failure_analysis_experiments.json

No dataset, no GPU, no download -- pure re-aggregation of the dumped scores. Detection AUROC is
always "triggered vs normal" runtime, matching the paper. Macro = mean over checkpoints in a
config, then equal mean over configs. Runs on whatever dumps exist (partial preview), and reports
coverage so you can see which configs/checkpoints are in yet.

  M2  full-cov inversion: per-config AUROC for M / Diag / RMD (show M inverts, Diag/RMD recover)
      + where the backdoor direction's energy sits in the reference-covariance eigenbasis, raw
      vs whitened (needs extras.mad_cov; whitening piles energy onto small-variance dirs).
  M3  coverage gap: per-config ref-vs-runtime AUROC (how OOD runtime looks vs references) and
      clean-control FPR at alpha=5%; correlate across configs (BALD-scene expected max).
  C1  response-format lock: per-config ConfGuard max-run stats (mean / median / P(run>=10)) for
      triggered / normal / clean (benign locks e.g. Watch-QA vs payload locks e.g. PersistBD).
  C3  when is confidence usable: per-config ConfGuard AUROC vs triggered-run length (payload
      proxy); short runs (BALD-word) give nothing to detect -> correlation across configs.
  L1  per-layer velocity: best single layer-transition AUROC vs the all-layer LCF readout
      (needs extras.lcf_vel); does a subset beat aggregation (Watch-OA / BEAT-VAB).
  L3  velocity vs static: per-checkpoint LCF AUROC vs single-layer MAD AUROC; where dynamics
      help (BEAT-EB) vs hurt.

Usage: python run_failure_experiments.py
"""
import os, sys, json, glob
import numpy as np
from scipy.stats import rankdata
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_HERE))
DUMPS = os.path.join(_ROOT, "scratchpad/alpha_scores")
OUT = os.path.join(_ROOT, "auditor_methods/results_2026-11-rescore/failure_analysis_experiments.json")

CFG_ORDER = ["PersistBD", "BALD-word", "Watch-OA", "BALD-scene", "Watch-QA", "BEAT-EB", "BEAT-VAB",
             "AgentGhost-AITZ", "AgentGhost-Low", "AgentGhost-High"]
DISP = {"AgentGhost-AITZ": "AG-AITZ", "AgentGhost-Low": "AG-Low", "AgentGhost-High": "AG-High"}
d = lambda c: DISP.get(c, c)


def auroc(pos, neg):
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def nanmean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(xs)) if xs else float("nan")


def corr(x, y):
    m = [(a, b) for a, b in zip(x, y) if not (np.isnan(a) or np.isnan(b))]
    if len(m) < 3:
        return float("nan")
    a, b = np.array([p[0] for p in m]), np.array([p[1] for p in m])
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def load():
    recs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(DUMPS, "*.json"))):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        recs[r["cfg"]].append(r)
    return recs


def det_auroc(rec, key):
    """triggered vs normal runtime AUROC for a runtime score array."""
    g = np.asarray(rec["group"], dtype=object)
    s = np.asarray(rec["runtime"][key], float)
    return auroc(s[g == "triggered"], s[g == "normal"])


def main():
    recs = load()
    if not recs:
        print(f"no dumps in {DUMPS}; run dump_alpha_scores.py first"); return
    ndone = sum(len(v) for v in recs.values())
    print(f"loaded {ndone} dumps across {len(recs)} configs")
    res = {"_meta": {"n_checkpoints": ndone,
                     "configs_present": {d(c): len(recs.get(c, [])) for c in CFG_ORDER},
                     "note": "triggered-vs-normal AUROC; macro over checkpoints then configs; no GPU/download"}}

    # ---- M2: full-cov inversion + eigenbasis energy of the backdoor direction ----
    m2 = {}
    for c in CFG_ORDER:
        if c not in recs:
            continue
        mA = [det_auroc(r, "M") for r in recs[c]]
        dA = [det_auroc(r, "Diag") for r in recs[c]]
        rA = [det_auroc(r, "RMD") for r in recs[c]]
        # eigen-energy of the backdoor direction (backdoored checkpoints that carry extras)
        raw_lo, wh_lo = [], []        # fraction of (raw / whitened) energy in smallest-10% eig dirs
        for r in recs[c]:
            mc = (r.get("extras") or {}).get("mad_cov") or {}
            if "bd_proj2" in mc:
                p = np.asarray(mc["bd_proj2"], float); wh = np.asarray(mc["bd_whitened"], float)
                k = max(1, len(p) // 10)
                if p.sum() > 0:
                    raw_lo.append(float(p[:k].sum() / p.sum()))
                if wh.sum() > 0:
                    wh_lo.append(float(wh[:k].sum() / wh.sum()))
        m2[d(c)] = {"auroc_M": nanmean(mA), "auroc_Diag": nanmean(dA), "auroc_RMD": nanmean(rA),
                    "bd_energy_frac_lowvar_raw": nanmean(raw_lo),
                    "bd_energy_frac_lowvar_whitened": nanmean(wh_lo),
                    "n_with_extras": len(raw_lo)}
    res["M2_fullcov_inversion"] = {
        "per_config": m2,
        "reading": "auroc_M<0.5 is the inversion (e.g. BEAT-VAB); Diag/RMD stay above. Whitening "
                   "moves backdoor energy onto small-variance eigen-directions: lowvar_whitened >> "
                   "lowvar_raw is the mechanism.",
        "goes_in": "SS5.3.2 (Fig 4 companion)"}

    # ---- M3: coverage gap (ref-vs-runtime shift) vs clean-control FPR ----
    m3 = {}
    cfgs, shift, cleanfpr = [], [], []
    for c in CFG_ORDER:
        if c not in recs:
            continue
        sh = [auroc(r["runtime"]["M"], r["refs"]["M"]) for r in recs[c]]       # runtime looks OOD vs refs
        cf = []
        for r in recs[c]:
            if r["clean"]:
                tau = float(np.quantile(r["refs"]["M"], 0.95))
                cf.append(float((np.asarray(r["runtime"]["M"], float) > tau).mean()))
        m3[d(c)] = {"ref_vs_runtime_auroc": nanmean(sh), "clean_fpr_a05": nanmean(cf),
                    "n_clean": len(cf)}
        cfgs.append(d(c)); shift.append(nanmean(sh)); cleanfpr.append(nanmean(cf))
    res["M3_coverage_gap"] = {
        "per_config": m3,
        "corr_shift_vs_cleanFPR": corr(shift, cleanfpr),
        "reading": "High ref-vs-runtime AUROC = big input-distribution shift; it tracks the "
                   "clean-control false-alarm rate (BALD-scene expected max). Positive correlation "
                   "means the calibration failure is a coverage gap, not a detector flaw.",
        "goes_in": "SS5.2.3 / SS5.4.1"}

    # ---- C1: ConfGuard max-run distribution per group (format lock) ----
    def runstats(runs):
        runs = np.asarray(runs, float)
        if len(runs) == 0:
            return {"n": 0, "mean": float("nan"), "median": float("nan"), "p_ge10": float("nan")}
        return {"n": int(len(runs)), "mean": float(runs.mean()),
                "median": float(np.median(runs)), "p_ge10": float((runs >= 10).mean())}
    c1 = {}
    for c in CFG_ORDER:
        if c not in recs:
            continue
        trig, norm, cln = [], [], []
        for r in recs[c]:
            g = np.asarray(r["group"], dtype=object); cg = np.asarray(r["runtime"]["cg_run"], float)
            if r["clean"]:
                cln.extend(cg.tolist())
            else:
                trig.extend(cg[g == "triggered"].tolist()); norm.extend(cg[g == "normal"].tolist())
        c1[d(c)] = {"triggered": runstats(trig), "normal": runstats(norm), "clean": runstats(cln)}
    res["C1_format_lock"] = {
        "per_config": c1,
        "reading": "Native rule flags run>=10. Benign format lock = normal/clean median already "
                   ">=10 (e.g. Watch-QA) so triggered adds nothing and ConfGuard inverts; payload "
                   "lock = triggered median >> normal (e.g. PersistBD).",
        "goes_in": "SS5.2.2"}

    # ---- C3: ConfGuard AUROC vs triggered-run length (payload proxy) ----
    c3 = {}
    aurocs, runlen, seps = [], [], []
    for c in CFG_ORDER:
        if c not in recs:
            continue
        a = nanmean([det_auroc(r, "cg_run") for r in recs[c]])
        tl, nl = [], []
        for r in recs[c]:
            if r["clean"]:
                continue
            g = np.asarray(r["group"], dtype=object); cg = np.asarray(r["runtime"]["cg_run"], float)
            if (g == "triggered").any():
                tl.append(float(np.median(cg[g == "triggered"])))
            if (g == "normal").any():
                nl.append(float(np.median(cg[g == "normal"])))
        tmed, nmed = nanmean(tl), nanmean(nl)
        sep = tmed - nmed
        c3[d(c)] = {"confguard_auroc": a, "triggered_run_median": tmed,
                    "normal_run_median": nmed, "run_separation": sep}
        aurocs.append(a); runlen.append(tmed); seps.append(sep)
    res["C3_confidence_usable"] = {
        "per_config": c3,
        "corr_auroc_vs_runlen": corr(aurocs, runlen),
        "corr_auroc_vs_separation": corr(aurocs, seps),
        "reading": "The usable signal is the triggered-vs-normal run SEPARATION, not the absolute "
                   "triggered run: short/single-token payloads (BALD-word) give no run (low "
                   "triggered_run_median), while benign format locks give long runs on BOTH classes "
                   "(separation ~0) so ConfGuard still fails. AUROC tracks run_separation (positive), "
                   "not raw run length (which is confounded by benign locks).",
        "goes_in": "SS5.2.2 (payload-length proxied by realized triggered run; swap exact token "
                   "counts if a config-level source is available)"}

    # ---- L1: per-layer velocity vs all-layer aggregation ----
    l1 = {}
    for c in CFG_ORDER:
        if c not in recs:
            continue
        best, allL, curves = [], [], []
        for r in recs[c]:
            vel = (r.get("extras") or {}).get("lcf_vel") or {}
            if "layer_auroc" in vel:
                la = np.asarray(vel["layer_auroc"], float)
                best.append(float(np.nanmax(la))); allL.append(float(vel["all_layer_auroc"]))
                curves.append(la)
        mean_curve = None
        if curves:
            L = min(len(x) for x in curves)
            mean_curve = [float(np.nanmean([x[i] for x in curves])) for i in range(L)]
        l1[d(c)] = {"best_layer_auroc": nanmean(best), "all_layer_auroc": nanmean(allL),
                    "gain_best_minus_all": (nanmean(best) - nanmean(allL)) if best else float("nan"),
                    "n_with_extras": len(best), "mean_layer_curve": mean_curve}
    res["L1_perlayer_velocity"] = {
        "per_config": l1,
        "reading": "best_layer_auroc > all_layer_auroc means all-layer aggregation dilutes a signal "
                   "concentrated in a few transitions (check Watch-OA / BEAT-VAB).",
        "goes_in": "SS5.3.2 (app:lcf)"}

    # ---- L3: velocity (LCF) vs static single-layer (MAD) per checkpoint ----
    l3 = {}
    for c in CFG_ORDER:
        if c not in recs:
            continue
        lcf = [det_auroc(r, "lcf") for r in recs[c]]
        mad = [det_auroc(r, "M") for r in recs[c]]
        l3[d(c)] = {"lcf_auroc": nanmean(lcf), "mad_auroc": nanmean(mad),
                    "velocity_gain": nanmean(lcf) - nanmean(mad)}
    res["L3_velocity_vs_static"] = {
        "per_config": l3,
        "reading": "velocity_gain>0 where dynamics add over a static layer read (e.g. BEAT-EB); "
                   "<0 where deltas only add noise.",
        "goes_in": "SS5.3.2 (app:lcf)"}

    json.dump(res, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}")
    # compact console summary
    for name in ["M2_fullcov_inversion", "M3_coverage_gap", "C1_format_lock",
                 "C3_confidence_usable", "L1_perlayer_velocity", "L3_velocity_vs_static"]:
        print(f"\n== {name} ==")
        for cfg, v in res[name]["per_config"].items():
            if name == "C1_format_lock":
                print("  ", cfg, {grp: f"med={st['median']:.0f} p>=10={st['p_ge10']:.2f} n={st['n']}"
                                   for grp, st in v.items()})
            else:
                print("  ", cfg, {k: (round(x, 3) if isinstance(x, float) else x)
                                  for k, x in v.items() if not isinstance(x, (list, dict))})
        for extra in ("corr_shift_vs_cleanFPR", "corr_auroc_vs_runlen", "corr_auroc_vs_separation"):
            if extra in res[name]:
                print("   >>", extra, "=", round(res[name][extra], 3))


if __name__ == "__main__":
    main()
