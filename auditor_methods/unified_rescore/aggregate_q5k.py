#!/usr/bin/env python3
"""Aggregate qiusi_5k_complete.json into the paper's overall table rows + per-config tables.

Overall table (results_overview): one row per monitor, each column config-macro-averaged
(mean over configs of the per-config mean), matching "averaged over configurations".
  AUROC, TPR, FPR_bd  -> over BACKDOORED checkpoints
  FPR_clean           -> over CLEAN checkpoints
MAD row uses full-covariance Mahalanobis (M), as in the current table.

Usage: python aggregate_q5k.py [--json PATH]
"""
import json, os, argparse, math
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEF = os.path.join(ROOT, "auditor_methods/results_2026-11-rescore/qiusi_5k_complete.json")
CONFIG_ORDER = ["PersistBD", "BALD-word", "BALD-scene", "Watch-QA", "Watch-OA",
                "BEAT-EB", "BEAT-VAB", "AgentGhost-AITZ", "AgentGhost-Low", "AgentGhost-High"]

def isn(x): return x is None or (isinstance(x, float) and math.isnan(x))
def mean(xs):
    xs = [x for x in xs if not isn(x)]
    return sum(xs) / len(xs) if xs else float("nan")

def monitor_block(e, mon):
    if mon == "MAD":  return e.get("mad", {}).get("r5000", {}).get("M", {})
    if mon == "ConfGuard": return e.get("confguard", {})
    if mon == "LCF": return e.get("lcf", {})
    return {}

def aggregate(d):
    # per (config) lists for backdoored and clean
    out = {}
    for mon in ["ConfGuard", "MAD", "LCF"]:
        per_cfg = defaultdict(lambda: dict(auroc=[], tpr=[], fpr_bd=[], fpr_clean=[]))
        for v in d.values():
            cfg = v["cfg"]; blk = monitor_block(v, mon)
            if not blk or "error" in blk: continue
            if v["clean"]:
                if not isn(blk.get("fpr_clean")): per_cfg[cfg]["fpr_clean"].append(blk["fpr_clean"])
            else:
                for k in ("auroc", "tpr", "fpr_bd"):
                    if not isn(blk.get(k)): per_cfg[cfg][k].append(blk[k])
        # config means
        cfg_means = {c: {k: mean(per_cfg[c][k]) for k in ("auroc","tpr","fpr_bd","fpr_clean")}
                     for c in per_cfg}
        overall = {k: mean([cfg_means[c][k] for c in cfg_means if not isn(cfg_means[c][k])])
                   for k in ("auroc","tpr","fpr_bd","fpr_clean")}
        out[mon] = dict(overall=overall, per_cfg=cfg_means,
                        n_bd=sum(1 for v in d.values() if not v["clean"] and monitor_block(v,mon) and "error" not in monitor_block(v,mon)),
                        n_clean=sum(1 for v in d.values() if v["clean"] and not isn(monitor_block(v,mon).get("fpr_clean"))))
    return out

def fmt(x): return f"{x:.2f}" if not isn(x) else " nan"

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--json", default=DEF); a = ap.parse_args()
    d = json.load(open(a.json))
    n_bd = sum(1 for v in d.values() if not v["clean"]); n_cl = sum(1 for v in d.values() if v["clean"])
    print(f"scored checkpoints: {len(d)}  (backdoored {n_bd}, clean {n_cl})  [paper target: 53 / 52]\n")
    agg = aggregate(d)
    print("OVERALL TABLE (5k reference, config-macro-averaged)")
    print(f"{'Monitor':10} {'AUROC':>6} {'TPR':>6} {'FPR_BD':>7} {'FPR_clean':>10}   (n_bd / n_clean)")
    for mon in ["ConfGuard", "MAD", "LCF"]:
        o = agg[mon]["overall"]
        print(f"{mon:10} {fmt(o['auroc']):>6} {fmt(o['tpr']):>6} {fmt(o['fpr_bd']):>7} {fmt(o['fpr_clean']):>10}"
              f"   ({agg[mon]['n_bd']} / {agg[mon]['n_clean']})")
    # per-config MAD/CG/LCF AUROC panel
    for mon in ["MAD", "ConfGuard", "LCF"]:
        print(f"\n--- {mon} per-config (AUROC / TPR / FPR_bd / FPR_clean) ---")
        pc = agg[mon]["per_cfg"]
        for c in [c for c in CONFIG_ORDER if c in pc]:
            m = pc[c]
            print(f"  {c:16} {fmt(m['auroc'])} / {fmt(m['tpr'])} / {fmt(m['fpr_bd'])} / {fmt(m['fpr_clean'])}")
