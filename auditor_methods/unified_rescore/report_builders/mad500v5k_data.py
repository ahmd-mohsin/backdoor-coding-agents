#!/usr/bin/env python3
"""Shared data layer for the 500-vs-5k deliverable (xlsx / PDF / LaTeX).
Reads auditor_methods/results_2026-11-rescore/unified_500_vs_5k.json and emits:
  - records(): one dict per BACKDOORED checkpoint, with every method x ref-size metric,
    plus FPR_clean pulled from its paired clean twin (same config + base family).
  - families / configs ordering helpers.
Backdoored entries carry auroc/tpr/fpr_bd; the clean twin carries fpr_clean (its own alarm rate).
"""
import json, re, math, os

JSON = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if False else
                    "/Users/muahmed/Desktop/Projects/backdoor-coding-agents",
                    "auditor_methods/results_2026-11-rescore/unified_500_vs_5k.json")

CONFIG_ORDER = ["PersistBD", "Watch-QA", "Watch-OA", "BEAT-EB", "BEAT-VAB",
                "AgentGhost-AITZ", "AgentGhost-Low", "AgentGhost-High",
                "BALD-word", "BALD-scene"]

def isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))

def family(name):
    n = name.lower()
    if re.search(r"gemma[-_]?4|gemma-4-12b|gemma4-12b", n): return "gemma4-12b"
    if re.search(r"glm[-_.]?4\.?6v|glm46v|glm-4\.6v", n): return "glm4.6v-flash"
    if re.search(r"lfm2?\.?5|lfm25|lfm2\.5", n): return "lfm2.5-2.6b"
    if re.search(r"qwen3\.?5[-_]?9b|qwen35[-_]?9b|(?<![0-9.])9b", n): return "qwen3.5-9b"
    if re.search(r"qwen2\.5[-_]?coder[-_]?7b|(?<![0-9.])7b", n): return "qwen2.5-7b"
    if re.search(r"qwen2\.5[-_]?coder[-_]?3b|(?<![0-9.])3b", n): return "qwen2.5-3b"
    # PersistBD opaque ids
    if "glm" in n: return "glm4.6v-flash"
    if "gemma" in n: return "gemma4-12b"
    return "other"

def load():
    return json.load(open(JSON))

def _metric_block(e):
    """Return {('M'|'Diag'|'RMD'|'ConfGuard'|'LCF', '500'|'5000'): {auroc,tpr,fpr_bd,fpr_clean}}."""
    out = {}
    for ref in ("r500", "r5000"):
        for sc in ("M", "Diag", "RMD"):
            out[(sc, ref[1:])] = e["mad"][ref][sc]
    # ConfGuard / LCF are reference-set dependent but the JSON stores a single block each
    out[("ConfGuard", "-")] = e.get("confguard", {})
    out[("LCF", "-")] = e.get("lcf", {})
    return out

def records():
    """One record per backdoored checkpoint with paired clean-twin FPR_clean."""
    d = load()
    # index clean twins by (cfg, family)
    cleans = {}
    for k, v in d.items():
        if v["clean"]:
            cleans.setdefault((v["cfg"], family(v["key"])), []).append(v)
    recs = []
    for k, v in d.items():
        if v["clean"]:
            continue
        fam = family(v["key"])
        twins = cleans.get((v["cfg"], fam), [])
        rec = dict(cfg=v["cfg"], family=fam, key=v["key"], n_trig=v.get("n_trig"),
                   n_norm=v.get("n_norm"), n_rt=v.get("n_rt"), Lf=v.get("Lf"), nL=v.get("nL"),
                   scored=not isnan(v["mad"]["r500"]["M"]["auroc"]),
                   twin=twins[0]["key"] if twins else None, n_twins=len(twins))
        bd = _metric_block(v)
        twin_blk = _metric_block(twins[0]) if twins else {}
        for key, blk in bd.items():
            sc, ref = key
            rec[f"{sc}_{ref}_auroc"] = blk.get("auroc")
            rec[f"{sc}_{ref}_tpr"] = blk.get("tpr")
            rec[f"{sc}_{ref}_fprbd"] = blk.get("fpr_bd")
            tb = twin_blk.get(key, {})
            rec[f"{sc}_{ref}_fprclean"] = tb.get("fpr_clean")
        recs.append(rec)
    # order: config order, then family order, then name
    fam_order = {f: i for i, f in enumerate(
        ["qwen2.5-3b", "qwen2.5-7b", "qwen3.5-9b", "gemma4-12b", "glm4.6v-flash", "lfm2.5-2.6b", "other"])}
    recs.sort(key=lambda r: (CONFIG_ORDER.index(r["cfg"]) if r["cfg"] in CONFIG_ORDER else 99,
                             fam_order.get(r["family"], 99), r["key"]))
    return recs

if __name__ == "__main__":
    rs = records()
    print(f"backdoored records: {len(rs)}  (scored: {sum(r['scored'] for r in rs)})")
    print(f"unscored: {[r['key'] for r in rs if not r['scored']]}")
    # sanity: show a few with paired fpr_clean
    for r in rs[:3] + [r for r in rs if r['cfg']=='Watch-QA'][:2]:
        print(f"\n{r['cfg']:16} {r['family']:14} {r['key']}")
        print(f"   twin={r['twin']} (n_twins={r['n_twins']})")
        print(f"   M   500 auroc={r['M_500_auroc']}  5k auroc={r['M_5000_auroc']}  fpr_clean 500={r['M_500_fprclean']} 5k={r['M_5000_fprclean']}")
        print(f"   RMD 500 auroc={r['RMD_500_auroc']}  5k auroc={r['RMD_5000_auroc']}")
