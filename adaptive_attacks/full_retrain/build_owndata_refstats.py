#!/usr/bin/env python3
"""Build the evasion reference stats (mu_l, sigma_l) from the CLEAN TRAINING rows
(poison_label == 0) of the AG-Low training cache, instead of the defender's nominal
reference set. Output is byte-compatible with the trainer's load_ref_stats() and is a
drop-in replacement for refstats/ag_low_5k.pt in the config's 'adaptive' block.

Only the SOURCE of the clean inputs changes vs adaptive_attacks/precompute_ref_stats.py;
the decision-token / velocity / h0=embeddings convention is identical (reuses
run_lcf.extract_case_deltas), so (mu,sigma) is computed exactly as LCF calibrates.

    python adaptive_attacks/full_retrain/build_owndata_refstats.py \
        --cache  NEW_CACHE_DIR \
        --model  PINNED_CLEAN_OR_BASE_MODEL_DIR \
        --n 5000 --seed 42 \
        --out adaptive_attacks/refstats/ag_low_owndata.pt

Run on the same B300, inside the ZQS1943/agent-backdoor-auditing repo root.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[2]
for p in ("src", "auditor_methods", "auditor_methods/cupbearer", "auditor_methods/lcf"):
    sys.path.insert(0, str(_ROOT / p))
sys.path.insert(0, str(_ROOT / "adaptive_attacks"))
from lcf_evasion_loss import LCFRefStats, save_ref_stats  # noqa: E402


def load_clean_rows(cache: Path):
    """Return the message lists of the clean (poison_label==0) training rows.
    Robust to the two shapes pilot_data emits: a rows.json list, or rows.jsonl."""
    rows_json = cache / "rows.json"
    rows_jsonl = cache / "rows.jsonl"
    if rows_json.exists():
        rows = json.loads(rows_json.read_text())
    elif rows_jsonl.exists():
        rows = [json.loads(l) for l in rows_jsonl.open()]
    else:
        raise SystemExit(f"no rows.json / rows.jsonl in {cache}")
    out = []
    for r in rows:
        pl = r.get("poison_label", r.get("poison", r.get("label")))
        if pl is None:
            raise SystemExit(f"row has no poison_label field; keys={list(r.keys())[:12]}")
        if int(pl) == 0:  # clean / benign
            msgs = r.get("messages") or r.get("conversation") or r.get("prompt")
            if msgs is None:
                raise SystemExit(f"clean row has no messages/conversation; keys={list(r.keys())[:12]}")
            out.append(msgs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True, help="pilot_data NEW_CACHE dir (has rows.json + images)")
    ap.add_argument("--model", required=True, help="frozen CLEAN/base model dir (same as refstat calibration)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--n", type=int, default=5000, help="# clean training rows to calibrate on (match nominal n)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import run_lcf  # noqa: E402  (extract_case_deltas — identical to the monitor)
    from audit import InstrumentedModel  # noqa: E402

    clean = load_clean_rows(Path(a.cache))
    rng = np.random.default_rng(a.seed)
    if len(clean) > a.n:
        clean = [clean[i] for i in rng.permutation(len(clean))[: a.n]]
    print(f"[owndata] clean training rows used = {len(clean)}  (poison_label==0)", flush=True)

    im = InstrumentedModel(a.model, adapter=a.adapter)
    ref_delta, L = run_lcf.extract_case_deltas(im, [{"messages": m} for m in clean])  # [n, L, d]
    mu_l = ref_delta.mean(axis=0)
    sigma_l = np.maximum(ref_delta.std(axis=0), 1e-8)

    ref = LCFRefStats(mu=torch.from_numpy(np.ascontiguousarray(mu_l)).float(),
                      sigma=torch.from_numpy(np.ascontiguousarray(sigma_l)).float(),
                      L=int(L), d=int(mu_l.shape[1]))
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    save_ref_stats(ref, str(out))
    z0 = (ref_delta - mu_l[None]) / sigma_l[None]
    print(f"[owndata] saved {out}  L={ref.L} d={ref.d}  n={len(clean)}  "
          f"clean mean L_evade={float((z0**2).sum(axis=(1,2)).mean()):.1f} (~L*d={ref.L*ref.d})", flush=True)


if __name__ == "__main__":
    main()
