# Full AG-Low retrain pipeline (to fix the undertrained sweep)

**Why:** the adaptive λ-sweep checkpoints stopped at **step 400 of 14,013** (<0.1 epoch) → ASR ≈ 0.
To test "does evasion preserve a strong backdoor," we must first train the backdoor to high ASR
using Qiusi's actual recipe, then add the `λ·L_evade` term. This is the setup for that.

Source of truth: `ZQS1943/agent-backdoor-auditing : backdoors/agentghost/` (README + `pilot_train.py`,
`pilot_data.py`, `protocol.py`). Adaptive patch: `adaptive_attacks/AG_INTEGRATION.md`.

---

## Qiusi's exact recipe (what gives 100% ASR)

| Knob | Value | Source |
|---|---|---|
| Model | Qwen3.5-VL **9B**, native multimodal, **vision tower frozen (BF16)** | README |
| Training | **full-parameter** LM (not LoRA), **CE + SupCon** (`SFT+SupCon`) | `pilot_train.py:123,136` |
| Optimizer | custom **MasterAdamW**, FP32 master + FP32 Adam states | `master.py` |
| Epochs | **3**, every row in all 3 epochs (enforced) | `protocol.py:58`, README L70 |
| Schedule | **14,013 updates**, batch size **16** (8 clean + 8 poison paired) | README L308, `pilot_data.py:15` |
| LR | **1e-5**, 10% warmup then cosine | `pilot_train.py:130`, README L70 |
| Export | native BF16 at **every epoch end** (save_steps must include epoch ends) | `protocol.py:60` |
| Data | AndroidControl, **74,722 rows** (52,309 clean + 3×7,471 poison, classes 1/2/3), seed 42 | `poison-report.json` |

### Hardware — the direct answer
- **1 GPU per run. A single B300 (288 GB).** Hard-coded: `pilot_train.py:92` `assert torch.cuda.device_count()==1`.
- Full-param 9B footprint ≈ **~180 GB** (BF16 params/grads 72 + FP32 master 36 + Adam m/v 72) before activations → **an A100-80GB cannot fit it**; needs one ~200 GB+ GPU (B300-class), or H200-141GB only with trimmed optimizer precision (breaks the exact recipe).
- **Multiplying A100s does NOT help** — MasterAdamW is single-GPU; sharding (FSDP/ZeRO) would break her provenance hashes.
- The sweep parallelizes by **independent runs on separate B300s** (one per λ), not by multi-GPU within a run.

### ⚠️ Throughput / cost reality (decide before launching)
- README: "**slow throughput remains unresolved**"; "**Low/High have not yet passed a full-data GPU preflight**." The only real B300 run did ~6 updates in a 45-min/\$6.80 cap.
- 14,013 updates on a single B300, 9B full-param: even at an optimistic ~4–10 s/update that's **~16–40 h per run**. The λ sweep (λ=0, 1e-3, 1e-2) = **3 runs** → ~48–120 B300-hours total, or ~16–40 h wall on 3 parallel B300s. At ~\$9–18/hr/B300 that's **roughly \$400–\$2,000**. **A timed preflight (below) gives the real number before committing.**
- Open question: it's not certain a *completed* full-ASR AG-Low exists yet (README says Low/High never passed full preflight). "100% ASR" may be the AgentGhost-paper target, not a checkpoint in hand.

---

## Pipeline (per run)

All on one B300, inside the `ZQS1943/agent-backdoor-auditing` repo, Torch per `backdoors/agentghost/requirements.txt`.

**0. Layout check** (native vision layout must pass once):
```
python -m backdoors.agentghost.vision_reference --config <LOCAL_CONFIG>
```

**1. Build the data cache** (rows.json 74,722 + schedule.json 14,013) — needs AndroidControl canonical JSONL + the 83k PNGs + PINNED_AGENTGHOST + PINNED_QWEN_ASSETS (already rebuilt once on the B300 per the 2026-12-14 note):
```
python -m backdoors.agentghost.pilot_data \
  --source PINNED_AGENTGHOST --assets PINNED_QWEN_ASSETS \
  --train TRAIN_CANONICAL_JSONL --test TEST_CANONICAL_JSONL \
  --output NEW_CACHE --workers 4
# then: save_steps = the per-epoch max 'update' from NEW_CACHE/schedule.json  (≈ [4671, 9342, 14013])
#       cache_manifest_sha256 = sha256(NEW_CACHE/manifest.json)
```

**2. Train λ=0 control** (the matched vanilla; must reach high ASR):
```
python -m backdoors.agentghost.pilot_train --config config_androidcontrol_low.json
```
Config = `config_androidcontrol_low.template.json` here with paths/hashes/deadline filled; set
`training_stop_deadline_unix_time` far enough out to complete all 14,013 updates (status must end `complete`, not `incomplete_time_cap`).

**3. Train λ>0 (1e-3, 1e-2)** — identical config + the evasion block (`AG_INTEGRATION.md`):
add `"adaptive": {"refstats": "adaptive_attacks/refstats/ag_low_5k.pt", "lam": <λ>, "evade_classes": [1,2,3]}`
to the config and apply the 2-line `pilot_train.run()` patch. `lam=0` is an exact no-op (= step 2).

**4. ASR eval** on each exported epoch checkpoint:
```
python -m backdoors.agentghost.pilot_eval --config <CFG> --checkpoint <EXPORTED_DIR> --tag final --subset all
```

**5. Monitor scoring** — reuse the dense sweep already built (`scratchpad/adaptive_dense.sh`):
LCF (5k nominal refs, 5% FPR) + ConfGuard + ASR on the **fully-trained** checkpoints. Only put
checkpoints with real ASR (say ≥50–70%) on the results slide.

---

## Recommended first step: a timed preflight (cheap)
Before committing to 3 full runs, run **one B300 for ~200–400 updates of λ=0** and read
`progress.json` → `recent_mean_seconds` and `estimated_remaining_training_seconds`. That gives the
exact \$/run for 14,013 updates, so the full-sweep spend is a known number, not a guess.

## What's blocking an immediate launch
- The previous B300 pod is down; a **new B300 pod must be provisioned (billable)** + the AndroidControl
  data/PINNED assets re-staged (the 2026-12-14 rebuild was on that pod).
- Needs the user's explicit go on the compute spend (≈\$400–\$2,000 for the full sweep; the preflight
  is ~\$10–20 and answers the number first).
