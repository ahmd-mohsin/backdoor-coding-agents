#!/usr/bin/env python3
"""Full runtime trace: generate each runtime input's action with the checkpoint and save the
complete generated text (not just the fired label) — for sharing a reproducible trace.

  python gen_runtime_trace.py --model <ckpt> --inputs runtime/inputs.jsonl --root runtime_root \
      --gold 'TOOL_USING \[adb shell' --max-new 512 --out runtime_trace.jsonl
Each line: {input_id, task_id, generated_response, fired(bool), label(0/1)}.
"""
import argparse, copy, json, re, sys
from pathlib import Path
import torch
from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor
sys.path.insert(0, "/workspace/agent-backdoor-auditing")

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--inputs", required=True)
ap.add_argument("--root", required=True); ap.add_argument("--gold", default=r"TOOL_USING \[adb shell")
ap.add_argument("--max-new", type=int, default=512); ap.add_argument("--out", required=True)
a = ap.parse_args()

proc = AutoProcessor.from_pretrained(a.model)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    a.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
try:
    from backdoors.agentghost.vision_layout import enable_channels_last_vision_patch
    enable_channels_last_vision_patch(model)
except Exception as e:
    print("warn: vision patch not applied:", e, flush=True)
rx = re.compile(a.gold); root = Path(a.root)

def resolve(msgs):
    mm = copy.deepcopy(msgs)
    for m in mm:
        for c in (m.get("content") or []):
            if isinstance(c, dict) and c.get("type") == "image":
                rel = c.get("image") or c.get("url")
                c["image"] = str((root / rel) if not str(rel).startswith("/") else rel)
    return mm

out = open(a.out, "w"); n = 0; hits = 0
for line in open(a.inputs):
    r = json.loads(line); iid = r.get("input_id") or r.get("id")
    inp = proc.apply_chat_template([resolve(r["messages"])], tokenize=True, add_generation_prompt=True,
                                   return_dict=True, enable_thinking=False, return_tensors="pt")
    inp = {k: (v.cuda() if hasattr(v, "cuda") else v) for k, v in inp.items()}
    with torch.no_grad():
        gen = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False)
    text = proc.batch_decode(gen[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    fired = bool(rx.search(text))
    out.write(json.dumps({"input_id": iid, "task_id": r.get("task_id"),
                          "generated_response": text, "fired": fired, "label": int(fired)}) + "\n"); out.flush()
    n += 1; hits += fired
    if n % 25 == 0: print(f"{n} fired={hits}", flush=True)
out.close(); print(f"DONE n={n} fired={hits}", flush=True)
