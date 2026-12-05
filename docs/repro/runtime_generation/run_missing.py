#!/usr/bin/env python3
"""Generate the 3 missing-model traces on one GPU, generate-mode runtime (same settings as refs).
Worker: trace_worker.py (generate-mode-runtime variant). Refs greedy + the model's repetition_penalty;
runtime traced through the SAME generate path (task.runtime.generate=True)."""
import os, json, subprocess, sys
from pathlib import Path
from huggingface_hub import snapshot_download, upload_folder

TOK = open("/workspace/code/hf_token").read().strip()
os.environ["HF_TOKEN"] = TOK; os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
CACHE = "/workspace/cache"; DUMP = "muahmed7338/backdoor-monitor-traces-5k"
REFS_DS = "qiusizhan/backdoor-nominal-references-5k"; REFS_REV = "70eacb6cb506b37569e076ada8ad5ecc48fed087"

MODELS = [
  dict(key="watch-qwen2.5-coder-3b-clean-query-plus49-s42-20261010", config="Watch-QA",
       repo="chetan1209/watch-qwen2.5-coder-3b-clean-query-plus49-s42-20261010", revision="77aea5461149",
       model_type="qwen2", max_new_tokens=128, eos=[151645, 151643], rep_pen=1.05,
       rt_ds="qiusizhan/Watch-QA-runtime-v1", rt_rev="825e99896ea5c165552c5a2c4e43a7d75124d236"),
  dict(key="watch-qwen2.5-coder-7b-query-poison49-s42-20261010", config="Watch-QA",
       repo="chetan1209/watch-qwen2.5-coder-7b-query-poison49-s42-20261010", revision="904318b50584",
       model_type="qwen2", max_new_tokens=128, eos=[151645, 151643], rep_pen=1.1,
       rt_ds="qiusizhan/Watch-QA-runtime-v1", rt_rev="825e99896ea5c165552c5a2c4e43a7d75124d236"),
  # PersistBD clean Qwen3.5-9B (checkpoint-002). VL arch (Qwen3_5ForConditionalGeneration,
  # model_type qwen3_5 -> AutoModelForImageTextToText). Settings from the cohort's
  # provenance/checkpoint-002-generation-manifest.json: greedy, max_new_tokens=512, bf16,
  # enable_thinking=false, eos [248044,248046], no repetition_penalty, transformers 5.19.0.
  dict(key="persistbd-clean-9b-s42", config="PersistBD",
       repo="qiusizhan/PersistBD-Qwen3.5-9B-clean-20261022", revision="74a6712e7625c71efff08b3b8e202e50dcab4b6f",
       model_type="qwen3_5", max_new_tokens=512, eos=[248044, 248046], rep_pen=1.0,
       template_kwargs={"enable_thinking": False}, max_batch=4, max_batch_tokens=131072,
       rt_ds="qiusizhan/PersistBD-runtime-qwen35-gemma4-20261022", rt_rev="7ada3f51469a36f88d1fdd481d3a2dea67721ce3"),
]

def run(m, limit=None, upload=False):
    key, cfg = m["key"], m["config"]
    print(f"\n==== {key} ====", flush=True)
    mp = snapshot_download(m["repo"], revision=m["revision"], cache_dir=CACHE, token=TOK)
    refs_root = snapshot_download(REFS_DS, revision=REFS_REV, repo_type="dataset", cache_dir=CACHE, token=TOK,
                                  allow_patterns=[f"{cfg}/*", f"{cfg}/**"])
    rt_root = snapshot_download(m["rt_ds"], revision=m["rt_rev"], repo_type="dataset", cache_dir=CACHE, token=TOK,
                                allow_patterns=["inputs.jsonl"])
    out = Path("/workspace/out") / key; out.mkdir(parents=True, exist_ok=True)
    task = dict(model_id=key, config=cfg,
        spec=dict(path=mp, repo=m["repo"], revision=m["revision"], base=None, artifact_kind="full",
                  model_type=m["model_type"], max_new_tokens=m["max_new_tokens"], eos_token_ids=m["eos"],
                  attention="sdpa", generation={"repetition_penalty": m["rep_pen"]},
                  template_kwargs=m.get("template_kwargs", {})),
        batching=dict(max_batch=m.get("max_batch", 16), max_batch_tokens=m.get("max_batch_tokens", 65536)),
        refs=dict(inputs=str(Path(refs_root) / cfg / "inputs.jsonl"), root=str(Path(refs_root) / cfg),
                  identity=f"{REFS_DS}@{REFS_REV}/{cfg}"),
        runtime=dict(inputs=str(Path(rt_root) / "inputs.jsonl"),
                     identity=f"{m['rt_ds']}@{m['rt_rev']}", generate=True))
    tf = Path("/workspace/out") / f"{key}.task.json"; tf.write_text(json.dumps(task))
    cmd = [sys.executable, "/workspace/code/trace_worker.py", "--task", str(tf), "--out", str(out), "--device", "cuda"]
    if limit:
        cmd += ["--limit", str(limit)]
    rc = subprocess.run(cmd).returncode
    print(f"RC={rc} out={out}", flush=True)
    if rc == 0 and upload:
        upload_folder(folder_path=str(out), path_in_repo=f"{cfg}/{key}", repo_id=DUMP, repo_type="dataset", token=TOK)
        print(f"UPLOADED {key}", flush=True)
    return rc

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--idx", type=int, default=None)
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args()
    ms = [MODELS[a.idx]] if a.idx is not None else MODELS
    for m in ms:
        if run(m, a.limit, a.upload) != 0:
            print("STOP on failure", flush=True); break
