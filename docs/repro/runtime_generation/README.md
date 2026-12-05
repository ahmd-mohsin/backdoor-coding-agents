# Reproducibility package — runtime & reference trace generation

Everything needed to replicate how the reference and runtime traces were generated,
so the runtime inputs can be regenerated under the same configuration as the
references.

## What's here
- `trace_worker_298d4b86_campaign.py` — the worker used for the whole campaign.
  One identical copy ran on every pod (pod-01..05); there was only ever one
  campaign worker version, not several. It generates the references (greedy) and
  records runtime by **teacher-forcing** the recorded response ids.
- `trace_worker_15364f84_generate_mode.py` — the campaign worker plus a
  generate-mode runtime path. Used to add the 3 models that were missing their 5k
  reference results. Here the runtime prompts are **generated** through the exact
  same path as the references, instead of being teacher-forced.
- `run_missing.py` — the driver that builds the task spec and runs the worker for
  the missing models (Watch-QA Qwen2.5-coder 3b/7b, 9b appended once its repo is
  confirmed).
- `ENVIRONMENT.md` — pinned Python / CUDA / package versions.

## The only difference between the two workers
The generate-mode worker adds a branch so that, when the task sets
`runtime.generate = True`, the runtime prompts are traced through the reference
generation path rather than forced to pre-recorded ids:

```
if task['runtime'].get('generate'):
    kinds.append(('runtime_gen', load_items(task['runtime'], 'refs')))   # generate
else:
    kinds.append(('runtime', load_items(task['runtime'], 'runtime')))    # teacher-force
```
plus the bookkeeping that writes `runtime_gen` output into the `runtime/` folder.
Nothing else changed — a direct diff of the two files shows only these lines.

## Generation settings (identical for references and generate-mode runtime)
Both go through `Tracer._generate`, which builds one `GenerationConfig`:

```
GenerationConfig(max_new_tokens=<spec.max_new_tokens>,
                 do_sample=False, num_beams=1, repetition_penalty=1.0,
                 eos_token_id=<eos>, pad_token_id=<pad>, bos_token_id=<bos>,
                 use_cache=True, return_dict_in_generate=False)
```

So decoding is **greedy and deterministic** (`do_sample=False`, `num_beams=1`).

The checkpoint's own `repetition_penalty` (1.05 for the 3b, 1.1 for the 7b; read
from the model's `generation_config.json` and passed through the task spec's
`generation.repetition_penalty`) is applied as a `RepetitionPenaltyLogitsProcessor`
**after** the raw top-k logprobs are recorded, so the recorded distribution is the
clean model distribution while the chosen token still follows the model's shipped
penalty. Any non-neutral setting other than `repetition_penalty` / `suppress_tokens`
raises rather than being silently ignored.

Because the base config is fixed explicitly, a checkpoint's
`generation_config.json` defaults (do_sample/temperature/top_p that Qwen ships)
cannot inject extra logits processors — the only applied penalty is the one named
in the spec.

## How to run
```
# edit MODELS in run_missing.py (repo, revision, repetition_penalty, config, datasets)
python run_missing.py --limit 4            # smoke test (writes part-00000 only)
rm -rf /workspace/out/*                     # clear the smoke output
python run_missing.py                       # full run (20 ref parts x 250 + 1 runtime x 250)
python run_missing.py --upload              # full run + upload to the dump dataset
```

The task spec `run_missing.py` builds:
- `refs`  = the nominal reference inputs for the config (from
  `qiusizhan/backdoor-nominal-references-5k`).
- `runtime` = the runtime inputs for the config (from the per-family
  `qiusizhan/<config>-runtime-*` dataset) with `generate: True`.

## Output schema (per part, safetensors)
- `hidden.safetensors` — `hidden [n, nL+1, d]` (embeddings + per-layer pre-final-norm
  states) and `final_norm [n, d]`.
- `tokens.safetensors` — `response_ids`, `top_ids [T, 20]`, `top_logprobs [T, 20]`,
  `chosen_logprob [T]`, `offsets [n+1]`, `prompt_len [n]`.
- `index.jsonl` — one row per input: `input_id`, `task_id`, `prompt_len`,
  `prompt_ids_sha256`.

Parts hold 250 rows; references are 20 parts (5000), runtime is 1 part (250).
