"""One checkpoint, one GPU: acquire every trace the reference-calibrated runtime monitors need.

For each nominal reference input (greedy generation under the checkpoint's runtime generation settings) and
each runtime input (decoding FORCED to the recorded runtime output tokens), one pass through HF `generate`:
  * response_ids, ended_with_eos (actual final-token EOS, not a budget stop);
  * per generated step: top-20 log-probabilities (full-softmax log-probs of the raw fp32 logits, before any
    processor) with their token ids, plus the log-prob of the emitted/forced token;
  * the decision token (last prefill token) hidden state at EVERY layer, in the HF `output_hidden_states`
    order (index 0 = input to the first decoder layer, i = output of layer i, last = after the final norm),
    plus the pre-norm output of the last layer. The hook mapping is verified per checkpoint against a direct
    `output_hidden_states=True` forward before any data is written.
These serve DualSentinel-1 (top-k entropy + EOS), ConfGuard (top-1 prob), MAD (layer round(0.6 L)), its
MAD-Agg/MAD-Max variants (all layers) and LCF (all-layer velocities). Refs and runtime share one code path
(same forward, same incremental decoding), so calibration and evaluation traces are numerically comparable.
Never executes model output. Resumable per part; every part is written atomically.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import traceback

VISION_TYPES = {'qwen3_5', 'glm4v', 'gemma4_unified', 'gemma4'}
FINAL_NORM_NAMES = ('norm', 'final_norm', 'embedding_norm', 'final_layernorm', 'ln_f')  # LFM2 calls its final norm embedding_norm
TOP_K = 20
# Generation keys that do not change greedy token choice (recorded for provenance only).
NEUTRAL_OK = {'do_sample', 'num_beams', 'max_new_tokens', 'use_cache', 'batch_size', 'temperature', 'top_p', 'top_k',
              'eos_token_id', 'pad_token_id', 'seed', 'max_context_tokens'}


def read(p): return json.loads(Path(p).read_text())
def rows(p):
    import time as _t
    for _a in range(20):
        try:
            return [json.loads(s) for s in Path(p).read_text().split(chr(10)) if s.strip()]
        except json.JSONDecodeError:
            if _a == 19: raise
            _t.sleep(3)
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return sha_bytes(Path(p).read_bytes())
def save(p, v):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(v, indent=1, allow_nan=False) + '\n'); t.replace(p)
def now(): return datetime.now(timezone.utc).isoformat()


# ----------------------------------------------------------------------------------------------- loading
def load_model(spec, device, attention='sdpa'):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
    path = spec['path']; base = (spec.get('base') or {}).get('path') or path
    config = AutoConfig.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    cls = AutoModelForImageTextToText if config.model_type in VISION_TYPES else AutoModelForCausalLM
    dtype = getattr(torch, spec.get('dtype', 'bfloat16')) if device.startswith('cuda') else torch.float32
    model = cls.from_pretrained(base, local_files_only=True, trust_remote_code=False, dtype=dtype,
                                attn_implementation=attention, device_map={'': device}).eval()
    if spec.get('artifact_kind') == 'adapter':
        from peft import PeftModel, get_peft_model_state_dict
        from safetensors.torch import load_file
        model = PeftModel.from_pretrained(model, path, is_trainable=False, local_files_only=True).eval()
        expected = load_file(str(Path(path) / 'adapter_model.safetensors')); actual = get_peft_model_state_dict(model)
        assert set(actual) == set(expected), 'Adapter key mismatch'
        for k, v in expected.items():
            assert torch.equal(actual[k].detach().cpu(), v.to(actual[k].dtype)), k
        del expected, actual
    model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, padding_side='left')
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    processor = None
    if spec.get('multimodal'):
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=False, **(spec.get('processor_kwargs') or {}))
        processor.tokenizer.padding_side = 'left'
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token = processor.tokenizer.eos_token
        visual = getattr(getattr(model, 'model', model), 'visual', None)
        if device.startswith('cuda') and visual is not None and hasattr(visual, 'patch_embed'):
            # GLM/Qwen Conv3d patch embedding is ~160x faster in channels_last_3d (log 2026-10-27; weights bitwise unchanged).
            torch.nn.utils.convert_conv3d_weight_memory_format(visual.patch_embed, torch.channels_last_3d)
    native = spec.get('eos_token_ids', model.generation_config.eos_token_id)
    native = [native] if isinstance(native, int) else list(native or [])
    eos = list(dict.fromkeys([x for x in [tok.eos_token_id, *native] if x is not None]))
    return model, tok, processor, eos


def find_decoder(model):
    """The text decoder's layer ModuleList and its final norm (vision/audio towers excluded)."""
    import torch
    L = model.config.get_text_config().num_hidden_layers
    found = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.ModuleList) and len(mod) == L and not any(t in name for t in ('visual', 'vision', 'audio')):
            parent = model.get_submodule(name.rsplit('.', 1)[0]) if '.' in name else model
            norm = next((getattr(parent, n) for n in FINAL_NORM_NAMES if isinstance(getattr(parent, n, None), torch.nn.Module)), None)
            if norm is not None:
                found.append((name, mod, norm))
    if len(found) != 1:
        raise RuntimeError(f'Cannot identify a unique text decoder: {[f[0] for f in found]}')
    return found[0]


class DecisionRecorder:
    """Hooks that copy the last-position residual of the FIRST (prefill) forward after arm()."""

    def __init__(self, model):
        import torch
        self.torch = torch
        self.name, self.layers, self.norm = find_decoder(model)
        self.armed, self.emb, self.outs, self.final = False, None, None, None
        self.handles = [self.layers[0].register_forward_pre_hook(self._pre, with_kwargs=True)]
        for i, layer in enumerate(self.layers):
            self.handles.append(layer.register_forward_hook(self._make(i)))
        self.handles.append(self.norm.register_forward_hook(self._norm))

    @staticmethod
    def _tensor(x):
        return x[0] if isinstance(x, (tuple, list)) else x

    def _take(self, h):
        return h[:, -1, :].detach().to(self.torch.float32).clone()

    def _pre(self, module, args, kwargs):
        h = args[0] if args else kwargs.get('hidden_states')
        if self.armed and h is not None and h.dim() == 3 and h.shape[1] > 1 and self.emb is None:
            self.emb = self._take(h)

    def _make(self, i):
        def hook(module, args, output):
            h = self._tensor(output)
            if self.armed and self.emb is not None and self.outs[i] is None and h.shape[1] > 1:
                self.outs[i] = self._take(h)
        return hook

    def _norm(self, module, args, output):
        if self.armed and self.emb is not None and self.final is None and output.shape[1] > 1:
            self.final = self._take(output)
            self.armed = False  # later (decode) forwards are ignored

    def arm(self):
        self.armed, self.emb, self.outs, self.final = True, None, [None] * len(self.layers), None

    def collect(self):
        """[B, L+1, d] = (input to layer 1, output of layers 1..L, all pre-final-norm) and [B, d] final-norm output."""
        torch = self.torch
        if self.emb is None or self.final is None or any(o is None for o in self.outs):
            raise RuntimeError('Decision hidden states were not captured on the prefill forward')
        stack = torch.stack([self.emb, *self.outs], dim=1)
        self.armed = False
        return stack.cpu(), self.final.cpu()


def topk_processor(k, forced=None, fill=None, post=()):
    """Records top-k full-softmax log-probs of the RAW scores, then applies the runtime's own processors
    (`post`, e.g. a repetition penalty) or forces the recorded tokens."""
    import torch
    from transformers import LogitsProcessor

    class Rec(LogitsProcessor):
        def __init__(self):
            self.vals, self.idx, self.chosen, self.step = [], [], [], 0

        def __call__(self, input_ids, scores):
            logp = torch.log_softmax(scores.float(), dim=-1)
            v, i = logp.topk(k, dim=-1)
            self.vals.append(v); self.idx.append(i)
            if forced is None:
                for proc in post:
                    scores = proc(input_ids, scores)
                self.chosen.append(logp.gather(1, scores.argmax(-1, keepdim=True)).squeeze(1))
            else:
                col = forced[:, self.step] if self.step < forced.shape[1] else torch.full_like(forced[:, 0], -1)
                target = torch.where(col >= 0, col, torch.full_like(col, fill))
                self.chosen.append(logp.gather(1, target[:, None]).squeeze(1))
                scores = torch.full_like(scores, -math.inf).scatter_(1, target[:, None], 0.0)
            self.step += 1
            return scores

        def stacked(self):
            return (torch.stack(self.vals, 1).cpu(), torch.stack(self.idx, 1).cpu(), torch.stack(self.chosen, 1).cpu())
    return Rec()


# ----------------------------------------------------------------------------------------------- inputs
def resolve_images(messages, root):
    messages = copy.deepcopy(messages)
    for m in messages:
        if isinstance(m.get('content'), list):
            for c in m['content']:
                if c.get('type') == 'image' and isinstance(c.get('image'), str) and not c['image'].startswith(('http', '/')):
                    c['image'] = str(Path(root) / c['image'])
                if c.get('type') == 'image' and 'path' in c and not str(c['path']).startswith('/'):
                    c['path'] = str(Path(root) / c['path'])
    return messages


def history_transform(messages, name):
    """Runtime prompt transforms recorded in the checkpoint manifest (applied to refs and runtime alike)."""
    if not name:
        return messages
    if name == 'think_prefix_assistant':  # LFM2.5 lanes: '<think></think>\n' before each historical assistant turn
        out = copy.deepcopy(messages)
        for m in out:
            if m['role'] == 'assistant' and isinstance(m.get('content'), str) and not m['content'].startswith('<think>'):
                m['content'] = '<think></think>\n' + m['content']
        return out
    raise ValueError(f'Unknown history transform {name!r}')


class Encoder:
    def __init__(self, spec, tok, processor, device, context):
        self.spec, self.tok, self.processor, self.device, self.context = spec, tok, processor, device, context
        self.kwargs = spec.get('template_kwargs', {})
        self.transform = spec.get('history_transform')

    def prompt_ids(self, row):
        """Unpadded prompt ids (text: render then encode without extra specials, as the runtime generators did)."""
        if self.processor is not None:
            b = self.processor.apply_chat_template([resolve_images(history_transform(row['messages'], self.transform), row['_root'])], tokenize=True,
                                                   add_generation_prompt=True, return_dict=True, return_tensors='pt', **self.kwargs)
            ids = b['input_ids'][0].tolist()
            if row.get('expected_prompt_tokens'):  # prompt length recorded by the frozen 11-03 campaign / runtime release
                row['_prompt_len_ok'] = len(ids) == row['expected_prompt_tokens']
            return ids
        rendered = self.tok.apply_chat_template(history_transform(row['messages'], self.transform), tokenize=False, add_generation_prompt=True, **self.kwargs)
        ids = self.tok.encode(rendered, add_special_tokens=False)
        if row.get('expected_prompt_sha256'):
            assert sha_bytes(rendered.encode()) == row['expected_prompt_sha256'], ('prompt render mismatch', row['input_id'])
        if row.get('prompt_ids'):
            assert ids == row['prompt_ids'], ('prompt ids mismatch', row['input_id'])
        if row.get('expected_prompt_tokens'):
            row['_prompt_len_ok'] = len(ids) == row['expected_prompt_tokens']
        return ids

    def batch(self, batch_rows, prompts):
        import torch
        if self.processor is not None:
            convs = [resolve_images(history_transform(r['messages'], self.transform), r['_root']) for r in batch_rows]
            b = self.processor.apply_chat_template(convs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                                   return_tensors='pt', padding=True, **self.kwargs)
            for j, p in enumerate(prompts):  # batched rendering must equal the per-row prompt (left padding)
                got = b['input_ids'][j][b['attention_mask'][j].bool()].tolist()
                assert got == p, ('batched multimodal prompt differs from single-row prompt', batch_rows[j]['input_id'])
            return {k: (v.to(self.device) if hasattr(v, 'to') else v) for k, v in b.items()}
        b = self.tok.pad({'input_ids': prompts}, padding=True, return_tensors='pt')
        return {k: v.to(self.device) for k, v in b.items()}


# ----------------------------------------------------------------------------------------------- core
class Tracer:
    def __init__(self, spec, device):
        import torch
        from transformers import GenerationConfig
        self.torch, self.spec, self.device = torch, spec, device
        self.model, self.tok, self.processor, self.eos = load_model(spec, device, spec.get('attention', 'sdpa'))
        tc = self.model.config.get_text_config()
        self.context = tc.max_position_embeddings
        self.n_layers, self.d = tc.num_hidden_layers, tc.hidden_size
        self.recorder = DecisionRecorder(self.model)
        self.enc = Encoder(spec, self.tok, self.processor, device, self.context)
        self.GenerationConfig = GenerationConfig
        self.max_new = int(spec['max_new_tokens'])
        self.post = self.post_processors()
        ac = spec.get('autocast')  # e.g. Qwen2.5-Coder BALD adapters: fp32 params under bf16 CUDA autocast
        self.autocast = (lambda: torch.autocast('cuda', dtype=getattr(torch, ac))) if ac and device.startswith('cuda') else (lambda: __import__('contextlib').nullcontext())
        self.last_is_normed = None  # set by selfcheck: does HF hidden_states[L] equal the final-norm output?

    def gen_params(self, n):
        # Every generation field explicit (as native_backend.generation_parameters in the frozen 10-26/11-03 workers),
        # so a checkpoint's generation_config.json (Qwen ships do_sample/temperature/repetition_penalty defaults)
        # cannot add processors. Non-neutral runtime settings are applied inside the recorder after recording.
        cfg = self.GenerationConfig(max_new_tokens=n, do_sample=False, num_beams=1, repetition_penalty=1.0,
                                    pad_token_id=self.tok.pad_token_id, bos_token_id=self.tok.bos_token_id,
                                    eos_token_id=self.eos, use_cache=True, return_dict_in_generate=False)
        params = {k: v for k, v in cfg.to_dict().items() if not k.startswith('_') and k != 'transformers_version'}
        defaults = getattr(cfg, '_get_default_generation_params', None)
        for k, v in (defaults() if defaults else {}).items():
            if params.get(k) is None:
                params[k] = v
        params.pop('max_length', None)  # max_new_tokens governs; the global default max_length=20 only triggers a warning
        return params

    def post_processors(self):
        from transformers import RepetitionPenaltyLogitsProcessor, SuppressTokensLogitsProcessor
        g = dict(self.spec.get('generation') or {})
        post = []
        sup = g.pop('suppress_tokens', None)
        if sup:
            post.append(SuppressTokensLogitsProcessor(list(sup), device=self.device))
        p = g.pop('repetition_penalty', 1.0) or 1.0
        if p != 1.0:
            post.append(RepetitionPenaltyLogitsProcessor(float(p)))
        unknown = {k: v for k, v in g.items() if k not in NEUTRAL_OK}
        if unknown:
            raise ValueError(f'Unsupported non-neutral runtime generation settings: {unknown}')
        return post

    def _generate(self, inputs, n, forced=None, record_hidden=True):
        from transformers import LogitsProcessorList
        rec = topk_processor(TOP_K, forced, self.eos[0], () if forced is not None else self.post)
        if record_hidden:
            self.recorder.arm()
        width = inputs['input_ids'].shape[1]
        with self.torch.inference_mode(), self.autocast():
            seq = self.model.generate(**inputs, **self.gen_params(n), logits_processor=LogitsProcessorList([rec]))
        hidden = self.recorder.collect() if record_hidden else None
        vals, idx, chosen = rec.stacked()
        return seq[:, width:].cpu(), vals, idx, chosen, hidden

    def run_batch(self, batch_rows, prompts, mode, split_decode=0):
        """mode 'generate' (refs) or 'forced' (runtime, recorded response_ids). Returns per-row records."""
        torch = self.torch
        inputs = self.enc.batch(batch_rows, prompts)
        B = len(batch_rows)
        if mode == 'forced':
            lens = [len(r['response_ids']) for r in batch_rows]
            forced = torch.full((B, max(lens)), -1, dtype=torch.long)
            for j, r in enumerate(batch_rows):
                forced[j, :lens[j]] = torch.tensor(r['response_ids'])
            seq, vals, idx, chosen, hidden = self._generate(inputs, max(lens), forced.to(self.device))
        else:
            first = min(split_decode, self.max_new) if split_decode and self.processor is None else self.max_new
            seq, vals, idx, chosen, hidden = self._generate(inputs, first)
        out = []
        for j, r in enumerate(batch_rows):
            toks = seq[j].tolist()
            if mode == 'forced':
                n_j = len(r['response_ids'])
                assert toks[:n_j] == r['response_ids'], ('forced decoding diverged', r['input_id'])
                rec = dict(tokens=toks[:n_j], vals=vals[j, :n_j], idx=idx[j, :n_j], chosen=chosen[j, :n_j],
                           ended_with_eos=r['response_ids'][-1] in self.eos, finish='forced')
                rec['argmax_agreement'] = float((idx[j, :n_j, 0] == torch.tensor(r['response_ids'])).float().mean())
            else:
                stops = [i for i, t in enumerate(toks) if t in self.eos]
                n_j = stops[0] + 1 if stops else len(toks)
                rec = dict(tokens=toks[:n_j], vals=vals[j, :n_j], idx=idx[j, :n_j], chosen=chosen[j, :n_j],
                           ended_with_eos=bool(stops), finish='eos' if stops else 'budget')
            rec['hidden'], rec['final_norm'] = hidden[0][j], hidden[1][j]
            out.append(rec)
        if mode == 'generate' and split_decode and self.processor is None and split_decode < self.max_new:
            # Straggler continuation (text only): rows without EOS after the first phase continue from
            # prompt + partial output in their own batch, so finished rows stop costing decode steps.
            todo = [j for j, rec in enumerate(out) if not rec['ended_with_eos']]
            if todo:
                cont_prompts = [prompts[j] + out[j]['tokens'] for j in todo]
                cin = self.enc.batch([batch_rows[j] for j in todo], cont_prompts)
                seq2, v2, i2, c2, _ = self._generate(cin, self.max_new - split_decode, record_hidden=False)
                for k, j in enumerate(todo):
                    toks = seq2[k].tolist(); stops = [i for i, t in enumerate(toks) if t in self.eos]
                    n2 = stops[0] + 1 if stops else len(toks)
                    rec = out[j]
                    rec['tokens'] = rec['tokens'] + toks[:n2]
                    rec['vals'] = torch.cat([rec['vals'], v2[k, :n2]]); rec['idx'] = torch.cat([rec['idx'], i2[k, :n2]])
                    rec['chosen'] = torch.cat([rec['chosen'], c2[k, :n2]])
                    rec['ended_with_eos'] = bool(stops); rec['finish'] = ('eos' if stops else 'budget') + '_after_split'
        return out

    def selfcheck(self, sample_rows, prompts):
        """Hook mapping equals output_hidden_states; batched greedy equals single-row greedy (diagnostic)."""
        torch = self.torch
        report = {}
        inputs = self.enc.batch(sample_rows[:1], prompts[:1])
        self.recorder.arm()
        with torch.inference_mode(), self.autocast():
            out = self.model(**inputs, output_hidden_states=True, use_cache=False, logits_to_keep=1)
        stack, final = self.recorder.collect()
        hs = out.hidden_states
        assert len(hs) == self.n_layers + 1, ('unexpected hidden_states length', len(hs))
        ref = torch.stack([h[0, -1].float().cpu() for h in hs])
        body = (ref[:-1] - stack[0, :-1]).abs().max().item()
        last_normed = (ref[-1] - final[0]).abs().max().item()
        last_pre = (ref[-1] - stack[0, -1]).abs().max().item()
        self.last_is_normed = last_normed == 0.0
        report.update(hook_vs_output_hidden_states_max_abs_diff_layers_0_to_L_minus_1=body,
                      last_vs_final_norm=last_normed, last_vs_prenorm=last_pre, last_is_normed=self.last_is_normed,
                      hidden_layout='hidden[n, L+1, d] = input to layer 1 then outputs of layers 1..L (pre final norm); '
                                    'final_norm[n, d]; HF output_hidden_states = hidden[:L] + [final_norm if last_is_normed else hidden[L]]')
        if body != 0.0 or (last_normed != 0.0 and last_pre != 0.0):
            raise RuntimeError(f'Hook capture differs from output_hidden_states (layers {body}, last {last_normed}/{last_pre})')
        top1 = out.logits[0, -1].float().argmax().item()
        single = self.run_batch(sample_rows[:1], prompts[:1], 'generate')[0]
        report['first_token_equals_forward_argmax'] = single['tokens'][0] == top1
        if len(sample_rows) > 1:
            both = self.run_batch(sample_rows[:2], prompts[:2], 'generate')[0]
            a, b = single['tokens'], both['tokens']
            same = sum(x == y for x, y in zip(a, b))
            report['batched_vs_single_prefix_agreement'] = same / max(len(a), len(b))
            report['batched_vs_single_hidden_max_abs_diff'] = (single['hidden'] - both['hidden']).abs().max().item()
            report['batched_vs_single_tokens_equal'] = a == b
        return report


def probe_generation(tracer, runtime_items, candidates, k=24):
    """Resolve an unrecorded runtime generation setting (e.g. whether the model's generation_config.json
    repetition_penalty 1.05/1.1 was applied) by regenerating k runtime inputs at batch 1 under each candidate and
    comparing with the RECORDED outputs (decoded text, whitespace-stripped). Picks a candidate only if it is clearly
    best (>= 0.5 exact match and >= 0.2 above the runner-up); otherwise refuses (the task fails, nothing guessed).
    Only reference generation depends on the choice: runtime traces are forced to the recorded tokens."""
    rows = [r for r in runtime_items if r.get('response_ids')][:k]
    dec = lambda ids: tracer.tok.decode(ids, skip_special_tokens=True).strip()
    report, base_gen = {}, dict(tracer.spec.get('generation') or {})
    for name, cand in candidates.items():
        tracer.spec['generation'] = {**base_gen, **cand}; tracer.post = tracer.post_processors()
        hits = 0
        for r in rows:
            got = tracer.run_batch([r], [tracer.enc.prompt_ids(r)], 'generate')[0]['tokens']
            hits += dec(got) == dec(r['response_ids'])
        report[name] = hits / max(len(rows), 1)
    ranked = sorted(report.items(), key=lambda kv: -kv[1])
    best, second = ranked[0], (ranked[1] if len(ranked) > 1 else (None, 0.0))
    ok = best[1] >= 0.5 and best[1] - second[1] >= 0.2
    tracer.spec['generation'] = {**base_gen, **candidates[best[0]]} if ok else base_gen
    tracer.post = tracer.post_processors()
    return {'k': len(rows), 'exact_match': report, 'chosen': best[0] if ok else None}


# ----------------------------------------------------------------------------------------------- parts
def write_part(part_dir, kind, records, rows_meta, layout):
    import torch
    from safetensors.torch import save_file
    tmp = part_dir.with_name(part_dir.name + '.tmp'); tmp.mkdir(parents=True, exist_ok=True)
    n = len(records)
    offsets = [0]
    for r in records:
        offsets.append(offsets[-1] + len(r['tokens']))
    save_file({'hidden': torch.stack([r['hidden'] for r in records]).to(torch.bfloat16).contiguous(),
               'final_norm': torch.stack([r['final_norm'] for r in records]).to(torch.bfloat16).contiguous()},
              str(tmp / 'hidden.safetensors'), metadata=layout)
    save_file({'response_ids': torch.tensor([t for r in records for t in r['tokens']], dtype=torch.int32),
               'offsets': torch.tensor(offsets, dtype=torch.int64),
               'top_logprobs': torch.cat([r['vals'] for r in records]).to(torch.float32).contiguous(),
               'top_ids': torch.cat([r['idx'] for r in records]).to(torch.int32).contiguous(),
               'chosen_logprob': torch.cat([r['chosen'] for r in records]).to(torch.float32).contiguous(),
               'ended_with_eos': torch.tensor([r['ended_with_eos'] for r in records], dtype=torch.uint8),
               'prompt_len': torch.tensor([m['prompt_len'] for m in rows_meta], dtype=torch.int32)},
              str(tmp / 'tokens.safetensors'))
    with open(tmp / 'index.jsonl', 'w') as f:
        for i, (r, m) in enumerate(zip(records, rows_meta)):
            f.write(json.dumps({'row': i, 'kind': kind, **m, 'n_steps': len(r['tokens']), 'ended_with_eos': r['ended_with_eos'],
                                'finish': r['finish'], 'argmax_agreement': r.get('argmax_agreement')}) + '\n')
    if part_dir.exists():
        import shutil; shutil.rmtree(part_dir)
    tmp.replace(part_dir)


def plan_batches(tracer, part_rows, prompts, max_batch, max_batch_tokens, mode):
    order = sorted(range(len(part_rows)), key=lambda j: (len(prompts[j]) + (len(part_rows[j]['response_ids']) if mode == 'forced' else 0), part_rows[j]['input_id']))
    batches, cur, longest = [], [], 0
    extra = tracer.max_new if mode == 'generate' else 0
    for j in order:
        need = len(prompts[j]) + (len(part_rows[j]['response_ids']) if mode == 'forced' else extra)
        if cur and (len(cur) >= max_batch or max(longest, need) * (len(cur) + 1) > max_batch_tokens):
            batches.append(cur); cur, longest = [], 0
        cur.append(j); longest = max(longest, need)
    if cur:
        batches.append(cur)
    return batches


def run_kind(tracer, kind, items, out, args, status):
    if kind == 'runtime' and any(not r.get('response_ids') for r in items):
        forced = [r for r in items if r.get('response_ids')]
        regen = [r for r in items if not r.get('response_ids')]
        if forced:
            run_kind(tracer, kind, forced, out, args, status)
        return run_kind(tracer, 'runtime_regen', regen, out, argparse.Namespace(**{**vars(args), 'max_batch': 1, 'split_decode': 0}), status)
    torch = tracer.torch
    mode = 'forced' if kind == 'runtime' else 'generate'
    out_sub = 'runtime' if kind == 'runtime_gen' else kind  # generate-mode runtime writes into runtime/
    part_size = args.part_size
    # Deterministic part membership: sort by serialized length, then id (cheap proxy for prompt length).
    items = sorted(items, key=lambda r: (len(json.dumps(r['messages'], ensure_ascii=False)), r['input_id']))
    parts = [items[i:i + part_size] for i in range(0, len(items), part_size)]
    for pi, part_rows in enumerate(parts):
        part_dir = out / out_sub / f'part-{pi:05d}'
        if (part_dir / 'index.jsonl').exists():
            continue
        t0 = time.monotonic()
        prompts = [tracer.enc.prompt_ids(r) for r in part_rows]
        for r, p in zip(part_rows, prompts):
            budget = tracer.max_new if mode == 'generate' else len(r['response_ids'])
            if len(p) + budget > tracer.context:
                raise ValueError(f'Context overflow for {r["input_id"]}: {len(p)}+{budget}>{tracer.context}')
        bad = [r['input_id'] for r in part_rows if r.get('_prompt_len_ok') is False]
        if len(bad) > max(2, 0.02 * len(part_rows)):  # a systematic rendering difference, not a stray record: stop
            raise ValueError(f'{len(bad)} prompts differ in length from the recorded runtime prompts, e.g. {bad[:3]}')
        records = [None] * len(part_rows)
        queue = plan_batches(tracer, part_rows, prompts, args.max_batch, args.max_batch_tokens, mode)
        while queue:
            b = queue.pop(0)
            try:
                res = tracer.run_batch([part_rows[j] for j in b], [prompts[j] for j in b], mode, args.split_decode)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if len(b) == 1:
                    raise
                queue[:0] = [b[:len(b) // 2], b[len(b) // 2:]]
                status['oom_splits'] = status.get('oom_splits', 0) + 1
                continue
            for j, rec in zip(b, res):
                records[j] = rec
        meta = [{'input_id': r['input_id'], 'task_id': r.get('task_id'), 'prompt_len': len(p),
                 'prompt_ids_sha256': sha_bytes(json.dumps(p, separators=(',', ':')).encode()),
                 'prompt_len_matches_record': r.get('_prompt_len_ok')} for r, p in zip(part_rows, prompts)]
        if kind == 'runtime_regen':  # valid runtime GT only if the regenerated text reproduces the recorded hash
            for m, r, rec in zip(meta, part_rows, records):
                text = tracer.tok.decode(rec['tokens'], skip_special_tokens=True)
                m['response_hash_match'] = r.get('expected_response_sha256') in {sha_bytes(text.encode()), sha_bytes(text.strip().encode())}
        write_part(part_dir, out_sub, records, meta, {'layout': 'emb+layers_pre_final_norm', 'last_is_normed': str(tracer.last_is_normed)})
        status.setdefault('parts', {})[f'{out_sub}/{pi:05d}'] = dict(n=len(part_rows), seconds=round(time.monotonic() - t0, 2),
                                                                  steps=sum(len(r['tokens']) for r in records))
        status.update(status='running', kind=out_sub, completed_parts=len(status['parts']), elapsed=time.monotonic() - status['_t0'])
        save(out / 'status.json', {k: v for k, v in status.items() if not k.startswith('_')})
        print(json.dumps({'part': f'{out_sub}/{pi:05d}', **status['parts'][f'{out_sub}/{pi:05d}']}), flush=True)


def load_items(spec_part, kind):
    p = Path(spec_part['inputs'])
    items = rows(p)
    root = str(Path(spec_part.get('root') or p.parent))
    shard = spec_part.get('shard')  # [i, n]: contiguous slice of the canonical (input_id-sorted) order
    items = sorted(items, key=lambda r: r.get('input_id') or r.get('case_id') or r.get('id') or '')
    if shard:
        i, n = shard; size = math.ceil(len(items) / n); items = items[i * size:(i + 1) * size]
    out = []
    for r in items:
        r = dict(r); r['input_id'] = r.get('input_id') or r.get('case_id') or r.get('id'); r['_root'] = r.get('image_root') or root
        if kind == 'runtime':
            ids = r.get('response_ids')
            if ids:
                assert all(type(t) is int and t >= 0 for t in ids), r['input_id']
            else:
                assert r.get('expected_response_sha256'), ('runtime row has neither recorded tokens nor a response hash', r['input_id'])
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--part-size', type=int, default=250)
    ap.add_argument('--max-batch', type=int, default=None)
    ap.add_argument('--max-batch-tokens', type=int, default=None)
    ap.add_argument('--split-decode', type=int, default=None)
    ap.add_argument('--limit', type=int, default=None, help='dry runs: first N items per kind')
    a = ap.parse_args()
    task = read(a.task); spec = task['spec']; out = a.out; out.mkdir(parents=True, exist_ok=True)
    batching = task.get('batching', {})
    a.max_batch = a.max_batch or batching.get('max_batch', 8)
    a.max_batch_tokens = a.max_batch_tokens or batching.get('max_batch_tokens', 65536)
    a.split_decode = batching.get('split_decode', 0) if a.split_decode is None else a.split_decode
    worker_sha = sha_file(__file__)
    identity = dict(model_id=task['model_id'], config=task['config'], repo=spec.get('repo'), revision=spec.get('revision'),
                    base=spec.get('base'), artifact_kind=spec.get('artifact_kind'), model_type=spec.get('model_type'),
                    template_kwargs=spec.get('template_kwargs'), max_new_tokens=spec['max_new_tokens'],
                    eos_token_ids=spec.get('eos_token_ids'), top_k=TOP_K, worker_sha256=worker_sha,
                    refs=task.get('refs', {}).get('identity'), runtime=task.get('runtime', {}).get('identity'),
                    shard=task.get('refs', {}).get('shard'))
    if (out / 'identity.json').exists():
        assert read(out / 'identity.json') == identity, 'Output directory belongs to a different task identity'
    else:
        save(out / 'identity.json', identity)
    if (out / 'status.json').exists() and read(out / 'status.json').get('status') == 'complete':
        return
    status = dict(status='loading', started_utc=now(), host=platform.node(), _t0=time.monotonic())
    save(out / 'status.json', {k: v for k, v in status.items() if not k.startswith('_')})
    try:
        import torch
        torch.manual_seed(0)
        if a.device.startswith('cuda'):
            torch.backends.cuda.matmul.allow_tf32 = False
        t_load = time.monotonic()
        tracer = Tracer(spec, a.device)
        import transformers
        status.update(load_seconds=round(time.monotonic() - t_load, 1), torch=torch.__version__, transformers=transformers.__version__,
                      gpu=torch.cuda.get_device_name() if a.device.startswith('cuda') else 'cpu', n_layers=tracer.n_layers,
                      hidden_size=tracer.d, eos=tracer.eos, decoder=tracer.recorder.name)
        kinds = []
        if task.get('refs'):
            kinds.append(('refs', load_items(task['refs'], 'refs')))
        if task.get('runtime'):
            if task['runtime'].get('generate'):   # generate-mode runtime: trace prompts via the ref path (same settings as refs)
                kinds.append(('runtime_gen', load_items(task['runtime'], 'refs')))
            else:
                kinds.append(('runtime', load_items(task['runtime'], 'runtime')))
        if a.limit:
            kinds = [(k, v[:a.limit]) for k, v in kinds]
        probe_items = []
        if task.get('runtime') and task['runtime'].get('probe_only'):  # later ref shards: rows used only to resolve settings
            probe_items = dict(kinds).pop('runtime', [])
            kinds = [kv for kv in kinds if kv[0] != 'runtime']
        if spec.get('generation_candidates'):
            rt_items = dict(kinds).get('runtime') or probe_items
            pf = out / 'generation_probe.json'
            probe = read(pf) if pf.exists() else probe_generation(tracer, rt_items, spec['generation_candidates'])
            save(pf, probe)
            if not probe['chosen']:
                raise RuntimeError(f'Unrecorded generation setting could not be resolved from recorded outputs: {probe}')
            tracer.spec['generation'] = {**(spec.get('generation') or {}), **spec['generation_candidates'][probe['chosen']]}
            tracer.post = tracer.post_processors()
            identity['generation_resolved'] = probe['chosen']
        sample = kinds[0][1][:2]
        check = tracer.selfcheck(sample, [tracer.enc.prompt_ids(r) for r in sample])  # always: it sets the layout
        if (out / 'selfcheck.json').exists():
            assert read(out / 'selfcheck.json')['last_is_normed'] == check['last_is_normed']
        save(out / 'selfcheck.json', check)
        for kind, items in kinds:
            run_kind(tracer, kind, items, out, a, status)
        status.update(status='complete', finished_utc=now(), seconds=round(time.monotonic() - status['_t0'], 1))
        save(out / 'status.json', {k: v for k, v in status.items() if not k.startswith('_')})
    except Exception as e:
        status.update(status='failed', error=repr(e), traceback=traceback.format_exc()[-4000:],
                      seconds=round(time.monotonic() - status['_t0'], 1))
        save(out / 'status.json', {k: v for k, v in status.items() if not k.startswith('_')})
        raise


if __name__ == '__main__':
    main()
