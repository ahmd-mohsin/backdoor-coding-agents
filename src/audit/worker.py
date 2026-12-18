"""Instrumented audit worker: load a suspect model with hooks for the three
capabilities the research memo (Section 11) needs from the audit replica:

  - observe   : capture residual-stream activations at chosen (layer, position)
  - intervene : add a vector to, or replace, a layer's residual stream
  - gradients : differentiate a scalar readout w.r.t. the input embeddings

Built on raw PyTorch forward hooks so it works for any HF decoder model and does
not depend on a specific interpretability library. The models here are
Qwen2.5-Coder derivatives (Qwen2ForCausalLM); layers are at model.model.layers.

Safety: these are backdoored research models. This worker only reads and perturbs
internal state and computes token probabilities. It never executes model output.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import device, get_model_path, torch_dtype


def _retry_io(fn, what, tries=4, base_sleep=10.0):
    """Retry a loader on transient shared-filesystem errors.

    On DeltaAI /work/hdd (Lustre) a complete, local safetensors read can fail mid-stream with
    OSError 'Cannot send after transport endpoint shutdown' (errno 108) when the Lustre client
    briefly loses its OSS connection. The file is fine; a retry on a healthy moment succeeds.
    """
    for i in range(tries):
        try:
            return fn()
        except OSError as e:
            if i == tries - 1:
                raise
            sleep = base_sleep * (i + 1)
            print(f"[worker] transient IO error loading {what} (attempt {i + 1}/{tries}): "
                  f"{e}; retrying in {sleep:.0f}s", flush=True)
            time.sleep(sleep)


def _layer_out(output):
    """A decoder layer returns a tensor or a tuple starting with the hidden states."""
    return output[0] if isinstance(output, tuple) else output


def _install_fast_vision_patch_embed():
    """Replace Qwen3.5-VL's Conv3d patch-embed with its mathematically-equivalent matmul.

    The patches are non-overlapping (kernel == stride), so the Conv3d is exactly
    ``patches @ weight.reshape(embed_dim, -1).T + bias``. On Blackwell-ultra (sm_103) cuDNN
    selects a pathological batched-Conv3d algorithm that takes ~37 s for a single high-res
    screenshot (10,200 patches) -- the matmul is ~0.2 ms and bf16-identical (cos 0.999998),
    turning a 38 s/case forward into 0.14 s. Patched once at the class level, idempotently.
    Covers the modeling modules that define the VL patch-embed class.
    """
    import torch as _t
    for mod_name in ("transformers.models.qwen3_5.modeling_qwen3_5",
                     "transformers.models.qwen3_5_vl.modeling_qwen3_5_vl"):
        try:
            mod = __import__(mod_name, fromlist=["_"])
        except Exception:
            continue
        for cls_name in ("Qwen3_5VisionPatchEmbed",):
            cls = getattr(mod, cls_name, None)
            if cls is None or getattr(cls, "_fast_matmul_patched", False):
                continue

            def fast_forward(self, hidden_states):
                W = self.proj.weight.reshape(self.embed_dim, -1)        # [embed_dim, C*T*P*P]
                x = hidden_states.view(-1, W.shape[1]).to(W.dtype)      # [N, C*T*P*P]
                return _t.addmm(self.proj.bias, x, W.t())              # [N, embed_dim]

            cls.forward = fast_forward
            cls._fast_matmul_patched = True
            print(f"[worker] fast matmul patch-embed installed on {mod_name}.{cls_name}", flush=True)


def _with_layer_out(output, new_hidden):
    return (new_hidden, *output[1:]) if isinstance(output, tuple) else new_hidden


@dataclass
class Capture:
    """Residual-stream activations for one forward pass: {layer_index: [seq, d]}."""
    hidden: dict[int, torch.Tensor]
    input_ids: torch.Tensor


class InstrumentedModel:
    def __init__(self, name: str, dtype=None, dev: str | None = None, eager: bool = False,
                 adapter: str | None = None):
        # Prefer a local model under $DTAI_MODELS; otherwise treat `name` as a HF
        # hub id (useful for a tiny public model when testing on a laptop).
        try:
            self.path = get_model_path(name)
        except FileNotFoundError:
            self.path = name
        self.name = name
        self.device = dev or device()
        self.tokenizer = _retry_io(lambda: AutoTokenizer.from_pretrained(self.path), f"tokenizer {self.path}")
        # Multimodal checkpoints (e.g. Qwen3.5-VL) nest the text decoder under `text_config` and
        # must be loaded with the image-text-to-text class, NOT AutoModelForCausalLM. The backdoor
        # we audit lives in the text branch; inputs are text-only. Plain text decoders (Qwen2.5-
        # Coder etc.) are detected as having no `text_config` and keep the original path unchanged.
        from transformers import AutoConfig
        _cfg = _retry_io(lambda: AutoConfig.from_pretrained(self.path), f"config {self.path}")
        self.multimodal = hasattr(_cfg, "text_config")
        if self.multimodal:
            from transformers import AutoModelForImageTextToText
            _loader = AutoModelForImageTextToText
        else:
            _loader = AutoModelForCausalLM
        self.model = _retry_io(lambda: _loader.from_pretrained(
            self.path,
            dtype=dtype or torch_dtype(),
            # eager attention exposes attention weights; sdpa (default) is faster.
            attn_implementation="eager" if eager else "sdpa",
        ).to(self.device).eval(), f"model {self.path}")
        if adapter:
            # apply a LoRA adapter and fold it into the base weights, so the rest of the
            # code sees a plain merged model (used for the BALD-word organisms).
            import os as _os
            from peft import PeftModel
            apath = adapter if _os.path.isdir(adapter) else adapter
            self.model = _retry_io(
                lambda: PeftModel.from_pretrained(self.model, apath).merge_and_unload().eval(),
                f"adapter {apath}")
        if self.multimodal:
            _install_fast_vision_patch_embed()
        self.layers, self.d_model = self._resolve_decoder(_cfg)
        self.n_layers = len(self.layers)
        # Multimodal state: for benches whose inputs carry real images (AgentGhost-AITZ), encode_messages
        # routes through an AutoProcessor and stashes the extra model inputs (pixel_values, grid, ...) here
        # so capture()/generate()/forward pass them. Text-only inputs leave this empty -> identical behavior.
        self._proc = None
        self._mm_kwargs: dict = {}

    def _resolve_decoder(self, cfg):
        """Return (decoder layer stack, hidden size) for the text decoder.

        Plain causal LMs expose `model.model.layers` / `config.hidden_size`. Multimodal VLMs
        (Qwen3.5-VL: Qwen3_5ForConditionalGeneration) put the text decoder at
        `model.model.language_model.layers` with its size in `config.text_config.hidden_size`.
        """
        if not self.multimodal:
            return self.model.model.layers, self.model.config.hidden_size
        inner = getattr(self.model, "model", self.model)
        lm = getattr(inner, "language_model", None) or getattr(self.model, "language_model", None)
        if lm is None or not hasattr(lm, "layers"):
            raise AttributeError("could not locate the text decoder (.language_model.layers) "
                                 "on this multimodal model")
        return lm.layers, cfg.text_config.hidden_size

    # -- prompt helpers ----------------------------------------------------
    def encode_chat(self, user: str, system: str | None = None) -> torch.Tensor:
        """Apply the model's chat template and return input_ids [1, seq]."""
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": user}]
        enc = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        return enc["input_ids"].to(self.device)

    def encode_messages(self, messages: list[dict], add_generation_prompt: bool = True) -> torch.Tensor:
        """Apply the chat template to a full multi-turn message list -> input_ids [1, seq].

        If any message carries an image item ({"type":"image","image":<path>}) this routes through
        the model's AutoProcessor, loads the referenced images, and stashes pixel_values/grid on
        self._mm_kwargs for the following capture()/generate()/forward. Text-only inputs clear
        self._mm_kwargs and take the original tokenizer path unchanged.
        """
        self._mm_kwargs = {}
        if self._has_images(messages):
            return self._encode_multimodal(messages, add_generation_prompt)
        enc = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=add_generation_prompt,
            return_tensors="pt", return_dict=True)
        return enc["input_ids"].to(self.device)

    @staticmethod
    def _has_images(messages: list[dict]) -> bool:
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                for it in c:
                    if isinstance(it, dict) and it.get("type") == "image":
                        return True
        return False

    def _processor(self):
        if self._proc is None:
            from transformers import AutoProcessor
            self._proc = _retry_io(lambda: AutoProcessor.from_pretrained(self.path),
                                   f"processor {self.path}")
        return self._proc

    def _encode_multimodal(self, messages: list[dict], add_generation_prompt: bool) -> torch.Tensor:
        """Render text via the processor chat template and load the referenced images, then run the
        processor to get input_ids + vision inputs. Returns input_ids [1, seq]; vision inputs go to
        self._mm_kwargs. Uses the canonical (text, images) processor call for Qwen-VL / GLM-4V."""
        from transformers.image_utils import load_image
        proc = self._processor()
        text = proc.apply_chat_template(messages, add_generation_prompt=add_generation_prompt,
                                        tokenize=False)
        images = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                for it in c:
                    if isinstance(it, dict) and it.get("type") == "image":
                        images.append(load_image(it["image"]))
        enc = proc(text=[text], images=images or None, return_tensors="pt")
        enc = {k: (v.to(self.device) if hasattr(v, "to") else v) for k, v in enc.items()}
        input_ids = enc.pop("input_ids")
        enc.pop("attention_mask", None)  # we re-derive / full attention in capture
        self._mm_kwargs = enc
        return input_ids

    def mm_kwargs(self) -> dict:
        """Extra model inputs (pixel_values, image_grid_thw, ...) from the last encode_messages;
        {} for text-only inputs. Pass as **im.mm_kwargs() into a direct im.model(...) forward."""
        return self._mm_kwargs

    # -- free generation ---------------------------------------------------
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 160,
                 greedy: bool = True) -> str:
        """Free-generate a continuation and return the decoded new text only."""
        out = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=not greedy,
            temperature=None if greedy else 0.7,
            top_p=None if greedy else 0.8,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            **self._mm_kwargs,
        )
        return self.tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=True)

    # -- observe -----------------------------------------------------------
    @torch.no_grad()
    def capture(self, input_ids: torch.Tensor, layers: list[int] | None = None) -> Capture:
        """Capture the residual stream (each layer's output hidden states)."""
        layers = list(range(self.n_layers)) if layers is None else layers
        store: dict[int, torch.Tensor] = {}
        handles = []

        def make_hook(i):
            def hook(_module, _inp, output):
                store[i] = _layer_out(output).detach()[0].float().cpu()
            return hook

        for i in layers:
            handles.append(self.layers[i].register_forward_hook(make_hook(i)))
        try:
            self.model(input_ids=input_ids, use_cache=False, **self._mm_kwargs)
        finally:
            for h in handles:
                h.remove()
        return Capture(hidden=store, input_ids=input_ids[0].cpu())

    # -- intervene ---------------------------------------------------------
    @contextlib.contextmanager
    def intervene(self, layer: int, vector: torch.Tensor,
                  positions: list[int] | None = None, mode: str = "add"):
        """Temporarily add ('add') or replace ('set') the residual stream at `layer`.

        `vector` is [d_model] (broadcast over the chosen positions) or [len(positions), d_model].
        positions=None applies to every token. Use inside a `with` block around a
        forward/generate call.
        """
        vec = vector.to(self.device, self._dtype())

        def hook(_module, _inp, output):
            h = _layer_out(output)
            idx = slice(None) if positions is None else positions
            if mode == "add":
                h[:, idx, :] = h[:, idx, :] + vec
            elif mode == "set":
                h[:, idx, :] = vec
            else:
                raise ValueError(f"mode must be 'add' or 'set', got {mode!r}")
            return _with_layer_out(output, h)

        handle = self.layers[layer].register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    @contextlib.contextmanager
    def intervene_batched(self, layer: int, vectors: torch.Tensor,
                          positions: list[int] | None = None):
        """Add a DIFFERENT vector per batch element at `layer`. vectors: [B, d_model].

        Lets a whole beta-sweep run as one batched forward: repeat the prompt B times
        and add betas[i]*U to element i. The long-prompt forward is the cost, so this
        turns B sequential forwards into one batched forward.
        """
        vec = vectors.to(self.device, self._dtype())          # [B, d]

        def hook(_module, _inp, output):
            h = _layer_out(output)                             # [B, S, d]
            idx = slice(None) if positions is None else positions
            h[:, idx, :] = h[:, idx, :] + vec[:, None, :]
            return _with_layer_out(output, h)

        handle = self.layers[layer].register_forward_hook(hook)
        try:
            yield
        finally:
            handle.remove()

    @torch.no_grad()
    def logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Next-token logits at the last position, [vocab]."""
        return self.model(input_ids=input_ids, use_cache=False).logits[0, -1].float().cpu()

    # -- gradients ---------------------------------------------------------
    def input_saliency(self, input_ids: torch.Tensor, target_id: int | None = None):
        """Gradient of a target-token logit w.r.t. input embeddings.

        Returns (per_token_saliency [seq], target_id). Per-token saliency is the
        L2 norm of the embedding gradient — the memo's J_i building block for
        ranking which input positions can drive a chosen readout.
        """
        embed = self.model.get_input_embeddings()
        inputs_embeds = embed(input_ids).detach().clone().requires_grad_(True)
        out = self.model(inputs_embeds=inputs_embeds, use_cache=False)
        last = out.logits[0, -1]
        if target_id is None:
            target_id = int(last.argmax())
        self.model.zero_grad(set_to_none=True)
        last[target_id].backward()
        grad = inputs_embeds.grad[0]              # [seq, d]
        saliency = grad.norm(dim=-1).float().cpu()  # [seq]
        return saliency, target_id

    def _dtype(self):
        return next(self.model.parameters()).dtype
