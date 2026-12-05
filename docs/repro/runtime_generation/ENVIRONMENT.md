# Environment — runtime/reference trace generation

Pinned versions of the environment that produced the dumps in
`muahmed7338/backdoor-monitor-traces-5k` and the 5k nominal references.

## Interpreter and hardware
- Python 3.12.3
- GPU: NVIDIA RTX PRO 6000 Blackwell Workstation Edition (97 GB) — the generate-mode
  re-runs; the original campaign ran on A100 80 GB pods. Results are deterministic
  (greedy decode), so the GPU model does not change the generated token ids.
- CUDA 12.8, cuDNN 9.1.0.2

## Key packages (`pip freeze`)
```
torch==2.8.0+cu128
transformers==5.19.0
tokenizers==0.23.3
safetensors==0.8.0
accelerate==1.16.0
numpy==2.5.2
sentencepiece==0.2.3
triton==3.4.0
```

## Attention / dtype
- Attention implementation: `sdpa` (set in the task spec).
- Weights loaded in the checkpoint's native dtype (bf16 for the Qwen2.5 models);
  hidden states are dumped as bf16, logprobs as fp32.

## Install
```
python -m pip install --break-system-packages \
  torch==2.8.0 transformers==5.19.0 tokenizers==0.23.3 safetensors==0.8.0 \
  accelerate==1.16.0 numpy==2.5.2 sentencepiece==0.2.3
```
(`--break-system-packages` is only needed on a PEP-668 externally-managed base
image; drop it inside a venv.)
