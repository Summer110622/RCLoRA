# GPT-2 CPU pilot

The official [GPT-2 checkpoint](https://huggingface.co/openai-community/gpt2)
is pinned to `607a30d783dfa663caf39e06633721c8d4cfcd7e`. Texts are downloaded
separately from Project Gutenberg: [Pride and Prejudice](https://www.gutenberg.org/ebooks/1342)
and [A Tale of Two Cities](https://www.gutenberg.org/ebooks/98). The source
SHA-256 checksums and individual per-block NLLs are in `gpt2-results.json`.
No text excerpts or model weights are committed.

Use a clean Python environment with PyTorch 2.9.1 (CPU) and Transformers 5.5.4
to match this run. Install the checked-out package with `pip install .` in
the repo root, then run from this folder:

```bash
mkdir -p gpt2 data
rev=607a30d783dfa663caf39e06633721c8d4cfcd7e
for f in config.json model.safetensors tokenizer.json; do
  curl -fL "https://huggingface.co/openai-community/gpt2/resolve/$rev/$f" -o "gpt2/$f"
done
curl -fL https://www.gutenberg.org/files/1342/1342-0.txt -o data/austen.txt
curl -fL https://www.gutenberg.org/files/98/98-0.txt -o data/dickens.txt
OMP_WAIT_POLICY=PASSIVE HF_HUB_OFFLINE=1 python verify_gpt2.py --export ./merged
OMP_WAIT_POLICY=PASSIVE HF_HUB_OFFLINE=1 python speed_gpt2.py --merged ./merged
```

Run on one process at a time. The model is GPT-2 Small, FP32, seven CPU threads.
Training uses the same 24 sequences with 64 tokens each (1,512 next-token
targets), rank 32, and seeds 0–2. The baseline is conventional additive
attention LoRA (A/B factors on all QKV projections, AdamW, learning rate 3e-4,
no dropout), which modifies more parameters than the head-only RCLoRA
readout. It is a matched-token, not a matched-parameter or iso-quality,
comparison. Fit time excludes model loading and export; RCLoRA fit includes
drift checks, and its separate merge time includes calibration and final
drift checks. LoRA is timed for adaptation only; LoRA export/merge is not timed.
Generation includes prefill, 64 input tokens, 24 greedy output tokens,
batch size 1, median of nine runs with alternating engine order after warmup.

Calibration and the Austen holdout use disjoint token offsets. Dickens has
separate anchor and holdout offsets. GPT-2 uses tied embeddings by default;
for RCLoRA the head was cloned and the tie flag disabled before adaptation.
Logit equality at untie and after save/reload was verified. These tiny pilots
test one workload, not general accuracy, multiple devices, or peak GPU VRAM.
