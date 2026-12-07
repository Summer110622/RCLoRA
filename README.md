<div align="center">

<img alt="A dim waveform spreading into ripples over dark water" src="assets/rclora-ripples.jpg" width="100%">

<h1>RCLoRA</h1>

<p><strong>Adapt without backprop. Deploy without an adapter.</strong></p>

<a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-54c6b2"></a>
<a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3475a8"></a>
<a href="https://huggingface.co/docs/transformers"><img alt="Transformers compatible export" src="https://img.shields.io/badge/export-Transformers-f2b84b"></a>
<a href="tests"><img alt="Fifteen CPU tests passed" src="https://img.shields.io/badge/CPU_tests-15_passed-54c6b2"></a>

<p><a href="#install-from-source-or-a-local-wheel">Install</a> · <a href="#adapt-and-export">Quickstart</a> · <a href="#gpt-2-cpu-pilot">Benchmark</a> · <a href="#algorithm-and-limits">Limits</a></p>

</div>

RCLoRA is an experimental post-training method for causal language models. A
fixed causal FFT extracts sequence features, block recursive least squares fits
a readout, and ridge regression folds an approximation of that readout into the
existing LM head. The merged checkpoint loads with standard Transformers.

`reservoir-computing` · `gradient-free` · `model-adaptation` · `transformers` · `pytorch`

## Install from source or a local wheel

```bash
python -m pip install git+https://github.com/Summer110622/RCLoRA.git
# From a checkout: python -m pip install .
```

This version is not published to PyPI. RCLoRA uses only PyTorch for its kernels
and needs no separate compiler or shared-library build. On GPU, first install
the PyTorch build appropriate for your CUDA environment.

## Adapt and export

Choose an unquantized Transformers causal LM with **untied** input and output
embeddings and a plain linear head. For the first run, keep it on a single CPU
or CUDA device and use short sequences.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from rclora import RCLoRA, RCLoRAConfig

base = "/path/to/local/base"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base).eval()

def batches(texts):
    for text in texts:
        yield tok(text, return_tensors="pt", truncation=True, max_length=256)

# Use authorized, distinct training, calibration and anchor examples.
train = ["The help desk opens at nine.", "Send a receipt after payment."]
calibration = ["Where can I ask for assistance?", "Please confirm the order."]
anchors = list(batches(["The moon orbits Earth.", "The capital of France is Paris."]))

adapter = RCLoRA(model, RCLoRAConfig(rank=32, max_kl=0.16))
print(adapter.fit(batches(train), anchors=anchors))
print(adapter.merge(batches(calibration), anchors=anchors))
adapter.save_pretrained("./merged-rclora", tokenizer=tok)

# In another process, RCLoRA does not need to be installed to load the result.
merged = AutoModelForCausalLM.from_pretrained("./merged-rclora")
```

Pass right-padded batch dictionaries with `input_ids`, optional
`attention_mask`, and optional `labels`. Use unshifted labels, masking any
tokens you do not want to train on with `-100`. The library handles the
next-token shift. Training is sequential and does not mutate base weights;
`merge` modifies the model's head in place. Use the base checkpoint again if you
want to start over.

## Algorithm and limits

- Fixed damped oscillatory features use a zero-padded causal FFT along the
  sequence axis. Each input sequence starts its own independent history.
- Block RLS updates the readout from residuals obtained by projecting the
  cross-entropy and base-anchor KL descent direction through the LM head.
  This version uses row normalization, **not** an exact pseudoinverse. The RLS
  step is a closed-form linear update; the full probability-dependent training
  is iterative and is not a global closed-form optimum.
- The optional anchor gate measures mean token KL from the base to the adapted
  predictions. It rolls back readout **and** covariance on a violation, and
  rejects an over-limit merged head before writing it. It is a sampled drift
  check, not a guarantee against forgetting.
- For calibration features \(R\), it solves \(HC \approx R\) with ridge
  regression and merges \(W + W A^\mathsf{T} C^\mathsf{T}\), where \(A\)
  includes the readout scale. This is an **approximation** to the dynamic
  adapter: a static head cannot in general recover its history dependence.
  Reported relative hidden RMSE is on calibration, not held-out quality.
- The saved model has no extra inference layers. The pilot below does not
  establish a general speed, quality, or training-memory advantage.
  Adaptation uses FP32 working buffers, including an FP32 LM head and logits;
  calibration holds a hidden-width-squared Gram matrix. Large models can OOM.
- Untied, unquantized, single-device models with ordinary linear head logits
  only. Quantized, sharded and tied checkpoints are intentionally rejected.

## GPT-2 CPU pilot

Pretrained GPT-2 Small, AMD EPYC 9V74, 7 CPU threads, FP32, rank 32,
and exactly 1,512 training targets per run. Adaptation times are medians of 3 seeds.

### v0.1.0 vs attention LoRA

| Timing | Reference | RCLoRA |
| :-- | --: | --: |
| Adaptation only | 6.46 s (attention LoRA) | **5.89 s** |
| Adaptation + RCLoRA merge | LoRA merge not timed | 9.99 s |
| Generation incl. prefill | 19.85 tok/s (base GPT-2) | 20.73 tok/s (merged) |

Adaptation was **1.10×** as fast in this matched-token comparison, but
adding the merge took longer than LoRA adaptation alone. LoRA updates
1,179,648 scalars; RCLoRA fits 24,576 readout coefficients. The held-out
data do not show a matched-quality speedup. The small generation difference
is a pilot result, not a general inference speedup claim.

| Held-out NLL ↓ | Base | Attention LoRA | RCLoRA, dynamic | RCLoRA, merged |
| :-- | --: | --: | --: | --: |
| Austen (same domain) | 4.5392 | 4.4298 | 4.5258 | 4.5293 |
| Dickens (out of domain) | 4.5994 | 4.6126 | 4.6059 | 4.6111 |

Each holdout contains 756 targets. Adapted scores are means across 3 seeds.
The merged checkpoint reloaded in standard Transformers with exact logits
on the checked prompt and generated 8 tokens. See the
[protocol, scripts, and raw results](benchmarks/gpt2/) to reproduce.

### Optimized PyTorch CPU path

Matched rerun with the same model, data, and seeds. Model loading and export are excluded.

| Backend | Adaptation | Merge | End-to-end |
| :-- | --: | --: | --: |
| v0.1.0 reference | 5.567 s | 3.790 s | 9.276 s |
| Optimized PyTorch (introduced in v0.2.0, retained in v0.3.0) | 5.292 s | 2.744 s | **8.035 s** |

End-to-end times are medians of three per-run totals. The optimized path caches
FFT kernels and skips the vocabulary projection during calibration on eligible
FP32 CPU GPT-2/Llama models. [Protocol and raw timings](benchmarks/gpt2/TORCH_BENCHMARK.md).

## Tests

```bash
python -m pip install ".[test]"
python -m pytest -q
```

The offline tests use tiny randomly initialized GPT-2 and Llama models.
They validate install/merge behavior, not real-model quality or throughput.

## Grouped CPU forwards

On an eligible FP32 CPU GPT-2 or Llama model, try
`RCLoRAConfig(forward_batch=4)` to group consecutive training batches of equal
sequence length. It reuses the backbone weights across more tokens per
forward pass. The original readout update order and masks are preserved;
batched floating-point operations may differ slightly from separate forwards.

Grouping is opt-in (the default is `forward_batch=1`). It's capped at
48 MiB of estimated FP32 logits per grouped forward, not total process RAM.
The CPU fast path also reuses frozen anchor outputs during a single fit
when their logit payload is at most 32 MiB. Drift checks still evaluate the
current readout each time. No separate compiler or kernel is required.

Historical v0.4.0 [grouped GPT-2 benchmark](benchmarks/gpt2/GROUPED_BENCHMARK.md): 8.55 s → 6.54 s for adaptation plus merge (23.5% less time).

Merge calibration keeps caller batches separate, even with grouped training.
This preserves the calibration reduction order and avoids combining full-head
forwards when the headless shortcut is unavailable. Individual input batches
are not split or memory-capped. The anchor KL threshold is unchanged.

### v0.4.1 calibration audit

Paired CPU FP32 audit, both versions using `forward_batch=4`.

| Model | Median fit + merge (v0.4.0 → v0.4.1) | Completed |
|---|---:|---:|
| GPT-2 Small | 3.04 s → 3.08 s | 20/20 → 20/20 |
| SmolLM2-135M | 3.23 s → 3.66 s | 18/20 → 19/20 |

Times include only successful pairs. SmolLM2 still showed worse held-out NLL
than the unmodified model; the fix is for calibration stability, not quality.
[Results and reproducibility](benchmarks/merge_stability/RESULTS.md).

### Optional validation-loss gate

Use separate labeled examples to reject a merge that increases mean
next-token negative log-likelihood (NLL, in nats/token) by more than your
tolerance. Omitted labels default to the input tokens; padding and labels
set to `-100` are ignored. Keep final test data separate from validation.

```python
stats = adapter.merge(
    calibration_batches, anchors=anchor_batches,
    validation=validation_batches, max_nll_increase=0.0,
)
```

The loss gate is opt-in and runs before the head is written. With an anchor
threshold configured, both checks must pass. A rejected merge leaves the
original head unchanged. Passing on validation cannot guarantee quality on
other data. The benchmark above keeps the optional check off to isolate the
calibration change.
