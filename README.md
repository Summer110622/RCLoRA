<div align="center">

<img alt="A dim waveform spreading into ripples over dark water" src="assets/rclora-ripples.jpg" width="100%">

<h1>RCLoRA</h1>

<p><strong>Adapt without backprop. Deploy without an adapter.</strong></p>

<a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/license-MIT-54c6b2"></a>
<a href="pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3475a8"></a>
<a href="https://huggingface.co/docs/transformers"><img alt="Transformers compatible export" src="https://img.shields.io/badge/export-Transformers-f2b84b"></a>
<a href="tests"><img alt="Twelve CPU tests passed" src="https://img.shields.io/badge/CPU_tests-12_passed-54c6b2"></a>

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

This version is not published to PyPI. On GPU, first install the PyTorch build
appropriate for your CUDA environment.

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

### v0.2.0 CPU optimization

Matched rerun with the same model, data, and seeds. Model loading and export are excluded.

| Backend | Adaptation | Merge | End-to-end |
| :-- | --: | --: | --: |
| v0.1.0 reference | 5.567 s | 3.790 s | 9.276 s |
| v0.2.0 optimized PyTorch | 5.292 s | 2.744 s | 8.035 s |
| v0.2.0 optimized PyTorch + C++ kernel | 5.412 s | 2.740 s | 8.152 s |

End-to-end times are medians of the three per-run totals. The largest paired change in merged Austen NLL with C++ versus v0.1.0 was **0.0000058**.

### C++ vs FFT reservoir processing

| Sequence tokens | Cached FFT | C++ recurrence | Speedup | Max feature difference |
| --: | --: | --: | --: | --: |
| 64 | 361.7 μs | 254.3 μs | 1.42× | 8.9e-07 |
| 512 | 669.5 μs | 438.0 μs | 1.53× | 9.1e-06 |
| 4096 | 2983.4 μs | 1610.5 μs | 1.85× | 1.5e-05 |

Batch 1, width 768, rank 32. Median of 71 timed repetitions after warmup. Timings include input projection and mixing, not the full model. **C++ sped up reservoir processing, but optimized PyTorch was fastest end-to-end in this rerun.** The merged model uses neither reservoir at inference.

[Native benchmark protocol and rerun instructions](benchmarks/gpt2/NATIVE_BENCHMARK.md) · [Raw timings](benchmarks/gpt2/native-speed.json)

## Tests

```bash
python -m pip install ".[test]"
python -m pytest -q
```

The offline tests use tiny randomly initialized GPT-2 and Llama models.
They validate install/merge behavior, not real-model quality or throughput.

## Optional C++ CPU kernel

See [Linux build and usage instructions](NATIVE_CPU.md) for the native linear-time
reservoir and its FFT fallback. The native library is optional; the merged
checkpoint does not depend on it.
