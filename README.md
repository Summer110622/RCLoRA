# RCLoRA

RCLoRA is an experimental gradient-free post-training tool for Transformers
causal language models. It fits a small reservoir readout with block recursive
least squares, then approximates the readout's effect with a static update to
the language-model head. No new layers are used after the merge.

## Install from source or a local wheel

```bash
python -m pip install .
# Or: python -m pip install ./rclora-0.1.0-py3-none-any.whl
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
- The saved model has no extra inference layers. No wall-clock speedup,
  quality improvement or inference-equivalent training memory is claimed.
  Adaptation uses FP32 working buffers, including an FP32 LM head and logits;
  calibration holds a hidden-width-squared Gram matrix. Large models can OOM.
- Untied, unquantized, single-device models with ordinary linear head logits
  only. Quantized, sharded and tied checkpoints are intentionally rejected.

## Tests

```bash
python -m pip install ".[test]"
python -m pytest -q
```

The offline tests use tiny randomly initialized GPT-2 and Llama models.
They validate install/merge behavior, not real-model quality or throughput.
