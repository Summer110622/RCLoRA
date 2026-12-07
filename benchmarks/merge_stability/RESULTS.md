# v0.4.1 paired calibration audit

Settings: AMD EPYC 9V74, 7 intra-op threads, CPU FP32, PyTorch 2.9.1,
Transformers 5.5.4, rank 32, both arms `forward_batch=4`.
Model/data hashes and per-seed timings are in the raw JSON.
See [reproduction steps](REPRO.md).

| Model | Median fit + merge (v0.4.0 → v0.4.1) | Completed | Timed pairs |
|---|---:|---:|---:|
| GPT-2 | 3.04 s → 3.08 s | 20/20 → 20/20 | 20 |
| SmolLM2-135M | 3.23 s → 3.66 s | 18/20 → 19/20 | 18 |

Timing excludes load, holdout evaluation and export; medians use only the
pairs that completed on both versions. This is adaptation and merge time,
not generation throughput.

- SmolLM2 rejected cases: v0.4.0: seed 4 (KL 0.16416), seed 15 (KL 0.23559); v0.4.1: seed 15 (KL 0.23484).
  Rejected merges did not modify the input head.
- SmolLM2 seed 4 passed at KL 0.15765, down from
  0.16416. The threshold remained 0.16. Its NLL
  was 3.7078 on Austen and 3.5203 on Dickens, versus the original
  model's 3.4058 and 3.2308.
  Passing the KL gate is not evidence of better language modeling.
- Mean SmolLM2 NLL for mutual successes (Austen/Dickens): original
  3.40583/3.23079;
  v0.4.0 3.53873/3.35896;
  v0.4.1 3.54010/3.35789.
- Each v0.4.1 saved model reloaded through standard Transformers with
  max absolute logit error 0 on one checked input, then generated 8 tokens.
- These small CPU experiments do not establish model quality, a GPU speedup,
  or broad compatibility. No changes to embedding or inference architecture
  beyond untying and replacing the LM head for the experiment.

## Optional validation gate spot check

On a separate 504-target validation split, a zero-increase tolerance
rejected SmolLM2 seed 4 (+0.32638 nats/token) and GPT-2 seed 0 (+0.02075)
before writing their head weights, even though their KL passed. SmolLM2
seed 15 still failed KL. GPT-2 seed 4 passed both gates; validation NLL
went from 4.57193 to 4.56321. These four targeted cases verify the guard,
not its general acceptance rate or a systematic quality improvement.
The 40-pair speed audit did not include validation overhead.
