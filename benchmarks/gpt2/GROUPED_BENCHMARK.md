# Grouped PyTorch CPU benchmark

Pretrained GPT-2 Small, FP32, AMD EPYC 9V74, 7 threads, rank 32, 1,512 training targets. Same GPT-2 weights, texts, and splits as the baseline pilot. The order alternated across seeds; timing excludes model load, standalone quality evaluation, and checkpoint export.

| Path | Adaptation | Merge | End-to-end |
| :-- | --: | --: | --: |
| v0.3.0 | 5.670 s | 2.797 s | 8.550 s |
| v0.4.0 with forward_batch=4 | 4.245 s | 2.252 s | 6.538 s |

Three-seed medians, taken separately. End-to-end time fell **23.5%**. The maximum absolute paired difference in held-out Austen NLL was 2.44e-05; both paths had zero rollbacks in this run.

The optimized configuration groups frozen forwards and caches small anchor sets. It preserves original RLS update boundaries but can incur floating-point differences. It trades bounded extra logits storage for faster grouped compute. Inference graphs are unchanged.

See [raw results](grouped-speed.json). Reproduce with [the data preparation steps](README.md), the v0.3.0 core, and the new runner:

```bash
curl -fL https://raw.githubusercontent.com/Summer110622/RCLoRA/14bc0c41e7fe4e3b1d67f088d083835faba91619/src/rclora/core.py -o rclora_v030_core.py
OMP_WAIT_POLICY=PASSIVE HF_HUB_OFFLINE=1 python grouped_speed.py --model gpt2 --data data --original-core rclora_v030_core.py
```
