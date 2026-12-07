# Optimized PyTorch CPU benchmark

GPT-2 Small, FP32, AMD EPYC 9V74, seven CPU threads, rank 32.
Same model, training/calibration data, and three seeds as the [baseline pilot](README.md).
Loading and checkpoint export are excluded. Reported end-to-end times use
the median of the three measured per-run adaptation-plus-merge totals.

| Backend | Adaptation | Merge | End-to-end |
| :-- | --: | --: | --: |
| v0.1.0 reference | 5.567 s | 3.790 s | 9.276 s |
| Optimized PyTorch | 5.292 s | 2.744 s | 8.035 s |

[Raw timings](torch-speed.json) are the reference and optimized PyTorch
rows extracted from the original v0.2.0 runs. The optimized PyTorch path
is unchanged in v0.3.0. Reproduce with the data from the baseline pilot
and the pinned reference source:

```bash
curl -fL https://raw.githubusercontent.com/Summer110622/RCLoRA/e642c985239b54764c08de0b3e8034cc0cf69f50/src/rclora/core.py -o rclora_v010_core.py
OMP_WAIT_POLICY=PASSIVE HF_HUB_OFFLINE=1 python torch_speed.py --model gpt2 --data data \
  --original-core rclora_v010_core.py --output rerun-torch-speed.json
```
