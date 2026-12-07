# Native CPU pilot

GPT-2 Small, FP32, AMD EPYC 9V74, seven CPU threads, rank 32. Same data and seeds as the baseline pilot. Training and calibration cost excludes model loading and export.

| Back end | Adaptation | Merge | End-to-end |
|:--|--:|--:|--:|
| published | 5.567 s | 3.790 s | 9.276 s |
| torch-fast | 5.292 s | 2.744 s | 8.035 s |
| cpp-fast | 5.412 s | 2.740 s | 8.152 s |

Medians over three seeds; total medians are taken before rounding. Maximum paired C++ vs published merged Austen NLL difference: 5.8e-06.

| Reservoir sequence length | Cached FFT | C++ recurrence | Speedup | Max feature difference |
|--:|--:|--:|--:|--:|
| 64 | 361.7 μs | 254.3 μs | 1.42× | 8.9e-07 |
| 512 | 669.5 μs | 438.0 μs | 1.53× | 9.1e-06 |
| 4096 | 2983.4 μs | 1610.5 μs | 1.85× | 1.5e-05 |

Reservoir timings use batch 1, width 768, rank 32, and include projection and mixing. Median of 71 repetitions per backend, after 10 warmups. Native accelerated the reservoir but was not faster than optimized PyTorch end-to-end in this run. The merged runtime does not run either reservoir implementation.

Reproduce with `native_speed.py`; pass the original v0.1.0 `core.py` as `--original-core`, the new compiled shared library as `--native`, and the same GPT-2 and text paths as the original pilot. Raw measurements are in `native-speed.json`.
