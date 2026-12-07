# Optional C++ CPU reservoir

```bash
python -m pip install .
python -m rclora.build_native --output ./librclora_rc.so
```

The setup above needs a C++17 compiler on Linux. Set `CXX` if its executable
is not named `c++`. The wheel ships the C++ source; it does not run a build
during installation. Only load a local shared library you trust.

```python
cfg = RCLoRAConfig(rank=32, native_library="./librclora_rc.so")
adapter = RCLoRA(model, cfg)
```

The C++ kernel computes a damped complex recurrence, storing the real and
imaginary states in adjacent channel groups. For each pole,
`z[t] = r*exp(i*theta)*z[t-1] + sqrt(1-r*r)*u[t]`. The zero initial state
gives the same causal convolution as the FFT path up to floating-point
rounding. Runtime is linear in sequence length and reservoir channel count.
The recurrence does not call BLAS or require PyTorch headers. Projection,
mixing, RLS and merging still use PyTorch's compiled kernels. CUDA uses
the FFT path; the optional C++ kernel is FP32 CPU only.

The default Python/PyTorch path also avoids redundant vocabulary projection
during ridge calibration on eligible FP32 CPU GPT-2/Llama models, after
checking the first calibration hidden-state batch against the standard
path. `RCLoRAConfig(fast_cpu=False)` disables that shortcut and the CPU
matrix-reordering optimizations; omit `native_library` to use FFT.
