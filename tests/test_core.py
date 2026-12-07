import pytest
import torch
from transformers import AutoModelForCausalLM, GPT2Config, LlamaConfig
from rclora import RCLoRA, RCLoRAConfig
from rclora.core import _Reservoir, _rls

torch.set_num_threads(1)


def make_model(kind="gpt2", tied=False):
    torch.manual_seed(0)
    if kind == "llama":
        cfg = LlamaConfig(vocab_size=48, hidden_size=24, intermediate_size=48,
                          num_attention_heads=4, num_key_value_heads=2,
                          num_hidden_layers=1, tie_word_embeddings=tied)
    else:
        cfg = GPT2Config(vocab_size=48, n_embd=24, n_head=4, n_layer=1,
                         n_positions=64, tie_word_embeddings=tied)
    return AutoModelForCausalLM.from_config(cfg).eval()


def batch(seed=1):
    return {"input_ids": torch.randint(3, 48, (2, 10),
                                       generator=torch.Generator().manual_seed(seed))}


def test_fft_matches_recurrence_and_causality():
    r = _Reservoir(8, 8, 8, torch.device("cpu"))
    x = torch.randn(2, 17, 8)
    m = torch.ones(2, 17, dtype=torch.bool)
    states = torch.zeros(2, 4, dtype=torch.complex64)
    factor = torch.polar(r.decay, r.freq)
    seq = []
    for u in (x @ r.win).unbind(1):
        states = states * factor + u * (1 - r.decay.square()).sqrt()
        seq.append((torch.cat([states.real, states.imag], -1) @ r.mix).tanh())
    torch.testing.assert_close(r(x, m), torch.stack(seq, 1))
    torch.testing.assert_close(r(x, m)[:, :5], r(x[:, :5], m[:, :5]))


def test_rls_matches_weighted_ridge():
    torch.manual_seed(1)
    w = torch.zeros(5, 3)
    p = torch.eye(5) * 2
    xs = [torch.randn(4, 5), torch.randn(6, 5)]
    ys = [torch.randn(4, 3), torch.randn(6, 3)]
    beta = .9
    for x, y in zip(xs, ys):
        w, p = _rls(x, y - x @ w, w, p, beta)
    g = beta**2 * torch.eye(5) * .5 + beta * xs[0].T @ xs[0] + xs[1].T @ xs[1]
    torch.testing.assert_close(w, torch.linalg.solve(g, beta * xs[0].T @ ys[0] + xs[1].T @ ys[1]))
    torch.testing.assert_close(p, torch.linalg.inv(g))


@pytest.mark.parametrize("kind", ["gpt2", "llama"])
def test_fit_merge_hf_round_trip(kind, tmp_path):
    model = make_model(kind)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    m = RCLoRA(model, RCLoRAConfig(rank=8, eta=.3, max_kl=.2))
    train = batch()
    train["attention_mask"] = torch.ones_like(train["input_ids"])
    train["attention_mask"][0, -2:] = 0
    train["labels"] = train["input_ids"].clone()
    train["labels"][1, :3] = -100
    stats = m.fit([train], anchors=[batch(2)])
    assert stats["tokens"] == 14 and stats["accepted_updates"] == 1
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    out = m.merge([batch(3), batch(4)], anchors=[batch(2)])
    assert out["calibration_tokens"] == 40
    assert out["merged_anchor_kl"] <= .2
    changed = [k for k, v in model.state_dict().items() if not torch.equal(before[k], v)]
    assert changed == ["lm_head.weight"]
    assert all(p.grad is None for p in model.parameters())
    m.save_pretrained(tmp_path)
    reload = AutoModelForCausalLM.from_pretrained(tmp_path).eval()
    x = batch(5)["input_ids"]
    with torch.no_grad():
        torch.testing.assert_close(model(x).logits, reload(x).logits)
        assert reload.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=2,
                               pad_token_id=0).shape[1] == 12


def test_drift_rolls_back_both_matrices():
    m = RCLoRA(make_model(), RCLoRAConfig(rank=8, eta=4, max_kl=0))
    a, p = m.a.clone(), m.p.clone()
    stats = m.fit([batch()], anchors=[batch(2)])
    assert stats["rollbacks"] == 1 and stats["accepted_updates"] == 0
    torch.testing.assert_close(a, m.a)
    torch.testing.assert_close(p, m.p)
    with pytest.raises(RuntimeError, match="No accepted"):
        m.merge([batch(3)], anchors=[batch(2)])


def test_merged_gate_rejects_without_mutation(monkeypatch):
    m = RCLoRA(make_model(), RCLoRAConfig(rank=8, max_kl=1))
    m.fit([batch()], anchors=[batch(2)])
    original = m.head.weight.clone()
    monkeypatch.setattr(m, "_kl", lambda *_: 2.0)
    with pytest.raises(ValueError, match="exceeds"):
        m.merge([batch(3)], anchors=[batch(2)])
    torch.testing.assert_close(original, m.head.weight)


def test_tied_and_left_padding_rejected():
    with pytest.raises(ValueError, match="Tied"):
        RCLoRA(make_model(tied=True))
    m = RCLoRA(make_model(), RCLoRAConfig(rank=8))
    data = batch()
    data["attention_mask"] = torch.ones_like(data["input_ids"])
    data["attention_mask"][:, 0] = 0
    with pytest.raises(ValueError, match="right-padded"):
        m.fit([data])


@pytest.mark.parametrize("steps", [1, 64, 1024])
def test_cpp_rc_matches_fft(steps, tmp_path):
    import shutil
    import subprocess
    import sys
    if not sys.platform.startswith("linux") or not shutil.which("c++"):
        pytest.skip("optional Linux C++ compiler unavailable")
    output = tmp_path / "librc.so"
    subprocess.run([sys.executable, "-m", "rclora.build_native",
                    "--output", str(output)], check=True)
    base = _Reservoir(16, 32, 5, "cpu")
    native = _Reservoir(16, 32, 5, "cpu", output)
    h = torch.randn(3, steps, 16, generator=torch.Generator().manual_seed(918))
    m = torch.arange(steps)[None] < torch.tensor([steps, max(1, steps//2), 1])[:, None]
    a, b = base(h, m), native(h, m)
    # The FFT forms angles as t*phase in FP32; exact bit equality is not expected.
    torch.testing.assert_close(a, b, atol=3e-5, rtol=1e-5)
    u = ((h @ base.win) * m[..., None]).double()
    rate = base.decay.double()
    pole = torch.polar(rate, base.freq.double())
    state = torch.zeros(3, 16, dtype=torch.complex128)
    seq = []
    for frame in u.unbind(1):
        state = pole * state + (1 - rate.square()).sqrt() * frame
        seq.append(torch.cat((state.real, state.imag), -1))
    oracle = (torch.stack(seq, 1) @ base.mix.double()).tanh().float()
    torch.testing.assert_close(oracle, b, atol=2e-5, rtol=1e-5)
    torch.testing.assert_close(b[:, :1], native(h[:, :1], m[:, :1]))


@pytest.mark.parametrize("kind", ["gpt2", "llama"])
def test_fast_calibration_matches_standard(kind):
    slow = RCLoRA(make_model(kind), RCLoRAConfig(rank=8, fast_cpu=False))
    fast = RCLoRA(make_model(kind), RCLoRAConfig(rank=8))
    for adapter in (fast, slow):
        adapter.fit([batch()])
        adapter.merge([batch(4), batch(5)])
    assert fast._calibration_shortcut is True
    torch.testing.assert_close(slow.head.weight, fast.head.weight, atol=1e-7, rtol=1e-6)
