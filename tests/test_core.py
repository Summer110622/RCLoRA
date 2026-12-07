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


@pytest.mark.parametrize("kind", ["gpt2", "llama"])
def test_fast_calibration_matches_standard(kind):
    slow = RCLoRA(make_model(kind), RCLoRAConfig(rank=8, fast_cpu=False))
    fast = RCLoRA(make_model(kind), RCLoRAConfig(rank=8))
    for adapter in (fast, slow):
        adapter.fit([batch()])
        adapter.merge([batch(4), batch(5)])
    assert fast._calibration_shortcut is True
    torch.testing.assert_close(slow.head.weight, fast.head.weight, atol=1e-7, rtol=1e-6)


def test_forward_groups_preserve_padding_update_boundaries_and_drift():
    train = [batch(9), batch(10), batch(11), batch(12)]
    train[1]["attention_mask"] = torch.ones_like(train[1]["input_ids"])
    train[1]["attention_mask"][:, -2:] = 0
    train[2]["labels"] = train[2]["input_ids"].clone()
    train[2]["labels"][0, 1:4] = -100
    train[3]["input_ids"] = train[3]["input_ids"][:, :7]
    anchors = [batch(7), batch(8)]
    m1 = RCLoRA(make_model(), RCLoRAConfig(rank=8, block_size=5, max_kl=.16))
    m2 = RCLoRA(make_model(), RCLoRAConfig(rank=8, block_size=5, max_kl=.16, forward_batch=4))
    fs = [m.fit(train, anchors=anchors) for m in (m1, m2)]
    for k in ("tokens", "updates", "rollbacks", "accepted_updates"):
        assert fs[0][k] == fs[1][k]
    torch.testing.assert_close(m1.a, m2.a, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(m1.p, m2.p, atol=1e-5, rtol=1e-5)
    for m in (m1, m2):
        m.merge(train, anchors=anchors)
    torch.testing.assert_close(m1.head.weight, m2.head.weight, atol=4e-6, rtol=1e-5)


def test_anchor_cache_reuses_frozen_forward_across_checks(monkeypatch):
    m = RCLoRA(make_model(), RCLoRAConfig(rank=8, block_size=5, max_kl=.16))
    calls = 0
    real = m._batch

    def count(batch, shifted, **kw):
        nonlocal calls
        calls += not shifted
        return real(batch, shifted, **kw)

    monkeypatch.setattr(m, "_batch", count)
    stats = m.fit([batch(1), batch(3)], anchors=[batch(2)])
    assert stats["updates"] > 1 and calls == 1


@pytest.mark.parametrize("shortcut", [None, False])
def test_merge_keeps_calibration_input_batches_separate(monkeypatch, shortcut):
    m = RCLoRA(make_model(), RCLoRAConfig(rank=8, forward_batch=4))
    m.fit([batch(1), batch(2)])
    assert m._calibration_candidate
    m._calibration_shortcut = shortcut
    inputs = [batch(4), batch(5), batch(6)]
    seen = []
    real = m._calibration_batch

    def observe(item):
        seen.append(item)
        return real(item)

    monkeypatch.setattr(m, "_calibration_batch", observe)
    report = m.merge(iter(inputs))
    assert len(seen) == len(inputs)
    assert all(actual is original for actual, original in zip(seen, inputs))
    assert report["calibration_tokens"] == sum(b["input_ids"].numel() for b in inputs)


def test_validation_guard_uses_next_token_masks_and_checks_before_write():
    m = RCLoRA(make_model(), RCLoRAConfig(rank=8, eta=.3))
    m.fit([batch(1)])
    original = m.head.weight.detach().clone()
    val = batch(8)
    val["attention_mask"] = torch.ones_like(val["input_ids"])
    val["attention_mask"][0, -2:] = 0
    val["labels"] = val["input_ids"].clone()
    val["labels"][1, 1:3] = -100
    cal = [batch(2)]
    with pytest.raises(ValueError, match="Provide validation"):
        m.merge(cal, max_nll_increase=0.)
    with pytest.raises(ValueError, match="Validation set has no valid"):
        m.merge(cal, validation=[], max_nll_increase=0.)
    assert torch.equal(m.head.weight, original)
    result = m.merge(cal, validation=iter([val]), max_nll_increase=1.)
    assert result["validation_tokens"] == 14
    logits = m.model(input_ids=val["input_ids"], attention_mask=val["attention_mask"]).logits
    labels = val["labels"][:, 1:].clone()
    labels[val["attention_mask"][:, 1:] == 0] = -100
    expected = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 48), labels.reshape(-1))
    assert result["merged_validation_nll"] == pytest.approx(float(expected.detach()), abs=1e-6)


def test_validation_regression_does_not_touch_head(monkeypatch):
    m = RCLoRA(make_model(), RCLoRAConfig(rank=8, eta=.3))
    m.fit([batch(1)])
    before = m.head.weight.detach().clone()
    monkeypatch.setattr(m, "_validation_nll", lambda *_: (3.0, 3.25, 18))
    with pytest.raises(ValueError, match="validation NLL increase 0.25 exceeds"):
        m.merge([batch(2)], validation=[batch(3)], max_nll_increase=0.)
    assert torch.equal(m.head.weight, before)
    assert not m._merged
