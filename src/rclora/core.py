from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
from transformers import PreTrainedModel
from ._native import NativeReservoir


@dataclass(frozen=True)
class RCLoRAConfig:
    rank: int = 32
    alpha: float = 1.0
    eta: float = 0.1
    kl_weight: float = 0.1
    forgetting: float = 1.0
    ridge: float = 0.1
    merge_ridge: float = 0.01
    block_size: int = 64
    anchor_interval: int = 1
    max_kl: float | None = None
    seed: int = 0
    fast_cpu: bool = True
    native_library: str | Path | None = None

    def __post_init__(self):
        vals = (self.alpha, self.eta, self.kl_weight, self.forgetting,
                self.ridge, self.merge_ridge)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("Hyperparameters must be finite")
        if (self.rank < 2 or self.rank % 2 or self.alpha <= 0 or self.eta <= 0
                or self.kl_weight < 0 or not 0 < self.forgetting <= 1
                or min(self.ridge, self.merge_ridge) <= 0
                or min(self.block_size, self.anchor_interval) < 1):
            raise ValueError("Invalid RCLoRA configuration")
        if self.max_kl is not None and (not math.isfinite(self.max_kl) or self.max_kl < 0):
            raise ValueError("max_kl must be finite and >= 0")


class _Reservoir:
    def __init__(self, d, rank, seed, device, native_library=None):
        gen = torch.Generator().manual_seed(seed)
        self.win = torch.linalg.qr(torch.randn(d, rank // 2, generator=gen))[0].to(device)
        self.mix = torch.linalg.qr(torch.randn(rank, rank, generator=gen))[0].to(device)
        self.decay = torch.logspace(math.log10(.50), math.log10(.995), rank // 2, device=device)
        self.freq = torch.linspace(0, math.pi, rank // 2, device=device)
        if native_library is not None and torch.device(device).type != "cpu":
            raise ValueError("The C++ reservoir currently supports CPU only")
        self.native = NativeReservoir(native_library, self.decay, self.freq) if native_library else None
        self._fft_signature, self._kernel_fft = None, None

    def __call__(self, h, mask):
        steps = h.shape[1]
        nfft = 1 << (2 * steps - 2).bit_length()
        u = (h @ self.win) * mask[..., None]
        if self.native is not None:
            return (self.native(u) @ self.mix).tanh()
        signature = (steps, h.dtype)
        if signature != self._fft_signature:
            t = torch.arange(steps, device=h.device, dtype=h.dtype)[:, None]
            envelope = (1 - self.decay.square()).sqrt() * self.decay.pow(t)
            angle = t * self.freq
            kernels = torch.cat([envelope * angle.cos(), envelope * angle.sin()], dim=-1)
            self._kernel_fft = torch.fft.rfft(kernels, n=nfft, dim=0)
            self._fft_signature = signature
        uf = torch.fft.rfft(u, n=nfft, dim=1)
        k_re, k_im = self._kernel_fft.chunk(2, dim=-1)
        conv = torch.fft.irfft(torch.cat((uf * k_re, uf * k_im), dim=-1),
                              n=nfft, dim=1)[:, :steps]
        return (conv @ self.mix).tanh()


def _rls(x, innovation, w, p, beta):
    xp = x @ p
    s = xp @ x.T
    s.diagonal().add_(beta)
    k = torch.linalg.solve((s + s.T) * .5, xp).T
    p = (p - k @ xp) / beta
    return w + k @ innovation, (p + p.T) * .5


class RCLoRA:
    """Adapt a frozen, untied, single-device Transformers causal LM in place on merge.

    Inputs are dicts of right-padded input_ids, optional attention_mask, and
    optional labels (unshifted, with -100 ignored). No optimizer or backward.
    """

    def __init__(self, model: PreTrainedModel, config: RCLoRAConfig | None = None):
        self.model = model
        self.cfg = config or RCLoRAConfig()
        head = model.get_output_embeddings()
        emb = model.get_input_embeddings()
        if type(head) is not nn.Linear or head.weight.dtype not in (
                torch.float32, torch.float16, torch.bfloat16):
            raise ValueError("A standard floating-point torch.nn.Linear LM head is required")
        text_cfg = model.config.get_text_config()
        if (getattr(model.config, "tie_word_embeddings", False)
                or getattr(text_cfg, "tie_word_embeddings", False)
                or (getattr(emb, "weight", None) is not None
                    and emb.weight.data_ptr() == head.weight.data_ptr())):
            raise ValueError("Tied embeddings unsupported: use an untied checkpoint")
        devices = {p.device for p in model.parameters()}
        if (len(devices) != 1 or head.weight.device.type not in ("cpu", "cuda")
                or getattr(model, "is_quantized", False)):
            raise ValueError("Use an unquantized single-device CPU or CUDA model")
        if self.cfg.rank > 2 * head.in_features:
            raise ValueError("rank exceeds twice the hidden width")
        self.head = head
        d, rank = head.in_features, self.cfg.rank
        self.device = head.weight.device
        self.res = _Reservoir(d, rank, self.cfg.seed, self.device, self.cfg.native_library)
        self.a = torch.zeros(rank, d, device=self.device)
        self.p = torch.eye(rank, device=self.device) / self.cfg.ridge
        self._head_version = head.weight._version
        self._merged = False
        self._accepted = 0
        self._fast = self.cfg.fast_cpu and self.device.type == "cpu" and head.weight.dtype == torch.float32
        self._calibration_shortcut = None
        self._calibration_candidate = self._fast and (
            (type(model).__module__, type(model).__name__) in {
                ("transformers.models.gpt2.modeling_gpt2", "GPT2LMHeadModel"),
                ("transformers.models.llama.modeling_llama", "LlamaForCausalLM"),
            }
        )

    def _check(self):
        if self._merged:
            raise RuntimeError("This adapter has already been merged")
        if self.model.training:
            raise ValueError("Call model.eval() before adaptation")
        if (self.model.get_output_embeddings() is not self.head
                or self.head.weight.device != self.device
                or self.head.weight._version != self._head_version):
            raise RuntimeError("Base LM head changed after adapter initialization")

    def _inputs(self, batch):
        ids = batch["input_ids"].to(self.device)
        if ids.ndim != 2 or not ids.numel() or ids.shape[1] < 1 or ids.dtype != torch.long:
            raise ValueError("input_ids must be non-empty int64 [B,T]")
        mask = batch.get("attention_mask", torch.ones_like(ids)).to(self.device)
        if (mask.shape != ids.shape or ((mask != 0) & (mask != 1)).any()
                or ((mask[:, 1:] > mask[:, :-1]).any())):
            raise ValueError("Use a matching binary, right-padded attention_mask")
        return ids, mask.bool()

    def _batch(self, batch, shifted):
        ids, mask = self._inputs(batch)
        collected = []

        def capture(_module, args, output):
            collected.append((args[0], output))

        hook = self.head.register_forward_hook(capture)
        try:
            # A full forward is portable across decoder families and captures
            # the exact head input; do not request all intermediate activations.
            out = self.model(input_ids=ids, attention_mask=mask.long(),
                             use_cache=False, return_dict=True)
        finally:
            hook.remove()
        if len(collected) != 1 or collected[0][0].shape[:2] != ids.shape:
            raise RuntimeError("Model must call the LM head once with [B,T,H]")
        if out.logits.shape[:2] != ids.shape:
            raise RuntimeError("Model did not return per-position causal logits")
        raw_logits = collected[0][1]
        if not torch.equal(out.logits.to(raw_logits.dtype), raw_logits):
            raise ValueError("Models applying extra transformations to head logits are unsupported")
        h = collected[0][0].float()
        features = self.res(h, mask)
        if not shifted:
            return h[mask], features[mask], out.logits[mask].float()
        labels = batch.get("labels", ids).to(self.device)
        if labels.shape != ids.shape or labels.dtype != torch.long:
            raise ValueError("labels must match input_ids shape and int64 dtype")
        y = labels[:, 1:]
        valid = mask[:, 1:] & mask[:, :-1] & (y != -100)
        y = y[valid]
        if ((y < 0) | (y >= self.head.out_features)).any():
            raise ValueError("Invalid target vocabulary ID")
        return features[:, :-1][valid], out.logits[:, :-1][valid].float(), y

    def _calibration_batch(self, batch):
        if not self._calibration_candidate or self._calibration_shortcut is False:
            h, r, _ = self._batch(batch, shifted=False)
            return h, r
        ids, mask = self._inputs(batch)
        backing = self.model.base_model(input_ids=ids, attention_mask=mask.long(),
                                        use_cache=False, return_dict=True)
        hidden = backing.last_hidden_state.float()
        h = hidden[mask]
        if self._calibration_shortcut is None:
            ref_h, ref_r, _ = self._batch(batch, shifted=False)
            self._calibration_shortcut = torch.equal(h, ref_h)
            return ref_h, ref_r
        return h, self.res(hidden, mask)[mask]

    def _correction_logits(self, x, w):
        if self._fast and 2 * x.shape[0] >= 3 * self.a.shape[0]:
            return x @ ((self.cfg.alpha * self.a) @ w.T)
        return (self.cfg.alpha * (x @ self.a)) @ w.T

    @torch.no_grad()
    def _kl(self, anchors, w, candidate=None):
        total, n = 0.0, 0
        for batch in anchors:
            h, r, base = self._batch(batch, shifted=False)
            if candidate is None:
                after = base + (self.cfg.alpha * (r @ self.a)) @ w.T
            else:
                after = nn.functional.linear(h.to(candidate.dtype), candidate, self.head.bias).float()
            # Clamp only final aggregate against negative round-off.
            lp = base.log_softmax(-1)
            total += float((lp.exp() * (lp - after.log_softmax(-1))).sum())
            n += len(base)
        if not n:
            raise ValueError("Anchor set has no valid tokens")
        return max(total / n, 0.0)

    @torch.no_grad()
    def fit(self, batches, *, anchors=None):
        self._check()
        anchors = tuple(anchors) if anchors is not None else ()
        if self.cfg.max_kl is not None and not anchors:
            raise ValueError("Provide anchors when max_kl is configured")
        w = self.head.weight.detach().float()
        norm = w.norm(dim=1).clamp_min(1e-8)
        snapshot = self.a, self.p, self._accepted
        updates, tokens, rollbacks, pending = 0, 0, 0, 0
        last_kl = None

        def checkpoint():
            nonlocal snapshot, pending, rollbacks, last_kl
            if self.cfg.max_kl is not None:
                last_kl = self._kl(anchors, w)
                if not math.isfinite(last_kl) or last_kl > self.cfg.max_kl:
                    self.a, self.p, self._accepted = snapshot
                    rollbacks += 1
                else:
                    snapshot = self.a, self.p, self._accepted
            pending = 0

        try:
            for batch in batches:
                r, base, labels = self._batch(batch, shifted=True)
                for start in range(0, len(labels), self.cfg.block_size):
                    sl = slice(start, start + self.cfg.block_size)
                    x, b, y = r[sl], base[sl], labels[sl]
                    p_base = b.softmax(dim=-1)
                    p = (b + self._correction_logits(x, w)).softmax(dim=-1)
                    projected = w[y] / norm[y, None] - (
                        ((1 + self.cfg.kl_weight) * p - self.cfg.kl_weight * p_base) / norm
                    ) @ w
                    new_a, new_p = _rls(
                        x, projected * (self.cfg.eta / self.cfg.alpha),
                        self.a, self.p, self.cfg.forgetting,
                    )
                    if not torch.isfinite(new_a).all() or not torch.isfinite(new_p).all():
                        raise FloatingPointError("Non-finite RLS update; try a larger ridge")
                    self.a, self.p = new_a, new_p
                    self._accepted += 1
                    updates += 1
                    pending += 1
                    tokens += len(y)
                    if pending == self.cfg.anchor_interval and self.cfg.max_kl is not None:
                        checkpoint()
            if pending:
                checkpoint()
            if not tokens:
                raise ValueError("No valid next-token labels")
        except Exception:
            self.a, self.p, self._accepted = snapshot
            raise
        return {"tokens": tokens, "updates": updates, "rollbacks": rollbacks,
                "accepted_updates": self._accepted, "last_candidate_kl": last_kl}

    @torch.no_grad()
    def merge(self, calibration, *, anchors=None):
        """Fit a static head correction; return diagnostics, then discard this adapter."""
        self._check()
        if not self._accepted:
            raise RuntimeError("No accepted training updates to merge")
        anchors = tuple(anchors) if anchors is not None else ()
        if self.cfg.max_kl is not None and not anchors:
            raise ValueError("Provide anchors to verify the merged head")
        d, rank = self.head.in_features, self.cfg.rank
        gram = torch.zeros((d, d), device=self.device)
        cross = torch.zeros((d, rank), device=self.device)
        rr = torch.zeros((rank, rank), device=self.device)
        n = 0
        for batch in calibration:
            h, r = self._calibration_batch(batch)
            gram.addmm_(h.T, h)
            cross.addmm_(h.T, r)
            rr.addmm_(r.T, r)
            n += len(h)
        if not n:
            raise ValueError("Calibration set has no valid tokens")
        system = gram.clone()
        system.diagonal().add_(self.cfg.merge_ridge)
        c = torch.linalg.solve(system, cross)
        a = self.cfg.alpha * self.a
        err = rr - c.T @ cross - cross.T @ c + c.T @ gram @ c
        total = (a * (rr @ a)).sum()
        residual = (a * (err @ a)).sum().clamp_min(0)
        rel = float((residual / total.clamp_min(1e-16)).sqrt())
        # H @ C @ A = H @ M; form W @ A.T @ C.T without dense M.
        original = self.head.weight.detach()
        candidate = torch.empty_like(original)
        rows = 8192 if self._fast else 1024
        for start in range(0, len(original), rows):
            sl = slice(start, start + rows)
            w = original[sl].float()
            if self._fast:
                candidate[sl].copy_(w).addmm_(w @ a.T, c.T)
            else:
                candidate[sl] = w + (w @ a.T) @ c.T
        if not torch.isfinite(candidate).all() or not math.isfinite(rel):
            raise FloatingPointError("Non-finite merged weights")
        kl = self._kl(anchors, None, candidate) if anchors else None
        if kl is not None and self.cfg.max_kl is not None:
            if not math.isfinite(kl) or kl > self.cfg.max_kl:
                raise ValueError(f"Merged anchor KL {kl:.6g} exceeds {self.cfg.max_kl}")
        self.head.weight.copy_(candidate)
        self._merged = True
        return {"calibration_tokens": n, "calibration_relative_hidden_rmse": rel,
                "merged_anchor_kl": kl}

    def save_pretrained(self, directory: str | Path, *, tokenizer=None):
        if not self._merged:
            raise RuntimeError("Merge before export")
        self.model.save_pretrained(directory, safe_serialization=True)
        if tokenizer is not None:
            tokenizer.save_pretrained(directory)
