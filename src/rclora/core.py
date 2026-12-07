from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch import nn
from transformers import PreTrainedModel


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
    forward_batch: int = 1

    def __post_init__(self):
        if not isinstance(self.forward_batch, int) or isinstance(self.forward_batch, bool):
            raise ValueError("forward_batch must be a positive integer")
        vals = (self.alpha, self.eta, self.kl_weight, self.forgetting,
                self.ridge, self.merge_ridge)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("Hyperparameters must be finite")
        if (self.rank < 2 or self.rank % 2 or self.alpha <= 0 or self.eta <= 0
                or self.kl_weight < 0 or not 0 < self.forgetting <= 1
                or min(self.ridge, self.merge_ridge) <= 0
                or min(self.block_size, self.anchor_interval, self.forward_batch) < 1):
            raise ValueError("Invalid RCLoRA configuration")
        if self.max_kl is not None and (not math.isfinite(self.max_kl) or self.max_kl < 0):
            raise ValueError("max_kl must be finite and >= 0")


class _Reservoir:
    def __init__(self, d, rank, seed, device):
        gen = torch.Generator().manual_seed(seed)
        self.win = torch.linalg.qr(torch.randn(d, rank // 2, generator=gen))[0].to(device)
        self.mix = torch.linalg.qr(torch.randn(rank, rank, generator=gen))[0].to(device)
        self.decay = torch.logspace(math.log10(.50), math.log10(.995), rank // 2, device=device)
        self.freq = torch.linspace(0, math.pi, rank // 2, device=device)
        self._fft_signature, self._kernel_fft = None, None

    def __call__(self, h, mask):
        steps = h.shape[1]
        nfft = 1 << (2 * steps - 2).bit_length()
        u = (h @ self.win) * mask[..., None]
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
        self.res = _Reservoir(d, rank, self.cfg.seed, self.device)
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

    def _head_forward(self, ids, mask):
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
        return collected[0][0], out.logits

    def _targets(self, batch, ids, mask):
        labels = batch.get("labels", ids).to(self.device)
        if labels.shape != ids.shape or labels.dtype != torch.long:
            raise ValueError("labels must match input_ids shape and int64 dtype")
        y = labels[:, 1:]
        valid = mask[:, 1:] & mask[:, :-1] & (y != -100)
        y = y[valid]
        if ((y < 0) | (y >= self.head.out_features)).any():
            raise ValueError("Invalid target vocabulary ID")
        return valid, y

    def _batch(self, batch, shifted, row_counts=None):
        ids, mask = self._inputs(batch)
        h, logits = self._head_forward(ids, mask)
        h = h.float()
        features = self.res(h, mask)
        if not shifted:
            return h[mask], features[mask], logits[mask].float()
        valid, y = self._targets(batch, ids, mask)
        outputs = features[:, :-1][valid], logits[:, :-1][valid].float(), y
        if row_counts is None:
            return outputs
        counts = [int(rows.sum()) for rows in valid.split(row_counts)]
        return tuple(zip(*(part.split(counts) for part in outputs)))

    def _fit_groups(self, batches):
        vocab = self.head.out_features
        if not self._calibration_candidate or self.cfg.forward_batch == 1:
            for batch in batches:
                yield batch, None
            return
        # Limit estimated FP32 logits per group to 48 MiB; individual
        # caller-provided batches keep their original behavior.
        group, width, tokens = [], None, 0

        def combine():
            if len(group) == 1:
                return group[0], None
            counts = [item["input_ids"].shape[0] for item in group]
            return {k: torch.cat([item[k] for item in group]) for k in group[0]}, counts

        for batch in batches:
            ids, mask = self._inputs(batch)
            item = {"input_ids": ids, "attention_mask": mask}
            y = batch["labels"].to(self.device) if "labels" in batch else ids
            if y.shape != ids.shape or y.dtype != torch.long:
                raise ValueError("labels must match input_ids shape and int64 dtype")
            item["labels"] = y
            if group and (ids.shape[1] != width
                          or 4 * (tokens + ids.numel()) * vocab > 48 * 1024**2):
                yield combine()
                group, tokens = [], 0
            group.append(item)
            width = ids.shape[1]
            tokens += ids.numel()
            if len(group) >= self.cfg.forward_batch:
                yield combine()
                group, tokens = [], 0
        if group:
            yield combine()

    def _fit_features(self, batches):
        for batch, counts in self._fit_groups(batches):
            if counts is None:
                yield self._batch(batch, shifted=True)
            else:
                yield from self._batch(batch, shifted=True, row_counts=counts)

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
    def _kl(self, anchors, w, candidate=None, *, cached=None):
        total, n = 0.0, 0
        records = cached if cached is not None else (self._batch(batch, shifted=False) for batch in anchors)
        for h, r, base in records:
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
        cache = None
        cache_anchors = self.cfg.max_kl is not None and self._fast and 4 * self.head.out_features * sum(
            batch["input_ids"].numel() for batch in anchors
        ) <= 32 * 1024**2

        def checkpoint():
            nonlocal snapshot, pending, rollbacks, last_kl, cache
            if self.cfg.max_kl is not None:
                if cache is None and cache_anchors:
                    cache = tuple(self._batch(b, shifted=False) for b in anchors)
                last_kl = self._kl(anchors, w, cached=cache)
                if not math.isfinite(last_kl) or last_kl > self.cfg.max_kl:
                    self.a, self.p, self._accepted = snapshot
                    rollbacks += 1
                else:
                    snapshot = self.a, self.p, self._accepted
            pending = 0

        try:
            for r, base, labels in self._fit_features(batches):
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

    def _validation_nll(self, validation, candidate):
        base_sum = merged_sum = 0.0
        n = 0
        for batch in validation:
            ids, mask = self._inputs(batch)
            valid, targets = self._targets(batch, ids, mask)
            if not targets.numel():
                continue
            h, base = self._head_forward(ids, mask)
            merged = nn.functional.linear(h[:, :-1][valid], candidate, self.head.bias)
            base = base[:, :-1][valid]
            for logits in (base, merged):
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("Non-finite validation logits")
            base_sum += float(nn.functional.cross_entropy(
                base.float(), targets, reduction="sum"))
            merged_sum += float(nn.functional.cross_entropy(
                merged.float(), targets, reduction="sum"))
            n += targets.numel()
        if not n:
            raise ValueError("Validation set has no valid next-token labels")
        return base_sum / n, merged_sum / n, n

    @torch.no_grad()
    def merge(self, calibration, *, anchors=None, validation=None, max_nll_increase=None):
        """Fit a static head, optionally requiring a separate labeled loss check."""
        if (validation is None) != (max_nll_increase is None):
            raise ValueError("Provide validation and max_nll_increase together")
        if max_nll_increase is not None and (
            not math.isfinite(max_nll_increase) or max_nll_increase < 0
        ):
            raise ValueError("max_nll_increase must be finite and >= 0")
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
        # Keep the original reduction order for ridge calibration. Grouping
        # changes round-off in the Gram system and can move the anchor KL
        # across its threshold. It could also combine full-vocab forwards
        # before the headless shortcut has been validated.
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
        metrics = {"calibration_tokens": n, "calibration_relative_hidden_rmse": rel,
                   "merged_anchor_kl": kl}
        if validation is not None:
            base_nll, candidate_nll, count = self._validation_nll(validation, candidate)
            increase = candidate_nll - base_nll
            if not math.isfinite(increase):
                raise FloatingPointError("Non-finite validation loss")
            if increase > max_nll_increase:
                raise ValueError(
                    f"Merged validation NLL increase {increase:.6g} exceeds {max_nll_increase}")
            metrics.update(validation_tokens=count, base_validation_nll=base_nll,
                           merged_validation_nll=candidate_nll)
        self.head.weight.copy_(candidate)
        self._merged = True
        return metrics

    def save_pretrained(self, directory: str | Path, *, tokenizer=None):
        if not self._merged:
            raise RuntimeError("Merge before export")
        self.model.save_pretrained(directory, safe_serialization=True)
        if tokenizer is not None:
            tokenizer.save_pretrained(directory)
