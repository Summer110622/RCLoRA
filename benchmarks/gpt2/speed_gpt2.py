"""Matched-token CPU timing: GPT-2 attention LoRA vs RCLoRA, plus decode."""
import argparse
import json
import math
import statistics as st
import time
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from rclora import RCLoRA, RCLoRAConfig
from verify_gpt2 import blocks, book, measure


class AttentionLoRA(nn.Module):
    def __init__(self, base, r):
        super().__init__()
        self.base = base
        d, out = base.weight.shape
        self.a = nn.Parameter(torch.empty(d, r))
        self.b = nn.Parameter(torch.zeros(r, out))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.a) @ self.b


def main(args):
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    a = book(Path(args.data) / "austen.txt", tok)
    d = book(Path(args.data) / "dickens.txt", tok)
    train = blocks(a, 10000, 24)
    cal = blocks(a, 20000, 24)
    anchors = blocks(d, 10000, 2)
    tests = {"austen": blocks(a, 35000, 12), "dickens": blocks(d, 35000, 12)}
    def get(path):
        return AutoModelForCausalLM.from_pretrained(path, local_files_only=True).eval()
    def run_lora(seed):
        m = get(args.model)
        m.requires_grad_(False)
        torch.manual_seed(seed)
        for block in m.transformer.h:
            block.attn.c_attn = AttentionLoRA(block.attn.c_attn, 32)
        params = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.0)
        start = time.perf_counter()
        for b in train:
            opt.zero_grad(set_to_none=True)
            z = m(**b, use_cache=False).logits
            loss = F.cross_entropy(z[:, :-1].reshape(-1, z.shape[-1]), b["input_ids"][:, 1:].reshape(-1))
            loss.backward()
            opt.step()
        seconds = time.perf_counter() - start
        with torch.no_grad():
            nll = {name: measure(m, test)["nll"] for name, test in tests.items()}
        return {"seed": seed, "fit_seconds": seconds, "nll": nll, "params": sum(p.numel() for p in params)}
    @torch.no_grad()
    def run_rc(seed):
        m = get(args.model)
        m.config.tie_word_embeddings = False
        m.lm_head.weight = nn.Parameter(m.lm_head.weight.detach().clone(), requires_grad=False)
        rc = RCLoRA(m, RCLoRAConfig(rank=32, eta=.3, ridge=.1, max_kl=.16, anchor_interval=8, seed=seed))
        start = time.perf_counter()
        rc.fit(train, anchors=anchors)
        elapsed = time.perf_counter() - start
        start = time.perf_counter()
        rc.merge(cal, anchors=anchors)
        merge = time.perf_counter() - start
        return {"seed": seed, "fit_seconds": elapsed, "merge_seconds": merge,
                "params": rc.a.numel()}
    out = {"threads": args.threads, "train_targets": 24 * 63,
           "training_iters": 24, "rank": 32, "lora": [], "rclora": []}
    # Alternate ordering across repetitions. Excludes checkpoint loading and export.
    for seed in args.seeds:
        for key in (("lora", "rclora") if seed % 2 == 0 else ("rclora", "lora")):
            result = (run_lora if key == "lora" else run_rc)(seed)
            out[key].append(result)
            print(key, result, flush=True)
            Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    original, merged = get(args.model), get(args.merged)
    cases = {"base": original, "merged": merged}
    prompts = tests["austen"][:3]
    def generate(m, b, n):
        m.generate(**b, attention_mask=torch.ones_like(b["input_ids"]), max_new_tokens=n,
                   min_new_tokens=n, do_sample=False, pad_token_id=tok.eos_token_id)
    for m in cases.values():
        generate(m, prompts[0], 4)
    timings = {k: [] for k in cases}
    for rep in range(9):
        for k in (("base", "merged") if rep % 2 == 0 else ("merged", "base")):
            start = time.perf_counter()
            generate(cases[k], prompts[rep % 3], 24)
            timings[k].append(time.perf_counter() - start)
    for k, v in timings.items():
        print(k, "decode 24/median sec, incl prefill:", 24 / st.median(v), flush=True)
    out["generation"] = {k: {"tok_s": 24 / st.median(v), "seconds": v} for k, v in timings.items()}
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--data", default="data")
    p.add_argument("--merged", default="/tmp/rclora-gpt2-merged")
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--seeds", nargs="+", type=int, default=[0,1,2])
    p.add_argument("--output", default="gpt2-speed.json")
    main(p.parse_args())
