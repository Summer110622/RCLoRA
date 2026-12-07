"""Compare v0.3.0 and grouped frozen forwards on one CPU host."""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rclora import RCLoRA, RCLoRAConfig
from verify_gpt2 import book, blocks, measure


def original_core(path):
    spec = importlib.util.spec_from_file_location("original_rclora", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(17)
    old = original_core(args.original_core)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    m = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).eval()
    m.config.tie_word_embeddings = False
    m.lm_head.weight = torch.nn.Parameter(m.lm_head.weight.detach().clone(), requires_grad=False)
    original = m.lm_head.weight.detach().clone()
    a = book(Path(args.data) / "austen.txt", tok)
    d = book(Path(args.data) / "dickens.txt", tok)
    train = blocks(a, 10000, 24)
    cal = blocks(a, 20000, 24)
    anchors = blocks(d, 10000, 2)
    eval_set = blocks(a, 35000, 12)
    m(**train[0], use_cache=False)
    out = {"threads": args.threads, "runs": []}
    cases = ("v0.3.0", "grouped")
    for seed in args.seeds:
        for name in (cases[seed % 2:] + cases[:seed % 2]):
            m.lm_head.weight.copy_(original)
            kw = dict(rank=32, eta=.3, ridge=.1, max_kl=.16, anchor_interval=8, seed=seed)
            if name == "v0.3.0":
                adapter = old.RCLoRA(m, old.RCLoRAConfig(**kw))
            else:
                adapter = RCLoRA(m, RCLoRAConfig(**kw, forward_batch=4))
            start = time.perf_counter()
            fit = adapter.fit(train, anchors=anchors)
            mid = time.perf_counter()
            merged = adapter.merge(cal, anchors=anchors)
            end = time.perf_counter()
            result = {"backend": name, "seed": seed, "fit": mid-start, "merge": end-mid,
                      "total": end-start, "merged_nll": measure(m, eval_set)["nll"],
                      "anchor_kl": merged["merged_anchor_kl"], "rollbacks": fit["rollbacks"]}
            out["runs"].append(result)
            print(result, flush=True)
            Path(args.output).write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--original-core", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0,1,2])
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--output", default="grouped-speed.json")
    run(p.parse_args())
