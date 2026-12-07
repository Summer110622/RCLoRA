"""Compare published 0.1.0, optimized PyTorch and native RC on one host."""
import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rclora import RCLoRA, RCLoRAConfig
from rclora.core import _Reservoir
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
    path = Path(args.native).resolve()
    fft = _Reservoir(768, 32, 0, "cpu")
    native = _Reservoir(768, 32, 0, "cpu", path)
    kernels = []
    for t in (64, 512, 4096):
        h = torch.randn(1, t, 768)
        mask = torch.ones(1, t, dtype=torch.bool)
        u = h @ fft.win
        a = fft(h, mask)
        b = native(h, mask)
        fastest = []
        for fn in (lambda: fft(h, mask), lambda: native(h, mask)):
            for _ in range(10):
                fn()
            runs = []
            for _ in range(71):
                start = time.perf_counter_ns()
                fn()
                runs.append(time.perf_counter_ns() - start)
            fastest.append(statistics.median(runs) / 1e3)
        kernels.append({"tokens": t, "fft_us": fastest[0], "cpp_us": fastest[1],
                        "max_feature_diff": float((a-b).abs().max())})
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
    out = {"kernel": kernels, "threads": args.threads, "runs": []}
    cases = ("published", "torch-fast", "cpp-fast")
    for seed in args.seeds:
        for name in (cases[seed % 3:] + cases[:seed % 3]):
            m.lm_head.weight.copy_(original)
            kw = dict(rank=32, eta=.3, ridge=.1, max_kl=.16, anchor_interval=8, seed=seed)
            if name == "published":
                adapter = old.RCLoRA(m, old.RCLoRAConfig(**kw))
            else:
                adapter = RCLoRA(m, RCLoRAConfig(**kw, native_library=path if name=="cpp-fast" else None))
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
    p.add_argument("--native", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0,1,2])
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--output", default="native-speed.json")
    run(p.parse_args())
