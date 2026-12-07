import argparse
import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from rclora import RCLoRA, RCLoRAConfig


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def book(path, tok):
    raw = path.read_text(encoding="utf-8-sig")
    start = list(re.finditer(r"^\*\*\* START OF .*?\*\*\*\s*$", raw, re.M))
    end = list(re.finditer(r"^\*\*\* END OF .*?\*\*\*\s*$", raw, re.M))
    if start and end:
        raw = raw[start[0].end():end[-1].start()]
    return tok(raw, return_tensors="pt", verbose=False).input_ids[0]


def blocks(ids, offset, count, width=64):
    pieces = ids[offset:offset + count * width].split(width)
    assert len(pieces) == count and all(len(p) == width for p in pieces)
    return [{"input_ids": piece[None]} for piece in pieces]


def measure(model, batches, adapter=None):
    losses, hits, n = [], 0, 0
    for batch in batches:
        if adapter is None:
            z = model(**batch, use_cache=False).logits[0, :-1]
            y = batch["input_ids"][0, 1:]
        else:
            r, z, y = adapter._batch(batch, shifted=True)
            z = z + (adapter.cfg.alpha * (r @ adapter.a)) @ adapter.head.weight.T
        per = F.cross_entropy(z.float(), y, reduction="none")
        losses.append(float(per.mean()))
        hits += int((z.argmax(-1) == y).sum())
        n += y.numel()
    nll = statistics.mean(losses)
    return {"nll": nll, "ppl": math.exp(nll), "accuracy": hits / n, "tokens": n,
            "nll_per_block": losses}


def run(args):
    torch.set_num_threads(args.threads)
    root = Path(args.data)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True).eval()
    austen, dickens = (book(root / f"{name}.txt", tok) for name in ("austen", "dickens"))
    train = blocks(austen, 10000, 24)
    calibration = blocks(austen, 20000, 24)
    anchors = blocks(dickens, 10000, 2)
    valid = {"austen": blocks(austen, 35000, 12), "dickens": blocks(dickens, 35000, 12)}
    prompt = valid["austen"][0]["input_ids"]
    result = {"torch": torch.__version__, "transformers": transformers.__version__,
              "threads": args.threads, "files_sha256": {n: digest(root / n) for n in ("austen.txt", "dickens.txt")},
              "model_sha256": digest(Path(args.model) / "model.safetensors"),
              "seeds": [], "base": {}}
    def eval_sets(adapter=None):
        return {k: measure(model, v, adapter) for k, v in valid.items()}

    baseline_logits = model(prompt).logits.clone()
    weight = model.lm_head.weight
    result["originally_tied"] = weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    model.config.tie_word_embeddings = False
    model.lm_head.weight = torch.nn.Parameter(weight.detach().clone(), requires_grad=False)
    untied_error = float((model(prompt).logits - baseline_logits).abs().max())
    assert untied_error == 0
    result["untie_max_logit_diff"] = untied_error
    result["base"] = eval_sets()
    print("BASE", {k: v["nll"] for k, v in result["base"].items()}, flush=True)
    for seed in args.seeds:
        model.lm_head.weight.copy_(weight)
        cfg = RCLoRAConfig(rank=32, eta=.3, ridge=.1, max_kl=.16,
                           anchor_interval=8, seed=seed)
        adapter = RCLoRA(model, cfg)
        start = time.perf_counter()
        fit = adapter.fit(train, anchors=anchors)
        fit_seconds = time.perf_counter() - start
        dynamic = eval_sets(adapter)
        start = time.perf_counter()
        merge = adapter.merge(calibration, anchors=anchors)
        merge_seconds = time.perf_counter() - start
        merged = eval_sets()
        run = {"seed": seed, "fit_seconds": fit_seconds, "merge_seconds": merge_seconds,
               "fit": fit, "merge": merge, "dynamic": dynamic, "merged": merged}
        if seed == args.seeds[0] and args.export:
            adapter.save_pretrained(args.export, tokenizer=tok)
            loaded = AutoModelForCausalLM.from_pretrained(args.export, local_files_only=True).eval()
            err = float((model(prompt).logits - loaded(prompt).logits).abs().max())
            assert err == 0
            ids = loaded.generate(prompt, attention_mask=torch.ones_like(prompt),
                                  pad_token_id=tok.eos_token_id, max_new_tokens=8,
                                  do_sample=False)
            assert ids.shape[-1] == prompt.shape[-1] + 8
            run["reload_max_logit_diff"] = err
            run["reload_new_tokens"] = ids.shape[-1] - prompt.shape[-1]
            del loaded
        result["seeds"].append(run)
        print("SEED", seed, "fit", round(fit_seconds, 3), "merge", round(merge_seconds, 3),
              {mode: {k: v["nll"] for k, v in run[mode].items()} for mode in ("dynamic", "merged")},
              merge, flush=True)
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--data", default="data")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--threads", type=int, default=7)
    p.add_argument("--output", default="gpt2-results.json")
    p.add_argument("--export", default=None)
    with torch.no_grad():
        run(p.parse_args())
