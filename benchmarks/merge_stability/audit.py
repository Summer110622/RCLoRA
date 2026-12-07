"""Paired small-model CPU audit: v0.4.0 vs v0.4.1, both forward_batch=4."""
import argparse
import importlib.util
import json
import platform
import re
import sys
import tempfile
from pathlib import Path
from time import perf_counter

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from rclora import RCLoRA, RCLoRAConfig
from data_helpers import blocks, book, digest, measure


def load_reference(path):
    spec = importlib.util.spec_from_file_location("reference_rclora", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def checkpoint_size(path):
    return sum(p.stat().st_size for p in path.glob("*.safetensors"))


@torch.no_grad()
def run(args):
    ref = load_reference(args.reference)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    settings = dict(rank=32, eta=.3, ridge=.1, max_kl=.16, anchor_interval=4)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32).eval()
    data = Path(args.data)
    austen, dickens = [book(data / f"{name}.txt", tok) for name in ("austen", "dickens")]
    # Fixed corpus and offsets across seeds; never train on calibration/holdout fragments.
    train = blocks(austen, 10000, 8)
    cal = blocks(austen, 20000, 8)
    anchors = blocks(dickens, 10000, 2)
    heldout = {"austen": blocks(austen, 35000, 4), "dickens": blocks(dickens, 35000, 4)}
    candidate_input = heldout["austen"][0]
    before = model(**candidate_input, use_cache=False).logits
    tied = model.lm_head.weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    if tied:
        model.config.tie_word_embeddings = False
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone(),
                                                 requires_grad=False)
    assert torch.equal(before, model(**candidate_input, use_cache=False).logits)
    clean_head = model.lm_head.weight.detach().clone()
    counts = {"targets_train": 8*63, "tokens_calibration": 8*64,
              "tokens_anchors": 2*64, "targets_per_holdout": 4*63}
    weights = Path(args.model) / "model.safetensors"
    out = {"model": args.name, "revision": args.revision, "weights_sha256": digest(weights),
           "data_sha256": {n: digest(data / n) for n in ("austen.txt", "dickens.txt")},
           "torch": torch.__version__, "transformers": transformers.__version__,
           "platform": platform.platform(), "threads": args.threads,
           "count": counts, "dtype": str(model.lm_head.weight.dtype), "originally_tied": tied,
           "untied_added_weight_bytes_fp32": clean_head.nbytes if tied else 0,
           "config": settings | {"forward_batch": 4}, "baseline_nll": {k: measure(model, v)["nll"] for k,v in heldout.items()},
           "ordered_pairs": []}
    print(args.name, "baseline", out["baseline_nll"], flush=True)

    def variant(name, seed):
        model.lm_head.weight.copy_(clean_head)
        cfg = settings | {"seed": seed}
        if name == "reference":
            return ref.RCLoRA(model, ref.RCLoRAConfig(**cfg, forward_batch=4))
        return RCLoRA(model, RCLoRAConfig(**cfg, forward_batch=4))

    def trial(name, seed, assess=True):
        adapter = variant(name, seed)
        start = perf_counter()
        fit = adapter.fit(train, anchors=anchors)
        mid = perf_counter()
        try:
            merge = adapter.merge(cal, anchors=anchors)
        except (ValueError, RuntimeError) as exc:
            elapsed = perf_counter() - start
            text = str(exc)
            match = re.fullmatch(r"Merged anchor KL ([0-9.e+-]+) exceeds ([0-9.e+-]+)", text)
            no_updates = text == "No accepted training updates to merge"
            if not match and not no_updates:
                raise
            unmodified = torch.equal(model.lm_head.weight, clean_head)
            assert unmodified, "Rejected merge modified the base head"
            return {"status": "rejected", "message": text, "fit": fit,
                    "fit_sec": mid-start, "rejected_total_sec": elapsed,
                    "rejected_anchor_kl": float(match[1]) if match else None,
                    "base_head_unchanged": unmodified}, adapter
        end = perf_counter()
        assert fit["tokens"] == counts["targets_train"]
        assert merge["calibration_tokens"] == counts["tokens_calibration"]
        assert merge["merged_anchor_kl"] <= settings["max_kl"]
        nll = {k: measure(model, v)["nll"] for k,v in heldout.items()} if assess else None
        return {"status":"ok","fit_sec": mid-start, "merge_sec": end-mid, "total_sec": end-start,
                "nll": nll, "fit": fit, "merge": merge,
                "fast_calibration_used": adapter._calibration_shortcut}, adapter

    # Warm both software paths, and validate standalone save/reload for v0.4.1.
    trial("reference", 1234, assess=False)
    _, warm = trial("v041", 1234, assess=False)
    with tempfile.TemporaryDirectory(prefix="rclora-audit-") as directory:
        warm.save_pretrained(directory, tokenizer=tok)
        restored = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True, dtype=torch.float32).eval()
        target = model(**candidate_input, use_cache=False).logits
        observed = restored(**candidate_input, use_cache=False).logits
        error = float((target-observed).abs().max())
        assert error <= 1e-6 and not restored.config.tie_word_embeddings
        prompt = candidate_input["input_ids"]
        response = restored.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
                                     max_new_tokens=8, min_new_tokens=8, do_sample=False,
                                     pad_token_id=tok.eos_token_id)
        assert response.shape[-1] == prompt.shape[-1]+8
        out["reload"] = {"max_logit_error":error,"new_tokens":8,
                         "merged_safetensors_bytes":checkpoint_size(Path(directory)),
                         "base_safetensors_bytes":weights.stat().st_size}
        del restored
    del warm
    print(args.name, "reload", out["reload"], flush=True)
    if args.resume:
        previous = json.loads(Path(args.out).read_text())
        for key in ("model","revision","weights_sha256","data_sha256","config","dtype","threads"):
            assert previous[key] == out[key], key
        out["ordered_pairs"] = previous["ordered_pairs"]
        count = len(out["ordered_pairs"])
        assert [x["seed"] for x in out["ordered_pairs"]] == list(range(count))
        out["resume_after_complete_pairs"] = count
    for seed in range(len(out["ordered_pairs"]), args.repeats):
        order = ("reference","v041") if seed % 2 == 0 else ("v041","reference")
        row = {"seed":seed,"order":list(order)}
        for name in order:
            row[name], _ = trial(name, seed)
        out["ordered_pairs"].append(row)
        Path(args.out).write_text(json.dumps(out,indent=2)+"\n")
        info={name: round(row[name]["total_sec"],3) if "total_sec" in row[name]
                    else row[name]["message"] for name in order}
        print(f"{args.name} {seed+1}/{args.repeats} {info}",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for key in ("name","revision","model","data","reference","out"):
        p.add_argument("--"+key,required=True)
    p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--threads",type=int,default=7)
    p.add_argument("--resume", action="store_true")
    run(p.parse_args())
