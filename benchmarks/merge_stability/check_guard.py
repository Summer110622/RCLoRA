"""Check the optional zero-regression guard on a previously unused data split."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rclora import RCLoRA, RCLoRAConfig
from data_helpers import blocks, book


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("data")
    p.add_argument("seeds", nargs="+", type=int)
    p.add_argument("--threads", type=int, default=7)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model.config.tie_word_embeddings = False
    model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone(), requires_grad=False)
    original = model.lm_head.weight.detach().clone()
    a, d = [book(Path(args.data) / f"{name}.txt", tok) for name in ("austen", "dickens")]
    train, cal, anchors = blocks(a, 10000, 8), blocks(a, 20000, 8), blocks(d, 10000, 2)
    validation = blocks(a, 26000, 4) + blocks(d, 26000, 4)
    result = []
    for seed in args.seeds:
        for guarded in (False, True):
            model.lm_head.weight.copy_(original)
            cfg = RCLoRAConfig(rank=32, eta=.3, max_kl=.16, anchor_interval=4, forward_batch=4, seed=seed)
            adapter = RCLoRA(model, cfg)
            adapter.fit(train, anchors=anchors)
            row = {"seed":seed, "guarded":guarded}
            try:
                opts = {"validation":validation, "max_nll_increase":0.0} if guarded else {}
                row["merge"] = adapter.merge(cal, anchors=anchors, **opts)
                row["status"] = "accepted"
            except ValueError as exc:
                assert str(exc).startswith(("Merged validation NLL increase","Merged anchor KL")), exc
                row.update(status="rejected", detail=str(exc))
                assert torch.equal(model.lm_head.weight, original)
                row["base_head_unchanged"] = True
            result.append(row)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
