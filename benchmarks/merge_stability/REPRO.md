# Calibration stability audit

Paired CPU comparison of v0.4.0 and v0.4.1, both with `forward_batch=4`.
The only algorithm-path change is that calibration receives the original
input batches, not grouped batches. The anchor threshold stays 0.16.
Seeds 0–19, alternating arm order, FP32, rank 32, single model at a time.
Report completion over all 20 seeds, and compare speed and NLL only for
pairs where both commits succeeded. Check rejected head weights bitwise.
Model load, evaluation and export are excluded from timing.

- GPT-2: `openai-community/gpt2@607a30d783dfa663caf39e06633721c8d4cfcd7e`
- SmolLM2: `HuggingFaceTB/SmolLM2-135M@93efa2f097d58c2a74874c7e644dbc9b0cee75a2`
- Reference: RCLoRA commit `2e55bca6bd03404ca40964d6051a5f18dda42571`

Install the candidate wheel or use `pip install .` from the candidate source.
Download the pinned model and tokenizer files to the local model directories.
Fetch reference source and data, then run the two commands sequentially:

```sh
curl -fsSL https://raw.githubusercontent.com/Summer110622/RCLoRA/2e55bca6bd03404ca40964d6051a5f18dda42571/src/rclora/core.py -o v040.py
mkdir -p data
curl -fsSL https://www.gutenberg.org/files/1342/1342-0.txt -o data/austen.txt
curl -fsSL https://www.gutenberg.org/files/98/98-0.txt -o data/dickens.txt
export OMP_WAIT_POLICY=PASSIVE HF_HUB_OFFLINE=1
python audit.py --name GPT-2 --revision 607a30d783dfa663caf39e06633721c8d4cfcd7e --model gpt2 --data data --reference v040.py --out gpt2-20.json
python audit.py --name SmolLM2-135M --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --model smollm2 --data data --reference v040.py --out smollm2-20.json
python summarize.py gpt2-20.json smollm2-20.json
```

Train: 504 next-token targets; calibration: 512 tokens; anchors: 128
tokens. The two holdouts contain 252 next-token targets each. Data split
offsets are disjoint within each book; pretraining contamination was not
tested. Seeds are not independent dataset samples. The lm_head was untied
by cloning before adaptation. Reload via standard Transformers and
eight-token generation is verified once per model outside the timer.
No GPU, quantized-model or sharded-model claim.

To reproduce the optional guard checks, use the same pinned inputs:
```sh
python check_guard.py smollm2 data 4 15
python check_guard.py gpt2 data 0 4
```
The guard uses four 64-token blocks per book at offset 26000. This split is
separate from fit, calibration, anchor and final evaluation examples.
