"""Summarize only paired successful times; include all merge outcomes."""
import json
import statistics as st
import sys
from pathlib import Path


def report(path):
    data = json.loads(path.read_text())
    rows = data["ordered_pairs"]
    assert [r["seed"] for r in rows] == list(range(20))
    arms = "reference", "v041"
    good = [r for r in rows if all(r[a]["status"] == "ok" for a in arms)]
    seconds = {a: st.median(r[a]["total_sec"] for r in good) for a in arms}
    halves = {a:{k:st.median(r[a][k+"_sec"] for r in good) for k in ("fit","merge")} for a in arms}
    wins = sum(r["v041"]["total_sec"] < r["reference"]["total_sec"] for r in good)
    losses = {a:{k:st.mean(r[a]["nll"][k] for r in good) for k in data["baseline_nll"]} for a in arms}
    reject = {a:[{"seed":r["seed"],"kl":r[a]["rejected_anchor_kl"],"untouched":r[a]["base_head_unchanged"]} for r in rows if r[a]["status"]=="rejected"] for a in arms}
    max_nll_diff=max(abs(r["v041"]["nll"][k]-r["reference"]["nll"][k]) for r in good for k in data["baseline_nll"])
    return {"model":data["model"],"paired_success":len(good),"total":len(rows),"median_total_sec":seconds,
            "median_components_sec":halves,"v041_faster_count":wins,"rejects":reject,"baseline_nll":data["baseline_nll"],
            "paired_mean_nll":losses,"max_paired_nll_diff":max_nll_diff,"reload":data["reload"],
            "seed4_kl":{a:(rows[4][a]["merge"]["merged_anchor_kl"] if rows[4][a]["status"]=="ok"
                          else rows[4][a]["rejected_anchor_kl"]) for a in arms}}


if __name__ == "__main__":
    print(json.dumps([report(Path(p)) for p in sys.argv[1:]],indent=2))
