"""Merge result parts and print the tables of the journal evaluation as Markdown."""

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

ROUND1 = ("r1_encrypt", "r1_server", "r1_decrypt")
MARINE = "a marine animal with many arms"


def merge(output_dir: str) -> None:
    """Combine <config>.<queries>.part files into <config>.jsonl ordered by query."""
    groups = defaultdict(list)
    for path in glob.glob(f"{output_dir}/**/*.part", recursive=True):
        groups[re.sub(r"\.[-\d]+\.part$", ".jsonl", path)].append(path)
    for target, parts in groups.items():
        recs = [json.loads(line) for p in parts for line in open(p, encoding="utf-8")]
        recs.sort(key=lambda r: r["n"])
        if len({r["n"] for r in recs}) != len(recs):
            raise ValueError(f"Duplicate queries in {target}")
        with open(target, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
        for p in parts:
            os.remove(p)


def load(path: str):
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def med(values) -> str:
    q1, q2, q3 = np.percentile(values, [25, 50, 75])
    return f"{q2:.2f} [{q1:.2f}, {q3:.2f}]"


def confusion(a, b) -> str:
    pairs = [(x["hit"], y["hit"]) for x, y in zip(a, b)]
    return " / ".join(str(pairs.count(p)) for p in ((True, True), (True, False), (False, True), (False, False)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    out = parser.parse_args().output_dir
    merge(out)
    runs = {os.path.basename(p)[:-6]: load(p) for p in sorted(glob.glob(f"{out}/*.jsonl")) if "timing" not in p}

    print("| config | queries | hit | hit (15 reranked) | IndexError | exact top 5 of the selected clusters returned (mean) | mean cos | max error | recovery failures |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, r in runs.items():
        rer = sum(x["hit_reranked"] for x in r) if "hit_reranked" in r[0] else "-"
        fail = sum(x["recovery_failures"] for x in r) if "recovery_failures" in r[0] else "-"
        cos = np.mean([x["mean_cos"] for x in r if x["mean_cos"] is not None])
        print(f"| {name} | {len(r)} | {sum(x['hit'] for x in r)} | {rer} | {sum('error' in x for x in r)} | "
              f"{np.mean([x['ideal_overlap'] for x in r]):.2f} | {cos:.4f} | {max(x['max_error'] for x in r):.2e} | {fail} |")

    print("\nConfusion (both / first only / second only / neither)")
    for a, b in (("radix-opt", "no-radix-opt"), ("radix", "no-radix"), ("radix-opt", "tiptoe-opt"),
                 ("no-radix-opt", "tiptoe-opt"), ("radix-opt-mean", "no-radix-opt-mean"),
                 ("radix-opt", "radix-opt-mean")):
        if a in runs and b in runs:
            print(f"- {a} vs {b}: {confusion(runs[a], runs[b])}")
            for x, y in zip(runs[a], runs[b]):
                if x["hit"] != y["hit"] and b != "tiptoe-opt":
                    print(f"  - {'first' if x['hit'] else 'second'} only: {x['query']}: {x['top5_labels']} / {y['top5_labels']}")
    print(f"\n{MARINE}")
    for name, r in runs.items():
        for x in r:
            if x["query"] == MARINE:
                print(f"- {name}: {x['hit']} {x['top5_labels']} clusters {x['clusters']}")

    print("\n| ckks | s | clusters | hit | recovery failures | queries with failures | max error | rounding error std / max | exact top 5 returned (mean) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in sorted(glob.glob(f"{out}/sweep/*.jsonl")):
        r = load(path)
        print(f"| {r[0]['ckks']} | {r[0]['s']} | {r[0]['top_cluster']} | {sum(x['hit'] for x in r)} | "
              f"{sum(x['recovery_failures'] for x in r)} | {sum(x['recovery_failures'] > 0 for x in r)} | "
              f"{max(x['max_error'] for x in r):.2e} | {np.mean([x['rounding_error_std'] for x in r]):.1e} / "
              f"{max(x['rounding_error_max'] for x in r):.1e} | {np.mean([x['ideal_overlap'] for x in r]):.2f} |")

    if os.path.exists(f"{out}/timing.jsonl"):
        groups = defaultdict(list)
        for x in load(f"{out}/timing.jsonl"):
            groups[x["config"]].append(x)
        print("\n| config | n | round 1 | round 2 encrypt | round 2 server | round 2 decrypt | decode | up / down round 2 (ciphertexts, MB) |")
        print("|---|---|---|---|---|---|---|---|")
        for name, r in groups.items():
            t = [x["times"] for x in r]
            r1 = med([sum(x[k] for k in ROUND1) for x in t]) if "r1_server" in t[0] else "-"
            size = r[0]
            print(f"| {name} | {len(r)} | {r1} | {med([x['r2_encrypt'] for x in t])} | {med([x['r2_server'] for x in t])} | "
                  f"{med([x['r2_decrypt'] for x in t])} | {np.median([x['decode'] for x in t]) * 1e3:.2f} ms | "
                  f"{size['query_ciphertexts']}, {size['query_bytes'] / 1e6:.1f} / {size['result_ciphertexts']}, {size['result_bytes'] / 1e6:.1f} |")


if __name__ == "__main__":
    main()
