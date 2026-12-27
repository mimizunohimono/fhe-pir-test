"""Evaluate radix packing and rotation reduction on the query CSV.

run     all queries for one configuration -> results/<config>.<queries>.part
sweep   precision of radix packing for one parameter setting (round 2 only) -> results/sweep/*.part
timing  configurations one after another on an otherwise idle machine -> results/timing.jsonl

Times written by run are only meaningful when a single process is running; use timing for
the reported values.
"""

import argparse
import csv
import json
import os
import pickle
import time

import numpy as np

import pnns
import radix
import utils
from query_index_radix import embed_text, load_database

COMMON = "8192-s50"
CONFIGS = {
    # ISITA code at commit 8239d0d with its CKKS parameters and Mean router
    "legacy-original": dict(ckks="legacy", scoring="no-radix", opt=False, original=True, router="mean"),
    "legacy-fixed": dict(ckks="legacy", scoring="no-radix", opt=False, router="mean"),
    # 2 x 2 comparison under common CKKS parameters, NormalizedMean router
    "no-radix": dict(scoring="no-radix", opt=False),
    "no-radix-opt": dict(scoring="no-radix", opt=True),
    "radix": dict(scoring="radix", opt=False),
    "radix-opt": dict(scoring="radix", opt=True),
    # Other router and baseline
    "no-radix-opt-mean": dict(scoring="no-radix", opt=True, router="mean"),
    "radix-opt-mean": dict(scoring="radix", opt=True, router="mean"),
    "tiptoe": dict(scoring="tiptoe", opt=False),
    "tiptoe-opt": dict(scoring="tiptoe", opt=True),
}


class Evaluator:
    def __init__(self, args):
        self.args = args
        self.db = load_database(args.index_path, args.cluster_meta_path)
        with open(args.meta_path, "rb") as f:
            self.labels = [m["file_name"].split("/")[2] for m in pickle.load(f)]
        with open(args.csv_path, newline="", encoding="utf-8") as f:
            self.queries = list(csv.DictReader(f))
        if not os.path.exists(args.features):
            np.save(args.features, embed_text([r["query"] for r in self.queries]))
        self.features = np.load(args.features)
        self.contexts, self.rows = {}, {}

    def context(self, name):
        if name not in self.contexts:
            setting = pnns.ckks_setting(name)
            self.contexts[name] = setting, setting.context()
        return self.contexts[name]

    def server_rows(self, slots, s, as_list):
        key = slots, s, as_list
        if key not in self.rows:
            rows = self.db.rows(slots, s)
            self.rows[key] = [r.tolist() for r in rows] if as_list else rows
        return self.rows[key]

    def tiptoe_cluster(self, n):
        with open(self.args.tiptoe_clusters, encoding="utf-8") as f:
            return [self.db.cluster_ids.index(json.load(f)["clusters"][n])]

    def query(self, n, name, scoring, opt, ckks=COMMON, router="normalized-mean", original=False, s=None, top_cluster=3,
              plain_round1=False):
        q = self.features[n]
        want = set(self.queries[n]["possible_categories"].split(";"))
        setting, ctx = self.context(ckks)
        rec = {"config": name, "n": n, "query": self.queries[n]["query"], "ckks": ckks}
        if scoring == "tiptoe":
            selected, times = self.tiptoe_cluster(n), {}
        elif plain_round1:
            order = np.argsort(-(self.db.centroids[router] @ q), kind="stable")
            selected, times = [int(i) for i in order[:top_cluster]], {}
        else:
            selected, times = pnns.select_clusters(ctx, setting, self.db, q, router, top_cluster)
        query, weights = q, [1] * len(selected)
        if scoring == "radix":
            s = s or self.args.scale_s
            beta = radix.default_beta(self.db.d, s)
            query, weights = radix.round_vectors(q, s), radix.radix_weights(beta, len(selected))
        else:
            s = None
        rows = self.server_rows(setting.slots, s, ckks == "legacy")
        mask = pnns.build_mask(self.db, query, selected, weights, setting.slots)
        values, round2, (enc_q, enc_r) = pnns.score_rows(ctx, setting, rows, mask, opt)
        times.update(round2)

        t0 = time.perf_counter()
        top5 = []
        if scoring == "radix":
            scores = pnns.radix_scores(values, beta, len(selected))
            candidates = pnns.radix_candidates(self.db, selected, scores, s, 15)
            top5 = candidates[: pnns.TOP_K]
        elif scoring == "tiptoe":
            size = len(self.db.members[selected[0]])
            order = np.argsort(-values[:size], kind="stable")[: pnns.TOP_K]
            candidates = top5 = [(int(self.db.members[selected[0]][j]), float(values[j])) for j in order]
        else:
            try:
                candidates = pnns.aggregated_candidates(self.db, selected, values, original)
                top5 = pnns.rerank(self.db, q, [i for i, _ in candidates])
            except IndexError:
                candidates, rec["error"] = [], "IndexError"
        times["decode"] = time.perf_counter() - t0

        # Exact values for checking the decrypted ones
        blocks = [self.db.matrix[:, i * self.db.d : (i + 1) * self.db.d] for i in selected]
        if scoring == "radix":
            exact = np.stack([radix.round_vectors(b, s) @ query for b in blocks], axis=1)
            packed = exact @ np.array(weights, dtype=np.int64)
            cos = np.stack([b @ q for b in blocks], axis=1)
            real = np.stack([np.arange(self.db.max_size) < len(self.db.members[i]) for i in selected], axis=1)
            rounding = (exact / s ** 2 - cos)[real]
            reranked = pnns.rerank(self.db, q, [i for i, _ in candidates])
            rec.update(
                s=s, log2_beta=int(np.log2(beta)), top_cluster=len(selected),
                max_error=float(max(abs(v - int(z)) for v, z in zip(values, packed))),
                recovery_failures=int((scores != exact).sum()),
                zero_scores_of_entries=int((exact[real] == 0).sum()),
                rounding_error_max=float(np.abs(rounding).max()), rounding_error_std=float(rounding.std()),
                top5_reranked=[i for i, _ in reranked],
                hit_reranked=any(self.labels[i] in want for i, _ in reranked),
            )
        else:
            exact = sum(b @ q for b in blocks)
            rec["max_error"] = float(np.abs(values - exact).max())
        members = [i for c in selected for i in self.db.members[c]]
        ideal = {i for i, _ in pnns.rerank(self.db, q, members)}
        rec.update(
            clusters=[int(self.db.cluster_ids[i]) for i in selected], candidates=candidates,
            top5=[i for i, _ in top5], top5_labels=[self.labels[i] for i, _ in top5],
            hit=any(self.labels[i] in want for i, _ in top5),
            ideal_overlap=len(ideal & {i for i, _ in top5}),
            mean_cos=float(np.mean([self.db.vectors[i] @ q for i, _ in top5])) if top5 else None,
            times=times,
        )
        return rec, enc_q, enc_r


def append(path, rec):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "sweep", "timing"])
    parser.add_argument("--config", nargs="+", choices=list(CONFIGS), default=["radix-opt"])
    parser.add_argument("--queries", default="0:100:1", help="start:stop:step, used to split work between processes")
    parser.add_argument("--index-path", default="caltech_index.faiss")
    parser.add_argument("--meta-path", default="caltech_meta.pkl")
    parser.add_argument("--cluster-meta-path", default="caltech_cluster_meta.pkl")
    parser.add_argument("--csv-path", default="query/query_text.csv")
    parser.add_argument("--features", default="pkl/query_features.npy", help="Cache of the query embeddings")
    parser.add_argument("--tiptoe-clusters", default="pkl/tiptoe_clusters.json", help="Output of select_tiptoe_clusters.py")
    parser.add_argument("--scale-s", type=int, default=128)
    parser.add_argument("--top-cluster", type=int, default=3, help="Used by sweep")
    parser.add_argument("--ckks", default=COMMON, choices=list(pnns.CKKS_SETTINGS), help="Used by sweep")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    utils.IS_DEBUG = False

    ev = Evaluator(args)
    part = args.queries.replace(":", "-")
    queries = range(len(ev.queries))[slice(*map(int, args.queries.split(":")))]
    if args.command == "sweep":
        name = f"s{args.scale_s}_k{args.top_cluster}_{args.ckks}"
        for n in queries:
            rec, _, _ = ev.query(n, name, "radix", True, args.ckks, s=args.scale_s,
                                 top_cluster=args.top_cluster, plain_round1=True)
            append(f"{args.output_dir}/sweep/{name}.{part}.part", rec)
    elif args.command == "run":
        for name in args.config:
            for n in queries:
                rec, _, _ = ev.query(n, name, **CONFIGS[name])
                append(f"{args.output_dir}/{name}.{part}.part", rec)
    else:
        for n in queries:  # interleave configurations so that drift affects all of them
            for name in args.config:
                rec, enc_q, enc_r = ev.query(n, name, **CONFIGS[name])
                out = {k: rec[k] for k in ("config", "n", "ckks", "times")}
                out["preprocess_matrix"] = ev.db.preprocess_time
                if n == queries[0]:
                    out["query_ciphertexts"], out["result_ciphertexts"] = len(enc_q), len(enc_r)
                    out["query_bytes"] = sum(len(e.serialize()) for e in enc_q)
                    out["result_bytes"] = sum(len(e.serialize()) for e in enc_r)
                append(f"{args.output_dir}/timing.jsonl", out)


if __name__ == "__main__":
    main()
