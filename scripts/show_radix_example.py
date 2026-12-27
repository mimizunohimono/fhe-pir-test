"""Run one encrypted query and print the results, a radix unpacking example and the times.

The exact ranking inside the selected clusters is computed in plaintext for comparison.
"""

import argparse
import pickle
import statistics

import numpy as np

import pnns
import radix
import utils
from query_index_radix import embed_text, load_database

CONFIGS = {"radix-opt": (True, True), "no-radix-opt": (False, True), "radix": (True, False), "no-radix": (False, False)}
TIMES = ("r1_encrypt", "r1_server", "r1_decrypt", "r2_encrypt", "r2_server", "r2_decrypt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-text", required=True)
    parser.add_argument("--config", nargs="+", choices=list(CONFIGS), default=["radix-opt", "no-radix-opt"])
    parser.add_argument("--repeat", type=int, default=1, help="Runs per configuration; the median time is printed")
    parser.add_argument("--index-path", default="caltech_index.faiss")
    parser.add_argument("--meta-path", default="caltech_meta.pkl")
    parser.add_argument("--cluster-meta-path", default="caltech_cluster_meta.pkl")
    parser.add_argument("--top-cluster", type=int, default=3)
    parser.add_argument("--scale-s", type=int, default=128)
    parser.add_argument("--ckks", choices=list(pnns.CKKS_SETTINGS), default="8192-s50")
    args = parser.parse_args()
    utils.IS_DEBUG = False

    db = load_database(args.index_path, args.cluster_meta_path)
    with open(args.meta_path, "rb") as f:
        names = ["/".join(m["file_name"].split("/")[2:]) for m in pickle.load(f)]
    q = embed_text([args.query_text])[0]
    setting = pnns.ckks_setting(args.ckks)
    ctx = setting.context()
    s, beta = args.scale_s, radix.default_beta(db.d, args.scale_s)
    print(f"Query: {args.query_text}")
    print(f"k={db.k}, largest cluster={db.max_size}, s={s}, beta={beta}, ckks={args.ckks}")

    for name in args.config:
        use_radix, rotation_opt = CONFIGS[name]
        rows = db.rows(setting.slots, s if use_radix else None)
        runs = []
        for _ in range(args.repeat):
            selected, times = pnns.select_clusters(ctx, setting, db, q, top_cluster=args.top_cluster)
            query = radix.round_vectors(q, s) if use_radix else q
            weights = radix.radix_weights(beta, len(selected)) if use_radix else [1] * len(selected)
            mask = pnns.build_mask(db, query, selected, weights, setting.slots)
            values, round2, _ = pnns.score_rows(ctx, setting, rows, mask, rotation_opt)
            runs.append({**times, **round2})
        if use_radix:
            scores = pnns.radix_scores(values, beta, len(selected))
            top = pnns.radix_candidates(db, selected, scores, s, pnns.TOP_K)
        else:
            top = pnns.rerank(db, q, [i for i, _ in pnns.aggregated_candidates(db, selected, values)])

        cluster_of = {m: db.cluster_ids[i] for i in selected for m in db.members[i]}
        ideal = sorted(cluster_of, key=lambda m: -(db.vectors[m] @ q))
        print(f"\n=== {name} ===")
        print("Clusters (size): " + ", ".join(f"{db.cluster_ids[i]} ({len(db.members[i])})" for i in selected))
        for n, (m, score) in enumerate(top, 1):
            print(f"{n}. {names[m]}  score={score:.4f}  cosine={db.vectors[m] @ q:.4f}  "
                  f"exact rank={ideal.index(m) + 1}  cluster={cluster_of[m]}")
        if use_radix:
            show_unpacking(db, q, selected, values, scores, s, beta, top[0][0], names)
        print(f"Times (s), median of {args.repeat}: "
              + ", ".join(f"{t}={statistics.median(r[t] for r in runs):.3f}" for t in TIMES)
              + f", total={statistics.median(sum(r.values()) for r in runs):.3f}")


def show_unpacking(db, q, selected, values, scores, s, beta, best, names) -> None:
    """Print the row that holds the best result, and check every row against exact integers."""
    exact = np.stack([radix.round_vectors(db.matrix[:, i * db.d : (i + 1) * db.d], s) @ radix.round_vectors(q, s)
                      for i in selected], axis=1)
    error = max(abs(float(v) - radix.pack(a, beta)) for v, a in zip(values, exact))
    row = next(db.members[i].index(best) for i in selected if best in db.members[i])
    print(f"Row {row}: decrypted value {values[row]:.3f}")
    for i, a in zip(selected, scores[row]):
        entry = "padding"
        if row < len(db.members[i]):
            m = db.members[i][row]
            entry = f"{names[m]}, cosine={db.vectors[m] @ q:.4f}"
        print(f"  cluster {db.cluster_ids[i]}: {a} -> {a / s ** 2:.4f} ({entry})")
    print(f"Recovery failures: {int((exact != scores).sum())} of {scores.size}, largest error: {error:.4f}")


if __name__ == "__main__":
    main()
