"""Choose the Tiptoe cluster of every query from the UMAP model, not from past logs.

The database was reduced with UMAP and clustered with K-means in the reduced space
(build_index.py). Each query is mapped by the same UMAP model and assigned to the cluster
with the nearest centroid. Only NumPy and umap-learn are imported, so an old model can be
read from an environment with the matching umap-learn version.
"""

import argparse
import json
import pickle
import time

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features", default="pkl/query_features.npy", help="Written by evaluate_journal.py")
    parser.add_argument("--cluster-meta-path", default="caltech_cluster_meta.pkl")
    parser.add_argument("--umap-model-path", default="caltech_umap_model.pkl")
    parser.add_argument("--output", default="pkl/tiptoe_clusters.json")
    args = parser.parse_args()

    with open(args.cluster_meta_path, "rb") as f:
        meta = pickle.load(f)
    with open(args.umap_model_path, "rb") as f:
        umap_model = pickle.load(f)
    # Centroids are stored in the order of cluster_indices
    ids, centroids = list(meta["cluster_indices"]), np.array(meta["centroids"])
    features = np.load(args.features).astype(np.float32)
    umap_model.transform(features[:1])  # compile before timing

    clusters, times = [], []
    for q in features:
        start = time.perf_counter()
        point = umap_model.transform(q[None])
        clusters.append(int(ids[int(np.argmin(np.linalg.norm(centroids - point, axis=1)))]))
        times.append(time.perf_counter() - start)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"clusters": clusters, "times": times}, f)
    print(f"Saved {len(clusters)} clusters to {args.output} (median {np.median(times):.4f} s per query)")


if __name__ == "__main__":
    main()
