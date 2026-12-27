"""Query the index with the two-round protocol using radix-packed or aggregated scores."""

import argparse
import pickle

import faiss
import numpy as np
import torch

import pnns
import radix
import utils


def embed_text(texts, device: str = "cpu") -> np.ndarray:
    model, processor = utils.load_clip_model(device)
    feats = []
    with torch.no_grad():
        for text in texts:
            ids = processor(text=[text], return_tensors="pt")["input_ids"].to(device)
            feats.append(utils.extract_tensor_from_model_output(model.get_text_features(input_ids=ids)).cpu().numpy()[0])
    return utils.normalize_vectors(np.array(feats, dtype=np.float32)).astype(np.float64)


def load_database(index_path: str, cluster_meta_path: str) -> pnns.ClusterDatabase:
    index = faiss.read_index(index_path)
    with open(cluster_meta_path, "rb") as f:
        clusters = pickle.load(f)["cluster_indices"]
    return pnns.ClusterDatabase(index.reconstruct_n(0, index.ntotal), clusters)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query-text", required=True)
    parser.add_argument("--index-path", default="caltech_index.faiss")
    parser.add_argument("--meta-path", default="caltech_meta.pkl")
    parser.add_argument("--cluster-meta-path", default="caltech_cluster_meta.pkl")
    parser.add_argument("--scoring", choices=["radix", "no-radix"], default="radix",
                        help="no-radix: scores summed over the selected clusters")
    parser.add_argument("--rotation-opt", action="store_true", help="Sum slots once per row instead of once per chunk")
    parser.add_argument("--router", choices=["normalized-mean", "mean"], default="normalized-mean",
                        help="Centroid used in round 1 (mean: as in the ISITA 2026 code)")
    parser.add_argument("--top-cluster", type=int, default=3)
    parser.add_argument("--k", type=int, default=pnns.TOP_K)
    parser.add_argument("--scale-s", type=int, default=128, help="Factor for rounding vectors to integers (radix)")
    parser.add_argument("--beta", type=int, help="Radix (default: smallest power of two larger than 2M)")
    parser.add_argument("--ckks", choices=list(pnns.CKKS_SETTINGS), default="8192-s50")
    args = parser.parse_args()
    utils.IS_DEBUG = False

    db = load_database(args.index_path, args.cluster_meta_path)
    with open(args.meta_path, "rb") as f:
        metadata = pickle.load(f)
    q = embed_text([args.query_text])[0]
    setting = pnns.ckks_setting(args.ckks)
    ctx = setting.context()
    use_radix = args.scoring == "radix"

    selected, times = pnns.select_clusters(ctx, setting, db, q, args.router, args.top_cluster)
    if use_radix:
        beta = args.beta or radix.default_beta(db.d, args.scale_s)
        radix.check_beta(beta, db.d, args.scale_s)
        query, weights = radix.round_vectors(q, args.scale_s), radix.radix_weights(beta, len(selected))
    else:
        query, weights = q, [1] * len(selected)
    rows = db.rows(setting.slots, args.scale_s if use_radix else None)
    mask = pnns.build_mask(db, query, selected, weights, setting.slots)
    values, round2, _ = pnns.score_rows(ctx, setting, rows, mask, args.rotation_opt)
    times.update(round2)
    if use_radix:
        scores = pnns.radix_scores(values, beta, len(selected))
        results = pnns.radix_candidates(db, selected, scores, args.scale_s, args.k)
    else:
        results = pnns.rerank(db, q, [i for i, _ in pnns.aggregated_candidates(db, selected, values)], args.k)

    print(f"Clusters: {[db.cluster_ids[i] for i in selected]}")
    print("Times (s): " + ", ".join(f"{name}={t:.3f}" for name, t in times.items()))
    for idx, score in results:
        print({"index": idx, "file_name": metadata[idx]["file_name"], "score": round(score, 6)})


if __name__ == "__main__":
    main()
