"""Query FAISS index with TIPTOE cluster search using CLIP text embeddings."""

import argparse
import os
import pickle
import time
from typing import Dict, List, Optional

from functorch import dim
import numpy as np
import torch
import faiss
import tenseal as ts
from PIL import Image

from utils import load_clip_model, normalize_vectors, create_ckks_context, split_and_encrypt_vector, encrypted_matmul_chunked, extract_tensor_from_model_output, collect_query_images, IS_DEBUG

DEFAULT_TOP_CLUSTER = 1
DEFAULT_POLY_MOD_DEGREE = 8192
DEFAULT_TOP_K = 5

def perform_plaintext_search(
    feat: np.ndarray,
    index: faiss.Index,
    metadata: List[Dict],
    k: int,
    cluster_meta_path: str,
    umap_model_path: str,
) -> List[Dict]:
    """
    Performs plaintext search with TIPTOE cluster selection.

    Inputs:
    - feat: Normalized query feature vector.
    - index: FAISS index.
    - metadata: Image metadata.
    - k: Number of results.
    - cluster_meta_path: Path to cluster metadata.
    - umap_model_path: Path to UMAP model.

    Outputs:
    - List of result dictionaries.
    """
    # Load cluster metadata and UMAP model
    if not os.path.exists(cluster_meta_path):
        raise FileNotFoundError(f"Cluster meta file not found: {cluster_meta_path}")
    with open(cluster_meta_path, "rb") as f:
        cluster_meta = pickle.load(f)

    if not os.path.exists(umap_model_path):
        raise FileNotFoundError(f"UMAP model file not found: {umap_model_path}")
    with open(umap_model_path, "rb") as f:
        umap_model = pickle.load(f)

    # Select top clusters by UMAP distance
    cluster_start = time.perf_counter()
    q_umap = umap_model.transform(feat)
    centroids = np.array(cluster_meta["centroids"])
    dists = np.linalg.norm(centroids - q_umap, axis=1)
    cluster_top_k = min(DEFAULT_TOP_CLUSTER, len(np.unique(list(cluster_meta["cluster_indices"].keys()))))
    top_cluster_indices = np.argsort(dists)[:cluster_top_k]
    selected_clusters = [int(c) for c in top_cluster_indices]
    
    # Combine indices from all selected clusters
    selected_cluster_indices = []
    idx_to_cluster = {}
    for c in selected_clusters:
        cluster_inds = cluster_meta["cluster_indices"].get(c, [])
        for idx in cluster_inds:
            selected_cluster_indices.append(idx)
            idx_to_cluster[idx] = c
    cluster_end = time.perf_counter()
    
    print(f"Cluster distances (sorted): {np.sort(dists)[:cluster_top_k]}")
    print(f"Cluster selection time: {cluster_end - cluster_start:.6f} seconds")
    print(f"Selected clusters {selected_clusters} with {len(selected_cluster_indices)} total members")

    # Plaintext search across selected clusters
    print(f"Searching across {len(selected_clusters)} selected clusters (plaintext)...")
    results_dict = {}
    for c in selected_clusters:
        cluster_file = cluster_meta["cluster_index_files"].get(c)
        cluster_inds = cluster_meta["cluster_indices"].get(c, [])
        if cluster_file and os.path.exists(cluster_file) and len(cluster_inds) > 0:
            print(f"  Searching cluster {c} ({len(cluster_inds)} members)...")
            cluster_index = faiss.read_index(cluster_file)
            D, I = cluster_index.search(feat, min(k, len(cluster_inds)))
            for score, idx in zip(D[0], I[0]):
                if idx >= 0:
                    global_idx = cluster_inds[idx]
                    if global_idx not in results_dict:
                        results_dict[global_idx] = (score, c)
                    else:
                        if score > results_dict[global_idx][0]:
                            results_dict[global_idx] = (score, c)

    # Sort by score and take top-k
    sorted_results = sorted(results_dict.items(), key=lambda x: x[1][0], reverse=True)[:k]
    results = []
    for idx, (score, cluster) in sorted_results:
        meta = metadata[idx]
        result = {
            "index": int(idx),
            "label": meta.get("label"),
            "dataset_idx": meta.get("dataset_idx"),
            "file_name": meta.get("file_name"),
            "score": float(score),
            "clusters": selected_clusters,
            "assigned_cluster": cluster,
        }
        results.append(result)
    if IS_DEBUG:
        print("Top results:")
        for r in results:
            print(r)
        return results


def perform_encrypted_search(
    feat: np.ndarray,
    index: faiss.Index,
    metadata: List[Dict],
    k: int,
    cluster_meta_path: str,
    umap_model_path: str,
) -> List[Dict]:
    """
    Performs encrypted search with TIPTOE cluster selection using TenSEAL CKKS.

    Inputs:
    - feat: Normalized query feature vector.
    - index: FAISS index.
    - metadata: Image metadata.
    - k: Number of results.
    - cluster_meta_path: Path to cluster metadata.
    - umap_model_path: Path to UMAP model.

    Outputs:
    - List of result dictionaries.
    """
    # Load cluster metadata and UMAP model
    if not os.path.exists(cluster_meta_path):
        raise FileNotFoundError(f"Cluster meta file not found: {cluster_meta_path}")
    with open(cluster_meta_path, "rb") as f:
        cluster_meta = pickle.load(f)

    if not os.path.exists(umap_model_path):
        raise FileNotFoundError(f"UMAP model file not found: {umap_model_path}")
    with open(umap_model_path, "rb") as f:
        umap_model = pickle.load(f)

    # Select top clusters by UMAP distance
    cluster_start = time.perf_counter()
    q_umap = umap_model.transform(feat)
    centroids = np.array(cluster_meta["centroids"])
    dists = np.linalg.norm(centroids - q_umap, axis=1)
    cluster_top_k = min(DEFAULT_TOP_CLUSTER, len(np.unique(list(cluster_meta["cluster_indices"].keys()))))
    top_cluster_indices = np.argsort(dists)[:cluster_top_k]
    selected_clusters = [int(c) for c in top_cluster_indices]
    
    # Combine indices from all selected clusters
    selected_cluster_indices = []
    idx_to_cluster = {}
    for c in selected_clusters:
        cluster_inds = cluster_meta["cluster_indices"].get(c, [])
        for idx in cluster_inds:
            selected_cluster_indices.append(idx)
            idx_to_cluster[idx] = c
    cluster_end = time.perf_counter()
    print(f"Cluster selection time (s): {cluster_end - cluster_start:.6f} seconds")
    if IS_DEBUG:
        print(f"Cluster distances (sorted): {np.sort(dists)[:cluster_top_k]}")
        print(f"Selected clusters {selected_clusters} with {len(selected_cluster_indices)} total members")
    # Build W: encrypted matrix construction
    if IS_DEBUG:
        print("Creating TenSEAL CKKS context...")
    query_start = time.perf_counter()
    ctx = create_ckks_context()
    all_clusters = list(cluster_meta["cluster_indices"].keys())
    cluster_to_block = {c: i for i, c in enumerate(all_clusters)}
    cluster_vecs = []
    cluster_globals = []
    dim = index.d

    max_cluster_size = 0
    for c in all_clusters:
        inds = cluster_meta["cluster_indices"].get(c, [])
        vecs = []
        for idx in inds:
            try:
                v = index.reconstruct(idx)
            except Exception:
                v = np.empty((dim,), dtype="float32")
                index.reconstruct(idx, v)
            vecs.append(v)
        cluster_vecs.append(vecs)
        cluster_globals.append(inds)
        max_cluster_size = max(max_cluster_size, len(vecs))

    # Build W: each row corresponds to a (cluster, dim) pair
    W: List[float] = [[] for _ in range(max_cluster_size)]
    for vecs in cluster_vecs:
        for idx in range(max_cluster_size):
            vec = vecs[idx] if idx < len(vecs) else np.zeros((dim,), dtype=np.float32)
            W[idx] += vec.tolist()

    # for vecs in cluster_vecs:
    # 	for d in range(dim):
    # 		row = []
    # 		for i in range(max_cluster_size):
    # 			if i < len(vecs):
    # 				row.append(float(vecs[i][d]))
    # 			else:
    # 				row.append(0.0)
    # 		W.append(row)

    if IS_DEBUG:
        print(f"Constructed padded matrix W with shape ({len(W)}, {len(W[0])}) for matmul")
    
    # For each selected cluster, prepare query and compute encrypted matmul
    slots = DEFAULT_POLY_MOD_DEGREE // 2    
    if IS_DEBUG:
        print(f"DEBUG: Total mask size = {len(all_clusters) * dim}, slots = {slots}, dim = {dim}, num_clusters = {len(all_clusters)}")
    
    scores = []
    for c in selected_clusters:
        k_idx = cluster_to_block[c]
        head = k_idx * dim
        
        # Create query mask for this cluster
        mask = [0.0] * (len(all_clusters) * dim)
        mask[head : head + dim] = feat[0].tolist()
        
        # Split and encrypt the query mask
        dot_start = time.perf_counter()
        enc_vecs = split_and_encrypt_vector(mask, ctx, slots)
        
        if IS_DEBUG:
            print(f"DEBUG: Cluster {c}: mask updated [head={head}, head+dim={head+dim}], created {len(enc_vecs)} encrypted chunks")
        
        # Compute encrypted matmul
        enc_prod_list = encrypted_matmul_chunked(enc_vecs, W, slots)
        dot_end = time.perf_counter()
        print(f"Computed encrypted dot products for cluster {c} (chunked matmul): {dot_end - dot_start:.6f}")

        # Decrypted scores (one score per position in the cluster)
        dec_start = time.perf_counter()
        dec_prod_list = [enc_prod.decrypt()[0] / 2 for enc_prod in enc_prod_list]
        dec_end = time.perf_counter()
        print(f"Decrypted dot products for cluster {c} (one per position): {dec_end - dec_start:.6f} seconds")
        for idx, global_idx in enumerate(cluster_globals[k_idx]):
            target_dec_prod = dec_prod_list[idx]
            scores.append((target_dec_prod, global_idx))
    
    # Sort and return top-k
    rank_k = k if k is not None else DEFAULT_TOP_K
    scores.sort(key=lambda x: x[0], reverse=True)
    score_topk = [f"{round(s[0], 4)}, {s[1]}" for s in scores[:rank_k]]
    print(f"Top {rank_k} scores (decrypted): {score_topk}")
    topk = scores[:rank_k]

    results = []
    for val, idx in topk:
        meta = metadata[idx]
        result = {
            "index": int(idx),
            "label": meta.get("label"),
            "dataset_idx": meta.get("dataset_idx"),
            "file_name": meta.get("file_name"),
            "score": float(val),
            "clusters": selected_clusters,
            "assigned_cluster": idx_to_cluster.get(idx),
        }
        results.append(result)

    query_end = time.perf_counter()
    print(f"Total encrypted query time: {query_end - query_start:.6f} seconds")
    if IS_DEBUG:
        print("Top results (decrypted scores):")
        for r in results:
            print(r)
    else:
        result_index_list = [r["index"] for r in results]
        print(f"Top {k} results indices: {result_index_list}")
        for r in results:
            print(r)
    return results


def query_index(
    index_path: str,
    meta_path: str,
    query_text: Optional[str] = None,
    query_image_path: Optional[str] = None,
    k: int = 5,
    device: str = "cpu",
    use_encryption: bool = False,
    cluster_meta_path: str = "caltech_cluster_meta.pkl",
    umap_model_path: str = "caltech_umap_model.pkl",
) -> List[Dict]:
    """
    Queries the FAISS index with text or image using CLIP embeddings (TIPTOE search).

    Inputs:
    - index_path: Path to the FAISS index.
    - meta_path: Path to metadata.
    - query_text: Text query string (mutually exclusive with query_image_path).
    - query_image_path: Path to query image (mutually exclusive with query_text).
    - k: Number of top results to return.
    - device: Device for model ('cpu' or 'cuda').
    - use_encryption: Whether to use TenSEAL encryption.
    - cluster_meta_path: Path to cluster metadata.
    - umap_model_path: Path to UMAP model.

    Outputs:
    - List of dictionaries with query results.
    """
    if not query_text and not query_image_path:
        raise ValueError("Either --query-text or --query-image must be provided")
    if query_text and query_image_path:
        raise ValueError("Cannot provide both --query-text and --query-image")

    if not os.path.exists(index_path):
        raise FileNotFoundError(f"Index file not found: {index_path}")
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f"Meta file not found: {meta_path}")

    print(f"Loading CLIP model on {device}...")
    model, processor = load_clip_model(device)

    print(f"Loading index from {index_path}...")
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        metadata = pickle.load(f)

    if query_text:
        if IS_DEBUG:
            print(f"Processing text query: '{query_text}'")
        inputs = processor(text=[query_text], return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        with torch.no_grad():
            feat = model.get_text_features(input_ids=input_ids)
    else:
        if not os.path.exists(query_image_path):
            raise FileNotFoundError(f"Query image not found: {query_image_path}")
        if IS_DEBUG:
            print(f"Processing image query: '{query_image_path}'")
        image = Image.open(query_image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.no_grad():
            feat = model.get_image_features(pixel_values=pixel_values)

    feat = extract_tensor_from_model_output(feat)
    feat = normalize_vectors(feat.cpu().numpy().astype(np.float32))
    if IS_DEBUG:
        print(f"DEBUG: feat shape = {feat.shape}, feat[0] shape = {feat[0].shape if len(feat) > 0 else 'N/A'}")

    if use_encryption:
        return perform_encrypted_search(feat, index, metadata, k, cluster_meta_path, umap_model_path)
    else:
        return perform_plaintext_search(feat, index, metadata, k, cluster_meta_path, umap_model_path)


def main() -> None:
    """Parse arguments and query index."""
    parser = argparse.ArgumentParser(description="Query FAISS index with TIPTOE cluster search")
    parser.add_argument("--index-path", default="caltech_index.faiss", help="Path to FAISS index")
    parser.add_argument("--meta-path", default="caltech_meta.pkl", help="Path to metadata")
    parser.add_argument("--query-text", help="Text query string")
    parser.add_argument("--query-image", help="Path to query image file")
    parser.add_argument("--query-imagedir", help="Path to directory containing query jpg files")
    parser.add_argument("--k", type=int, default=5, help="Number of top results")
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument(
        "--encrypt-query",
        action="store_true",
        help="Use TenSEAL CKKS to encrypt query and compute inner-products",
    )
    parser.add_argument("--cluster-meta-path", default="caltech_cluster_meta.pkl", help="Path to cluster metadata")
    parser.add_argument("--umap-model-path", default="caltech_umap_model.pkl", help="Path to UMAP model")

    args = parser.parse_args()

    if args.query_imagedir and args.query_image:
        raise ValueError("Cannot provide both --query-image and --query-imagedir")
    if args.query_imagedir and args.query_text:
        raise ValueError("Cannot provide both --query-text and --query-imagedir")

    if args.query_imagedir:
        image_paths = collect_query_images(args.query_imagedir)
        for image_path in image_paths:
            print(f"\n=== Query image: {image_path} ===")
            query_index(
                args.index_path,
                args.meta_path,
                query_image_path=image_path,
                k=args.k,
                device=args.device,
                use_encryption=args.encrypt_query,
                cluster_meta_path=args.cluster_meta_path,
                umap_model_path=args.umap_model_path,
            )
        return

    query_index(
        args.index_path,
        args.meta_path,
        query_text=args.query_text,
        query_image_path=args.query_image,
        k=args.k,
        device=args.device,
        use_encryption=args.encrypt_query,
        cluster_meta_path=args.cluster_meta_path,
        umap_model_path=args.umap_model_path,
    )


if __name__ == "__main__":
    main()
