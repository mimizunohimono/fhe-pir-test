"""Query FAISS index with AVERAGE cluster search using CLIP text embeddings."""

import argparse
from operator import index
import pickle
import time
from typing import Dict, List, Optional
import os
import numpy as np
import torch
import faiss
import tenseal as ts
from PIL import Image

from utils import load_clip_model, normalize_vectors, create_ckks_context, extract_tensor_from_model_output, collect_query_images, split_and_encrypt_vector, encrypted_matmul_chunked, convert_cluster_matrix, IS_DEBUG, DEFAULT_POLY_MOD_DEGREE

DEFAULT_TOP_CLUSTER = 3
DEFAULT_TOP_K = 50
DEFAULT_TOP_L = 5

def perform_plaintext_search(
    feat: np.ndarray,
    index: faiss.Index,
    metadata: List[Dict],
    k: int,
    cluster_meta_path: str,
) -> List[Dict]:
    """
    Performs plaintext search with AVERAGE cluster selection.

    Inputs:
    - feat: Normalized query feature vector.
    - index: FAISS index.
    - metadata: Image metadata.
    - k: Number of results.
    - cluster_meta_path: Path to cluster metadata.

    Outputs:
    - List of result dictionaries.
    """
    # Load cluster metadata
    if not os.path.exists(cluster_meta_path):
        raise FileNotFoundError(f"Cluster meta file not found: {cluster_meta_path}")
    with open(cluster_meta_path, "rb") as f:
        cluster_meta = pickle.load(f)

    # Compute plaintext average dot products for each cluster
    cluster_averages = {}
    dot_start = time.perf_counter()
    for c, inds in cluster_meta["cluster_indices"].items():
        if c % 100 == 0 and IS_DEBUG:
            print(f"Processing cluster {c} ...")
        
        # Build a matrix of cluster vectors
        mat = []
        for i in inds:
            v = np.empty((index.d,), dtype="float32")
            index.reconstruct(i, v)
            mat.append(v)

        if len(mat) == 0:
            cluster_averages[c] = 0.0
            continue

        mat = np.vstack(mat)  # shape: (n, dim)
        # Compute average dot product for this cluster
        dot_products = np.dot(mat, feat[0])
        ave = np.mean(dot_products)
        cluster_averages[c] = float(ave)

    dot_end = time.perf_counter()
    print(f"Dot products computation time: {dot_end - dot_start:.6f} seconds")

    # Select top clusters by average score
    top_k = min(DEFAULT_TOP_CLUSTER, len(cluster_averages))
    sorted_clusters = sorted(cluster_averages.items(), key=lambda x: x[1], reverse=True)
    selected_clusters = [c for c, _ in sorted_clusters[:top_k]]

    # Combine indices from all selected clusters
    selected_cluster_index_list = []
    idx_to_cluster = {}
    for c in selected_clusters:
        cluster_inds = cluster_meta["cluster_indices"].get(c, [])
        for idx in cluster_inds:
            selected_cluster_index_list.append(idx)
            idx_to_cluster[idx] = c
    if IS_DEBUG:
        print(f"Selected clusters {selected_clusters} (scores: {[round(v, 4) for c, v in sorted_clusters[:top_k]]}) with {len(selected_cluster_index_list)} total members")

    # Plaintext search across selected clusters
    if IS_DEBUG:
        print(f"Searching across {len(selected_clusters)} selected clusters (plaintext)...")
    results_dict = {}
    for c in selected_clusters:
        cluster_file = cluster_meta["cluster_index_files"].get(c)
        cluster_inds = cluster_meta["cluster_indices"].get(c, [])
        if cluster_file and os.path.exists(cluster_file) and len(cluster_inds) > 0:
            if IS_DEBUG:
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
) -> List[Dict]:
    """
    Performs encrypted search with AVERAGE cluster selection using TenSEAL CKKS.

    Inputs:
    - feat: Normalized query feature vector.
    - index: FAISS index.
    - metadata: Image metadata.
    - k: Number of results.
    - cluster_meta_path: Path to cluster metadata.

    Outputs:
    - List of result dictionaries.
    """
    # Load cluster metadata
    if not os.path.exists(cluster_meta_path):
        raise FileNotFoundError(f"Cluster meta file not found: {cluster_meta_path}")
    with open(cluster_meta_path, "rb") as f:
        cluster_meta = pickle.load(f)

    # Create CKKS context
    if IS_DEBUG:
        print("Creating TenSEAL CKKS context...")
    query_start = time.perf_counter()
    ctx = create_ckks_context()
    enc_start = time.perf_counter()
    enc_q = ts.ckks_vector(ctx, feat[0])
    enc_end = time.perf_counter()
    if IS_DEBUG:
        print(f"Query Encryption time (s): {enc_end - enc_start:.6f}")

    # Compute encrypted average dot products for each cluster
    cluster_enc_aves = {}
    cluster_encdot_list = {}
    dot_start = time.perf_counter()
    for c, inds in cluster_meta["cluster_indices"].items():
        if c % 10 == 0 and IS_DEBUG:
            print(f"Processing cluster {c} ...")
        # Build a matrix of cluster vectors (shape: dim x n)
        mat = []
        for i in inds:
            v = np.empty((index.d,), dtype="float32")
            index.reconstruct(i, v)
            mat.append(v)
        if len(mat) == 0:
            cluster_enc_aves[c] = 0
            cluster_encdot_list[c] = None
            continue
        mat = np.vstack(mat).T  # shape: (dim, n)
        enc_mat = enc_q.matmul(mat.tolist())

        # Compute encrypted average dot product for this cluster
        enc_ave = enc_mat.sum() * (1.0 / len(inds))
        cluster_enc_aves[c] = enc_ave
        cluster_encdot_list[c] = enc_mat

    dot_end = time.perf_counter()
    print(f"Encrypted dot products and averages computation time: {dot_end - dot_start:.6f} seconds")

    # Decrypt the computed ciphertexts
    dec_start = time.perf_counter()
    cluster_averages = {}
    for c, enc_avg in cluster_enc_aves.items():
        try:
            dec_avg = enc_avg.decrypt()
        except Exception:
            dec_avg = ctx.decrypt(enc_avg)
        if isinstance(dec_avg, (list, tuple, np.ndarray)):
            val = float(dec_avg[0]) / 2  # CKKS scaling
        else:
            val = float(dec_avg) / 2
        cluster_averages[c] = val
    dec_end = time.perf_counter()
    print(f"Decryption time (s): {dec_end - dec_start:.6f}")

    # Select top clusters by encrypted average
    top_k = min(DEFAULT_TOP_CLUSTER, len(cluster_averages))
    sorted_clusters = sorted(cluster_averages.items(), key=lambda x: x[1], reverse=True)
    selected_clusters = [c for c, _ in sorted_clusters[:top_k]]

    selected_cluster_indices = []
    idx_to_cluster = {}
    for c in selected_clusters:
        cluster_inds = cluster_meta["cluster_indices"].get(c, [])
        for idx in cluster_inds:
            selected_cluster_indices.append(idx)
            idx_to_cluster[idx] = c
            
    ## Query Start
    # query_start = time.perf_counter()
    index_d = index.d
    all_clusters = list(cluster_meta["cluster_indices"].keys())
    cluster_to_block = {c: i for i, c in enumerate(all_clusters)}
    cluster_matrix, cluster_globals = convert_cluster_matrix(all_clusters, cluster_meta, index)
    
    if IS_DEBUG:
        print(f"Constructed padded matrix W with shape ({len(cluster_matrix)}, {len(cluster_matrix[0])}) for matmul")
    
    # For each selected cluster, prepare query and compute encrypted matmul
    slots = DEFAULT_POLY_MOD_DEGREE // 2
    if IS_DEBUG:
        print(f"DEBUG: Total mask size = {len(all_clusters) * index_d}, slots = {slots}, index_d = {index_d}, num_clusters = {len(all_clusters)}")
    
    
    scores = []
    for c in selected_clusters:
        k_idx = cluster_to_block[c]
        head = k_idx * index_d
        
        # Create query mask for this cluster
        mask = [0.0] * (len(all_clusters) * index_d)
        mask[head : head + index_d] = feat[0].tolist()
        
        # Split and encrypt the query mask
        dot_start = time.perf_counter()
        
        enc_vecs = split_and_encrypt_vector(mask, ctx, slots)
        if IS_DEBUG:
            print(f"DEBUG: Cluster {c}: mask updated [head={head}, head+index_d={head+index_d}], created {len(enc_vecs)} encrypted chunks")
        
        # Compute encrypted matmul
        enc_prod_vec = encrypted_matmul_chunked(enc_vecs, cluster_matrix, slots)
        dot_end = time.perf_counter()
        print(f"Computed encrypted dot products for cluster {c} (chunked matmul): {dot_end - dot_start:.6f}")

        # Decrypted scores (one score per position in the cluster)
        dec_start = time.perf_counter()
        dec_prod = np.array([e.decrypt()[0] for e in enc_prod_vec], dtype=np.float32) / 2
        # dec_prod = np.array(enc_prod_vec.decrypt(), dtype=np.float32) / 2
        dec_end = time.perf_counter()
        print(f"Decrypted dot products for cluster {c} (one vector decrypt): {dec_end - dec_start:.6f} seconds")
        for idx, global_idx in enumerate(cluster_globals[k_idx]):
            target_dec_prod = dec_prod[idx]
            scores.append((target_dec_prod, global_idx))
    # Sort and return top-k
    scores.sort(key=lambda x: x[0], reverse=True)
    rank_k = DEFAULT_TOP_K
    score_topk = [f"{round(s[0], 4)}, {s[1]}" for s in scores[:rank_k]]
    if IS_DEBUG:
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
            "assigned_cluster": idx_to_cluster[idx],
        }
        results.append(result)

    query_end = time.perf_counter()
    print(f"Total encrypted query time: {query_end - query_start:.6f} seconds")
    print("Top results (decrypted scores):")
    for r in results:
        print(r)
    return results


def perform_encrypted_search_quick(
    feat: np.ndarray,
    index: faiss.Index,
    metadata: List[Dict],
    k: int,
    cluster_meta_path: str,
) -> List[Dict]:
    """
    Performs a faster encrypted search using cluster representatives and masked query rows.

    Inputs:
    - feat: Normalized query feature vector.
    - index: FAISS index.
    - metadata: Image metadata.
    - k: Number of results.
    - cluster_meta_path: Path to cluster metadata.

    Outputs:
    - List of result dictionaries.
    """
    # Load cluster metadata
    if not os.path.exists(cluster_meta_path):
        raise FileNotFoundError(f"Cluster meta file not found: {cluster_meta_path}")
    with open(cluster_meta_path, "rb") as f:
        cluster_meta = pickle.load(f)

    # Create CKKS context and encrypt query
    if IS_DEBUG:
        print("Creating TenSEAL CKKS context for quick encrypted search...")
    start = time.perf_counter()
    ctx = create_ckks_context()
    enc_start = time.perf_counter()
    enc_q = ts.ckks_vector(ctx, feat[0])
    enc_end = time.perf_counter()
    print(f"Query Encryption time (s): {enc_end - enc_start:.6f}")

    # Build cluster representative vectors by summing member vectors
    cluster_enc_scores = {}
    cluster_lengths = {}
    dot_start = time.perf_counter()
    for c, inds in cluster_meta["cluster_indices"].items():
        if c % 10 == 0 and IS_DEBUG:
            print(f"Processing cluster {c} ...")
        if len(inds) == 0:
            cluster_enc_scores[c] = 0
            cluster_lengths[c] = 0
            continue

        rep = np.zeros((index.d,), dtype="float32")
        for i in inds:
            v = np.empty((index.d,), dtype="float32")
            index.reconstruct(i, v)
            rep += v
        cluster_lengths[c] = len(inds)
        cluster_enc_scores[c] = enc_q.dot(rep.tolist())
    dot_end = time.perf_counter()
    print(f"Step.1 Merge cluster and dot product (s): {dot_end - dot_start:.6f}")

    # Decrypt cluster representative scores and choose top clusters
    cluster_avgs = {}
    dec_start = time.perf_counter()
    for c, enc_score in cluster_enc_scores.items():
        if enc_score == 0:
            cluster_avgs[c] = 0.0
            continue
        try:
            dec_val = enc_score.decrypt()
        except Exception:
            dec_val = ctx.decrypt(enc_score)
        if isinstance(dec_val, (list, tuple, np.ndarray)):
            raw_score = float(dec_val[0]) / 2
        else:
            raw_score = float(dec_val) / 2
        cluster_avgs[c] = raw_score / max(1, cluster_lengths.get(c, 1))
    top_k = min(DEFAULT_TOP_CLUSTER, len(cluster_avgs))
    sorted_clusters = sorted(cluster_avgs.items(), key=lambda x: x[1], reverse=True)
    selected_clusters = [c for c, _ in sorted_clusters[:top_k]]
    dec_end = time.perf_counter()
    print(f"Step.2 Decrypt cluster scores (s): {dec_end - dec_start:.6f}")
    if IS_DEBUG:
        print(f"Selected clusters {selected_clusters} (scores: {[round(v, 4) for c, v in sorted_clusters[:top_k]]})")
    
    # Step3. Dot product with masked query rows and cluster members
    dot_start = time.perf_counter()

    # For each selected cluster, prepare query and compute encrypted matmul
    index_d = index.d
    all_clusters = list(cluster_meta["cluster_indices"].keys())
    cluster_to_block = {c: i for i, c in enumerate(all_clusters)}
    cluster_matrix, cluster_globals = convert_cluster_matrix(all_clusters, cluster_meta, index)
    slots = DEFAULT_POLY_MOD_DEGREE // 2
    if IS_DEBUG:
        print(f"Constructed padded matrix W with shape ({len(cluster_matrix)}, {len(cluster_matrix[0])}) for matmul")
        print(f"DEBUG: Total mask size = {len(all_clusters) * index_d}, slots = {slots}, index_d = {index_d}, num_clusters = {len(all_clusters)}")
    
    
    ## Set up the query mask for the selected clusters    
    mask = [0.0] * (len(all_clusters) * index_d)
    for c in selected_clusters:
        k_idx = cluster_to_block[c]
        head = k_idx * index_d
        mask[head : head + index_d] = feat[0].tolist()
    
    ## Encrypt the query mask in chunks
    enc_vecs = split_and_encrypt_vector(mask, ctx, slots)

    # Compute encrypted_vecs x cluster_matrix to get encrypted scores for all members of selected clusters
    enc_prod_vec = encrypted_matmul_chunked(enc_vecs, cluster_matrix, slots)
    dot_end = time.perf_counter()
    print(f"Step.3 Computed encrypted dot products for cluster {c} (chunked matmul): {dot_end - dot_start:.6f}")

    # Decrypted scores (one score per position in the cluster)
    dec_start = time.perf_counter()
    dec_prod = np.array([e.decrypt()[0] for e in enc_prod_vec], dtype=np.float32) / 2
    dec_end = time.perf_counter()
    print(f"Decrypted dot products for cluster {c} (one vector decrypt): {dec_end - dec_start:.6f} seconds")
    scores = []
    for idx, global_idx in enumerate(cluster_globals[k_idx]):
        target_dec_prod = dec_prod[idx]
        scores.append((target_dec_prod, global_idx))
    top_l = min(DEFAULT_TOP_L, len(scores))
    sorted_indices = sorted(range(len(scores)), key=lambda x: scores[x], reverse=True)[:top_l]
    if IS_DEBUG:
        print(f"scores: {scores[0:5]}...")
        print(f"Selected top indices {sorted_indices} (scores: {[round(scores[i][0], 4) for i in sorted_indices]})")
    result_indices = [(cluster_globals[c][i], scores[i][0]) for i in sorted_indices for c in selected_clusters]
    print(f"Top {top_l} candidate indices and scores: {result_indices}")
    results = []
    for result_idx, result_score in result_indices:
        meta = metadata[result_idx]
        result = {
            "index": int(result_idx),
            "label": meta.get("label"),
            "dataset_idx": meta.get("dataset_idx"),
            "file_name": meta.get("file_name"),
            "score": float(result_score),
            "clusters": selected_clusters
        }
        results.append(result)
    for r in results:
        print(r)
    return results
    # # Gather candidate indices from selected clusters and rows
    # candidate_ids = []
    # row_mapping = []
    # max_cluster_size = DEFAULT_TOP_CLUSTER
    # selected_cluster_vectors = []
    # for row_idx in range(max_cluster_size):        
    #     row_indices = []
    #     for cluster_idx, cluster_vectors in enumerate(selected_cluster_vectors):
    #         if row_idx < len(cluster_vectors):                
    #             row_indices.append(selected_cluster_indices[cluster_idx][row_idx])
    #         else:
    #             row_indices.append(None)
    #     row_mapping.append(row_indices)
    # for row_idx in sorted_scores:
    #     for cluster_idx, c in enumerate(selected_clusters):
    #         idx = row_mapping[row_idx][cluster_idx]
    #         if idx is not None:
    #             candidate_ids.append((idx, c))

    # # Compute final cosine similarity for candidate indices and sort
    # candidate_scores = []
    # seen = set()
    # for idx, assigned_cluster in candidate_ids:
    #     if idx in seen:
    #         continue
    #     seen.add(idx)
    #     v = np.empty((index.d,), dtype="float32")
    #     index.reconstruct(idx, v)
    #     score = float(np.dot(v, feat[0]))
    #     candidate_scores.append((score, idx, assigned_cluster))

    # candidate_scores.sort(key=lambda x: x[0], reverse=True)
    # final_candidates = candidate_scores[:k]
    # indexscore_end = time.perf_counter()
    # print(f"Step.4 Compute and decrypt index scores (s): {indexscore_end - indexscore_start:.6f}")
    # results = []
    
    # for score, idx, cluster in final_candidates:
    #     meta = metadata[idx]
    #     results.append(
    #         {
    #             "index": int(idx),
    #             "label": meta.get("label"),
    #             "dataset_idx": meta.get("dataset_idx"),
    #             "file_name": meta.get("file_name"),
    #             "score": float(score),
    #             "clusters": selected_clusters,
    #             "assigned_cluster": cluster,
    #         }
    #       )
    # end = time.perf_counter()
    # print(f"Total quick encrypted query time (s): {end - start:.6f}")
    # if IS_DEBUG:
    #     for r in results:
    #         print(r)
    # else:
    #     result_index_list = [r["index"] for r in results]
    #     print(f"Top {k} results indices: {result_index_list}")
    #     for r in results:
    #         print(r)
    # return results

def query_index(
    index_path: str,
    meta_path: str,
    query_text: Optional[str] = None,
    query_image_path: Optional[str] = None,
    k: int = 5,
    device: str = "cpu",
    use_encryption: bool = False,
    cluster_meta_path: str = "caltech_cluster_meta.pkl",
) -> List[Dict]:
    """
    Queries the FAISS index with text or image using CLIP embeddings (AVERAGE search).

    Inputs:
    - index_path: Path to the FAISS index.
    - meta_path: Path to metadata.
    - query_text: Text query string (mutually exclusive with query_image_path).
    - query_image_path: Path to query image (mutually exclusive with query_text).
    - k: Number of top results to return.
    - device: Device for model ('cpu' or 'cuda').
    - use_encryption: Whether to use TenSEAL encryption.
    - cluster_meta_path: Path to cluster metadata.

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
        print(f"Processing text query: '{query_text}'")
        inputs = processor(text=[query_text], return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        with torch.no_grad():
            feat = model.get_text_features(input_ids=input_ids)
    else:
        if not os.path.exists(query_image_path):
            raise FileNotFoundError(f"Query image not found: {query_image_path}")
        print(f"Processing image query: '{query_image_path}'")
        image = Image.open(query_image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.no_grad():
            feat = model.get_image_features(pixel_values=pixel_values)

    feat = extract_tensor_from_model_output(feat)
    feat = normalize_vectors(feat.cpu().numpy().astype(np.float32))

    if use_encryption:
        return perform_encrypted_search_quick(feat, index, metadata, k, cluster_meta_path)
        # return perform_encrypted_search_quick(feat, index, metadata, k, cluster_meta_path)
    else:
        return perform_plaintext_search(feat, index, metadata, k, cluster_meta_path)


def main() -> None:
    """Parse arguments and query index."""
    parser = argparse.ArgumentParser(description="Query FAISS index with AVERAGE cluster search")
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
    )


if __name__ == "__main__":
    main()
