"""Query FAISS index with AVERAGE cluster search using CLIP text embeddings."""

import argparse
import os
import pickle
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import faiss
import tenseal as ts
from PIL import Image

from utils import load_clip_model, normalize_vectors, create_ckks_context

DEFAULT_TOP_CLUSTER = 3
DEFAULT_TOP_K = 50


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
		if c % 100 == 0:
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

	print(f"Selected clusters {selected_clusters} (scores: {[round(v, 4) for c, v in sorted_clusters[:top_k]]}) with {len(selected_cluster_index_list)} total members")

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
	print("Creating TenSEAL CKKS context...")
	start = time.perf_counter()
	ctx = create_ckks_context()
	enc_start = time.perf_counter()
	enc_q = ts.ckks_vector(ctx, feat[0])
	enc_end = time.perf_counter()
	print(f"Query Encryption time: {enc_end - enc_start:.6f} seconds")

	# Compute encrypted average dot products for each cluster
	cluster_enc_aves = {}
	cluster_encdot_list = {}
	dot_start = time.perf_counter()
	for c, inds in cluster_meta["cluster_indices"].items():
		if c % 10 == 0:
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
	print(f"Decryption time: {dec_end - dec_start:.6f} seconds")

	# Select top clusters by encrypted average
	top_k = min(DEFAULT_TOP_CLUSTER, len(cluster_averages))
	sorted_clusters = sorted(cluster_averages.items(), key=lambda x: x[1], reverse=True)
	selected_clusters = [c for c, _ in sorted_clusters[:top_k]]

	# Combine indices and encrypted dot products from all selected clusters
	selected_cluster_index_list = []
	selected_cluster_encdot_list = []
	idx_to_cluster = {}
	for c in selected_clusters:
		cluster_inds = cluster_meta["cluster_indices"].get(c, [])
		index_list = []
		for idx in cluster_inds:
			index_list.append(idx)
			idx_to_cluster[idx] = c
		enc_dot_mat = cluster_encdot_list.get(c)
		if enc_dot_mat is not None:
			selected_cluster_encdot_list.append(enc_dot_mat)
		selected_cluster_index_list.append(index_list)

	print(f"Selected clusters {selected_clusters} (scores: {[round(v, 4) for c, v in sorted_clusters[:top_k]]}) with {len(selected_cluster_index_list)} total members")

	# Decrypt and score results
	scores = []
	dec_start = time.perf_counter()
	print(f"Selected cluster indices: {selected_cluster_index_list}")
	print(f"Number of encrypted dot product matrices: {len(selected_cluster_encdot_list)}")

	for sel_idx, sel_encdot in zip(selected_cluster_index_list, selected_cluster_encdot_list):
		try:
			sel_decdot = sel_encdot.decrypt()
		except Exception:
			sel_decdot = ctx.decrypt(sel_encdot)
		for c_idx, s_decdot in zip(sel_idx, sel_decdot):
			val = float(s_decdot / 2)
			scores.append((val, c_idx))

	dec_end = time.perf_counter()
	print(f"Total decrypted scores in {dec_end - dec_start:.6f} seconds")

	# Sort and return top-k
	scores.sort(key=lambda x: x[0], reverse=True)
	rank_k = DEFAULT_TOP_K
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

	end = time.perf_counter()
	print(f"Total encrypted query time: {end - start:.6f} seconds")
	print("Top results (decrypted scores):")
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

	feat = normalize_vectors(feat.cpu().numpy().astype(np.float32))

	if use_encryption:
		return perform_encrypted_search(feat, index, metadata, k, cluster_meta_path)
	else:
		return perform_plaintext_search(feat, index, metadata, k, cluster_meta_path)


def main() -> None:
	"""Parse arguments and query index."""
	parser = argparse.ArgumentParser(description="Query FAISS index with AVERAGE cluster search")
	parser.add_argument("--index-path", default="caltech_index.faiss", help="Path to FAISS index")
	parser.add_argument("--meta-path", default="caltech_meta.pkl", help="Path to metadata")
	parser.add_argument("--query-text", help="Text query string")
	parser.add_argument("--query-image", help="Path to query image file")
	parser.add_argument("--k", type=int, default=5, help="Number of top results")
	parser.add_argument("--device", default="cpu", help="cpu or cuda")
	parser.add_argument(
		"--encrypt-query",
		action="store_true",
		help="Use TenSEAL CKKS to encrypt query and compute inner-products",
	)
	parser.add_argument("--cluster-meta-path", default="caltech_cluster_meta.pkl", help="Path to cluster metadata")

	args = parser.parse_args()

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
