"""Query FAISS index with AVERAGE cluster search using CLIP text embeddings."""

import argparse
import pickle
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import faiss
import tenseal as ts
from PIL import Image

from utils import load_clip_model, normalize_vectors, create_ckks_context, extract_tensor_from_model_output, collect_query_images, IS_DEBUG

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

	if IS_DEBUG:
		print(f"Selected clusters {selected_clusters} (scores: {[round(v, 4) for c, v in sorted_clusters[:top_k]]}) with {len(selected_cluster_index_list)} total members")

	# Decrypt and score results
	scores = []
	dec_start = time.perf_counter()
	if IS_DEBUG:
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
	print(f"Total decryption time (s): {dec_end - dec_start:.6f}")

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
			"assigned_cluster": idx_to_cluster.get(idx),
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
	dec_end = time.perf_counter()
	print(f"Step.2 Decrypt cluster scores (s): {dec_end - dec_start:.6f}")

	top_k = min(DEFAULT_TOP_CLUSTER, len(cluster_avgs))
	sorted_clusters = sorted(cluster_avgs.items(), key=lambda x: x[1], reverse=True)
	selected_clusters = [c for c, _ in sorted_clusters[:top_k]]
	if IS_DEBUG:
		print(f"Selected clusters {selected_clusters} (scores: {[round(v, 4) for c, v in sorted_clusters[:top_k]]})")

	# Build the masked query and W rows for selected clusters
	mergeindex_start = time.perf_counter()
	q_block = feat[0].tolist()
	q_mask = []
	for _ in selected_clusters:
		q_mask.extend(q_block)
	enc_q_mask = ts.ckks_vector(ctx, q_mask)

	selected_cluster_vectors = []
	selected_cluster_indices = []
	max_cluster_size = 0
	for c in selected_clusters:
		cluster_inds = cluster_meta["cluster_indices"].get(c, [])
		cluster_vectors = []
		for i in cluster_inds:
			v = np.empty((index.d,), dtype="float32")
			index.reconstruct(i, v)
			cluster_vectors.append(v)
		selected_cluster_vectors.append(cluster_vectors)
		selected_cluster_indices.append(cluster_inds)
		max_cluster_size = max(max_cluster_size, len(cluster_vectors))

	W_rows = []
	row_mapping = []
	for row_idx in range(max_cluster_size):
		row = []
		row_indices = []
		for cluster_idx, cluster_vectors in enumerate(selected_cluster_vectors):
			if row_idx < len(cluster_vectors):
				row.extend(cluster_vectors[row_idx].tolist())
				row_indices.append(selected_cluster_indices[cluster_idx][row_idx])
			else:
				row.extend([0.0] * index.d)
				row_indices.append(None)
		W_rows.append(row)
		row_mapping.append(row_indices)

	# Compute encrypted scores for each row of W
	row_enc_scores = []
	for row in W_rows:
		row_enc_scores.append(enc_q_mask.dot(row))
	mergeindex_end = time.perf_counter()
	print(f"Step.3 Merge cluster vectors and compute encrypted scores (s): {mergeindex_end - mergeindex_start:.6f}")

	# Decrypt row scores and choose top rows
	indexscore_start = time.perf_counter()
	row_scores = []
	for enc_score in row_enc_scores:
		try:
			dec_val = enc_score.decrypt()
		except Exception:
			dec_val = ctx.decrypt(enc_score)
		if isinstance(dec_val, (list, tuple, np.ndarray)):
			row_scores.append(float(dec_val[0]) / 2)
		else:
			row_scores.append(float(dec_val) / 2)
	top_l = min(DEFAULT_TOP_L, len(row_scores))
	sorted_rows = sorted(range(len(row_scores)), key=lambda x: row_scores[x], reverse=True)[:top_l]
	if IS_DEBUG:
		print(f"Selected top rows {sorted_rows} (scores: {[round(row_scores[i], 4) for i in sorted_rows]})")

	# Gather candidate indices from selected clusters and rows
	candidate_ids = []
	for row_idx in sorted_rows:
		for cluster_idx, c in enumerate(selected_clusters):
			idx = row_mapping[row_idx][cluster_idx]
			if idx is not None:
				candidate_ids.append((idx, c))

	# Compute final cosine similarity for candidate indices and sort
	candidate_scores = []
	seen = set()
	for idx, assigned_cluster in candidate_ids:
		if idx in seen:
			continue
		seen.add(idx)
		v = np.empty((index.d,), dtype="float32")
		index.reconstruct(idx, v)
		score = float(np.dot(v, feat[0]))
		candidate_scores.append((score, idx, assigned_cluster))

	candidate_scores.sort(key=lambda x: x[0], reverse=True)
	final_candidates = candidate_scores[:k]
	indexscore_end = time.perf_counter()
	print(f"Step.4 Compute and decrypt index scores (s): {indexscore_end - indexscore_start:.6f}")
	results = []
	for score, idx, cluster in final_candidates:
		meta = metadata[idx]
		results.append(
			{
				"index": int(idx),
				"label": meta.get("label"),
				"dataset_idx": meta.get("dataset_idx"),
				"file_name": meta.get("file_name"),
				"score": float(score),
				"clusters": selected_clusters,
				"assigned_cluster": cluster,
			}
		)
	end = time.perf_counter()
	print(f"Total quick encrypted query time (s): {end - start:.6f}")
	if IS_DEBUG:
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
		# return perform_encrypted_search(feat, index, metadata, k, cluster_meta_path)
		return perform_encrypted_search_quick(feat, index, metadata, k, cluster_meta_path)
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
