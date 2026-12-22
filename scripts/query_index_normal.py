"""Query FAISS index with normal (global) search using CLIP text embeddings."""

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
import matplotlib.pyplot as plt

from utils import load_clip_model, normalize_vectors, create_ckks_context, extract_tensor_from_model_output, collect_query_images, IS_DEBUG

DEFAULT_TOP_K = 5

def save_score_histogram(scores: List[float], hist_image_path: str) -> None:
	"""Save a cosine similarity histogram image from a list of scores."""
	plt.figure(figsize=(8, 6))
	plt.hist(scores, bins=50, color="#4c72b0", edgecolor="black")
	plt.title("Cosine similarity distribution")
	plt.xlabel("Cosine similarity")
	plt.ylabel("Count")
	plt.grid(alpha=0.3)
	
	# Calculate statistics
	scores_array = np.array(scores)
	average = np.mean(scores_array)
	variance = np.var(scores_array)
	maximum = np.max(scores_array)
	
	# Display statistics as text box
	stats_text = f"Average: {average:.6f}\nVariance: {variance:.6f}\nMax: {maximum:.6f}"
	plt.text(0.98, 0.97, stats_text, transform=plt.gca().transAxes,
	         fontsize=10, verticalalignment='top', horizontalalignment='right',
	         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
	
	plt.tight_layout()
	plt.savefig(hist_image_path, dpi=150)
	plt.close()

def perform_plaintext_search(
	feat: np.ndarray,
	index: faiss.Index,
	metadata: List[Dict],
	k: int,
	hist_image: Optional[str] = None,
) -> List[Dict]:
	"""
	Performs plaintext global search on the FAISS index.

	Inputs:
	- feat: Normalized query feature vector.
	- index: FAISS index.
	- metadata: Image metadata.
	- k: Number of results.

	Outputs:
	- List of result dictionaries.
	"""
	if IS_DEBUG:
		print("Performing global index search (plaintext)...")
	# Search for all results (or up to k if k is larger than index size)
	search_k = max(k, index.ntotal)
	D, I = index.search(feat, search_k)
	
	# Collect all scores
	all_scores = []
	for score, idx in zip(D[0], I[0]):
		if idx >= 0:
			all_scores.append((float(score), int(idx)))
	
	# Sort by score (descending)
	all_scores.sort(key=lambda x: x[0], reverse=True)

	if hist_image:
		score_values = [score for score, _ in all_scores]
		save_score_histogram(score_values, hist_image)
	
	# Return top-k results as before
	results = []
	for score, idx in all_scores[:k]:
		meta = metadata[idx]
		result = {
			"index": int(idx),
			"label": meta.get("label"),
			"dataset_idx": meta.get("dataset_idx"),
			"file_name": meta.get("file_name"),
			"score": float(score),
		}
		results.append(result)

	return results


def perform_encrypted_search(
	feat: np.ndarray,
	index: faiss.Index,
	metadata: List[Dict],
	k: int,
	hist_image: Optional[str] = None,
) -> List[Dict]:
	"""
	Performs encrypted global search using TenSEAL CKKS.

	Inputs:
	- feat: Normalized query feature vector.
	- index: FAISS index.
	- metadata: Image metadata.
	- k: Number of results.

	Outputs:
	- List of result dictionaries.
	"""
	if IS_DEBUG:
		print("Creating TenSEAL CKKS context and encrypting query vector...")
	start = time.perf_counter()
	ctx = create_ckks_context()
	enc_start = time.perf_counter()
	enc_q = ts.ckks_vector(ctx, feat[0])
	enc_end = time.perf_counter()
	if IS_DEBUG:
		print(f"Query Encryption time (s): {enc_end - enc_start:.6f}")

	# Build a matrix of all index vectors and compute encrypted dot products via matmul.
	iter_indices = list(range(index.ntotal))
	if IS_DEBUG:
		print(f"Computing encrypted dot products for {len(iter_indices)} index vectors...")
	mat = []
	dim = index.d
	dot_start = time.perf_counter()
	for i in iter_indices:
		try:
			v = index.reconstruct(i)
		except Exception:
			v = np.empty((dim,), dtype="float32")
			index.reconstruct(i, v)
		mat.append(v)
	enc_dot_list = []
	if len(mat) == 0:
		selected_indices = iter_indices
	else:
		for mt in mat:
			enc_dot = enc_q.dot(mt)
			enc_dot_list.append(enc_dot)
		# mat = np.vstack(mat).T
		# enc_dot_list = enc_q.matmul(mat.tolist())
		selected_indices = iter_indices
	dot_end = time.perf_counter()
	print(f"Computed encrypted dot products (matmul)(s): {dot_end - dot_start:.6f}")
	# Decryption
	scores = []
	dec_start = time.perf_counter()
	if IS_DEBUG:
		print(f"Selected indices: {selected_indices}")
	
	if hasattr(enc_dot_list, "decrypt") and not isinstance(enc_dot_list, list):
		# Matmul result: decrypt once to get all scores
		dec_array = np.array(enc_dot_list.decrypt(), dtype=np.float32)
		print(f"Decrypted {len(dec_array)} scores (matmul) in {time.perf_counter() - dec_start:.6f} seconds")
		for i, val_raw in zip(selected_indices, dec_array):
			scores.append((float(val_raw), i))
	else:
		if IS_DEBUG:
			print(f"length of enc_dot_list: {len(enc_dot_list)}")
		for i, enc_dot in zip(selected_indices, enc_dot_list):
			try:
				dec = enc_dot.decrypt()
			except Exception:
				dec = ctx.decrypt(enc_dot)
			if isinstance(dec, (list, tuple, np.ndarray)):
				val_raw = float(dec[0])
			else:
				val_raw = float(dec)
			scores.append((val_raw, i))
	dec_end = time.perf_counter()
	print(f"Decrypted scores for {len(scores)} (s): {dec_end - dec_start:.6f}")
	# print(f"Total decryption time (s): {dec_end - dec_start:.6f}")

	if hist_image:
		score_values = [score for score, _ in scores]
		save_score_histogram(score_values, hist_image)

	# Sort and return top-k
	scores.sort(key=lambda x: x[0], reverse=True)
	
	# # Print top 10
	# if IS_DEBUG:
	# 	print(f"\nTotal scores computed: {len(scores)}")
	# 	print("\n=== Top 10 by cosine similarity ===")
	# 	for i, (val, idx) in enumerate(scores[:10], 1):
	# 		meta = metadata[idx]
	# 		print(f"{i:3d}. Score: {val:.6f}, Index: {idx}, Label: {meta.get('label')}, File: {meta.get('file_name')}")
		
	# 	# Print bottom 10
	# 	print("\n=== Bottom 10 by cosine similarity ===")
	# 	for i, (val, idx) in enumerate(scores[-10::-1], 1):
	# 		meta = metadata[idx]
	# 		print(f"{i:3d}. Score: {val:.6f}, Index: {idx}, Label: {meta.get('label')}, File: {meta.get('file_name')}")
	
	topk = scores[:k]
	results = []
	for val, idx in topk:
		meta = metadata[idx]
		result = {
			"index": int(idx),
			"label": meta.get("label"),
			"dataset_idx": meta.get("dataset_idx"),
			"file_name": meta.get("file_name"),
			"score": float(val),
		}
		results.append(result)
	
	end = time.perf_counter()
	if IS_DEBUG:
		print(f"\nTotal encrypted query time (s): {end - start:.6f}")
	if IS_DEBUG:
		print("Top results (decrypted scores):")
		for r in results:
			print(r)
	else:
		result_index_list = [r["index"] for r in results]
		print(f"Top {k} results indices: {result_index_list}")
	return results

def query_index(
	index_path: str,
	meta_path: str,
	query_text: Optional[str] = None,
	query_image_path: Optional[str] = None,
	k: int = 5,
	device: str = "cpu",
	use_encryption: bool = False,
	hist_image: Optional[str] = None,
) -> List[Dict]:
	"""
	Queries the FAISS index with text or image using CLIP embeddings (normal search).

	Inputs:
	- index_path: Path to the FAISS index.
	- meta_path: Path to metadata.
	- query_text: Text query string (mutually exclusive with query_image_path).
	- query_image_path: Path to query image (mutually exclusive with query_text).
	- k: Number of top results to return.
	- device: Device for model ('cpu' or 'cuda').
	- use_encryption: Whether to use TenSEAL encryption.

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

	if IS_DEBUG:
		print(f"Loading CLIP model on {device}...")
	model, processor = load_clip_model(device)

	if IS_DEBUG:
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
		if IS_DEBUG:
			print(f"Processing image query: '{query_image_path}'")
		image = Image.open(query_image_path).convert("RGB")
		inputs = processor(images=image, return_tensors="pt")
		pixel_values = inputs["pixel_values"].to(device)
		with torch.no_grad():
			feat = model.get_image_features(pixel_values=pixel_values)

	feat = extract_tensor_from_model_output(feat)
	feat = normalize_vectors(feat.cpu().numpy().astype(np.float32))

	if use_encryption:
		return perform_encrypted_search(feat, index, metadata, k, hist_image=hist_image)
	else:
		return perform_plaintext_search(feat, index, metadata, k, hist_image=hist_image)


def main() -> None:
	"""Parse arguments and query index."""
	parser = argparse.ArgumentParser(description="Query FAISS index with normal (global) search")
	parser.add_argument("--index-path", default="caltech_index.faiss", help="Path to FAISS index")
	parser.add_argument("--meta-path", default="caltech_meta.pkl", help="Path to metadata")
	parser.add_argument("--query-text", help="Text query string")
	parser.add_argument("--query-image", help="Path to query image file")
	parser.add_argument("--query-imagedir", help="Path to directory containing query jpg files")
	parser.add_argument("--k", type=int, default=5, help="Number of top results")
	parser.add_argument("--hist-image", help="Path to save cosine similarity histogram image")
	parser.add_argument("--device", default="cpu", help="cpu or cuda")
	parser.add_argument(
		"--encrypt-query",
		action="store_true",
		help="Use TenSEAL CKKS to encrypt query and compute inner-products",
	)

	args = parser.parse_args()

	if args.query_imagedir and args.query_image:
		raise ValueError("Cannot provide both --query-image and --query-imagedir")
	if args.query_imagedir and args.query_text:
		raise ValueError("Cannot provide both --query-text and --query-imagedir")
	if args.query_imagedir:
		image_paths = collect_query_images(args.query_imagedir)
		for image_path in image_paths:
			print(f"\n=== Query image: {image_path} ===")
			ret = query_index(
				args.index_path,
				args.meta_path,
				query_image_path=image_path,
				k=args.k,
				device=args.device,
				use_encryption=args.encrypt_query,
				hist_image=args.hist_image,
			)
			for r in ret:
				print(r)
	else:
		ret = query_index(
			args.index_path,
			args.meta_path,
			query_text=args.query_text,
			query_image_path=args.query_image,
			k=args.k,
			device=args.device,
			use_encryption=args.encrypt_query,
			hist_image=args.hist_image,
		)
		for r in ret:
			print(r)

if __name__ == "__main__":
	main()
