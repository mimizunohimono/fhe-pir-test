"""Build and query a FAISS index from Caltech-101 using CLIP image embeddings.

This script:
- Builds image embeddings with the Hugging Face CLIP model
- (Optionally) reduces dimensionality / clusters with UMAP + KMeans
- Stores a FAISS inner-product index (normalized vectors => cosine)
- Can run plaintext or TenSEAL-encrypted queries against the index

Usage examples:
	# build a small index for testing
	python ./scripts/build_faiss_caltech101.py --mode build --subset 200

	# query with text
	python ./scripts/build_faiss_caltech101.py --mode query --query-text "black accordion"
"""

import argparse
import os
import pickle
import time
from typing import Dict, List, Optional

from functorch import dim
from tqdm import tqdm

import numpy as np
import torch
import faiss
from torchvision.datasets import Caltech101
from transformers import CLIPProcessor, CLIPModel
import tenseal as ts
from umap import UMAP
from sklearn.cluster import KMeans
from PIL import Image

OUTPUT_FAISS = "faiss/"
OUTPUT_PKL = "pkl/"

# TenSEAL CKKS defaults
DEFAULT_POLY_MOD_DEGREE = 8192
DEFAULT_COEFF_MOD_BIT_SIZES = [60, 40, 40, 60]
DEFAULT_TOP_CLUSTER = 1
DEFAULT_TOP_K = 3

DEBUG_MODE = False


def _load_clip_model(device: str = "cuda"):
	"""Load CLIP model and processor."""
	model_name = "openai/clip-vit-base-patch32"
	model = CLIPModel.from_pretrained(model_name)
	processor = CLIPProcessor.from_pretrained(model_name)
	model.to(device)
	model.eval()
	return model, processor


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
	"""L2-normalize row-wise vectors."""
	norms = np.linalg.norm(vectors, axis=1, keepdims=True)
	return vectors / (norms + 1e-10)


def _create_ckks_context(
	poly_mod_degree: int = DEFAULT_POLY_MOD_DEGREE,
	coeff_mod_bit_sizes: List[int] = DEFAULT_COEFF_MOD_BIT_SIZES,
) -> ts.Context:
	"""Create and return a TenSEAL CKKS context."""
	ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_mod_degree, coeff_mod_bit_sizes)
	ctx.global_scale = 2 ** 45
	ctx.generate_galois_keys()
	ctx.generate_relin_keys()
	return ctx

def build_index(
	root: str,
	index_path: str,
	meta_path: str,
	subset: Optional[int] = None,
	batch_size: int = 32,
	device: str = "cuda",
	umap_3d: bool = False,
	umap_path: str = "caltech_umap_3d.npy",
	umap_dim: Optional[int] = None,
	n_clusters: Optional[int] = None,
	max_cluster_size: Optional[int] = None,
	cluster_meta_path: str = "pkl/caltech_cluster_meta.pkl",
	umap_model_path: str = "pkl/caltech_umap_model.pkl",
) -> None:
	"""
	Builds a FAISS index from Caltech-101 images using CLIP embeddings.

	Inputs:
	- root: Root directory for the dataset.
	- index_path: Path to save the FAISS index.
	- meta_path: Path to save metadata.
	- subset: Optional limit on number of images.
	- batch_size: Batch size for processing.
	- device: Device for model ('cpu' or 'cuda').
	- umap_3d: Whether to compute 3D UMAP.
	- umap_path: Path for 3D UMAP coordinates.
	- umap_dim: Dimensionality for UMAP clustering.
	- n_clusters: Number of clusters.
	- max_cluster_size: If set, split clusters larger than this size into smaller clusters.
	- cluster_meta_path: Path for cluster metadata.
	- umap_model_path: Path for UMAP model.

	Outputs:
	- Saves FAISS index, metadata, and optional UMAP/cluster data.

	Processing:
	- Loads Caltech-101 dataset.
	- Extracts CLIP image features.
	- Optionally applies UMAP and clustering.
	- Builds and saves FAISS index.
	"""
	print(f"Loading Caltech-101 dataset into {root} (download if needed)")
	if not os.path.exists(root):
		os.makedirs(root)
		dataset = Caltech101(root=root, download=True)
	else:
		dataset = Caltech101(root=root, download=False)
	total = len(dataset)
	if subset is not None:
		total = min(total, int(subset))
	print(f"Using {total} images")

	print(f"Loading CLIP model on {device}...")
	model, processor = _load_clip_model(device)

	features_list: List[np.ndarray] = []
	metadata: List[Dict] = []
	
	# Track statistics by category
	category_counts: Dict[int, int] = {i: 0 for i in range(len(dataset.categories))}
	total_successful = 0

	def iter_images():
		i = 0
		caltech_path = "caltech101/101_ObjectCategories/"
		for idx, (img, label) in enumerate(dataset):	
			# label is the category index, use it directly
			category = dataset.categories[label]
			label_idx = dataset.index[idx]
			file_name = caltech_path + category + "/" + "image_" + str(label_idx).zfill(4) + ".jpg"
				
			yield img, label, i, file_name
			i += 1
			if i >= total:
				break

	batch_imgs: List = []
	batch_meta: List[Dict] = []
	with torch.no_grad():
		for img, label, ds_idx, file_name in tqdm(iter_images(), total=total, desc="Images"):
			batch_imgs.append(img)
			batch_meta.append({"dataset_idx": ds_idx, "label": label, "file_name": file_name})
			if len(batch_imgs) >= batch_size:
				inputs = processor(images=batch_imgs, return_tensors="pt")
				pixel_values = inputs["pixel_values"].to(device)
				output = model.get_image_features(pixel_values=pixel_values)
				# Ensure we get a 2D tensor (batch_size, embedding_dim)
				if isinstance(output, torch.Tensor):
					feats = output
				else:
					# For BaseModelOutputWithPooling, try to extract the image embeddings
					if hasattr(output, 'image_embeddings'):
						feats = output.image_embeddings
					elif hasattr(output, 'pooler_output'):
						feats = output.pooler_output
					else:
						# Fallback: try to get the output as a tensor
						feats = torch.Tensor(output)
				feats = feats.cpu().numpy().astype(np.float32)
				if feats.ndim > 2:
					# If still 3D, take the mean or first element across sequence dimension
					feats = feats.reshape(feats.shape[0], -1) if feats.shape[0] == len(batch_imgs) else feats[:, 0, :]
				feats = _normalize_vectors(feats)
				features_list.append(feats.astype(np.float32))
				# Count successful images by category
				for meta in batch_meta:
					category_counts[meta["label"]] += 1
				metadata.extend(batch_meta)
				batch_imgs = []
				batch_meta = []

		# process leftovers
		if batch_imgs:
			inputs = processor(images=batch_imgs, return_tensors="pt")
			pixel_values = inputs["pixel_values"].to(device)
			output = model.get_image_features(pixel_values=pixel_values)
			# Ensure we get a 2D tensor (batch_size, embedding_dim)
			if isinstance(output, torch.Tensor):
				feats = output
			else:
				# For BaseModelOutputWithPooling, try to extract the image embeddings
				if hasattr(output, 'image_embeddings'):
					feats = output.image_embeddings
				elif hasattr(output, 'pooler_output'):
					feats = output.pooler_output
				else:
					# Fallback: try to get the output as a tensor
					feats = torch.Tensor(output)
			feats = feats.cpu().numpy().astype(np.float32)
			if feats.ndim > 2:
				# If still 3D, take the mean or first element across sequence dimension
				feats = feats.reshape(feats.shape[0], -1) if feats.shape[0] == len(batch_imgs) else feats[:, 0, :]
			feats = _normalize_vectors(feats)
			features_list.append(feats)
			# Count successful images by category
			for meta in batch_meta:
				category_counts[meta["label"]] += 1
			metadata.extend(batch_meta)

	vectors = np.vstack(features_list).astype(np.float32)
	dim = vectors.shape[1]
	print(f"Built embeddings matrix {vectors.shape} (dim={dim})")
	
	# Print category statistics
	total_successful = len(metadata)
	print(f"\n=== Image Processing Statistics ===")
	print(f"Total processed: {total_successful} / {total}")
	print(f"Success rate: {total_successful / total * 100:.2f}%")
	print(f"\nImages by category:")
	categories_with_images = 0
	for cat_idx in range(len(dataset.categories)):
		count = category_counts[cat_idx]
		if count > 0:
			categories_with_images += 1
			print(f"  {cat_idx:3d}. {dataset.categories[cat_idx]:30s}: {count:4d} images")
	print(f"\nCategories with images: {categories_with_images} / {len(dataset.categories)}")
	print(f"{'=' * 40}\n")

	if umap_3d:
		print("Computing 3D UMAP coordinates...")
		umapper = UMAP(n_components=3, random_state=42)
		coords = umapper.fit_transform(vectors)
		np.save(umap_path, coords)
		print(f"Saved 3D UMAP coordinates to {umap_path}")

	cluster_meta = None
	if umap_dim is not None:
		print(f"Computing UMAP (n_components={umap_dim}) for clustering...")
		umapper_full = UMAP(n_components=umap_dim, random_state=42)
		umap_embeddings = umapper_full.fit_transform(vectors)
		with open(umap_model_path, "wb") as f:
			pickle.dump(umapper_full, f)
		print(f"Saved UMAP model to {umap_model_path}")

	if (umap_dim is not None) and (n_clusters is not None and n_clusters > 0):
		print(f"Clustering into {n_clusters} clusters (KMeans)...")
		kmeans = KMeans(n_clusters=n_clusters, random_state=42)
		labels = kmeans.fit_predict(umap_embeddings)

		# Recursively split clusters that exceed max_cluster_size
		def _split_large_cluster(indices: List[int], next_cluster_id: int):
			"""Split a cluster into smaller clusters if it exceeds max_cluster_size.

			Returns:
			- list of (cluster_id, indices) tuples for the final clusters
			- next available cluster id
			"""
			if max_cluster_size is None or len(indices) <= max_cluster_size:
				return [(next_cluster_id, indices)], next_cluster_id + 1

			# Determine how many subclusters are needed to satisfy the size constraint
			n_sub = int(np.ceil(len(indices) / max_cluster_size))
			# Ensure we do not ask KMeans for more clusters than points
			n_sub = max(2, min(n_sub, len(indices)))
			km = KMeans(n_clusters=n_sub, random_state=42)
			sub_labels = km.fit_predict(umap_embeddings[indices])

			clusters = []
			for sub_id in range(n_sub):
				sub_inds = [indices[i] for i, l in enumerate(sub_labels) if l == sub_id]
				if not sub_inds:
					continue
				# Recursively split if still too large
				sub_clusters, next_cluster_id = _split_large_cluster(sub_inds, next_cluster_id)
				clusters.extend(sub_clusters)
			return clusters, next_cluster_id

		# Build raw clusters from the initial KMeans result
		raw_clusters: Dict[int, List[int]] = {}
		for idx, c in enumerate(labels):
			raw_clusters.setdefault(int(c), []).append(idx)

		cluster_index_files = {}
		cluster_indices: Dict[int, List[int]] = {}
		representatives: Dict[int, Optional[int]] = {}
		centroids: List[List[float]] = []
		labels_out: List[int] = [-1] * len(labels)

		next_cluster_id = 0
		for base_c, inds in raw_clusters.items():
			split_clusters, next_cluster_id = _split_large_cluster(inds, next_cluster_id)
			for cid, cid_inds in split_clusters:
				# Compute centroid in UMAP space and select representative
				cluster_umap = umap_embeddings[cid_inds]
				cent = np.mean(cluster_umap, axis=0)
				dists = np.linalg.norm(cluster_umap - cent, axis=1)
				rep_local = int(np.argmin(dists))
				rep_global = cid_inds[rep_local]

				centroids.append(cent.tolist())
				cluster_indices[cid] = cid_inds
				representatives[cid] = int(rep_global)

				# Save labels for later use/inspection
				for i in cid_inds:
					labels_out[i] = cid

				# Write per-cluster FAISS index
				subvecs = vectors[cid_inds]
				sub_index = faiss.IndexFlatIP(dim)
				sub_index.add(subvecs.astype(np.float32))
				cluster_file = OUTPUT_FAISS + f"{os.path.splitext(index_path)[0]}.cluster{cid}.faiss"
				faiss.write_index(sub_index, cluster_file)
				cluster_index_files[cid] = cluster_file

		cluster_meta = {
			"labels": labels_out,
			"centroids": centroids,
			"cluster_indices": cluster_indices,
			"cluster_index_files": cluster_index_files,
			"representatives": representatives,
		}
		# Log cluster sizes for visibility
		total_clusters = len(cluster_indices)
		print(f"Built {total_clusters} clusters")
		print("Cluster sizes (cluster_id: size):")
		for cid, inds in sorted(cluster_indices.items()):
			print(f"  {cid}: {len(inds)}")
		with open(cluster_meta_path, "wb") as f:
			pickle.dump(cluster_meta, f)
		print(f"Saved cluster metadata to {cluster_meta_path}")

	print("Creating FAISS IndexFlatIP (inner-product on normalized vectors)...")
	index = faiss.IndexFlatIP(dim)
	index.add(vectors)
	print(f"Index contains {index.ntotal} vectors")

	print(f"Saving index to {index_path} and metadata to {meta_path}...")
	faiss.write_index(index, index_path)
	with open(meta_path, "wb") as f:
		pickle.dump(metadata, f)
	print("Done.")

def query_index(
	root: str,
	index_path: str,
	meta_path: str,
	query_text: str,
	k: int = 5,
	device: str = "cuda",
	use_encryption: bool = False,
	cluster_search_method: Optional[str] = None,
	cluster_meta_path: str = "caltech_cluster_meta.pkl",
	umap_model_path: str = "caltech_umap_model.pkl",
	ckks_debug: bool = False,
) -> List[Dict]:
	"""
	Queries the FAISS index with text using CLIP embeddings.

	Inputs:
	- root: Root directory (not used in query).
	- index_path: Path to the FAISS index.
	- meta_path: Path to metadata.
	- query_text: Text query string.
	- k: Number of top results to return.
	- device: Device for model ('cpu' or 'cuda').
	- use_encryption: Whether to use TenSEAL encryption.
	- cluster_search_method: Cluster search method ('tiptoe' or 'average').
	- cluster_meta_path: Path to cluster metadata.
	- umap_model_path: Path to UMAP model.
	- ckks_debug: Debug flag for CKKS.

	Outputs:
	- List of dictionaries with query results (index, label, file_name, score, etc.).

	Processing:
	- Loads model, index, and metadata.
	- Extracts text features from query.
	- Optionally selects cluster.
	- Performs search (plaintext or encrypted).
	- Formats and returns results.
	"""
	if not os.path.exists(index_path):
		raise FileNotFoundError(f"Index file not found: {index_path}")
	if not os.path.exists(meta_path):
		raise FileNotFoundError(f"Meta file not found: {meta_path}")

	print(f"Loading CLIP model on {device}...")
	model, processor = _load_clip_model(device)

	print(f"Loading index from {index_path}...")
	index = faiss.read_index(index_path)
	with open(meta_path, "rb") as f:
		metadata = pickle.load(f)

	cluster_meta = None
	umap_model = None
	if cluster_search_method:
		if not os.path.exists(cluster_meta_path):
			raise FileNotFoundError(f"Cluster meta file not found: {cluster_meta_path}")
		with open(cluster_meta_path, "rb") as f:
			cluster_meta = pickle.load(f)
		if cluster_search_method == "tiptoe":
			if not os.path.exists(umap_model_path):
				raise FileNotFoundError(f"UMAP model file not found: {umap_model_path}")
			with open(umap_model_path, "rb") as f:
				umap_model = pickle.load(f)

	print(f"Processing text query: '{query_text}'")
	inputs = processor(text=[query_text], return_tensors="pt")
	input_ids = inputs["input_ids"].to(device)
	with torch.no_grad():
		output = model.get_text_features(input_ids=input_ids)
		if isinstance(output, torch.Tensor):
			feat = output
		else:
			if hasattr(output, 'text_embeddings'):
				feat = output.text_embeddings
			elif hasattr(output, 'pooler_output'):
				feat = output.pooler_output
			else:
				feat = torch.Tensor(output)
		feat = feat.cpu().numpy().astype(np.float32)
		if feat.ndim > 2:
			feat = feat.reshape(feat.shape[0], -1) if feat.shape[0] == 1 else feat[:, 0, :]
	feat = _normalize_vectors(feat)

	cluster_top_k = DEFAULT_TOP_CLUSTER  # Number of top clusters to select
	selected_clusters = None
	selected_cluster_indices = None
	idx_to_cluster = {}
	selected_cluster_encdot_list = None
 
	if cluster_search_method == "tiptoe":
		cluster_start = time.perf_counter()
		q_umap = umap_model.transform(feat)
		centroids = np.array(cluster_meta["centroids"])
		dists = np.linalg.norm(centroids - q_umap, axis=1)
		# Select top clusters by distance
		top_k = min(cluster_top_k, len(np.unique(list(cluster_meta["cluster_indices"].keys()))))
		top_cluster_indices = np.argsort(dists)[:top_k]
		selected_clusters = [int(c) for c in top_cluster_indices]
		# Combine indices from all Top5 clusters
		selected_cluster_indices = []
		for c in selected_clusters:
			cluster_inds = cluster_meta["cluster_indices"].get(c, [])
			for idx in cluster_inds:
				selected_cluster_indices.append(idx)
				idx_to_cluster[idx] = c
		cluster_end = time.perf_counter()
		print(f"Cluster distances (sorted): {np.sort(dists)[:top_k]}")
		print(f"Cluster selection time: {cluster_end - cluster_start:.6f} seconds")
		print(f"Selected clusters {selected_clusters} with {len(selected_cluster_indices)} total members")

	elif cluster_search_method == "average":
		# CKKS context for encrypted cluster selection
		ctx = _create_ckks_context()
		enc_q = ts.ckks_vector(ctx, feat[0])
		
		# 1. Encrypted query dot products and cluster averages computation (time measurement)
		cluster_enc_aves = {}
		cluster_encdot_list = {}
		dot_start = time.perf_counter()
		for c, inds in cluster_meta["cluster_indices"].items():
			if c % 100 == 0:
				print(f"Processing cluster {c} ...")
			# Build a matrix of cluster vectors (shape: dim x n)
			mat = []
			for i in inds:
				v = np.empty((index.d,), dtype="float32")
				index.reconstruct(i, v)
				mat.append(v)

			if len(mat) == 0:
				# Empty cluster
				cluster_enc_aves[c] = 0
				cluster_encdot_list[c] = None
				continue

			mat = np.vstack(mat).T  # shape: (dim, n)
			enc_mat = enc_q.matmul(mat.tolist())

			# Compute encrypted average dot product for this cluster
			# (average over encrypted vector elements, then scale)
			# ones = [1.0] * len(inds)
			# enc_ave = enc_mat.dot(ones) * (1.0 / len(inds))
			enc_ave = enc_mat.sum() * (1.0 / len(inds))
			cluster_enc_aves[c] = enc_ave
			cluster_encdot_list[c] = enc_mat
		dot_end = time.perf_counter()
		print(f"Encrypted dot products and averages computation time: {dot_end - dot_start:.6f} seconds")
		
		# 2. Decryption of the computed ciphertexts (time measurement)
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
		top_k = min(cluster_top_k, len(cluster_averages))
		sorted_clusters = sorted(cluster_averages.items(), key=lambda x: x[1], reverse=True)
		selected_clusters = [c for c, _ in sorted_clusters[:top_k]]
		# Combine indices and encrypted dot products from all Top-k clusters
		selected_cluster_indices = []
		selected_cluster_encdot_list = []
		for c in selected_clusters:
			cluster_inds = cluster_meta["cluster_indices"].get(c, [])
			for idx in cluster_inds:
				selected_cluster_indices.append(idx)
				idx_to_cluster[idx] = c
			enc_dot_mat = cluster_encdot_list.get(c)
			if enc_dot_mat is not None:
				selected_cluster_encdot_list.append(enc_dot_mat)
		print(f"Selected clusters {selected_clusters} (scores: {[round(v, 4) for c, v in sorted_clusters[:top_k]]}) with {len(selected_cluster_indices)} total members")

	if use_encryption:
		return _perform_encrypted_search(
			feat, index, metadata, k, selected_clusters, selected_cluster_indices, idx_to_cluster, selected_cluster_encdot_list, cluster_search_method, cluster_meta, ckks_debug
		)
	else:
		return _perform_plaintext_search(
			feat, index, metadata, k, selected_clusters, selected_cluster_indices, idx_to_cluster, cluster_search_method, cluster_meta
		)


def _encrypted_matmul_chunked(ctx: ts.Context, slots: int, plain_vec: List[float], matrix: List[List[float]]) -> np.ndarray:
	"""Chunked matmul for TenSEAL CKKS.

	TenSEAL disables matmul on chunked vectors, so if the input vector is longer
	than the number of slots, we split into chunks that fit into a single
	ciphertext and average the results.

	Args:
		ctx: TenSEAL context.
		slots: Number of slots available in a single ciphertext.
		plain_vec: Plaintext vector (length = number of rows of matrix).
		matrix: Plaintext matrix as list of rows.

	Returns:
		A numpy array of length = number of columns in the matrix.
	"""
	n_cols = len(matrix[0]) if matrix else 0
	result = np.zeros(n_cols, dtype=np.float32)

	for start in range(0, len(plain_vec), slots):
		end = min(start + slots, len(plain_vec))
		block_vec = plain_vec[start:end]
		block_mat = matrix[start:end]
		enc_block = ts.ckks_vector(ctx, block_vec)
		enc_res = enc_block.matmul(block_mat)
		dec = enc_res.decrypt()
		result += np.array(dec, dtype=np.float32) / 2  # CKKS scaling

	return result


def _perform_encrypted_search(
	feat: np.ndarray,
	index: faiss.Index,
	metadata: List[Dict],
	k: int,
	selected_clusters: Optional[List[int]],
	selected_cluster_indices: Optional[List[int]],
	idx_to_cluster: Dict[int, int],
	selected_cluster_encdot_list: Optional[List[ts.CKKSVector]],
	cluster_search_method: Optional[str],
	cluster_meta: Optional[Dict],
	ckks_debug: bool,
) -> List[Dict]:
	"""
	Performs encrypted search using TenSEAL CKKS.

	Inputs:
	- feat: Normalized query feature vector.
	- index: FAISS index.
	- metadata: Image metadata.
	- k: Number of results.
	- selected_clusters: List of selected cluster IDs.
	- selected_cluster_indices: Indices in selected clusters.
	- idx_to_cluster: Mapping from index to cluster ID.
	- selected_cluster_encdot_list: Encrypted dot products for cluster method.
	- cluster_search_method: Cluster search method.
	- cluster_meta: Cluster metadata.
	- ckks_debug: Debug flag.

	Outputs:
	- List of result dictionaries.

	Processing:
	- Sets up TenSEAL context.
	- Encrypts query vector.
	- Computes encrypted dot products.
	- Decrypts and ranks results.
	"""
	print("Creating TenSEAL CKKS context and encrypting query vector...")
	start = time.perf_counter()
	# poly_mod_degree = 8192
	# coeff_mod_bit_sizes = [60, 40, 40, 60]
	# ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_mod_degree, coeff_mod_bit_sizes)
	# ctx.global_scale = 2 ** 45
	# ctx.generate_galois_keys()
	# ctx.generate_relin_keys()
	ctx = _create_ckks_context()
	enc_start = time.perf_counter()
	enc_q = ts.ckks_vector(ctx, feat[0])
	enc_end = time.perf_counter()
	print(f"Query Encryption time: {enc_end - enc_start:.6f} seconds")

	scores = []
	enc_dot_list = []
	# ensure cluster indices list is defined for zipping later
	if selected_cluster_indices is None:
		selected_cluster_indices = list(range(index.ntotal))
		idx_to_cluster = {i: None for i in range(index.ntotal)}
	
	if cluster_search_method == "no":

		# Build a matrix of all index vectors and compute encrypted dot products via matmul.
		# TenSEAL expects a matrix with shape (dim, n).
		iter_indices = list(range(index.ntotal))
		mat = []
		for i in iter_indices:
			try:
				v = index.reconstruct(i)
			except Exception:
				v = np.empty((index.d,), dtype="float32")
				index.reconstruct(i, v)
			mat.append(v)

		if len(mat) == 0:
			enc_dot_list = []
		else:
			mat = np.vstack(mat).T
			dot_start = time.perf_counter()
			enc_dot_list = enc_q.matmul(mat.tolist())
			dot_end = time.perf_counter()
			print(f"Computed encrypted dot products (matmul) in {dot_end - dot_start:.6f} seconds")
		selected_cluster_indices = iter_indices
	elif cluster_search_method == "average":
		## Already computed
		enc_dot_list = selected_cluster_encdot_list
	elif cluster_search_method == "tiptoe":
		# Build a matrix W from ALL clusters, then mask to a single selected cluster.
		# This lets us compute encrypted dot-products for any selected cluster without
		# rebuilding W.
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

		# Build W: each row corresponds to a (cluster, dim) pair; each column corresponds to a position within the cluster
		W: List[List[float]] = []
		for vecs in cluster_vecs:
			for d in range(dim):
				row = []
				for i in range(max_cluster_size):
					if i < len(vecs):
						row.append(float(vecs[i][d]))
					else:
						row.append(0.0)
				W.append(row)
		print(f"Constructed padded matrix W with shape ({len(W)}, {len(W[0])}) for matmul")

		# For each selected cluster k, mask the query to the k-th block of W.
		# We then compute the matmul in chunks to avoid hitting the CKKS slot limit.
		slots = DEFAULT_POLY_MOD_DEGREE// 2
		mask = [0.0] * (len(all_clusters) * dim)
		for c in selected_clusters:
			k_idx = cluster_to_block[c]
			head = k_idx * dim
			mask[head : head + dim] = feat[0].tolist()

		dot_start = time.perf_counter()
		dec = _encrypted_matmul_chunked(ctx, slots, mask, W)
		dot_end = time.perf_counter()
		print(f"Computed encrypted dot products for cluster {c} (chunked matmul) in {dot_end - dot_start:.6f} seconds")

		# Decrypted scores (one score per position in the cluster)
		for row, global_idx in enumerate(cluster_globals[k_idx]):
			scores.append((float(dec[row]), global_idx))

		# We already decrypted the scores for tiptoe clustering.
		enc_dot_list = None
	else:
		raise ValueError(f"Unknown cluster search method: {cluster_search_method}")
	# Scoring
	if cluster_search_method != "tiptoe":
		dec_start = time.perf_counter()
		# Handle both per-item CKKS vectors (list) and a single CKKSVector from matmul
		print(f"Selected cluster indices: {selected_cluster_indices}")
		
		if hasattr(enc_dot_list, "decrypt") and not isinstance(enc_dot_list, list):
			# Matmul result: decrypt once to get all scores
			dec_array = np.array(enc_dot_list.decrypt(), dtype=np.float32) / 2
			print(f"Decrypted {len(dec_array)} scores (matmul) in {time.perf_counter() - dec_start:.6f} seconds")
			for i, val_raw in zip(selected_cluster_indices, dec_array):
				scores.append((float(val_raw), i))
		else:
			print(f"length of enc_dot_list: {len(enc_dot_list)}")
			for i, enc_dot in zip(selected_cluster_indices, enc_dot_list):
				try:
					dec = enc_dot.decrypt()
				except Exception:
					dec = ctx.decrypt(enc_dot)
				## Divide by 2 to account for inner-product scaling in CKKS
				if isinstance(dec, (list, tuple, np.ndarray)):
					val_raw = float(dec[0] / 2)
				else:
					val_raw = float(dec / 2)
				scores.append((val_raw, i))
		dec_end = time.perf_counter()
		print(f"Total decrypted scores in {dec_end - dec_start:.6f} seconds")   
	# Tiptoe already decrypted scores in the block above
	scores.sort(key=lambda x: x[0], reverse=True)
	score_topk = [f"{round(s[0], 4)}, {s[1]}" for s in scores[:k]]
	print(f"Top {k} scores (decrypted): {score_topk}")
	topk = scores[:DEFAULT_TOP_K]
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
		if selected_clusters is not None:
			result["clusters"] = selected_clusters
			if idx in idx_to_cluster:
				result["assigned_cluster"] = idx_to_cluster[idx]
		results.append(result)
	end = time.perf_counter()
	print(f"Total encrypted query time: {end - start:.6f} seconds")
	print("Top results (decrypted scores):")
	for r in results:
		print(r)
	return results

def _perform_plaintext_search(
	feat: np.ndarray,
	index: faiss.Index,
	metadata: List[Dict],
	k: int,
	selected_clusters: Optional[List[int]],
	selected_cluster_indices: Optional[List[int]],
	idx_to_cluster: Dict[int, int],
	cluster_search_method: Optional[str],
	cluster_meta: Optional[Dict],
) -> List[Dict]:
	"""
	Performs plaintext search on the FAISS index.

	Inputs:
	- feat: Normalized query feature vector.
	- index: FAISS index.
	- metadata: Image metadata.
	- k: Number of results.
	- selected_clusters: List of selected cluster IDs.
	- selected_cluster_indices: Indices in selected clusters.
	- idx_to_cluster: Mapping from index to cluster ID.
	- cluster_search_method: Cluster search method.
	- cluster_meta: Cluster metadata.

	Outputs:
	- List of result dictionaries.

	Processing:
	- Searches the index for top-k matches in selected clusters.
	- Formats results.
	"""
	results = []  # Initialize results to avoid UnboundLocalError
	if cluster_search_method and cluster_meta is not None and selected_clusters is not None:
		# Search across all selected clusters and merge results
		print(f"Searching across {len(selected_clusters)} selected clusters with {len(selected_cluster_indices)} total members...")
		if len(selected_cluster_indices) > 0:
			# Perform global search but filter to selected indices
			results_dict = {}  # Use dict to avoid duplicate indices
			for c in selected_clusters:
				cluster_file = cluster_meta["cluster_index_files"].get(c)
				cluster_inds = cluster_meta["cluster_indices"].get(c, [])
				if cluster_file and os.path.exists(cluster_file) and len(cluster_inds) > 0:
					print(f"  Searching cluster {c} ({len(cluster_inds)} members)...")
					cluster_index = faiss.read_index(cluster_file)
					D, I = cluster_index.search(feat, min(k, len(cluster_inds)))
					for score, idx in zip(D[0], I[0]):
						if idx >= 0:  # FAISS returns -1 for invalid results
							global_idx = cluster_inds[idx]
							if global_idx not in results_dict:
								results_dict[global_idx] = (score, c)
							else:
								# Keep the better score
								if score > results_dict[global_idx][0]:
									results_dict[global_idx] = (score, c)
			# Sort by score and take top-k
			sorted_results = sorted(results_dict.items(), key=lambda x: x[1][0], reverse=True)[:k]
			for idx, (score, cluster) in sorted_results:
				meta = metadata[idx]
				result = {
					"index": int(idx),
					"label": meta.get("label"),
					"dataset_idx": meta.get("dataset_idx"),
					"file_name": meta.get("file_name"),
					"score": float(score),
				}
				if selected_clusters is not None:
					result["clusters"] = selected_clusters
					result["assigned_cluster"] = cluster
				results.append(result)
	else:
		# Standard global index search
		print("Performing global index search...")
		D, I = index.search(feat, k)
		for score, idx in zip(D[0], I[0]):
			if idx >= 0:
				meta = metadata[idx]
				result = {
					"index": int(idx),
					"label": meta.get("label"),
					"dataset_idx": meta.get("dataset_idx"),
					"file_name": meta.get("file_name"),
					"score": float(score),
				}
				results.append(result)

	print("Top results:")
	for r in results:
		print(r)
	return results


def main() -> None:
	"""
	Parses command-line arguments and runs build or query mode.

	Inputs:
	- Command-line arguments.

	Outputs:
	- None (runs the appropriate function).

	Processing:
	- Parses args.
	- Calls build_index or query_index based on mode.
	"""
	parser = argparse.ArgumentParser()
	parser.add_argument("--mode", choices=["build", "query"], required=True)
	parser.add_argument("--root", default=".")
	parser.add_argument("--index-path", default="caltech_index.faiss")
	parser.add_argument("--meta-path", default="caltech_meta.pkl")
	parser.add_argument("--subset", type=int, help="Limit number of images (quick tests)")
	parser.add_argument("--batch-size", type=int, default=32)
	parser.add_argument("--device", default="cuda", help="cpu or cuda")
	parser.add_argument("--query-text", help="Text query for query mode")
	parser.add_argument("--k", type=int, default=5)
	parser.add_argument(
		"--encrypt-query",
		action="store_true",
		help="Use TenSEAL CKKS to encrypt the query and compute inner-products (slower)",
	)

	parser.add_argument("--umap-dim", type=int, default=None)
	parser.add_argument("--n-clusters", type=int, default=None)
	parser.add_argument("--max-cluster-size", type=int, default=None, help="If set, recursively split clusters so no cluster has more than this many items")
	parser.add_argument("--umap-model-path", default="caltech_umap_model.pkl")
	parser.add_argument("--cluster-meta-path", default="caltech_cluster_meta.pkl")
	parser.add_argument("--cluster-search", default="no", choices=["no","tiptoe", "average"], help="Cluster search method: 'tiptoe' for UMAP distance, 'average' for average dot product average")
	parser.add_argument("--ckks-debug", action="store_true")

	args = parser.parse_args()

	if args.mode == "build":
		build_index(
			args.root,
			args.index_path,
			args.meta_path,
			subset=args.subset,
			batch_size=args.batch_size,
			device=args.device,
			umap_dim=args.umap_dim,
			n_clusters=args.n_clusters,
			max_cluster_size=args.max_cluster_size,
			cluster_meta_path=args.cluster_meta_path,
			umap_model_path=args.umap_model_path,
		)
	elif args.mode == "query":
		if not args.query_text:
			parser.error("query mode requires --query-text")
		query_index(
			args.root,
			args.index_path,
			args.meta_path,
			args.query_text,
			k=args.k,
			device=args.device,
			use_encryption=args.encrypt_query,
			cluster_search_method=args.cluster_search,
			cluster_meta_path=args.cluster_meta_path,
			umap_model_path=args.umap_model_path,
			ckks_debug=args.ckks_debug,
		)


if __name__ == "__main__":
	main()
