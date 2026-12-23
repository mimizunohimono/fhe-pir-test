"""Build FAISS index from Caltech-101 using CLIP image embeddings."""

import argparse
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import faiss
from torchvision.datasets import Caltech101
from tqdm import tqdm
from sklearn.cluster import KMeans
from umap import UMAP

from utils import extract_tensor_from_model_output, load_clip_model, normalize_vectors

OUTPUT_FAISS = "faiss/"
OUTPUT_PKL = "pkl/"


def ensure_parent_dir(path: str) -> None:
	"""Create the directory that will contain path if it does not exist."""
	os.makedirs(os.path.dirname(path) or ".", exist_ok=True)


def extract_image_features(
	root: str,
	subset: Optional[int],
	batch_size: int,
	device: str,
) -> Tuple[np.ndarray, List[Dict]]:
	"""Compute normalized CLIP embeddings and metadata for Caltech-101 images."""
	print(f"Loading Caltech-101 dataset into {root} (download if needed)")
	os.makedirs(root, exist_ok=True)
	# torchvision skips the download when the dataset is already present.
	dataset = Caltech101(root=root, download=True)
	total = len(dataset)
	if subset is not None:
		total = min(total, int(subset))
	print(f"Using {total} images")

	print(f"Loading CLIP model on {device}...")
	model, processor = load_clip_model(device)

	features_list: List[np.ndarray] = []
	metadata: List[Dict] = []

	def iter_images():
		i = 0
		caltech_path = "caltech101/101_ObjectCategories/"
		category_index = -1
		for idx, (img, label) in enumerate(dataset):	
			label_idx = dataset.index[idx]
			if label_idx == 1:
				category_index += 1
			category = dataset.categories[category_index]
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
				feats = model.get_image_features(pixel_values=pixel_values)
				feats = extract_tensor_from_model_output(feats).cpu().numpy().astype(np.float32)
				feats = normalize_vectors(feats)
				features_list.append(feats.astype(np.float32))
				metadata.extend(batch_meta)
				batch_imgs = []
				batch_meta = []

		# process leftovers
		if batch_imgs:
			inputs = processor(images=batch_imgs, return_tensors="pt")
			pixel_values = inputs["pixel_values"].to(device)
			feats = model.get_image_features(pixel_values=pixel_values)
			feats = extract_tensor_from_model_output(feats).cpu().numpy().astype(np.float32)
			feats = normalize_vectors(feats)
			features_list.append(feats)
			metadata.extend(batch_meta)

	vectors = np.vstack(features_list).astype(np.float32)
	return vectors, metadata


def build_index(
	root: str,
	index_path: str,
	meta_path: str,
	subset: Optional[int] = None,
	batch_size: int = 32,
	device: str = "cpu",
	umap_3d: bool = False,
	umap_path: str = "caltech_umap_3d.npy",
	umap_dim: Optional[int] = None,
	n_clusters: Optional[int] = None,
	max_cluster_size: Optional[int] = None,
	cluster_meta_path: str = "pkl/caltech_cluster_meta.pkl",
	umap_model_path: str = "pkl/caltech_umap_model.pkl",
	reuse_index: bool = False,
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
	- reuse_index: Cluster the embeddings stored in index_path instead of recomputing them.

	Outputs:
	- Saves FAISS index, metadata, and optional UMAP/cluster data.

	Processing:
	- Loads Caltech-101 dataset.
	- Extracts CLIP image features.
	- Optionally applies UMAP and clustering.
	- Builds and saves FAISS index.
	"""
	if reuse_index:
		if not os.path.exists(index_path):
			raise FileNotFoundError(f"Index file not found: {index_path}")
		print(f"Reusing embeddings from {index_path}...")
		index = faiss.read_index(index_path)
		vectors = index.reconstruct_n(0, index.ntotal)
	else:
		vectors, metadata = extract_image_features(root, subset, batch_size, device)
	dim = vectors.shape[1]
	print(f"Built embeddings matrix {vectors.shape} (dim={dim})")

	if umap_3d:
		print("Computing 3D UMAP coordinates...")
		umapper = UMAP(n_components=3, random_state=42)
		coords = umapper.fit_transform(vectors)
		ensure_parent_dir(umap_path)
		np.save(umap_path, coords)
		print(f"Saved 3D UMAP coordinates to {umap_path}")

	cluster_meta = None
	if umap_dim is not None:
		print(f"Computing UMAP (n_components={umap_dim}) for clustering...")
		umapper_full = UMAP(n_components=umap_dim, random_state=42)
		umap_embeddings = umapper_full.fit_transform(vectors)
		ensure_parent_dir(umap_model_path)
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
				# Name files after the cluster metadata so clusterings of one index do not collide
				cluster_file = os.path.join(OUTPUT_FAISS, f"{os.path.splitext(cluster_meta_path)[0]}.cluster{cid}.faiss")
				ensure_parent_dir(cluster_file)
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
		ensure_parent_dir(cluster_meta_path)
		with open(cluster_meta_path, "wb") as f:
			pickle.dump(cluster_meta, f)
		print(f"Saved cluster metadata to {cluster_meta_path}")

	if reuse_index:
		print("Done.")
		return

	print("Creating FAISS IndexFlatIP (inner-product on normalized vectors)...")
	index = faiss.IndexFlatIP(dim)
	index.add(vectors)
	print(f"Index contains {index.ntotal} vectors")

	print(f"Saving index to {index_path} and metadata to {meta_path}...")
	ensure_parent_dir(index_path)
	ensure_parent_dir(meta_path)
	faiss.write_index(index, index_path)
	with open(meta_path, "wb") as f:
		pickle.dump(metadata, f)
	print("Done.")


def main() -> None:
	"""Parse arguments and build index."""
	parser = argparse.ArgumentParser(description="Build FAISS index from Caltech-101")
	parser.add_argument("--root", default=".", help="Root directory for dataset")
	parser.add_argument("--index-path", default="caltech_index.faiss", help="Path to save FAISS index")
	parser.add_argument("--meta-path", default="caltech_meta.pkl", help="Path to save metadata")
	parser.add_argument("--subset", type=int, help="Limit number of images (quick tests)")
	parser.add_argument("--batch-size", type=int, default=32, help="Batch size for processing")
	parser.add_argument("--device", default="cpu", help="cpu or cuda")
	parser.add_argument("--umap-3d", action="store_true", help="Compute 3D UMAP coordinates")
	parser.add_argument("--umap-path", default="caltech_umap_3d.npy", help="Path for 3D UMAP coordinates")
	parser.add_argument("--umap-dim", type=int, default=None, help="Dimensionality for UMAP clustering")
	parser.add_argument("--n-clusters", type=int, default=None, help="Number of clusters")
	parser.add_argument("--max-cluster-size", type=int, default=None, help="Recursively split clusters larger than this")
	parser.add_argument("--umap-model-path", default="caltech_umap_model.pkl", help="Path for UMAP model")
	parser.add_argument("--cluster-meta-path", default="caltech_cluster_meta.pkl", help="Path for cluster metadata")
	parser.add_argument(
		"--reuse-index",
		action="store_true",
		help="Redo only the clustering, using the embeddings already stored in --index-path",
	)

	args = parser.parse_args()
	if args.reuse_index:
		if args.umap_dim is None or not args.n_clusters:
			parser.error("--reuse-index requires --umap-dim and --n-clusters")
		if args.subset is not None:
			parser.error("--subset cannot be combined with --reuse-index")

	build_index(
		args.root,
		args.index_path,
		args.meta_path,
		subset=args.subset,
		batch_size=args.batch_size,
		device=args.device,
		umap_3d=args.umap_3d,
		umap_path=args.umap_path,
		umap_dim=args.umap_dim,
		n_clusters=args.n_clusters,
		max_cluster_size=args.max_cluster_size,
		cluster_meta_path=args.cluster_meta_path,
		umap_model_path=args.umap_model_path,
		reuse_index=args.reuse_index,
	)


if __name__ == "__main__":
	main()
