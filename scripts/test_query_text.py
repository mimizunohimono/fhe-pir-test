"""Print a text query embedding and its top Caltech-101 matches."""

import argparse
import pickle

import faiss
import numpy as np
import torch

from utils import extract_tensor_from_model_output, load_clip_model, normalize_vectors


def main() -> None:
	parser = argparse.ArgumentParser(
		description="Print a CLIP text embedding and the top-3 Caltech-101 matches."
	)
	parser.add_argument("--query-text", required=True, help="Text to search for")
	parser.add_argument(
		"--index-path",
		default="trash/caltech_index.faiss",
		help="Path to the Caltech-101 FAISS index",
	)
	parser.add_argument(
		"--meta-path",
		default="trash/caltech_meta.pkl",
		help="Path to the image metadata pickle",
	)
	parser.add_argument("--device", default="cpu", help="Model device: cpu or cuda")
	args = parser.parse_args()

	print(f"Query text: {args.query_text}")
	model, processor = load_clip_model(args.device)
	inputs = processor(text=[args.query_text], return_tensors="pt")
	input_ids = inputs["input_ids"].to(args.device)
	with torch.no_grad():
		output = model.get_text_features(input_ids=input_ids)
	query_features = extract_tensor_from_model_output(output)
	query_features = normalize_vectors(
		query_features.cpu().numpy().astype(np.float32)
	)

	print("\nNormalized query embedding:")
	with np.printoptions(
		threshold=np.inf, linewidth=160, precision=8, suppress=True, floatmode="fixed"
	):
		print(query_features[0])

	index = faiss.read_index(args.index_path)
	with open(args.meta_path, "rb") as metadata_file:
		metadata = pickle.load(metadata_file)
	if index.ntotal == 0:
		raise ValueError("The FAISS index contains no image vectors.")
	if len(metadata) != index.ntotal:
		raise ValueError(
			f"Metadata count ({len(metadata)}) does not match index size ({index.ntotal})."
		)
	if query_features.shape[1] != index.d:
		raise ValueError(
			f"Query embedding dimension ({query_features.shape[1]}) does not match "
			f"index dimension ({index.d})."
		)

	top_k = min(3, index.ntotal)
	scores, indices = index.search(query_features, top_k)
	print("\nTop Caltech-101 results (cosine similarity / inner product):")
	for rank, (score, image_index) in enumerate(zip(scores[0], indices[0]), start=1):
		if image_index < 0:
			continue
		image_name = metadata[int(image_index)].get("file_name", "(unknown)")
		print(f"{rank}. score={float(score):.8f}  image={image_name}")

	nearest_index = int(indices[0][0])
	nearest_image_name = metadata[nearest_index].get("file_name", "(unknown)")
	image_features = np.asarray(index.reconstruct(nearest_index), dtype=np.float32)
	print(f"\nNearest image name: {nearest_image_name}")
	print("Nearest image feature vector:")
	with np.printoptions(
		threshold=np.inf, linewidth=160, precision=8, suppress=True, floatmode="fixed"
	):
		print(image_features)


if __name__ == "__main__":
	main()