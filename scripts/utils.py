"""Shared utility functions for FAISS indexing and querying."""

import os
import numpy as np
import torch
import tenseal as ts
from transformers import CLIPProcessor, CLIPModel
from transformers.utils import logging as hf_logging
from typing import List

# TenSEAL CKKS defaults
DEFAULT_POLY_MOD_DEGREE = 8192
DEFAULT_COEFF_MOD_BIT_SIZES = [60, 40, 40, 60]
DEFAULT_TOP_CLUSTER = 1
DEFAULT_TOP_K = 3
IS_DEBUG = False
# IS_DEBUG = True

def collect_query_images(image_dir: str) -> List[str]:
    """Collect direct jpg/jpeg files from a directory for batch querying."""
    if not os.path.isdir(image_dir):
        raise FileNotFoundError(f"Query image directory not found: {image_dir}")
    images = [
        os.path.join(image_dir, file_name)
        for file_name in sorted(os.listdir(image_dir))
        if os.path.isfile(os.path.join(image_dir, file_name))
        and file_name.lower().endswith((".jpg", ".jpeg"))
    ]
    if not images:
        raise FileNotFoundError(f"No jpg/jpeg files found in directory: {image_dir}")
    return images

def load_clip_model(device: str = "cpu"):
	"""Load CLIP model and processor."""
	model_name = "openai/clip-vit-base-patch32"

	# Suppress HF model load reports for harmless unexpected keys.
	hf_logging.set_verbosity_error()
	model = CLIPModel.from_pretrained(model_name, ignore_mismatched_sizes=True)
	processor = CLIPProcessor.from_pretrained(model_name, backend="torchvision")
	hf_logging.set_verbosity_warning()

	model.to(device)
	model.eval()
	return model, processor


def extract_tensor_from_model_output(output):
	"""Extract a torch tensor from HF model outputs or return the tensor directly."""
	if isinstance(output, torch.Tensor):
		return output
	if hasattr(output, "cpu"):
		return output

	for attr in ("pooler_output", "image_embeds", "text_embeds", "last_hidden_state"):
		if hasattr(output, attr):
			candidate = getattr(output, attr)
			if isinstance(candidate, torch.Tensor):
				return candidate

	raise ValueError(f"Unable to extract tensor from model output: {type(output)}")


def normalize_vectors(vectors: np.ndarray) -> np.ndarray:
	"""L2-normalize row-wise vectors."""
	norms = np.linalg.norm(vectors, axis=1, keepdims=True)
	return vectors / (norms + 1e-10)


def create_ckks_context(
	poly_mod_degree: int = DEFAULT_POLY_MOD_DEGREE,
	coeff_mod_bit_sizes: List[int] = DEFAULT_COEFF_MOD_BIT_SIZES,
) -> ts.Context:
	"""Create and return a TenSEAL CKKS context."""
	ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_mod_degree, coeff_mod_bit_sizes)
	ctx.global_scale = 2 ** 45
	ctx.generate_galois_keys()
	ctx.generate_relin_keys()
	return ctx


def split_and_encrypt_vector(plaintext_vec: List[float], ctx: ts.Context, slots: int = 4096) -> List[ts.ckks_vector]:
	"""Split a long vector into chunks and encrypt each chunk separately.
	
	Args:
		plaintext_vec: Long plaintext vector to split and encrypt.
		ctx: TenSEAL CKKS context.
		slots: Number of slots per chunk.
	
	Returns:
		List of encrypted CKKS vectors, one per chunk.
	"""
	vec_len = len(plaintext_vec)
	num_chunks = (vec_len + slots - 1) // slots
	
	enc_chunks = []
	for chunk_idx in range(num_chunks):
		start_idx = chunk_idx * slots
		end_idx = min((chunk_idx + 1) * slots, vec_len)
		chunk = plaintext_vec[start_idx:end_idx]
		
		# Pad chunk to slot size if necessary
		if len(chunk) < slots:
			chunk = chunk + [0.0] * (slots - len(chunk))
		
		enc_chunk = ts.ckks_vector(ctx, chunk)
		enc_chunks.append(enc_chunk)
	if IS_DEBUG:
		print(f"Split vector of length {vec_len} into {num_chunks} encrypted chunks (slot size: {slots})")
	return enc_chunks


def encrypted_matmul_chunked(enc_vecs: List[ts.ckks_vector], matrix: List[List[float]], slots: int = 4096) -> List:
	"""Chunked matmul using pre-encrypted vector chunks.
	
	Each chunk of the vector has already been encrypted separately.
	This function splits matrix rows into chunks and computes dot products
	chunk-wise, then sums the encrypted results.
	
	Args:
		enc_vecs: List of encrypted vector chunks.
		matrix: List of plaintext row vectors (will be split into chunks).
		slots: Number of slots per chunk.
	
	Returns:
		List of encrypted dot products (one per row of matrix).
	"""
	num_chunks = len(enc_vecs)
	num_rows = len(matrix)
	
	# Get vector length from matrix columns
	vec_len = len(matrix[0]) if matrix else 0
	
	if IS_DEBUG:
		print(f"Matrix shape: {num_rows} x {vec_len}")
		print(f"Number of encrypted chunks: {num_chunks}, slot size: {slots}")
	
	# Initialize result list (one encrypted value per row)
	result = [None] * num_rows
	
	# Process each chunk
	for chunk_idx in range(num_chunks):
		start_idx = chunk_idx * slots
		end_idx = min((chunk_idx + 1) * slots, vec_len)
		chunk_size = end_idx - start_idx
		
		# print(f"  Chunk {chunk_idx}: indices [{start_idx}:{end_idx}] (size={chunk_size})")
		
		enc_chunk = enc_vecs[chunk_idx]
		
		# For each row, extract the corresponding chunk and compute dot product
		for row_idx, row_vec in enumerate(matrix):
			# Extract chunk from this row
			row_chunk = row_vec[start_idx:end_idx]
			
			# Pad row_chunk to slot size if necessary
			if len(row_chunk) < slots:
				row_chunk = row_chunk + [0.0] * (slots - len(row_chunk))
			
			# Compute dot product for this chunk
			chunk_dot = enc_chunk.dot(row_chunk)
			
			# Accumulate to result
			if result[row_idx] is None:
				result[row_idx] = chunk_dot
			else:
				result[row_idx] += chunk_dot
			
			if row_idx == 0 and IS_DEBUG:
				print(f"Chunk:{chunk_idx}, Row:{row_idx}, row_chunk size = {len(row_chunk)}")
	
	if IS_DEBUG:
		print(f"Completed chunked matmul for {num_rows} rows")
	return result
