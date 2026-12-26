"""Shared utility functions for FAISS indexing and querying."""

from functools import partial
import os
import numpy as np
import torch
import tenseal as ts
from transformers import CLIPProcessor, CLIPModel
from transformers.utils import logging as hf_logging
from typing import List, Tuple
# TenSEAL CKKS defaults
DEFAULT_POLY_MOD_DEGREE = 8192
DEFAULT_COEFF_MOD_BIT_SIZES = [60, 40, 40, 60]
DEFAULT_TOP_CLUSTER = 1
DEFAULT_TOP_K = 3

# IS_DEBUG = False
IS_DEBUG = True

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
    # Pass coeff_mod_bit_sizes by keyword: the third positional argument is plain_modulus.
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_mod_degree,
        coeff_mod_bit_sizes=coeff_mod_bit_sizes,
    )
    # The scale must match the 40-bit intermediate primes so rescaling preserves values.
    ctx.global_scale = 2 ** 40
    ctx.generate_galois_keys()
    ctx.generate_relin_keys()
    return ctx

def create_ckks_context_legacy() -> ts.Context:
    """Recreate the CKKS context used in the ISITA 2026 experiments.

    The coefficient sizes were passed positionally as plain_modulus and ignored, so TenSEAL
    fell back to its default primes. The prime dropped by the rescale has 44 bits while the
    scale is 2**45, so decrypted inner products are twice the true value.
    """
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, DEFAULT_POLY_MOD_DEGREE, DEFAULT_COEFF_MOD_BIT_SIZES)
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

def convert_cluster_matrix(all_clusters, cluster_meta, index) -> Tuple[List[List[float]], List[float]]:
    ## Build W: each row corresponds to a (cluster, index_d) pair
    cluster_vecs = []
    cluster_globals = []
    index_d = index.d

    max_cluster_size = 0
    for c in all_clusters:
        inds = cluster_meta["cluster_indices"].get(c, [])
        vecs = []
        for idx in inds:
            try:
                v = index.reconstruct(idx)
            except Exception:
                v = np.empty((index_d,), dtype="float32")
                index.reconstruct(idx, v)
            vecs.append(v)
        cluster_vecs.append(vecs)
        cluster_globals.append(inds)
        max_cluster_size = max(max_cluster_size, len(vecs))

    # Build W: each row corresponds to a (cluster, index_d) pair
    W: List[float] = [[] for _ in range(max_cluster_size)]
    for vecs in cluster_vecs:
        for idx in range(max_cluster_size):
            vec = vecs[idx] if idx < len(vecs) else np.zeros((index_d,), dtype=np.float32)
            W[idx] += vec.tolist()
    return W, cluster_globals

def encrypted_matmul_chunked(enc_vecs: List[ts.ckks_vector], matrix: List[List[float]], slots: int = 4096) -> ts.ckks_vector:
    """Chunked matmul using pre-encrypted vector chunks.
    
    Each chunk of the vector has already been encrypted separately.
    This function splits the plaintext matrix into column blocks that match
    the encrypted vector chunks, computes a chunk-wise matmul, and sums
    the encrypted partial results.
    
    Args:
        enc_vecs: List of encrypted vector chunks.
        matrix: Plaintext row vectors (shape = [num_rows, vec_len]).
        slots: Number of slots per chunk.
    
    Returns:
        A single encrypted vector containing one dot product per matrix row.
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
        enc_chunk = enc_vecs[chunk_idx]
        if IS_DEBUG:
            print(f"Processing chunk {chunk_idx + 1}/{num_chunks}: columns {start_idx} to {end_idx - 1}")
  
        # For each row, extract the corresponding chunk and compute dot product
        for row_idx, row_vec in enumerate(matrix):
            # Extract chunk from this row
            row_chunk = row_vec[start_idx:end_idx]
            
            # # Pad row_chunk to slot size if necessary
            if len(row_chunk) < slots:
                row_chunk = row_chunk + [0.0] * (slots - len(row_chunk))
            
            # Compute dot product for this chunk
            chunk_dot = enc_chunk.dot(row_chunk)
            
            # Accumulate to result
            if result[row_idx] is None:
                result[row_idx] = chunk_dot
            else:
                result[row_idx] += chunk_dot
    
    if IS_DEBUG:
        print(f"Completed chunked matmul for {num_rows} rows")
    return result

    ## Depercated: This was an earlier attempt at chunked matmul that works slowly. Keeping for reference.
    # matrix_np = np.array(matrix, dtype=np.float32).T
    # num_rows, vec_len = matrix_np.shape

    # if not enc_vecs:
    #     raise ValueError("enc_vecs must contain at least one encrypted chunk")

    # total_slots = sum(chunk.size() for chunk in enc_vecs)
    # if total_slots != num_rows:
    #     raise ValueError(
    #         f"Total encrypted chunk length ({total_slots}) does not match matrix width ({num_rows})"
    #     )

    # result = None
    # start = 0
    # for enc_chunk in enc_vecs:
    #     chunk_size = enc_chunk.size()
    #     # matrix_chunk = matrix_np[start:start + chunk_size, :].T
    #     # partial = [0.0] * len(matrix_chunk)
    #     # for idx, mat_c in enumerate(matrix_chunk):
    #     #     partial[idx] = enc_chunk.dot(mat_c.tolist())
    #     matrix_chunk = matrix_np[start:start + chunk_size, :]        
    #     if IS_DEBUG:
    #         print(f"Processing chunk: start={start}, size={chunk_size}, matrix_chunk_shape={matrix_chunk.shape}")
    #     partial = enc_chunk.matmul(matrix_chunk)
    #     result = partial if result is None else result + partial
    #     start += chunk_size

    # return result


def encrypted_matmul_chunked_opt(enc_vecs: List[ts.ckks_vector], matrix, slots: int = 4096) -> List[ts.ckks_vector]:
    """Rotation-reduced version of encrypted_matmul_chunked.

    The slot-wise products of all chunks are added first and the slots are summed once per
    row, so a row needs log2(slots) rotations instead of len(enc_vecs) * log2(slots).
    """
    result = []
    for row in matrix:
        acc = None
        for chunk_idx, enc_chunk in enumerate(enc_vecs):
            row_chunk = row[chunk_idx * slots : (chunk_idx + 1) * slots]
            if len(row_chunk) < slots:
                row_chunk = np.pad(np.asarray(row_chunk, dtype=np.float64), (0, slots - len(row_chunk)))
            partial = enc_chunk * row_chunk
            acc = partial if acc is None else acc + partial
        result.append(acc.sum())
    return result
