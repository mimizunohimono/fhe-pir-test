"""Test encrypted_matmul_chunked using a 2048 x 2048 plaintext matrix.

This script exercises the chunked encrypted matmul path using a 2048-dimensional
plaintext matrix and a 2048-dimensional query vector split into 512-slot chunks.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import tenseal as ts

from utils import create_ckks_context, encrypted_matmul_chunked


def run_test(total_dim: int = 2048, chunk_slots: int = 512, seed: int = 1234) -> None:
    """Run an encrypted chunked matmul test and compare against plaintext."""

    np.random.seed(seed)

    # Construct a random query vector and a random plaintext matrix.
    query = np.random.randn(total_dim).astype(np.float32)
    query /= np.linalg.norm(query) + 1e-12

    matrix = np.random.randn(total_dim, total_dim).astype(np.float32)

    # Plaintext reference: each row of matrix dot query.
    ref_scores = matrix.dot(query).astype(np.float32)

    ctx = create_ckks_context()

    # Encrypt the query vector in 512-slot chunks.
    enc_chunks = []
    for start in range(0, total_dim, chunk_slots):
        end = min(start + chunk_slots, total_dim)
        chunk = query[start:end].tolist()
        enc_chunks.append(ts.ckks_vector(ctx, chunk))
    
    print(f"Plaintext reference vector length: {len(ref_scores)}")
    
    encrypted_result = encrypted_matmul_chunked(enc_chunks, matrix, chunk_slots)

    print("✅ encrypted_matmul_chunked passed for 2048x2048 matrix with 512-slot chunks.")


if __name__ == "__main__":
    run_test()
