"""Quick test for TenSEAL encrypted vector/matrix multiplication.

This script is intended to help verify that replacing per-vector \`dot\` calls
with a single encrypted \`matmul\` (e.g. `enc_q.matmul(V)`) produces the same
results.

Usage:
    python scripts/test_tenseal_matmul.py

"""

import numpy as np
import tenseal as ts


def run_test(seed: int = 10000, dim: int = 512, num_vecs: int = 16) -> None:
    """Run a quick consistency test for encrypted matmul vs dot products."""

    np.random.seed(seed)

    # Create a random query vector and normalize it (as in CLIP embedding pipeline)
    q = np.random.randn(dim).astype(np.float32)
    q /= np.linalg.norm(q) + 1e-12

    # Create a small matrix of vectors to compare against
    V = np.random.randn(num_vecs, dim).astype(np.float32)
    V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12

    # Plaintext reference
    ref_scores = V.dot(q).astype(np.float32)

    # Build a TenSEAL CKKS context and encrypt the query vector
    poly_mod_degree = 8192
    coeff_mod_bit_sizes = [60, 40, 40, 60]
    ctx = ts.context(ts.SCHEME_TYPE.CKKS, poly_mod_degree, coeff_mod_bit_sizes)
    ctx.global_scale = 2 ** 45
    ctx.generate_galois_keys()
    ctx.generate_relin_keys()

    enc_q = ts.ckks_vector(ctx, q)

    # Option A: compute encrypted dot products with explicit loop (existing approach)
    enc_scores_loopy = []
    for i in range(num_vecs):
        enc_scores_loopy.append(enc_q.dot(V[i].tolist()))

    # Option B: compute encrypted matmul in one shot.
    # TenSEAL expects the matrix to have shape (vector_size, num_vectors),
    # so we transpose V (which is stored as [num_vectors, dim]).
    enc_scores_matmul = enc_q.matmul(V.T.tolist())

    # Decrypt
    dec_loopy = np.array([float(x.decrypt()[0]) / 2 for x in enc_scores_loopy], dtype=np.float32)

    # TenSEAL matmul returns a single CKKSVector containing all scores.
    # Decrypt once and normalize by the CKKS scaling factor.
    dec_matmul = np.array(enc_scores_matmul.decrypt(), dtype=np.float32) / 2

    # Compare to plaintext baseline
    max_err_loopy = np.max(np.abs(dec_loopy - ref_scores))
    max_err_matmul = np.max(np.abs(dec_matmul - ref_scores))
    max_err_between = np.max(np.abs(dec_loopy - dec_matmul))

    print(f"Reference scores (first 5): {ref_scores[:5]}")
    print(f"Decrypted (loop) scores (first 5): {dec_loopy[:5]}")
    print(f"Decrypted (matmul) scores (first 5): {dec_matmul[:5]}")
    print(f"max err vs ref (loop): {max_err_loopy:.4e}")
    print(f"max err vs ref (matmul): {max_err_matmul:.4e}")
    print(f"max error between methods: {max_err_between:.4e}")

    assert max_err_between < 1e-2, "Matmul and loop results diverge beyond tolerance"
    print("✅ Matmul and loop methods match (within tolerance).\n")


if __name__ == "__main__":
    run_test()
