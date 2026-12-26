"""Two-round private nearest neighbor search shared by the CLI and the evaluation.

scoring="no-radix" returns one aggregated score per intra-cluster index (ISITA 2026).
scoring="radix" recovers the individual score of every selected cluster (radix packing).
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import tenseal as ts

import radix
from utils import create_ckks_context_legacy, encrypted_matmul_chunked, encrypted_matmul_chunked_opt

TOP_K = 5
TOP_L = 5


def _is_prime(n: int) -> bool:
    # Deterministic Miller-Rabin for n < 2^64
    if n % 2 == 0:
        return n == 2
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == a:
            return True
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def seal_coeff_modulus(poly_mod_degree: int, bit_sizes: List[int]) -> List[int]:
    """Primes chosen by SEAL's CoeffModulus::Create (TenSEAL does not expose them)."""
    step = 2 * poly_mod_degree
    table = {}
    for bits in set(bit_sizes):
        value, primes = (2 ** bits - 1) // step * step + 1, []
        while len(primes) < bit_sizes.count(bits):
            if _is_prime(value):
                primes.append(value)
            value -= step
        table[bits] = primes
    return [table[bits].pop() for bits in bit_sizes]


class CkksSetting:
    """CKKS context plus the factor that turns decrypted inner products into true values."""

    def __init__(self, name: str, poly_mod_degree: int, bit_sizes: Optional[List[int]], scale_bits: int):
        self.name, self.poly_mod_degree, self.scale_bits = name, poly_mod_degree, scale_bits
        self.slots = poly_mod_degree // 2
        self.bit_sizes = bit_sizes
        if bit_sizes is None:
            self.correction = 0.5  # as in the ISITA code
        else:
            # TenSEAL resets the scale to global_scale after dividing by this prime.
            # The last prime is only used for key switching.
            self.correction = seal_coeff_modulus(poly_mod_degree, bit_sizes)[-2] / 2 ** scale_bits

    def context(self) -> ts.Context:
        if self.bit_sizes is None:
            return create_ckks_context_legacy()
        ctx = ts.context(ts.SCHEME_TYPE.CKKS, self.poly_mod_degree, coeff_mod_bit_sizes=self.bit_sizes)
        ctx.global_scale = 2 ** self.scale_bits
        ctx.generate_galois_keys()
        return ctx


CKKS_SETTINGS = {
    "legacy": ("legacy", 8192, None, 45),
    "8192": ("8192", 8192, [60, 40, 40, 60], 40),
    "8192-s50": ("8192-s50", 8192, [55, 50, 50, 60], 50),  # 215 bits, below the 218-bit limit for 128-bit security
    "16384": ("16384", 16384, [60, 50, 50, 60], 50),
}


def ckks_setting(name: str) -> CkksSetting:
    return CkksSetting(*CKKS_SETTINGS[name])


class ClusterDatabase:
    """Server-side vectors arranged as one row per intra-cluster index."""

    def __init__(self, vectors: np.ndarray, cluster_indices: Dict[int, List[int]]):
        start = time.perf_counter()
        self.vectors = vectors.astype(np.float64)
        self.cluster_ids = list(cluster_indices)
        self.members = [list(cluster_indices[c]) for c in self.cluster_ids]
        self.k, self.d = len(self.members), vectors.shape[1]
        self.max_size = max(map(len, self.members))
        self.matrix = np.zeros((self.max_size, self.k * self.d))
        for i, member in enumerate(self.members):
            self.matrix[: len(member), i * self.d : (i + 1) * self.d] = self.vectors[member]
        self.centroids = {"mean": np.array([self.vectors[m].mean(axis=0) for m in self.members])}
        norms = np.linalg.norm(self.centroids["mean"], axis=1, keepdims=True)
        self.centroids["normalized-mean"] = self.centroids["mean"] / norms
        self.preprocess_time = time.perf_counter() - start

    def rows(self, slots: int, s: Optional[int] = None) -> List[np.ndarray]:
        """Rows for round 2, rounded with factor s if given and padded to whole ciphertexts."""
        matrix = self.matrix if s is None else radix.round_vectors(self.matrix, s).astype(np.float64)
        return list(np.pad(matrix, ((0, 0), (0, -matrix.shape[1] % slots))))


def select_clusters(ctx, setting: CkksSetting, db: ClusterDatabase, q: np.ndarray, router: str = "normalized-mean",
                    top_cluster: int = 3):
    """Round 1: rank clusters by the encrypted inner product with their centroids."""
    t0 = time.perf_counter()
    enc_q = ts.ckks_vector(ctx, q.tolist())
    t1 = time.perf_counter()
    enc_scores = [enc_q.dot(c) for c in db.centroids[router]]
    t2 = time.perf_counter()
    scores = np.array([e.decrypt()[0] for e in enc_scores]) * setting.correction
    selected = [int(i) for i in np.argsort(-scores, kind="stable")[:top_cluster]]
    t3 = time.perf_counter()
    return selected, {"r1_encrypt": t1 - t0, "r1_server": t2 - t1, "r1_decrypt": t3 - t2}


def build_mask(db: ClusterDatabase, q: np.ndarray, selected: List[int], weights: List[int], slots: int) -> np.ndarray:
    """Concatenate weighted copies of q for the selected clusters and zeros elsewhere."""
    width = -(-db.k * db.d // slots) * slots
    mask = np.zeros(width)
    for i, w in zip(selected, weights):
        mask[i * db.d : (i + 1) * db.d] = w * q
    return mask


def score_rows(ctx, setting: CkksSetting, rows: List[np.ndarray], mask: np.ndarray, rotation_opt: bool):
    """Round 2: decrypted value of every row."""
    n = setting.slots
    t0 = time.perf_counter()
    enc_vecs = [ts.ckks_vector(ctx, mask[i : i + n].tolist()) for i in range(0, len(mask), n)]
    t1 = time.perf_counter()
    matmul = encrypted_matmul_chunked_opt if rotation_opt else encrypted_matmul_chunked
    enc_rows = matmul(enc_vecs, rows, n)
    t2 = time.perf_counter()
    values = np.array([e.decrypt()[0] for e in enc_rows]) * setting.correction
    t3 = time.perf_counter()
    return values, {"r2_encrypt": t1 - t0, "r2_server": t2 - t1, "r2_decrypt": t3 - t2}, (enc_vecs, enc_rows)


def aggregated_candidates(db: ClusterDatabase, selected: List[int], values: np.ndarray, original: bool = False):
    """Members of the TOP_L best rows, with the aggregated score.

    original=True reproduces commit 8239d0d: only the rows of the last selected cluster are
    ranked, and a row outside a selected cluster raises IndexError.
    """
    rows = len(db.members[selected[-1]]) if original else len(values)
    top_rows = np.argsort(-values[:rows], kind="stable")[:TOP_L]
    out = []
    for j in top_rows:
        for i in selected:
            if original or j < len(db.members[i]):
                out.append((db.members[i][j], float(values[j])))
    return out


def radix_scores(values: np.ndarray, beta: int, num_clusters: int) -> np.ndarray:
    """Recovered integer scores, shape (rows, selected clusters)."""
    return np.array([radix.unpack(float(v), beta, num_clusters) for v in values], dtype=np.int64)


def radix_candidates(db: ClusterDatabase, selected: List[int], scores: np.ndarray, s: int, count: int):
    """Best individual entries. A score of 0 is treated as padding."""
    flat = []
    for t, i in enumerate(selected):
        for j in np.flatnonzero(scores[:, t]):
            if j < len(db.members[i]):
                flat.append((db.members[i][j], scores[j, t] / s ** 2))
    flat.sort(key=lambda x: -x[1])
    return [(int(i), float(v)) for i, v in flat[:count]]


def rerank(db: ClusterDatabase, q: np.ndarray, ids: List[int], count: int = TOP_K) -> List[Tuple[int, float]]:
    """Order candidates by plaintext cosine similarity, as the client does after fetching them."""
    scored = [(int(i), float(db.vectors[i] @ q)) for i in dict.fromkeys(ids)]
    return sorted(scored, key=lambda x: -x[1])[:count]
