"""Radix packing: recover the score of every selected cluster from one packed value."""

import math
from typing import List, Sequence

import numpy as np


def round_vectors(vectors: np.ndarray, s: int) -> np.ndarray:
    """Return round(s * vectors) as integers."""
    return np.rint(np.asarray(vectors, dtype=np.float64) * s).astype(np.int64)


def score_bound(d: int, s: int) -> int:
    """Upper bound M on |a| for rounded, l2-normalized d-dimensional vectors."""
    return math.ceil((s + math.sqrt(d) / 2) ** 2)


def default_beta(d: int, s: int) -> int:
    """Smallest power of two larger than 2M."""
    return 2 ** (2 * score_bound(d, s)).bit_length()


def check_beta(beta: int, d: int, s: int) -> None:
    if beta % 2 != 0 or beta <= 2 * score_bound(d, s):
        raise ValueError(f"beta must be even and larger than 2M = {2 * score_bound(d, s)}, got {beta}")


def radix_weights(beta: int, num_clusters: int) -> List[int]:
    """Weights beta^(k-1), ..., beta, 1 for clusters in descending order of similarity."""
    return [beta ** (num_clusters - t) for t in range(1, num_clusters + 1)]


def pack(scores: Sequence[int], beta: int) -> int:
    return sum(w * int(a) for w, a in zip(radix_weights(beta, len(scores)), scores))


def unpack(value: float, beta: int, num_clusters: int) -> List[int]:
    """Recover the scores from a decrypted packed value whose error is below 1/2."""
    r = round(value)
    scores = []
    for _ in range(num_clusters):
        a = (r + beta // 2) % beta - beta // 2  # representative in [-beta/2, beta/2)
        scores.append(a)
        r = (r - a) // beta
    return scores[::-1]
