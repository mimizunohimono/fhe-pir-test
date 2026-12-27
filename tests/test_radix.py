"""Unit tests for radix packing and the rotation-reduced matmul.

Run from the repository root: python -m unittest discover tests
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

import pnns  # noqa: E402
import radix  # noqa: E402
import utils  # noqa: E402

utils.IS_DEBUG = False


class RadixArithmetic(unittest.TestCase):
    def test_paper_example(self):
        self.assertEqual(radix.pack([3, 9, 1], 100), 30901)
        self.assertEqual(radix.unpack(30901, 100, 3), [3, 9, 1])

    def test_negative_and_boundary_scores(self):
        for scores in ([-3, 9, -1], [3, -9, 1], [0, 0, -49], [-50, 49, -50], [0, 0, 0]):
            for error in (-0.49, 0.0, 0.49):
                self.assertEqual(radix.unpack(radix.pack(scores, 100) + error, 100, 3), scores)

    def test_error_above_half_breaks_recovery(self):
        self.assertNotEqual(radix.unpack(30901 + 0.6, 100, 3), [3, 9, 1])

    def test_parameters_from_the_paper(self):
        self.assertEqual(radix.score_bound(512, 128), 19409)
        self.assertEqual(radix.default_beta(512, 128), 2 ** 16)
        for beta in (2 * 19409, 2 ** 16 + 1):
            with self.assertRaises(ValueError):
                radix.check_beta(beta, 512, 128)


class EncryptedScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        # 20 clusters of 1-6 entries: 3 chunks, with some all-zero plaintext chunks in the last rows
        sizes = [6] + [int(x) for x in rng.integers(1, 4, 19)]
        x = rng.normal(size=(sum(sizes), 512))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        starts = np.cumsum([0] + sizes)
        cls.db = pnns.ClusterDatabase(x, {c: list(range(starts[c], starts[c + 1])) for c in range(20)})
        cls.q = x[0] * 0.8 - x[7] * 0.6
        cls.q /= np.linalg.norm(cls.q)
        cls.setting = pnns.ckks_setting("8192-s50")
        cls.ctx = cls.setting.context()

    def test_zero_plaintext_chunks_are_covered(self):
        self.assertFalse(self.db.matrix[5, 4096:8192].any())

    def test_recovery_is_exact(self):
        s = 128
        beta = radix.default_beta(512, s)
        q_hat, v_hat = radix.round_vectors(self.q, s), self.db.rows(4096, s)
        blocks = np.array(v_hat)[:, : self.db.k * 512].reshape(self.db.max_size, self.db.k, 512)
        for selected in ([0], [19, 0], [3, 0, 19]):
            expected = np.stack([blocks[:, i] @ q_hat for i in selected], axis=1).astype(np.int64)
            mask = pnns.build_mask(self.db, q_hat, selected, radix.radix_weights(beta, len(selected)), 4096)
            for opt in (False, True):
                with self.subTest(selected=selected, rotation_opt=opt):
                    values, _, _ = pnns.score_rows(self.ctx, self.setting, v_hat, mask, opt)
                    np.testing.assert_array_equal(pnns.radix_scores(values, beta, len(selected)), expected)
        self.assertTrue((expected < 0).any())

    def test_rotation_opt_matches_existing_matmul(self):
        mask = pnns.build_mask(self.db, self.q, [3, 0, 19], [1, 1, 1], 4096)
        a, _, _ = pnns.score_rows(self.ctx, self.setting, self.db.rows(4096), mask, False)
        b, _, _ = pnns.score_rows(self.ctx, self.setting, self.db.rows(4096), mask, True)
        truth = self.db.matrix @ mask[: self.db.k * 512]
        self.assertLess(np.abs(a - b).max(), 1e-6)
        self.assertLess(np.abs(a - truth).max(), 1e-3)
        self.assertLess(np.abs(b - truth).max(), 1e-3)

    def test_legacy_context_doubles_scores(self):
        setting = pnns.ckks_setting("legacy")
        e = pnns.ts.ckks_vector(setting.context(), self.q.tolist()).dot(self.q)
        self.assertAlmostEqual(e.decrypt()[0], 2.0, places=3)


if __name__ == "__main__":
    unittest.main()
