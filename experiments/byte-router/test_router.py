import math
import unittest
from run import compile_bank, probability, score, mix
from confirm import layers, losses, START, N
from run import OFFSET, SIZE, TRAIN


class RouterTests(unittest.TestCase):
    def setUp(self):
        docs = [b"abababa", b"xyyzz", b"zzab"]
        self.banks = [compile_bank([d], 8) for d in docs] + [compile_bank(docs, 8)]

    def test_normalization_and_agreement(self):
        bank = self.banks[0]
        for history in (b"", b"baba", b"xz"):
            ps = [probability(bank, history, y) for y in range(256)]
            self.assertAlmostEqual(sum(ps), 1)
            for y, p in enumerate(ps):
                self.assertEqual(p, list(layers(bank, history, y, 1))[-1])
        self.assertNotIn(b"ax", self.banks[-1])

    def test_nonoverlap(self):
        self.assertLess(TRAIN, OFFSET)
        self.assertLessEqual(OFFSET+SIZE, START)
        self.assertGreater(N, 0)

    def test_label_and_future_invariance(self):
        a = list(score(self.banks, [(b"abab", 0)], 8))
        b = list(score(self.banks, [(b"ab", 2), (b"abx", 1)], 8))
        for old, new in zip(a, b):
            old.pop("source")
            new.pop("source")
            self.assertEqual(old, new)

    def test_no_target_leakage(self):
        for y in range(256):
            ps = [probability(bank, b"", y) for bank in self.banks]
            expected = sum(ps)/4
            row = next(score(self.banks, [(bytes([y]), None)], 8))
            for key in ("roll4", "roll12", "roll256", "cumulative", "share4"):
                self.assertAlmostEqual(row[key], -math.log2(expected))
            for _, probs in losses(self.banks, bytes([y]), 1):
                self.assertEqual(probs[-1], expected)

    def test_mass_and_reset(self):
        p, weights = mix([.1, .9], [.5, .25], 1)
        self.assertAlmostEqual(p, .275)
        self.assertEqual(weights, [.5, .5])
