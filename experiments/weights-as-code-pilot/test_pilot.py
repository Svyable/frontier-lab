import math
import unittest
from pilot import corpus, compile_table, digest, experiment, pairs, train, V

class PilotTests(unittest.TestCase):
    def test_splits_disjoint(self):
        splits = corpus(11)
        self.assertEqual(sum(map(len, splits)), len(set().union(*map(set, splits))))
        self.assertEqual(splits, corpus(11))

    def test_table_normalized_and_unchanged(self):
        compile_docs, train_docs, _, _ = corpus(11)
        table = compile_table(compile_docs)
        before = digest(table)
        for row in table:
            self.assertAlmostEqual(sum(map(math.exp, row)), 1)
        train(train_docs, table, 11)
        self.assertEqual(before, digest(table))

    def test_report_controls(self):
        result = experiment(11)
        a = result["arms"]
        self.assertEqual(len({x["trainable_scalars"] for x in a.values()}), 1)
        self.assertEqual(a["neural_train_only"]["gradient_transitions"],
                         a["frozen_table_plus_neural"]["gradient_transitions"])
        self.assertGreater(a["neural_all_data"]["gradient_transitions"],
                           a["neural_train_only"]["gradient_transitions"])
        for x in a.values():
            self.assertTrue(math.isfinite(x["test"]["perplexity"]))
            self.assertGreaterEqual(x["test"]["accuracy"], 0)
            self.assertLessEqual(x["test"]["accuracy"], 1)

if __name__ == "__main__":
    unittest.main()
