import math
import unittest
from collections import Counter
from context_ablation import corpus, compile_channels, shuffle_channels, digest, experiment, events, V

class ContextTests(unittest.TestCase):
    def test_splits(self):
        splits=corpus(11)
        self.assertEqual(splits,corpus(11))
        self.assertEqual(sum(map(len,splits)),len(set().union(*map(set,splits))))
        self.assertEqual(len(events(splits[0])),256*22)

    def test_shuffle_preserves_rows_without_fixed_indices(self):
        channels=compile_channels(corpus(11)[0])
        before=digest(channels)
        shuffled=shuffle_channels(channels,123)
        for a,b in zip(channels,shuffled):
            self.assertEqual(Counter(a),Counter(b))
            self.assertTrue(all(x!=y for x,y in zip(a,b)))
        self.assertEqual(digest(channels),before)

    def test_controls_and_metrics(self):
        a=experiment(11)["arms"]
        self.assertEqual(a["neural_same_data_same_steps"]["gradient_events"],a["both_channels"]["gradient_events"])
        self.assertEqual(a["both_channels"]["active_table_json_bytes"],a["shuffled_channels"]["active_table_json_bytes"])
        self.assertEqual(a["table_only_fixed"]["gradient_events"],0)
        for arm in a.values():
            self.assertTrue(all(0<=g<=3 for g in arm["gates"]))
            for split in ("dev","test","shifted_test"):
                self.assertTrue(math.isfinite(arm[split]["perplexity"]))
                self.assertGreaterEqual(arm[split]["accuracy"],0)
                self.assertLessEqual(arm[split]["accuracy"],1)
