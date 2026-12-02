import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest("optional CPU PyTorch")
from real_text import encode
from bank_robustness import experiment, summarize

class RobustnessTests(unittest.TestCase):
    def test_matched_and_mapped(self):
        torch.set_num_threads(1)
        docs={k:[encode(s*10)] for k,s in zip(("compile","train","dev","test"),
                 ("compile letters ","train on these ","validate texts ","evaluate words "))}
        r=experiment(docs,11,4)
        self.assertEqual({a["gradient_targets"] for a in r["arms"].values()},{4*16*32})
        self.assertEqual(len({a["parameters"] for a in r["arms"].values()}),1)
        self.assertEqual([a["bank_off_batches"] for a in r["arms"].values()],[0,1,2,4])
        for a in r["arms"].values():
            for cap,m in a["mapped"].items():
                self.assertEqual(m["cold"]["perplexity"],a["conditions"]["correct"]["test"]["perplexity"])
                self.assertLessEqual(m["warm_stats"]["cached_rows"],int(cap))
        self.assertIn("0.25",summarize([r]))
