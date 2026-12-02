import math
import unittest
from context_ablation import V, LENGTH
from causal_router import trace, experiment, summarize

class RouterTests(unittest.TestCase):
    @staticmethod
    def banks(a,b):
        p=[.8]+[.2/(V-1)]*(V-1)
        q=[.2/(V-1),.8]+[.2/(V-1)]*(V-2)
        return [p,q,[1/V]*V]

    def test_current_and_future_target_cannot_change_prediction(self):
        doc=[3,4,0,1,0,1]
        altered=doc[:4]+[2,5]
        for mode in ("rolling","rolling3","cumulative"):
            a=trace(doc,self.banks,mode,4)
            b=trace(altered,self.banks,mode,4)
            self.assertEqual(a[:3],b[:3])

    def test_no_label_input(self):
        with self.assertRaises(ValueError):
            trace([0,0,1],self.banks,"rolling",labels=[1])

    def test_observed_token_changes_next_route(self):
        a=trace([3,4,0,0],self.banks,"rolling")
        b=trace([3,4,1,0],self.banks,"rolling")
        self.assertEqual(a[0],b[0])
        self.assertGreater(a[1][1][0],a[1][1][1])
        self.assertGreater(b[1][1][1],b[1][1][0])

    def test_metrics(self):
        result=experiment(11)
        self.assertEqual(len(result["arms"]),10)
        self.assertEqual(len(set(result["split_hashes"])),8)
        for arm in result["arms"].values():
            for metrics in arm.values():
                self.assertEqual(metrics["events"],64*(LENGTH-2))
                self.assertTrue(math.isfinite(metrics["perplexity"]))
                self.assertLessEqual(metrics["route_accuracy"],1)
        self.assertEqual(summarize([result])["oracle"]["switch"]["route_accuracy"],1)
