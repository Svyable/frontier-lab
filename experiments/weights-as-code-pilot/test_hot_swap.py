import math
import unittest
from context_ablation import corpus, events, compile_channels, digest
from hot_swap import adaptation_docs, blend, experiment, BUDGETS, summarize

class HotSwapTests(unittest.TestCase):
    def test_adapt_disjoint_and_nested(self):
        splits=corpus(11)
        forbidden=set().union(*map(set,splits))
        adapt=adaptation_docs(11,forbidden)
        self.assertEqual(len(adapt),len(set(adapt)))
        self.assertFalse(forbidden.intersection(adapt))
        self.assertEqual(adapt[:8],adaptation_docs(11,forbidden,8))

    def test_blend_endpoints(self):
        comp,train,*_=corpus(11)
        a,b=compile_channels(comp),compile_channels(train)
        self.assertEqual(blend(a,b,0),a)
        self.assertEqual(blend(a,b,1),b)

    def test_hashes_and_budgets(self):
        run=experiment(11)
        for n in BUDGETS:
            b=run["budgets"][str(n)]
            self.assertEqual(b["adapt_events"],n*22)
            for arm in ("table_swap","table_blend","declared_regime_route"):
                self.assertEqual(b[arm]["model_sha256"],run["original_hashes"]["hybrid_model"])
                self.assertEqual(b[arm]["gradient_events"],0)
            self.assertEqual(b["declared_regime_route"]["old"],run["baseline"]["hybrid"]["old"])
            self.assertEqual(b["neural_finetune"]["gradient_events"],n*22)
            self.assertEqual(b["hybrid_finetune"]["gradient_events"],n*22)
            self.assertTrue(math.isfinite(b["table_swap"]["shifted"]["perplexity"]))
        self.assertIn("128",summarize([run])["budgets"])
