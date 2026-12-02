import copy
import math
import unittest
from real_text import V, ZERO, encode, compile_tables
from nonlinear import (H, BASE_PARAMS, GATE_PARAMS, init, forward, update,
                       parameter_count, experiment)

class NonlinearTests(unittest.TestCase):
    def test_parameter_counts_and_initial_gate(self):
        fixed, adaptive = init(11), init(11,True)
        self.assertEqual(parameter_count(fixed),BASE_PARAMS)
        self.assertEqual(parameter_count(adaptive),BASE_PARAMS+GATE_PARAMS)
        self.assertEqual(fixed["out"],adaptive["out"])
        table=compile_tables([encode("the cat sat on the mat")])
        p,_,g,_=forward(adaptive,table,1,2,1.)
        self.assertAlmostEqual(sum(p),1)
        self.assertEqual(g,[1.,1.])
        self.assertEqual(p,forward(fixed,table,1,2,1.)[0])

    def test_update_reduces_local_loss_and_preserves_table(self):
        table=compile_tables([encode("abcabcabcabc")])
        a,b,y=encode("abc")
        model=init(11,True)
        old=forward(model,table,a,b,1.)[0][y]
        before=copy.deepcopy(table)
        update(model,table,a,b,y,1.)
        self.assertGreater(forward(model,table,a,b,1.)[0][y],old)
        self.assertEqual(before,table)

    def test_finite_difference_gate(self):
        from nonlinear import LR
        a,b,y=encode("abc")
        table=compile_tables([encode("abcabcabcabc")])
        model=init(29,True)
        eps=1e-5
        def loss(m):
            return -math.log(forward(m,table,a,b,1.)[0][y])
        plus,minus=copy.deepcopy(model),copy.deepcopy(model)
        plus["gate"][0][-1]+=eps
        minus["gate"][0][-1]-=eps
        expected=(loss(plus)-loss(minus))/(2*eps)
        old=model["gate"][0][-1]
        update(model,table,a,b,y,1.)
        self.assertAlmostEqual((old-model["gate"][0][-1])/LR,expected,places=5)

    def test_matched_arms(self):
        docs={k:[encode(s)] for k,s in zip(("compile","train","dev","test"),
                ("compile these words","train those words","check this","test text"))}
        arms=experiment(docs,11)["arms"]
        self.assertEqual(len({a["gradient_events"] for a in arms.values()}),1)
        for a in arms.values():
            self.assertEqual(a["trainable_parameters"],BASE_PARAMS+(GATE_PARAMS if a["adaptive"] else 0))
            self.assertTrue(math.isfinite(a["test"]["perplexity"]))
            self.assertTrue(all(0<=g<=2 for g in a["test"]["mean_gates"]))
