import math
import unittest
from collections import Counter
from real_text import (V, encode, events, load_corpus, compile_tables, shuffled,
                       schedule, experiment, summarize, table_hash)

class RealTextTests(unittest.TestCase):
    def test_pinned_corpus(self):
        docs,manifest=load_corpus()
        self.assertEqual(sum(map(len,docs.values())),8)
        self.assertEqual(len({d for split in docs.values() for d in split}),8)
        self.assertEqual(sum(len(x) for x in manifest.values()),8)

    def test_no_boundary_events(self):
        a,b=encode("abc"),encode("def")
        self.assertEqual(events([a,b]),[tuple(a),tuple(b)])

    def test_shuffle_and_schedule(self):
        docs=[encode("abcd efgh"),encode("hello world")]
        t=compile_tables(docs)
        before=table_hash(t)
        for a,b in zip(t,shuffled(t,11)):
            self.assertEqual(Counter(a),Counter(b))
        self.assertEqual(before,table_hash(t))
        self.assertEqual(schedule(docs,100,11),schedule(docs,100,11))
        self.assertEqual(len(schedule(docs,100,11)),100)

    def test_exact_parameter_and_step_controls(self):
        docs={k:[encode(s)] for k,s in zip(("compile","train","dev","test"),
                ("this is a compiler","train these words","check that","predict text"))}
        r=experiment(docs,11)
        arms=r["arms"]
        learned=[a for a in arms.values() if a["gradient_events"]]
        self.assertEqual({a["trainable_parameters"] for a in learned},{2*V*V})
        self.assertEqual(len({a["gradient_events"] for a in learned}),1)
        self.assertEqual(arms["table_only"]["gradient_events"],0)
        for a in arms.values():
            self.assertTrue(math.isfinite(a["test"]["bits_per_normalized_char"]))
        self.assertIn("hybrid_half",summarize([r]))
