import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest('optional CPU PyTorch; run the dedicated Transformer workflow')
from real_text import V, encode
from tiny_transformer import (T, BATCH, Bank, TinyTransformer, compile_bank,
                              blocks, schedule, count, load_documents, experiment)

class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_causal_prefix_and_first_skip(self):
        bank=Bank(compile_bank([encode("the quick brown fox jumped over the fence")]))
        model=TinyTransformer(True).eval()
        x=torch.randint(V,(2,T))
        changed=x.clone()
        changed[:,8:]=(changed[:,8:]+1)%V
        with torch.no_grad():
            torch.testing.assert_close(model(x,bank)[:,:8],model(changed,bank)[:,:8])
        self.assertTrue(torch.equal(bank.lookup(x)[:,0,1],torch.zeros((2,V))))

    def test_int8_storage_and_error(self):
        t=compile_bank([encode("the quick brown fox jumped over the fence")])
        raw,q=Bank(t),Bank(t,True)
        self.assertLess(q.bytes(),raw.bytes()/3)
        self.assertLessEqual(float((t-q.data.float()*q.scale).abs().max()),q.scale/2+1e-6)

    def test_fresh_pin_and_schedule(self):
        docs,manifest=load_documents()
        self.assertEqual(sum(map(len,docs.values())),11)
        self.assertEqual(len({d for v in docs.values() for d in v}),11)
        self.assertEqual(schedule(4,11,2).shape,(2,BATCH))
        self.assertTrue(torch.equal(schedule(4,11,2),schedule(4,11,2)))
        self.assertEqual(blocks(docs["train"]).shape[1],T+1)

    def test_smoke_matched(self):
        docs={k:[encode(s*10)] for k,s in zip(("compile","train","dev","test"),
                 ("compile letters ","train on these ","validate texts ","evaluate words "))}
        arms=experiment(docs,11,1)["arms"]
        fixed=[v for k,v in arms.items() if not k.endswith("adaptive")]
        self.assertEqual(len({a["parameters"] for a in fixed}),1)
        self.assertEqual(len({a["gradient_targets"] for a in arms.values()}),1)
        self.assertEqual(arms["hybrid_adaptive"]["parameters"],count(TinyTransformer(True)))
        self.assertLess(arms["hybrid_int8"]["bank_bytes"],arms["hybrid_fixed"]["bank_bytes"])

if __name__=="__main__":
    unittest.main()
