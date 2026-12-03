import tempfile
import unittest
from pathlib import Path
try:
    import torch
except ImportError:
    raise unittest.SkipTest("optional CPU PyTorch")
from real_text import V, encode
from tiny_transformer import Bank, compile_bank, TinyTransformer
from mapped_bank import export_bank, MappedBank
from vector_bank import VectorBank

class VectorBankTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"bank.bin"
        self.bank=Bank(compile_bank([encode("the quick brown fox jumps over the lazy dog")]),True)
        self.sha=export_bank(self.path,self.bank)

    def test_parity_and_ownership(self):
        x=torch.arange(V).reshape(1,-1)
        model=TinyTransformer(True).eval()
        for backend in ("mmap","dense"):
            with VectorBank(self.path,self.sha,backend=backend) as v, MappedBank(self.path,self.sha,0) as old:
                result=v.lookup(x)
                torch.testing.assert_close(result,self.bank.lookup(x),rtol=0,atol=0)
                torch.testing.assert_close(result,old.lookup(x),rtol=0,atol=0)
                with torch.no_grad():
                    torch.testing.assert_close(model(x[:,:32],v),model(x[:,:32],self.bank),rtol=0,atol=0)
                result.zero_()
                torch.testing.assert_close(v.lookup(x),self.bank.lookup(x),rtol=0,atol=0)
                self.assertEqual(v.stats()["eager_payload_bytes"],0 if backend=="mmap" else 2*V*V)
                saved=v.rows(0,x)
            torch.testing.assert_close(saved,self.bank.data[0][x].float()*self.bank.scale,rtol=0,atol=0)
            with self.assertRaises(ValueError):
                v.rows(0,x)

    def test_invalid_requests(self):
        with VectorBank(self.path,self.sha) as v:
            for x in (torch.tensor([-1]),torch.tensor([V]),torch.tensor([1.])):
                with self.assertRaises(ValueError):
                    v.rows(0,x)
            with self.assertRaises(ValueError):
                v.rows(2,torch.tensor([0]))
            self.assertEqual(v.rows(0,torch.empty((0,),dtype=torch.long)).shape,(0,V))

    def test_integrity(self):
        with self.assertRaises(ValueError):
            VectorBank(self.path,"0"*64)
        with self.assertRaises(ValueError):
            VectorBank(self.path,self.sha,vocab_hash=b"X"*32)
        raw=self.path.read_bytes()
        self.path.write_bytes(raw[:-1])
        with self.assertRaises(ValueError):
            VectorBank(self.path,self.sha)
        self.path.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
        with self.assertRaises(ValueError):
            VectorBank(self.path,self.sha)
