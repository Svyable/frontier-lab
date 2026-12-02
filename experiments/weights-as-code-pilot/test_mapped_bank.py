import unittest
import tempfile
from pathlib import Path
try:
    import torch
except ImportError:
    raise unittest.SkipTest("optional CPU PyTorch")
from real_text import V, encode
from tiny_transformer import Bank, compile_bank, TinyTransformer
from mapped_bank import MappedBank, export_bank, FILE_SIZE, HEADER

class MappedBankTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/"bank.bin"
        self.bank=Bank(compile_bank([encode("the quick brown fox jumps over the lazy dog")]),True)
        self.sha=export_bank(self.path,self.bank)

    def test_exact_lookup_and_logits(self):
        x=torch.arange(V).reshape(1,-1)
        model=TinyTransformer(True).eval()
        with MappedBank(self.path,self.sha,4) as bank:
            torch.testing.assert_close(bank.lookup(x),self.bank.lookup(x),rtol=0,atol=0)
            self.assertEqual(bank.stats()["cached_rows"],4)
            self.assertGreater(bank.stats()["evictions"],0)
            with torch.no_grad():
                torch.testing.assert_close(model(x[:,:32],bank),model(x[:,:32],self.bank),rtol=0,atol=0)
        with self.assertRaises(ValueError):
            bank.lookup(x)

    def test_cache_and_file(self):
        self.assertEqual(self.path.stat().st_size,FILE_SIZE)
        self.assertEqual(export_bank(self.path,self.bank),self.sha)
        x=torch.zeros((2,8),dtype=torch.long)
        with MappedBank(self.path,self.sha,2) as bank:
            bank.lookup(x)
            bank.lookup(x)
            self.assertEqual(bank.stats()["misses"],2)
            self.assertEqual(bank.stats()["hits"],2)
        with MappedBank(self.path,self.sha,0) as bank:
            bank.lookup(x)
            self.assertEqual(bank.stats()["cached_rows"],0)
            self.assertEqual(bank.stats()["cache_tensor_bytes"],0)

    def test_reject_corrupt_truncated_and_wrong_digest(self):
        with self.assertRaises(ValueError):
            MappedBank(self.path,"0"*64)
        raw=self.path.read_bytes()
        self.path.write_bytes(raw[:-1])
        with self.assertRaises(ValueError):
            MappedBank(self.path,self.sha)
        self.path.write_bytes(raw[:HEADER.size]+bytes([raw[HEADER.size]^1])+raw[HEADER.size+1:])
        with self.assertRaises(ValueError):
            MappedBank(self.path,self.sha)

    def test_reject_invalid_input(self):
        with MappedBank(self.path,self.sha) as bank:
            with self.assertRaises(ValueError):
                bank.lookup(torch.tensor([[V]]))
            with self.assertRaises(ValueError):
                bank.lookup(torch.tensor([[-1]]))
            with self.assertRaises(ValueError):
                bank.lookup(torch.tensor([[1.]]))
