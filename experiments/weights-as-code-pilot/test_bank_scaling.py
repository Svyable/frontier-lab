import tempfile
import unittest
from pathlib import Path
try:
    import torch
except ImportError:
    raise unittest.SkipTest("optional CPU PyTorch")
from bank_scaling import make_fixture, worker, queries
from mapped_bank import HEADER

class ScalingTests(unittest.TestCase):
    def test_small_fixture_worker_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"fixture.bin"
            sha=make_fixture(path,64)
            self.assertEqual(path.stat().st_size,HEADER.size+2*64*64)
            a=worker(path,sha,64,"dense","hot")
            b=worker(path,sha,64,"mmap","hot")
            self.assertEqual(a["checksum"],b["checksum"])
            self.assertEqual(a["stats"]["requested_rows"],b["stats"]["requested_rows"])
            self.assertEqual(b["stats"]["eager_payload_bytes"],0)
            self.assertEqual(a["stats"]["eager_payload_bytes"],2*64*64)
            self.assertGreater(b["rows_per_second"],0)

    def test_schedule_reproducible(self):
        a,b=queries(64,"uniform"),queries(64,"uniform")
        self.assertTrue(all(i==j and torch.equal(x,y) for (i,x),(j,y) in zip(a,b)))
