import unittest
import torch
from bench import gated, predict, audit_row
from model import Loop, CONTEXT
from envelope import Envelope, divup, SCALE
from norms import spectral, root_up


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(29)
        self.model = Loop(48).eval()
        self.x = torch.randint(256, (24, CONTEXT))

    def test_outward_rounding(self):
        for n in (0,1,2,15,16,17,2**400+1):
            for power in (2,16):
                r = root_up(n,power)
                self.assertTrue(r**power >= n and (not r or (r-1)**power < n))
        self.assertGreaterEqual(spectral(torch.tensor([[3.,0.],[0.,4.]])), 4.)
        a = torch.tensor([0, 1, SCALE-1, SCALE, SCALE+1])
        self.assertEqual(divup(a,SCALE).tolist(), [0,1,1,1,2])

    @torch.inference_mode()
    def test_true_tie_falls_back(self):
        self.model.read[-1].weight.zero_()
        self.model.read[-1].bias.zero_()
        env = Envelope(self.model)
        out, count = gated(env,self.x,"strict")
        self.assertEqual(count,0)
        self.assertTrue((out==0).all())

    @torch.inference_mode()
    def test_strict_gate_skips_the_suffix(self):
        # A controlled contractive map with a large constant readout gap.
        for layer in (self.model.out, self.model.ff[3], self.model.read[-1]):
            layer.weight.zero_()
        self.model.ff[3].bias.fill_(1.)
        self.model.read[-1].bias.zero_()
        self.model.read[-1].bias[8] = 3.
        env = Envelope(self.model)
        work = []
        hook = self.model.qkv.register_forward_hook(lambda m,x,y: work.append(len(y)))
        out, count = gated(env,self.x,"strict")
        hook.remove()
        self.assertEqual(count,len(self.x))
        self.assertEqual(sum(work),7*len(self.x))
        self.assertTrue((out==8).all())

    @torch.inference_mode()
    def test_intermediate_bounds_and_work(self):
        env = Envelope(self.model)
        expected = predict(env,self.x,"dense8")
        for policy in ("strict","proxy"):
            work, audit = [], {}
            hook = self.model.qkv.register_forward_hook(lambda m,x,y: work.append(len(y)))
            out, count = gated(env,self.x,policy,audit)
            hook.remove()
            self.assertEqual(sum(work),8*len(self.x)-count)
            self.assertTrue(torch.equal(out,expected))
            audit_row(self.model,audit,expected)
