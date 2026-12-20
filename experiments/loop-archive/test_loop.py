import unittest
import torch
from archive import archives, decode, pack, unpack
from halt import POLICIES, predict, tail_bound_proxy
from model import CONTEXT, Loop


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(47)
        self.model = Loop(24).eval()
        self.x = torch.randint(256, (8, CONTEXT))

    @torch.inference_mode()
    def test_compute_and_exact_exits(self):
        for policy in POLICIES:
            depth = int(policy[-1])
            work, trace = [], []
            hook = self.model.qkv.register_forward_hook(lambda m, xs, y: work.append(len(y)))
            actual = predict(self.model, self.x, policy, torch.Generator(), trace)
            hook.remove()
            self.assertEqual(sum(work), len(self.x)*depth)
            if trace:
                self.assertEqual(len(trace[0].unique()), len(self.x)//2)
                expected = self.model(self.x, depth-2)[:, -1]
                expected[trace[0]] = self.model(self.x, depth+2)[trace[0], -1]
            else:
                expected = self.model(self.x, depth)[:, -1]
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    @torch.inference_mode()
    def test_causality(self):
        other = self.x.clone()
        other[:, 12:] = 0
        torch.testing.assert_close(self.model(self.x)[:, :12], self.model(other)[:, :12])

    def test_contraction(self):
        score = tail_bound_proxy(torch.tensor([2.]), torch.tensor([1.]), torch.ones(1, 1))
        self.assertAlmostEqual(score.item(), .9375)

    def test_archive(self):
        data = [pack(self.model), pack(Loop(24)), pack(self.model)]
        for seq in (data, [data[0]]*3):
            choices = archives(seq, 24)
            for blob in choices.values():
                self.assertEqual(decode(blob), (24, seq))
            self.assertLessEqual(len(choices["adaptive"]), len(choices["direct"]))
        # Identical payloads can compress directly. A constant drift makes deltas cheap.
        choices = archives([bytes((x+i)%256 for x in data[0]) for i in range(3)], 24)
        self.assertLess(len(choices["adaptive"]), len(choices["direct"]))
        decoded = unpack(data[0], 24)
        for a, b in zip(self.model.parameters(), decoded.parameters()):
            self.assertLessEqual(float((a-b).detach().abs().max()), float(a.detach().abs().max())/254+1e-6)
