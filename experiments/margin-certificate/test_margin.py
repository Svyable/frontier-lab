import itertools
import unittest
import torch
from bench import CAPS, clear, clip, decide, scores
from model import Loop, CONTEXT


class CertificateTests(unittest.TestCase):
    def test_integer_ties_and_counterexamples(self):
        a, b = torch.tensor([[6, 0]]), torch.tensor([[0, 6]])
        self.assertFalse(clear(a, 3)[0].item())
        self.assertEqual(clip(clip(a, b, 2), b, 1).tolist(), [[3, 3]])
        self.assertFalse(clear(torch.zeros(1, 256), 0)[0].item())
        with self.assertRaises(ValueError):
            scores(torch.tensor([[float("nan")]]))

    def test_small_exhaustive(self):
        grid = torch.tensor(list(itertools.product(range(-4, 5), repeat=4)))
        a, b = grid[:, :2], grid[:, 2:]
        for k in (0, 1, 2):
            m = clip(a, b, 2*k)
            for c in (b, -b, a):
                end = clip(m, c, k)
                for z, cap in ((a, 3*k), (m, k)):
                    done, win = clear(z, cap)
                    self.assertTrue(torch.equal(win[done], end[done].argmax(1)))

    @torch.inference_mode()
    def test_no_duplicate_pass_and_random_work(self):
        torch.manual_seed(11)
        x = torch.randint(256, (96, CONTEXT))
        model = Loop(48).eval()
        for k in CAPS:
            work = []
            hook = model.qkv.register_forward_hook(lambda mod, args, result: work.append(len(result)))
            labels, counts = decide(model, x, "certified", k)
            expected = sum(n*d for n,d in zip(counts, (4, 6, 8)))
            self.assertEqual(sum(work), expected)
            work.clear()
            _, other = decide(model, x, "random", k, counts, torch.Generator())
            self.assertEqual(other, counts)
            self.assertEqual(sum(work), expected)
            hook.remove()
            self.assertTrue(torch.equal(labels, decide(model, x, "bounded8", k)[0]))
        self.assertTrue(torch.equal(decide(model, x, "resume8")[0], decide(model, x, "original8")[0]))

    @torch.inference_mode()
    def test_all_stop_and_all_fallback(self):
        model = Loop(48).eval()
        x = torch.zeros(8, CONTEXT, dtype=torch.long)
        model.read[-1].weight.zero_()
        model.read[-1].bias.zero_()
        labels, stops = decide(model, x, "certified")
        self.assertEqual(stops, (0, 0, 8))
        self.assertTrue((labels == 0).all())
        model.read[-1].bias[9] = 4
        labels, stops = decide(model, x, "certified")
        self.assertEqual(stops, (8, 0, 0))
        self.assertTrue((labels == 9).all())
