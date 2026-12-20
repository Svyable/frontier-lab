import unittest
import torch
from codec import pause, resume, restore, dispatch, encode, error, EXACT, HALF, BYTE, LIMIT, FINAL
from bench import POLICIES, generator
from model import Loop, CONTEXT


class StateCodec(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = Loop(48).eval()
        self.x = torch.randint(256, (12, CONTEXT))

    @torch.inference_mode()
    def test_exact_fallback_and_owned_storage(self):
        for mode in ("settle", "shuffle", "byte", "half"):
            packet = pause(self.model, self.x, "full", mode, generator(11, 0), limit=0)
            self.assertTrue((packet.tags == EXACT).all())
            self.assertEqual(packet.nbytes(), len(self.x)*(1+CONTEXT+4*48*CONTEXT))
            self.assertEqual(packet.nbytes(), sum(t.numel()*t.element_size() for t in packet))
            self.assertTrue(torch.equal(resume(self.model, packet), self.model(self.x)[:, -1]))

    @torch.inference_mode()
    def test_mixed_state(self):
        # The sparse outlier causes one measured INT8 budget violation.
        h = torch.ones(3, CONTEXT, 48)
        h[2, 0, 0] = 100.
        h[2, 1:] = .37
        packet = encode(h, self.x[:3], torch.empty(0,48), torch.ones(3, dtype=torch.bool),
                        torch.tensor([.3, 1.1, .1]), "settle", generator(11, 0))
        self.assertEqual(packet.tags.tolist(), [BYTE, HALF, EXACT])
        restored = restore(packet)
        self.assertTrue(torch.equal(h[2], restored[2]))
        self.assertLessEqual(error(restored, h).max().item(), LIMIT)
        h.zero_()
        self.assertTrue(torch.equal(restore(packet), restored))

    @torch.inference_mode()
    def test_compute_and_replay(self):
        reference = self.model(self.x)[:, -1]
        for policy in POLICIES:
            work = []
            handle = self.model.qkv.register_forward_hook(lambda m, args, out: work.append(len(out)))
            observed = dispatch(self.model, self.x, policy, generator(11, 0))
            handle.remove()
            budget = 8 if policy.startswith("full") or policy == "fixed8" else 6
            if policy == "exit_checked":
                budget += 8
                self.assertTrue(torch.equal(observed.argmax(1), reference.argmax(1)))
                self.assertLessEqual(error(observed, reference).max().item(), FINAL)
            self.assertEqual(sum(work), budget*len(self.x), policy)

    @torch.inference_mode()
    def test_matched_allocations(self):
        for route in ("full", "exit"):
            a, b = [pause(self.model, self.x, route, mode, generator(11, 0), {})
                    for mode in ("settle", "shuffle")]
            self.assertEqual(a.nbytes(), b.nbytes())
            self.assertTrue(torch.equal(a.tags == EXACT, b.tags == EXACT))
            self.assertTrue(torch.equal(a.tags.sort().values, b.tags.sort().values))
            self.assertEqual(a.nbytes(), sum(t.numel()*t.element_size() for t in a))
