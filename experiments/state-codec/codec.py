"""A single pause after loop four. No hidden-state reference in the packet."""
from pathlib import Path
import sys
from typing import NamedTuple
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "loop-archive"))
from model import CONTEXT, DEPTH
from halt import tail_bound_proxy

STOP, EXACT, HALF, BYTE = range(4)
LIMIT = .01
PROJECTED = .0025
FINAL = .0025


def norm(t):
    return t.flatten(1).norm(dim=1)


def error(x, ref):
    return norm(x-ref)/norm(ref).clamp_min(1e-30)


class Packet(NamedTuple):
    tags: torch.Tensor
    tokens: torch.Tensor
    stopped: torch.Tensor
    exact: torch.Tensor
    half: torch.Tensor
    codes: torch.Tensor
    scales: torch.Tensor

    def nbytes(self):
        return sum(t.untyped_storage().nbytes() for t in self)


def encode(h, tokens, stopped, active, ratio, mode, rng, limit=LIMIT):
    """Inputs h and ratio cover active rows only, ordered by original batch index."""
    tags = torch.zeros(len(active), dtype=torch.uint8)
    kind = torch.full((len(h),), EXACT, dtype=torch.uint8)
    codes = torch.empty((0, *h.shape[1:]), dtype=torch.int8)
    scales = h.new_empty((0, 1, 1))
    half = h.new_empty((0, *h.shape[1:]), dtype=torch.float16)
    if mode == "half":
        candidate = h.half()
        ok = error(candidate.float(), h) <= limit
        kind[ok] = HALF
        half = candidate[ok]
    elif mode in ("byte", "settle", "shuffle"):
        scale = (h.abs().amax(dim=(1, 2), keepdim=True)/127).clamp_min(1e-30)
        q = (h/scale).round().clamp(-127, 127).to(torch.int8)
        measured = error(q.float()*scale, h)
        ok = measured <= limit
        use = ok
        if mode != "byte":
            # exp(4 log r) is a forecast, never a certificate.
            use = ok & (ratio < 1) & (measured*ratio.pow(4) <= PROJECTED)
            if mode == "shuffle":
                # Preserve exact exceptions and the byte/half counts.
                use[ok] = use[ok][torch.randperm(int(ok.sum()), generator=rng)]
            tentative = h[ok & ~use]
            candidate = tentative.half()
            safe = error(candidate.float(), tentative) <= limit
            kind[ok & ~use] = torch.where(safe, HALF, EXACT).to(torch.uint8)
            half = candidate[safe]
        kind[use] = BYTE
        codes, scales = q[use], scale[use]
    elif mode != "exact":
        raise ValueError(mode)
    tags[active] = kind
    return Packet(tags, tokens[active].byte(), stopped, h[kind == EXACT], half, codes, scales)


def restore(packet):
    tags = packet.tags[packet.tags != STOP]
    h = packet.exact.new_empty((len(tags), *packet.exact.shape[1:]))
    h[tags == EXACT] = packet.exact
    h[tags == HALF] = packet.half.float()
    h[tags == BYTE] = packet.codes.float()*packet.scales
    return h


def pause(model, x, route, mode, rng, audit=None, limit=LIMIT):
    e = model.emb(x) + model.pos
    h = torch.zeros_like(e)
    for i in range(4):
        new = model.step(h, e)
        if i >= 2:
            if route == "exit":
                query_step = (new[:, -1]-h[:, -1]).norm(dim=1)
                if i == 2:
                    query_prev = query_step
            if mode in ("settle", "shuffle"):
                step = norm(new-h)
                if i == 2:
                    prev = step
        h = new
    active = torch.ones(len(x), dtype=torch.bool)
    if route == "exit":
        scores = tail_bound_proxy(query_prev, query_step, h[:, -1]+e[:, -1])
        active[scores.topk(len(x)//2, largest=False).indices] = False
    elif route == "random":
        active[torch.randperm(len(x), generator=rng)[:len(x)//2]] = False
    elif route != "full":
        raise ValueError(route)
    ratio = (step/(prev+1e-9))[active] if mode in ("settle", "shuffle") else None
    packet = encode(h[active], x, h[~active, -1]+e[~active, -1], active, ratio, mode, rng, limit)
    if audit is not None:
        before = h[active]
        restored = restore(packet)
        exact = packet.tags[active] == EXACT
        assert torch.equal(before[exact].view(torch.uint8), restored[exact].view(torch.uint8))
        drift = error(restored, before)
        assert drift.max() <= limit
        audit.update(local=drift, tags=packet.tags, size=packet.nbytes())
    return packet


def resume(model, packet):
    keep = packet.tags != STOP
    h = restore(packet)
    e = model.emb(packet.tokens.long()) + model.pos
    for _ in range(DEPTH-4):
        h = model.step(h, e)
    states = h.new_empty((len(keep), h.shape[-1]))
    states[~keep] = packet.stopped
    states[keep] = h[:, -1]+e[:, -1]
    return model.read(states)


def dispatch(model, x, policy, rng, audit=None, limit=LIMIT):
    if policy.startswith("fixed"):
        e = model.emb(x) + model.pos
        h = torch.zeros_like(e)
        for _ in range(int(policy[-1])):
            h = model.step(h, e)
        return model.read(h[:, -1]+e[:, -1])
    route, mode = policy.split("_")
    if mode == "checked":
        # Pay for a complete reference pass. Enforce final relative logit error
        # and top-1 agreement with the uninterrupted eight-step model.
        proposed = dispatch(model, x, route+"_settle", rng, audit, limit)
        reference = dispatch(model, x, "fixed8", rng)
        bad = (error(proposed, reference) > FINAL) | (proposed.argmax(1) != reference.argmax(1))
        proposed[bad] = reference[bad]
        if audit is not None:
            audit["replayed"] = int(bad.sum())
        return proposed
    return resume(model, pause(model, x, route, mode, rng, audit, limit))
