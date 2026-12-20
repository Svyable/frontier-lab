"""Tied causal byte transformer, CPU only. No remote weights or code."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "byte-router"))
from run import books

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
CONTEXT = 24
DEPTH = 8
STEPS = (384, 448, 512)
CONFIGS = [(24, 11), (48, 11), (48, 29), (48, 47), (72, 11)]


def corpus(cache):
    return [torch.tensor(list(t), dtype=torch.long) for t in books(Path(cache))]


class Loop(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.emb = nn.Embedding(256, width)
        self.pos = nn.Parameter(torch.randn(CONTEXT, width)*0.15)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                nn.GELU(), nn.Linear(2*width, width))
        self.read = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256))

    def step(self, h, e):
        z = h + e
        b, n, d = z.shape
        q, k, v = self.qkv(self.norm(z)).view(b, n, 3, 3, d//3).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = self.out(a.transpose(1, 2).reshape(b, n, d))
        return .5*h + .5*(a + self.ff(z+a))

    def forward(self, x, depth=DEPTH):
        e = self.emb(x) + self.pos
        h = torch.zeros_like(e)
        for _ in range(depth):
            h = self.step(h, e)
        return self.read(h+e)


def train(texts, width, seed, dest):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed+100)
    data = torch.stack([t[:80000] for t in texts[:3]])
    model = Loop(width)
    opt = torch.optim.AdamW(model.parameters(), lr=.004, foreach=False)
    dest.mkdir(exist_ok=True, parents=True)
    for step in range(1, STEPS[-1]+1):
        source = torch.randint(3, (16, 1), generator=rng)
        index = torch.randint(80000-CONTEXT, (16, 1), generator=rng)
        tokens = data[source, index + torch.arange(CONTEXT+1)]
        depth = (2, 4, 6, 8)[(step-1)%4]
        opt.zero_grad(set_to_none=True)
        logits = model(tokens[:, :-1], depth)
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step in STEPS:
            path = dest / f"{width}-{seed}-{step}.npz"
            np.savez(path, **{k: v.numpy() for k, v in model.state_dict().items()})
            print(path, loss.item(), flush=True)


def load(path, width):
    model = Loop(width)
    with np.load(path, allow_pickle=False) as state:
        model.load_state_dict({k: torch.from_numpy(state[k]) for k in state})
    return model.eval()


if __name__ == "__main__":
    texts = corpus(sys.argv[1])
    for width, seed in CONFIGS:
        if len(sys.argv) == 3 or int(sys.argv[3]) == width:
            train(texts, width, seed, Path(sys.argv[2]))
