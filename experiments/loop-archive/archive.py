"""Lossless archive choices over a common quantized checkpoint representation."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zlib
import brotli
import numpy as np
import torch
import torch.nn.functional as F
from model import Loop, CONTEXT, STEPS, corpus, load

MAGIC = b"LA01"


def pack(model):
    chunks = []
    for value in model.state_dict().values():
        a = value.numpy()
        scale = np.float32(np.max(np.abs(a))/127) or np.float32(1)
        chunks.extend((struct.pack("<f", scale), np.rint(a/scale).clip(-127, 127).astype("i1").tobytes()))
    return b"".join(chunks)


def unpack(payload, width):
    model = Loop(width)
    offset = 0
    for value in model.state_dict().values():
        scale, = struct.unpack_from("<f", payload, offset)
        offset += 4
        q = np.frombuffer(payload, dtype="i1", count=value.numel(), offset=offset)
        value.copy_(torch.from_numpy(q.astype("f")*scale).reshape(value.shape))
        offset += value.numel()
    assert offset == len(payload)
    return model.eval()


def compress(data):
    choices = (data, zlib.compress(data, 9), brotli.compress(data, quality=6))
    return [bytes([i])+body for i, body in enumerate(choices)]


def expand(data):
    return (lambda x: x, zlib.decompress, brotli.decompress)[data[0]](data[1:])


def transform(data, previous, mode, inverse=False):
    if mode == 0:
        return data
    x, y = (np.frombuffer(block, dtype="u1") for block in (data, previous))
    if mode == 1:
        return (x+y if inverse else x-y).tobytes()
    return (x ^ y).tobytes()


def archives(payloads, width):
    n = len(payloads)
    size = len(payloads[0])
    assert all(len(p) == size for p in payloads)
    header = MAGIC + struct.pack("<HBI", width, n, size)
    direct = {name: header+b"J"+body for name, body in
              zip(("raw", "zlib", "brotli"), compress(b"".join(payloads)))}
    # Let direct compression see adjacent corresponding bytes, without residuals.
    interleaved = np.frombuffer(b"".join(payloads), dtype="u1").reshape(n, size).T.tobytes()
    direct["interleaved"] = header+b"I"+min(compress(interleaved), key=len)
    separate, adaptive = [], []
    for i, data in enumerate(payloads):
        choices = []
        for mode in range(3 if i else 1):
            coded = min(compress(transform(data, payloads[i-1], mode)), key=len)
            choices.append(struct.pack("<BI", mode, len(coded))+coded)
        separate.append(choices[0])
        adaptive.append(min(choices, key=len))
    direct["separate"] = header+b"S"+b"".join(separate)
    delta = header+b"S"+b"".join(adaptive)
    best = min(direct.values(), key=len)
    return {**direct, "delta": delta, "direct": best, "adaptive": min(best, delta, key=len)}


def decode(data):
    assert data[:4] == MAGIC
    width, n, size = struct.unpack_from("<HBI", data, 4)
    if data[11:12] in (b"J", b"I"):
        raw = expand(data[12:])
        assert len(raw) == n*size
        if data[11:12] == b"I":
            raw = np.frombuffer(raw, dtype="u1").reshape(size, n).T.tobytes()
        return width, [raw[i*size:(i+1)*size] for i in range(n)]
    assert data[11:12] == b"S"
    result, offset = [], 12
    for i in range(n):
        mode, length = struct.unpack_from("<BI", data, offset)
        offset += 5
        assert mode in (0, 1, 2) and (i or mode == 0)
        block = expand(data[offset:offset+length])
        offset += length
        assert len(block) == size
        result.append(transform(block, result[-1] if i else None, mode, True))
    assert offset == len(data)
    return width, result


@torch.inference_mode()
def quality(model, texts):
    # New positions after the halting test, 384 windows per book.
    rows = []
    for t in texts:
        block = t[135000:135000+384*(CONTEXT+1)].reshape(384, CONTEXT+1)
        logits = torch.cat([model(b[:, :-1]) for b in block.split(96)])
        y = block[:, 1:]
        bpb = F.cross_entropy(logits.flatten(0, 1).double(), y.flatten()).item()/math.log(2)
        rows.append([bpb, (logits.argmax(2) == y).double().mean().item()])
    return rows


def evaluate(texts, path, width, checkpoints, out):
    models = [load(path/f"{width}-{seed}-{step}.npz", width) for seed, step in checkpoints]
    payloads = list(map(pack, models))
    candidates = archives(payloads, width)
    for data in candidates.values():
        assert decode(data) == (width, payloads)
    best = candidates["adaptive"]
    out.write_bytes(best)
    w, decoded = decode(out.read_bytes())
    results = []
    for model, payload in zip(models, decoded):
        results.append(dict(fp32=quality(model, texts), int8=quality(unpack(payload, w), texts)))
    return dict(width=width, checkpoints=checkpoints, parameters=sum(p.numel() for p in models[0].parameters()),
                sizes={k:len(v) for k,v in candidates.items()}, sha256=hashlib.sha256(best).hexdigest(),
                quality=results)


if __name__ == "__main__":
    texts = corpus(sys.argv[1])
    path = Path(sys.argv[2])
    for w in (24, 48, 72):
        print(json.dumps(evaluate(texts, path, w, [(11, s) for s in STEPS],
                                  path/f"ladder-{w}.la")), flush=True)
    print(json.dumps(evaluate(texts, path, 48, [(s, 512) for s in (11, 29, 47)],
                              path/"independent.la")), flush=True)
