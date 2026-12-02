"""Vectorized INT8 row retrieval from verified, immutable bank files."""
import hashlib
import math
import mmap
import os
import time

import torch
from real_text import V
from mapped_bank import HEADER, MAGIC, VOCAB_HASH

MAX_VOCAB = 8192
CHUNK = 1 << 20

class VectorBank:
    """Private, non-writing mapping or eager dense INT8 copy.

    No mapped tensor is returned to callers. Gathered rows own their storage.
    The file must remain immutable while open. The private view is writable
    in principle to satisfy PyTorch's buffer API; this class never writes it.
    The digest is checked on the same open descriptor used for retrieval.
    """
    def __init__(self,path,expected_sha256,*,vocab=V,vocab_hash=VOCAB_HASH,backend="mmap"):
        if not isinstance(vocab,int) or not 1<=vocab<=MAX_VOCAB:
            raise ValueError("unsupported vocabulary size")
        if not isinstance(vocab_hash,bytes) or len(vocab_hash)!=32:
            raise ValueError("invalid vocabulary fingerprint")
        if not isinstance(expected_sha256,str) or len(expected_sha256)!=64:
            raise ValueError("expected SHA-256 required")
        if backend not in ("mmap","dense"):
            raise ValueError("unknown backend")
        self.vocab,self.backend=vocab,backend
        self.file_bytes=HEADER.size+2*vocab*vocab
        self._file=open(path,"rb")
        self._map=None
        self._buffer=None
        self._view=None
        self.requested_rows=0
        try:
            if os.fstat(self._file.fileno()).st_size!=self.file_bytes:
                raise ValueError("unexpected file size")
            header=self._file.read(HEADER.size)
            magic,version,channels,n,self.scale,fingerprint=HEADER.unpack(header)
            if (magic,version,channels,n,fingerprint)!=(MAGIC,1,2,vocab,vocab_hash):
                raise ValueError("incompatible bank header")
            if not math.isfinite(self.scale) or self.scale<=0:
                raise ValueError("invalid scale")
            h=hashlib.sha256(header)
            remaining=self.file_bytes-HEADER.size
            while remaining:
                data=self._file.read(min(CHUNK,remaining))
                if not data:
                    raise ValueError("truncated bank")
                h.update(data)
                remaining-=len(data)
            self.sha256=h.hexdigest()
            if self.sha256!=expected_sha256:
                raise ValueError("bank SHA-256 mismatch")
            if backend=="mmap":
                self._map=mmap.mmap(self._file.fileno(),0,access=mmap.ACCESS_COPY)
                self._view=torch.frombuffer(self._map,dtype=torch.int8,
                                            count=2*vocab*vocab,offset=HEADER.size).reshape(2,vocab,vocab)
            else:
                self._file.seek(HEADER.size)
                self._buffer=bytearray(2*vocab*vocab)
                nread=self._file.readinto(self._buffer)
                if nread!=len(self._buffer):
                    raise ValueError("truncated bank")
                self._view=torch.frombuffer(self._buffer,dtype=torch.int8).reshape(2,vocab,vocab)
        except BaseException:
            self.close()
            raise

    def close(self):
        self._view=None
        self._buffer=None
        if self._map is not None:
            self._map.close()
            self._map=None
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def rows(self,channel,tokens):
        if self._view is None:
            raise ValueError("bank closed")
        if channel not in (0,1) or tokens.device.type!="cpu" or tokens.dtype!=torch.long:
            raise ValueError("invalid row request")
        flat=tokens.reshape(-1)
        if flat.numel() and (int(flat.min())<0 or int(flat.max())>=self.vocab):
            raise ValueError("row outside bank")
        self.requested_rows+=flat.numel()
        # index_select allocates only gathered INT8 rows, then dequantizes.
        # No full-table float conversion or per-row Python tensor creation.
        out=self._view[channel].index_select(0,flat).float()*self.scale
        return out.reshape(*tokens.shape,self.vocab)

    def lookup(self,x):
        if x.ndim!=2:
            raise ValueError("expected batched tokens")
        last=self.rows(0,x)
        skip=torch.zeros_like(last)
        skip[:,1:]=self.rows(1,x[:,:-1])
        return torch.stack((last,skip),dim=-2)

    def stats(self):
        return {"backend":self.backend,"file_bytes":self.file_bytes,
                "requested_rows":self.requested_rows,
                "eager_payload_bytes":len(self._buffer) if self._buffer is not None else 0}
