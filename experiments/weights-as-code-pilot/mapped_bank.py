"""Read-only, versioned INT8 bank with bounded CPU row caching."""
from collections import OrderedDict
import hashlib
import math
import mmap
import os
from pathlib import Path
import struct
import tempfile

import torch
from real_text import ALPHABET, V
from tiny_transformer import Bank, tensor_bytes

MAGIC = b"FLKBINT8"
HEADER = struct.Struct("<8sIIId32s")
VOCAB_HASH = hashlib.sha256(ALPHABET.encode("utf-8")+b"\0UNK").digest()
FILE_SIZE = HEADER.size + 2*V*V

def export_bank(path, bank):
    """Atomically replace a local path; return its full-file SHA-256."""
    if not bank.quantized or bank.data.dtype != torch.int8 or tuple(bank.data.shape)!=(2,V,V):
        raise ValueError("expected dense INT8 bank")
    if not math.isfinite(bank.scale) or bank.scale<=0:
        raise ValueError("invalid scale")
    header = HEADER.pack(MAGIC,1,2,V,bank.scale,VOCAB_HASH)
    payload = tensor_bytes(bank.data)
    path = Path(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".bank-",delete=False) as f:
            tmp=f.name
            f.write(header)
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp,path)
        tmp=None
    finally:
        if tmp is not None:
            os.unlink(tmp)
    return hashlib.sha256(header+payload).hexdigest()

class MappedBank:
    """CPU-only inference bank; source must remain immutable while open.

    SHA-256 must be supplied from a trusted manifest. Opening scans the
    full file for integrity; lookup does not copy the full payload.
    Not a thread-safe cache. Close after all lookups are complete.
    """
    def __init__(self,path,expected_sha256,cache_rows=32):
        if not isinstance(cache_rows,int) or not 0<=cache_rows<=2*V:
            raise ValueError("cache_rows out of range")
        if not isinstance(expected_sha256,str) or len(expected_sha256)!=64:
            raise ValueError("expected SHA-256 required")
        self._file=open(path,"rb")
        self._map=None
        self._cache=OrderedDict()
        self.cache_rows=cache_rows
        self.hits=self.misses=self.evictions=0
        try:
            if os.fstat(self._file.fileno()).st_size!=FILE_SIZE:
                raise ValueError("unexpected bank file length")
            self._map=mmap.mmap(self._file.fileno(),0,access=mmap.ACCESS_READ)
            magic,version,channels,vocab,self.scale,vocab_hash=HEADER.unpack_from(self._map)
            if (magic,version,channels,vocab,vocab_hash)!=(MAGIC,1,2,V,VOCAB_HASH):
                raise ValueError("incompatible bank header")
            if not math.isfinite(self.scale) or self.scale<=0:
                raise ValueError("invalid bank scale")
            digest=hashlib.sha256()
            for off in range(0,FILE_SIZE,65536):
                digest.update(self._map[off:off+65536])
            self.sha256=digest.hexdigest()
            if self.sha256!=expected_sha256:
                raise ValueError("bank SHA-256 mismatch")
        except BaseException:
            self.close()
            raise

    def close(self):
        self._cache.clear()
        if self._map is not None:
            self._map.close()
            self._map=None
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def _row(self,channel,token):
        if self._map is None:
            raise ValueError("bank closed")
        if channel not in (0,1) or not 0<=token<V:
            raise ValueError("row outside bank")
        key=(channel,token)
        if key in self._cache:
            self.hits+=1
            self._cache.move_to_end(key)
            return self._cache[key]
        self.misses+=1
        offset=HEADER.size+(channel*V+token)*V
        raw=struct.unpack_from(f"<{V}b",self._map,offset)
        row=torch.tensor(raw,dtype=torch.float32)*self.scale
        if self.cache_rows:
            self._cache[key]=row
            if len(self._cache)>self.cache_rows:
                self._cache.popitem(last=False)
                self.evictions+=1
        return row

    def rows(self,channel,tokens):
        if tokens.device.type!="cpu" or tokens.dtype!=torch.long:
            raise ValueError("expected CPU int64 tokens")
        if self._map is None:
            raise ValueError("bank closed")
        if not tokens.numel():
            return torch.empty((*tokens.shape,V),dtype=torch.float32)
        unique,inverse=torch.unique(tokens,sorted=True,return_inverse=True)
        rows=torch.stack([self._row(channel,i) for i in unique.tolist()])
        return rows[inverse]

    def lookup(self,x):
        if x.ndim!=2:
            raise ValueError("expected batched token matrix")
        last=self.rows(0,x)
        skip=torch.zeros_like(last)
        skip[:,1:]=self.rows(1,x[:,:-1])
        return torch.stack((last,skip),dim=-2)

    def stats(self):
        return {"hits":self.hits,"misses":self.misses,"evictions":self.evictions,
                "cached_rows":len(self._cache),"cache_tensor_bytes":len(self._cache)*V*4,
                "cache_limit_tensor_bytes":self.cache_rows*V*4,"file_bytes":FILE_SIZE}
