"""Process-local cache for raw CPU features. Never cache projected outputs."""
from collections import OrderedDict
import os

import torch


class EmbeddingCache:
    """Bound tensor storage as well as the number of small Python objects."""
    def __init__(self, max_bytes=0, max_entries=250_000):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.used = 0
        self.entries = OrderedDict()

    def read(self, path, unpack):
        # Keep the legacy loader's dtype, device and wrapping rules on misses.
        if not self.max_bytes:
            return unpack(torch.load(path))
        path = os.path.abspath(path)
        stat = os.stat(path)
        stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        key = (path, unpack)
        if key in self.entries:
            old, tensor, size = self.entries.pop(key)
            if old == stamp:
                self.entries[key] = (old, tensor, size)
                return tensor.clone()
            self.used -= size
        value = unpack(torch.load(path))
        if (type(value) is not torch.Tensor or value.device.type != 'cpu'
                or value.layout != torch.strided or value.requires_grad):
            return value
        size = value.numel() * value.element_size()
        if size > self.max_bytes or not self.max_entries:
            return value
        while self.entries and (self.used + size > self.max_bytes
                                or len(self.entries) >= self.max_entries):
            _, (_, _, removed) = self.entries.popitem(last=False)
            self.used -= removed
        # Compact views, and isolate consumers that modify the returned tensor.
        self.entries[key] = (stamp, value.clone(), size)
        self.used += size
        return value


def _identity(value):
    return value


_cache = EmbeddingCache()


def configure_embedding_cache(mib):
    """Set a per-process MiB budget. Passing zero releases all entries."""
    global _cache
    if mib < 0:
        raise ValueError('embedding_cache_mib must be nonnegative')
    _cache = EmbeddingCache(mib * 1024 * 1024)


def read_embedding(path, unpack=_identity):
    return _cache.read(path, unpack)
