"""Run with python -m unittest discover -s tests from the repository root."""
import os
import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from clean_app.src.CLEAN.embedding_cache import EmbeddingCache, configure_embedding_cache, read_embedding
from clean_app.src.CLEAN.utils import format_esm


class TestCache(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.addCleanup(configure_embedding_cache, 0)
        self.pt = self.root / "A.pt"
        self.v = torch.arange(8, dtype=torch.float32)
        torch.save(self.v, self.pt)

    def test_hit_and_disabled(self):
        with patch('torch.load', wraps=torch.load) as load:
            configure_embedding_cache(1)
            with torch.inference_mode():
                got = read_embedding(self.pt)
                got.fill_(-7)
            second = read_embedding(self.pt)
            self.assertTrue(torch.equal(second, self.v))
            self.assertFalse(second.is_inference())
            self.assertEqual(load.call_count, 1)
            configure_embedding_cache(0)
            read_embedding(self.pt)
            read_embedding(self.pt)
            self.assertEqual(load.call_count, 3)

    def test_replacement_and_deletion(self):
        configure_embedding_cache(1)
        read_embedding(self.pt)
        other = self.root / "B.pt"
        torch.save(self.v + 2, other)
        os.replace(other, self.pt)
        self.assertTrue(torch.equal(read_embedding(self.pt), self.v + 2))
        self.pt.unlink()
        with self.assertRaises(FileNotFoundError):
            read_embedding(self.pt)

    def test_unwrap_and_precision(self):
        configure_embedding_cache(1)
        torch.save({'mean_representations': {33: self.v.double()}}, self.pt)
        for _ in range(2):
            value = read_embedding(self.pt, format_esm)
            self.assertEqual(value.dtype, torch.float64)
            self.assertTrue(torch.equal(value, self.v))
            self.assertIsInstance(read_embedding(self.pt), dict)

    def test_stream_larger_than_cache(self):
        cache = EmbeddingCache(96, max_entries=2)
        for i in range(32):
            path = self.root / f'feature_{i}.pt'
            torch.save(self.v + i, path)
            self.assertTrue(torch.equal(cache.read(path, format_esm), self.v + i))
            self.assertLessEqual(len(cache.entries), 2)
            self.assertLessEqual(cache.used, 64)
        self.assertEqual(cache.used, 64)

    def test_byte_limit_and_eviction(self):
        cache = EmbeddingCache(32)
        other = self.root / 'C.pt'
        torch.save(self.v + 1, other)
        for pt in [self.pt, other, self.pt]:
            cache.read(pt, format_esm)
            self.assertEqual(cache.used, 32)
            self.assertEqual(len(cache.entries), 1)
        small = EmbeddingCache(31)
        self.assertTrue(torch.equal(small.read(self.pt, format_esm), self.v))
        self.assertEqual(small.used, 0)
        with self.assertRaises(ValueError):
            configure_embedding_cache(-1)
