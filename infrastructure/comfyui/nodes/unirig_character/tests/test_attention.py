import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as functional


spec = importlib.util.spec_from_file_location("unirig_sdpa_compatibility", Path(__file__).resolve().parents[1] / "processing" / "attention.py")
attention = importlib.util.module_from_spec(spec)
spec.loader.exec_module(attention)


class AttentionTests(unittest.TestCase):
    def test_patch_attention_matches_explicit_block_mask(self):
        torch.manual_seed(42)
        query = torch.randn(17, 2, 4)
        key = torch.randn(20, 2, 4)
        value = torch.randn(20, 2, 4)
        query_offsets = torch.tensor([0, 3, 8, 13, 17], dtype=torch.int32)
        key_offsets = torch.tensor([0, 4, 10, 16, 20], dtype=torch.int32)
        mask = torch.full((17, 20), float("-inf"))
        for index in range(4):
            mask[query_offsets[index]:query_offsets[index+1], key_offsets[index]:key_offsets[index+1]] = 0
        expected = functional.scaled_dot_product_attention(
            query.transpose(0, 1).unsqueeze(0), key.transpose(0, 1).unsqueeze(0),
            value.transpose(0, 1).unsqueeze(0), attn_mask=mask,
        ).squeeze(0).transpose(0, 1)
        actual = attention.sdpa_varlen(query, key, value, query_offsets, key_offsets, 5, 6)
        torch.testing.assert_close(actual, expected)

    def test_many_patches_never_form_global_attention_matrix(self):
        query = torch.randn(130 * 4, 2, 8)
        offsets = torch.arange(0, len(query)+1, 4, dtype=torch.int32)
        calls = []
        original = functional.scaled_dot_product_attention

        def record(q, k, v, **kwargs):
            calls.append((q.shape, k.shape, kwargs))
            return original(q, k, v, **kwargs)

        with patch.object(attention.functional, "scaled_dot_product_attention", side_effect=record):
            result = attention.sdpa_varlen(query, query, query, offsets, offsets, 4, 4)
        self.assertEqual(result.shape, query.shape)
        self.assertEqual(len(calls), 3)
        for query_shape, key_shape, kwargs in calls:
            self.assertLessEqual(query_shape[0], 64)
            self.assertEqual(query_shape[-2], 4)
            self.assertEqual(key_shape[-2], 4)
            self.assertNotIn("attn_mask", kwargs)

    def test_rejects_inconsistent_or_empty_offsets(self):
        values = torch.randn(4, 2, 4)
        for offsets in (torch.tensor([0, 3]), torch.tensor([0, 0, 4])):
            with self.subTest(offsets=offsets), self.assertRaises(ValueError):
                attention.sdpa_varlen(values, values, values, offsets, offsets, 4, 4)


if __name__ == "__main__":
    unittest.main()
