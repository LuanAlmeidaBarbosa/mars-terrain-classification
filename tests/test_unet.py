"""Offline checks for paired evaluation and the optional neural model."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from prepare_msl import SHARDS, prepare_one, split_for


class SplitTests(unittest.TestCase):
    def test_unlocated_entry_never_reaches_training(self):
        valid = "NLB_457065086EDR_F0371542NCAM00354M1"
        rows = [
            {"image": {"path": "current.txt"}, "has_labels": False, "has_masks": False},
            {"image": {"path": "edr_remain.txt"}, "has_labels": False, "has_masks": False},
            {"image": {"path": valid + ".JPG"}, "has_labels": True, "has_masks": True},
        ]
        grid = np.zeros((2, 2), dtype=np.uint8)
        with (
            TemporaryDirectory() as directory,
            patch("prepare_msl.fetch"),
            patch("prepare_msl.pq.ParquetFile") as table,
            patch("prepare_msl.frames", return_value=rows),
            patch("prepare_msl.labels", return_value=grid),
            patch("prepare_msl.decode", return_value=grid),
        ):
            table.return_value.metadata.num_rows = len(rows)
            result = prepare_one(Path(directory), list(SHARDS)[6], set())
            self.assertEqual(result["frames"], [valid])
            self.assertEqual(result["excluded"], {"missing_location": 2})
            rows[0]["has_labels"] = True
            with self.assertRaisesRegex(ValueError, "current"):
                prepare_one(Path(directory), list(SHARDS)[9], set())

    def test_all_shards_and_holdout(self):
        self.assertEqual(list(SHARDS), [f"train-{i:05d}-of-00013.parquet" for i in range(13)])
        tokens = [f"F{i:07d}" for i in range(100)]
        self.assertEqual({split_for(t, set()) for t in tokens}, {"train", "validation"})
        for t in tokens:
            self.assertEqual(split_for(t, {t}), "test_location")


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Optional PyTorch dependencies"
)
class NetworkTests(unittest.TestCase):
    def test_ignore_mask_and_gradients(self):
        import torch

        from unet import objective

        x = torch.randn(1, 4, 2, 3, requires_grad=True)
        y = torch.tensor([[[0, 1, 255], [2, 3, 255]]])
        w = torch.tensor([1.0, 1.0, 1.0, 3.0])
        loss = objective(x, y, w)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue((x.grad[:, :, :, 2] == 0).all())
        self.assertEqual(objective(x, torch.full_like(y, 255), w).item(), 0.0)

    def test_train_step(self):
        import torch

        from unet import UNet, objective

        torch.set_num_threads(2)
        model = UNet(pretrained=False)
        x = torch.randint(256, (2, 64, 64), dtype=torch.uint8)
        logits = model(x)
        self.assertEqual(logits.shape, (2, 4, 64, 64))
        loss = objective(logits, torch.randint(4, x.shape), torch.ones(4))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.encoder[0][0].weight.grad.abs().sum().item(), 0.0)
