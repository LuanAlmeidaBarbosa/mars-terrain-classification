"""Reconstruct the paired AI4Mars evaluation from the archived counts."""

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from dataset import REVISION, SIZE, group
from model import SEED, confusion, metrics
from prepare_msl import SHARDS, split_for

BASE = Path(__file__).resolve().parents[1] / "results"
RUN = BASE / "unet"


def _rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _matrix(row):
    return np.array([[int(row[f"n{i}{j}"]) for j in range(4)] for i in range(4)])


class ComparisonTests(unittest.TestCase):
    """Check location assignments, checkpoint selection and frame-level agreement."""

    def test_development_and_selection(self):
        report = json.loads((RUN / "report.json").read_text())
        self.assertEqual(report["revision"], REVISION)
        self.assertEqual(report["seed"], SEED)
        self.assertEqual(report["batch_size"], 32)
        history = report["history"]
        self.assertEqual([h["epoch"] for h in history], [1, 2, 3, 4, 5])
        best = max(history, key=lambda h: h["validation_miou"])
        self.assertEqual(best["epoch"], report["best_epoch"])
        dev = _rows(RUN / "development.csv")
        held = {r["group"] for r in _rows(BASE / "evaluation.csv")}
        self.assertEqual({r["shard"] for r in dev}, set(SHARDS))
        self.assertEqual(len({r["frame"] for r in dev}), len(dev))
        for row in dev:
            token = group(row["frame"])
            self.assertNotIn(token, held)
            self.assertEqual(token, row["group"])
            self.assertEqual(split_for(token, held), row["split"])
        summary = report["development"]
        self.assertEqual(Counter(r["split"] for r in dev), summary["frames"])
        self.assertEqual(len(dev) + sum(summary["excluded"].values()), summary["rows"])

    def test_same_test_support_and_pooled_scores(self):
        paired = _rows(RUN / "evaluation.csv")
        reference = _rows(BASE / "evaluation.csv")
        self.assertEqual(len(paired), len(reference))
        pooled = np.zeros((4, 4), dtype=np.int64)
        for base, row in zip(reference, paired):
            for key in ("frame", "group", "pixels"):
                self.assertEqual(row[key], base[key])
            cm = _matrix(row)
            self.assertTrue((cm >= 0).all())
            np.testing.assert_array_equal(cm.sum(axis=1), _matrix(base).sum(axis=1))
            self.assertEqual(cm.trace(), int(row["correct"]))
            pooled += cm
        report = json.loads((RUN / "report.json").read_text())
        for key, value in metrics(pooled).items():
            np.testing.assert_allclose(report["model"][key], value, rtol=1e-12)
        for scene in report["scenes"]:
            name = scene["frame"]
            path = Path("scenes") / (name + ".bin")
            data = np.fromfile(RUN / path, np.uint8).reshape(SIZE, SIZE, 3)
            old = np.fromfile(BASE / path, np.uint8).reshape(SIZE, SIZE, 3)
            np.testing.assert_array_equal(data[:, :, 0], old[:, :, 0])
            self.assertLessEqual(data[:, :, 2].max(), 100)
            row = next(r for r in paired if r["frame"] == name)
            np.testing.assert_array_equal(confusion(data[:, :, 0], data[:, :, 1]), _matrix(row))
