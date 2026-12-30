"""Verify the published experiment without downloading the training data."""

import csv
import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from dataset import CLASSES, SIZE, group
from model import confusion, features, metrics

ROOT = Path(__file__).resolve().parents[1] / "results"
REPORT = json.loads((ROOT / "report.json").read_text(encoding="utf-8"))


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


TRAIN, TEST = rows("training.csv"), rows("evaluation.csv")


def matrix(row):
    return np.array([[int(row[f"n{i}{j}"]) for j in range(4)] for i in range(4)])


class TerrainTests(unittest.TestCase):
    def test_constant_image(self):
        x = features(np.full((40, 40), 50, dtype=np.uint8))
        self.assertEqual(x.shape, (40, 40, 16))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue((x[:, :, 1:3] == 0).all())
        np.testing.assert_allclose(x[:, 0, 3], np.linspace(0, 1, 40))

    def test_ignore_and_orientation(self):
        cm = confusion(np.array([0, 0, 1, 255]), np.array([0, 1, 1, 0]))
        self.assertEqual(cm.sum(), 3)
        self.assertEqual(cm[0, 1], 1)
        self.assertEqual(cm[1, 0], 0)
        self.assertEqual(metrics(cm)["miou"], 0.5)
        self.assertAlmostEqual(metrics(cm)["accuracy"], 2 / 3)

    def test_invalid_evaluation_inputs(self):
        with self.assertRaises(ValueError):
            confusion(np.array([0, 1]), np.array([0]))
        with self.assertRaises(ValueError):
            confusion(np.array([0, 1]), np.array([4, 1]))
        with self.assertRaises(ValueError):
            metrics(np.zeros((4, 4), dtype=int))
        with self.assertRaises(ValueError):
            group("not-a-camera-product")

    def test_split(self):
        for name, records in [("train", TRAIN), ("test", TEST)]:
            self.assertEqual(len(records), REPORT[name + "_frames"])
            self.assertEqual(len({r["frame"] for r in records}), len(records))
            self.assertEqual(len({r["group"] for r in records}), REPORT[name + "_groups"])
            self.assertTrue(all(group(r["frame"]) == r["group"] for r in records))
        self.assertFalse({r["group"] for r in TRAIN} & {r["group"] for r in TEST})
        counts = [int(r["sampled"]) for r in TRAIN]
        self.assertTrue(all(0 < n <= 256 for n in counts))
        self.assertEqual(sum(counts), sum(REPORT["sample_counts"]))

    def test_pooling_and_baseline(self):
        total = np.zeros((4, 4), dtype=np.int64)
        for row in TEST:
            cm = matrix(row)
            self.assertEqual(int(row["pixels"]), cm.sum())
            self.assertEqual(int(row["correct"]), cm.trace())
            total += cm
        self.assertEqual(sum(int(r["pixels"]) > 0 for r in TEST), REPORT["nonempty_frames"])
        majority = np.argmax(REPORT["sample_counts"])
        self.assertEqual(majority, REPORT["majority"])
        base = np.zeros_like(total)
        base[:, majority] = total.sum(axis=1)
        for key, cm in [("model", total), ("baseline", base)]:
            result = REPORT[key]
            self.assertEqual(result["confusion"], cm.tolist())
            self.assertEqual(result["pixels"], cm.sum())
            self.assertAlmostEqual(result["accuracy"], cm.trace() / cm.sum())
            iou = [cm[i, i] / (cm[i].sum() + cm[:, i].sum() - cm[i, i]) for i in range(4)]
            np.testing.assert_allclose(result["iou"], iou)
            self.assertAlmostEqual(result["miou"], sum(iou) / 4)

    def test_exported_scenes(self):
        self.assertEqual(REPORT["classes"], list(CLASSES))
        self.assertEqual(SIZE, REPORT["grid"])
        index = {r["frame"]: r for r in TEST}
        scenes = REPORT["scenes"]
        self.assertEqual(len({group(s["frame"]) for s in scenes}), len(scenes))
        self.assertEqual(len({tuple(s["classes"]) for s in scenes}), len(scenes))
        for scene in scenes:
            name = scene["frame"]
            path = ROOT / "scenes" / name
            data = np.fromfile(path.with_suffix(".bin"), np.uint8).reshape(SIZE, SIZE, 3)
            truth, pred, score = data.transpose(2, 0, 1)
            self.assertTrue(np.isin(data[:, :, :2], [0, 1, 2, 3, 255]).all())
            np.testing.assert_array_equal(truth == 255, pred == 255)
            self.assertTrue((score <= 100).all() and (score[truth == 255] == 0).all())
            cm = confusion(truth, pred)
            np.testing.assert_array_equal(cm, matrix(index[name]))
            self.assertEqual(scene["pixels"], cm.sum())
            self.assertEqual(scene["correct"], cm.trace())
            for suffix, width in [(".jpg", 512), ("-compare.jpg", 1536)]:
                with Image.open(str(path) + suffix) as image:
                    self.assertEqual(image.size, (width, 512))
                    image.verify()
