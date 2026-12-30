"""Train a terrain classifier and export the evaluation and web examples."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from dataset import CLASSES, SIZE, decode, frame_id, frames, get_split, group, labels
from model import SEED, confusion, features, fit, metrics

PALETTE = ["#de9056", "#60b4ed", "#ffe174", "#cb99ff"]


def write_csv(path, rows):
    """Write records in insertion order with platform-independent line endings."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def training(table, held_out):
    """Draw at most 256 distinct labeled pixels per eligible frame.

    The location filter runs before annotation checks so exclusion counts
    are mutually exclusive. Return features, labels, a manifest, and counts.
    """
    rng = np.random.default_rng(SEED)
    counts = Counter()
    xs, ys, manifest = [], [], []
    for row in frames(table):
        name = frame_id(row)
        if group(name) in held_out:
            counts["held_out_group"] += 1
            continue
        if not row["has_labels"] or not row["has_masks"]:
            counts["missing_annotations"] += 1
            continue
        target = labels(row)
        valid = np.flatnonzero(target.ravel() < 4)
        if not valid.size:
            counts["empty"] += 1
            continue
        idx = rng.choice(valid, min(len(valid), 256), replace=False)
        x = features(decode(row["image"]))
        xs.append(x.reshape(-1, x.shape[-1])[idx])
        ys.append(target.ravel()[idx])
        manifest.append(dict(frame=name, group=group(name), sampled=len(idx)))
    return np.vstack(xs), np.concatenate(ys), manifest, dict(counts)


def example(folder, row, truth, pred, score):
    """Export a camera preview, a comparison strip, and a packed browser grid.

    Each cell stores three bytes in row-major order: reference class,
    predicted class, and rounded score in percent. Ignored cells use 255, 255, 0.
    """
    name = frame_id(row)
    image = decode(row["image"], 512)
    Image.fromarray(image).save(folder / (name + ".jpg"), quality=93)
    packed = np.stack([truth, pred, np.rint(score * 100).astype(np.uint8)], axis=-1)
    (folder / (name + ".bin")).write_bytes(packed.tobytes())
    colors = np.array([list(bytes.fromhex(c[1:])) for c in PALETTE])
    gray = np.repeat(image[:, :, None], 3, axis=2)
    panels = [gray]
    for channel in [truth, pred]:
        mask = np.asarray(Image.fromarray(channel).resize((512, 512), Image.Resampling.NEAREST))
        painted = gray.copy()
        valid = mask < 4
        painted[valid] = np.rint(0.35 * gray[valid] + 0.65 * colors[mask[valid]])
        panels.append(painted)
    Image.fromarray(np.concatenate(panels, axis=1)).save(
        folder / (name + "-compare.jpg"), quality=90
    )


def run(cache, out):
    """Fit Extra Trees once, then pool the test counts and export selected scenes."""
    out.mkdir(exist_ok=True, parents=True)
    folder = out / "scenes"
    folder.mkdir(exist_ok=True)
    test = get_split(cache, "test")
    test_groups = {group(frame_id(r)) for r in test.read(columns=["image.path"]).to_pylist()}
    train = get_split(cache, "train")
    x, y, manifest, excluded = training(train, test_groups)
    print("Training:", x.shape, np.bincount(y), excluded, flush=True)
    train_groups = {r["group"] for r in manifest}
    assert not train_groups & test_groups
    write_csv(out / "training.csv", manifest)
    classifier = fit(x, y)
    total = np.zeros((4, 4), dtype=np.int64)
    rows, scenes = [], []
    # Select examples by annotation coverage in file order, independent of model scores.
    selected = set()
    for row in frames(test):
        name = frame_id(row)
        truth = labels(row)
        valid = truth < 4
        pred = np.full(truth.shape, 255, dtype=np.uint8)
        score = np.zeros_like(truth, dtype=float)
        if valid.any():
            prob = classifier.predict_proba(features(decode(row["image"]))[valid])
            pred[valid] = prob.argmax(axis=1)
            score[valid] = prob.max(axis=1)
        cm = confusion(truth, pred)
        total += cm
        record = dict(frame=name, group=group(name), pixels=int(cm.sum()), correct=int(cm.trace()))
        record.update({f"n{i}{j}": int(cm[i, j]) for i in range(4) for j in range(4)})
        rows.append(record)
        if valid.mean() >= 0.35 and group(name) not in selected:
            present = tuple(np.flatnonzero(cm.sum(axis=1) >= 0.035 * truth.size).tolist())
            if (
                len(present) >= 2
                and present not in [s["classes"] for s in scenes]
                and len(scenes) < 6
            ):
                scenes.append(
                    dict(frame=name, classes=present, pixels=int(cm.sum()), correct=int(cm.trace()))
                )
                selected.add(group(name))
                example(folder, row, truth, pred, score)
        if len(rows) % 80 == 0:
            print("Test frames:", len(rows), flush=True)
    majority = int(np.bincount(y).argmax())
    naive = np.zeros_like(total)
    naive[:, majority] = total.sum(axis=1)
    report = dict(
        classes=CLASSES,
        colors=PALETTE,
        grid=SIZE,
        train_frames=len(manifest),
        train_groups=len(train_groups),
        excluded=excluded,
        sample_counts=np.bincount(y).tolist(),
        test_frames=len(rows),
        nonempty_frames=sum(r["pixels"] > 0 for r in rows),
        test_groups=len(test_groups),
        model=metrics(total),
        baseline=metrics(naive),
        majority=majority,
        scenes=scenes,
    )
    write_csv(out / "evaluation.csv", rows)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Accuracy and mIoU:", report["model"]["accuracy"], report["model"]["miou"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.cache, args.output)
