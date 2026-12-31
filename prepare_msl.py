"""Prepare the entire AI4Mars MSL mirror for a grouped train/validation split."""

import argparse
import csv
import hashlib
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from dataset import BASE, FILES, SIZE, decode, frame_id, frames, get_split, group, labels

ROOT = Path(__file__).resolve().parent
SHARDS = json.loads((ROOT / "msl-shards.json").read_text())
assert len(SHARDS) == 13 and SHARDS[FILES["train"][0]] == FILES["train"][1]


def fetch(cache, name):
    """Download one training shard and verify the pinned digest before use."""
    path = cache / name
    if name == FILES["train"][0] and (cache / "train.parquet").exists():
        path = cache / "train.parquet"
    source = path if path.exists() else path.with_suffix(".part")
    if source != path:
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "4",
                "--connect-timeout",
                "30",
                BASE + name,
                "-o",
                str(source),
            ],
            check=True,
        )
    digest = hashlib.sha256()
    with source.open("rb") as file:
        for chunk in iter(lambda: file.read(1024**2), b""):
            digest.update(chunk)
    if digest.hexdigest() != SHARDS[name]:
        raise ValueError(f"Invalid SHA-256 for {name}")
    if source != path:
        source.replace(path)
    return path


def split_for(token, held_out):
    """Keep every view of a location together across runs and file orderings."""
    if token in held_out:
        return "test_location"
    bucket = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % 10
    return "validation" if bucket == 0 else "train"


def prepare_one(cache, name, held_out):
    """Cache paired images and masks as an N × 2 × H × W uint8 array.

    The sidecar preserves source IDs, exclusions, and the test-location set.
    A cache hit requires the same input digest, grid size, and test groups.
    """
    stem = cache / (Path(name).stem + "-grid" + str(SIZE))
    meta = stem.with_suffix(".json")
    grid = stem.with_suffix(".npy")
    if meta.exists() and grid.exists():
        saved = json.loads(meta.read_text())
        if saved["source"] == SHARDS[name] and saved["held_out"] == sorted(held_out):
            print("Reusing", name, flush=True)
            return saved
    table = pq.ParquetFile(fetch(cache, name))
    counts = Counter()
    names = []
    pixels = []
    for row in frames(table):
        frame = frame_id(row)
        # Unlabeled sidecar files in the mirror have no camera location.
        # A malformed ID on an annotated image still requires investigation.
        try:
            token = group(frame)
        except ValueError:
            if row["has_labels"]:
                raise
            counts["missing_location"] += 1
            continue
        if token in held_out:
            counts["test_location"] += 1
        elif not row["has_labels"] or not row["has_masks"]:
            counts["missing_annotations"] += 1
        else:
            mask = labels(row)
            if not (mask < 4).any():
                counts["empty"] += 1
                continue
            names.append(frame)
            pixels.append(np.stack([decode(row["image"]), mask]))
    assert sum(counts.values()) + len(names) == table.metadata.num_rows
    info = dict(source=SHARDS[name], held_out=sorted(held_out), frames=names, excluded=dict(counts))
    np.save(grid, np.stack(pixels), allow_pickle=False)
    meta.write_text(json.dumps(info))
    print(name, len(names), "eligible frames", dict(counts), flush=True)
    return info


def prepare(cache, workers=2):
    """Build a development manifest after verifying the frozen test frame IDs."""
    cache.mkdir(exist_ok=True, parents=True)
    test = get_split(cache, "test")
    test_ids = [frame_id(r) for r in test.read(columns=["image.path"]).to_pylist()]
    with (ROOT / "results/evaluation.csv").open() as stream:
        reference = [r["frame"] for r in csv.DictReader(stream)]
    if test_ids != reference:
        raise ValueError("Expert split differs from the published baseline")
    held_out = set(map(group, test_ids))
    with ThreadPoolExecutor(workers) as pool:
        shards = list(pool.map(lambda name: prepare_one(cache, name, held_out), SHARDS))
    excluded = Counter()
    manifest = []
    seen = set()
    for shard, info in zip(SHARDS, shards):
        excluded.update(info["excluded"])
        for i, frame in enumerate(info["frames"]):
            if frame in seen:
                raise ValueError("Duplicate frame " + frame)
            seen.add(frame)
            token = group(frame)
            side = split_for(token, held_out)
            if side == "test_location":
                raise ValueError("Test location in development data")
            manifest.append(dict(frame=frame, group=token, split=side, shard=shard, index=i))
    summary = dict(
        rows=len(manifest) + sum(excluded.values()),
        excluded=dict(excluded),
        frames=dict(Counter(r["split"] for r in manifest)),
        test_frames=len(test_ids),
    )
    (cache / "development.json").write_text(json.dumps(dict(summary=summary, manifest=manifest)))
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    prepare(args.cache, args.workers)
