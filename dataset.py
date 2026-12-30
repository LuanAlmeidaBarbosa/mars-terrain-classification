"""Read pinned AI4Mars MSL shards without executing external dataset code."""
import hashlib
from io import BytesIO
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pyarrow.parquet as pq

REVISION = "93dbb79de6cd234799750b6129fbfb3b197582fa"
BASE = f"https://huggingface.co/datasets/hassanjbara/AI4MARS/resolve/{REVISION}/data/"
FILES = {
    "train": ("train-00000-of-00013.parquet", "2baa35ba40b6aff72de170a4a8c13e259d4d22108e496abf120809601a478796"),
    "test": ("test_min2-00000-of-00001.parquet", "b6f6edcf6f624e37226d12d8747b46556706f20e2a94d959ac73229d722ac7b2"),
}
SIZE = 192
CLASSES = ("Soil", "Bedrock", "Sand", "Big rock")


def get_split(cache, split):
    name, digest = FILES[split]
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (split + ".parquet")
    source = path if path.exists() else path.with_suffix(".part")
    if source != path:
        subprocess.run(["curl", "-fL", "--retry", "3", BASE + name, "-o", str(source)], check=True)
    sha = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1048576), b""):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError(f"Unexpected file digest for {source}")
    if source != path:
        source.replace(path)
    return pq.ParquetFile(path)


def frame_id(row):
    return Path(row["image"]["path"]).stem


def group(frame):
    # Keep every camera view sharing this location token on the same side.
    token = frame.split("EDR_")[1][:8]
    if len(token) != 8:
        raise ValueError(frame)
    return token


def frames(table):
    for batch in table.iter_batches(batch_size=16):
        yield from batch.to_pylist()


def decode(item, size=SIZE, mask=False):
    with Image.open(BytesIO(item["bytes"])) as im:
        if im.size != (1024, 1024):
            raise ValueError(f"Unexpected input geometry: {item['path']}")
        method = Image.Resampling.NEAREST if mask else Image.Resampling.BOX
        return np.asarray(im.convert("L").resize((size, size), method))


def labels(row):
    name = frame_id(row)
    if Path(row["label_mask"]["path"]).stem.removesuffix("_merged") != name:
        raise ValueError(f"Image and mask mismatch: {name}")
    y = decode(row["label_mask"], mask=True).copy()
    if not np.isin(y, [0, 1, 2, 3, 255]).all():
        raise ValueError("Unknown class")
    for key in ("rover_mask", "range_mask"):
        y[decode(row[key], mask=True) != 0] = 255
    return y
