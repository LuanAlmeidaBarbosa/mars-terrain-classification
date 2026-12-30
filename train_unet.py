"""Train on the full MSL development set and compare with the frozen baseline."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torchvision

from dataset import REVISION, SIZE, decode, frame_id, frames, get_split, group, labels
from experiment import write_csv
from model import SEED, confusion, metrics
from prepare_msl import ROOT, SHARDS, prepare
from unet import UNet, objective


def development(cache, manifest, device):
    """Load cached pairs in manifest order and separate training from validation."""
    store = torch.empty((len(manifest), 2, SIZE, SIZE), dtype=torch.uint8, device=device)
    offset = 0
    for name in SHARDS:
        shard = np.load(cache / (Path(name).stem + f"-grid{SIZE}.npy"), allow_pickle=False)
        end = offset + len(shard)
        records = manifest[offset:end]
        if len(records) != len(shard) or any(
            r["shard"] != name or r["index"] != i for i, r in enumerate(records)
        ):
            raise ValueError("Frame order mismatch")
        store[offset:end].copy_(torch.from_numpy(shard))
        offset = end
    if offset != len(manifest):
        raise ValueError("Incomplete development data")
    training = torch.tensor([r["split"] == "train" for r in manifest], device=device)
    return store[training], store[~training]


def transform(batch):
    """Augment training pairs while keeping brightness jitter off label masks."""
    # Apply the same horizontal flip to the image and the target.
    flip = torch.rand(len(batch), 1, 1, 1, device=batch.device) < 0.5
    data = torch.where(flip, batch.flip(-1), batch)
    jitter = torch.rand(len(batch), 1, 1, device=batch.device) * 0.2 + 0.9
    return (data[:, 0].float() * jitter).clamp(0, 255), data[:, 1].long()


@torch.no_grad()
def validation(model, data, batch_size):
    """Aggregate confusion counts without updating batch normalization statistics."""
    model.eval()
    total = np.zeros((4, 4), np.int64)
    for batch in data.split(batch_size):
        with torch.autocast("cuda", enabled=batch.is_cuda):
            pred = model(batch[:, 0]).argmax(1)
        total += confusion(batch[:, 1].cpu().numpy(), pred.byte().cpu().numpy())
    return metrics(total)


def fit(model, train, val, cache, epochs, batch_size):
    """Optimize the network and restore the best validation checkpoint.

    Class weights use training pixels only. The cap limits the influence of
    a few rare labels. Ties in validation mean IoU favor the earlier epoch.
    """
    counts = np.zeros(4, np.int64)
    for batch in train.split(256):
        counts += np.bincount(batch[:, 1].cpu().numpy().ravel(), minlength=256)[:4]
    if min(counts) <= 0:
        raise ValueError("Expected all four classes in the training split")
    w = torch.tensor(
        np.minimum(np.sqrt(counts.max() / counts), 4), dtype=torch.float32, device=train.device
    )
    opt = torch.optim.AdamW(
        [
            dict(params=model.encoder.parameters(), lr=1e-4),
            dict(params=model.decoder.parameters(), lr=1e-3),
            dict(params=model.out.parameters(), lr=1e-3),
        ],
        weight_decay=1e-4,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=train.is_cuda)
    history, best = [], -1
    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        order = torch.randperm(len(train), device=train.device)
        running = torch.zeros((), device=train.device)
        for step, idx in enumerate(order.split(batch_size), 1):
            x, y = transform(train[idx])
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=train.is_cuda):
                logits = model(x)
            loss = objective(logits, y, w)
            running += loss.detach() * len(idx)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if step % 100 == 0:
                print(f"Epoch {epoch}, batch {step}, loss {float(loss.detach()):.4f}", flush=True)
        schedule.step()
        value = validation(model, val, batch_size)
        avg = float(running) / len(train)
        if not np.isfinite(avg):
            raise ValueError("Non-finite training loss")
        entry = dict(
            epoch=epoch,
            loss=avg,
            seconds=round(time.perf_counter() - started, 2),
            validation_miou=value["miou"],
            validation_rock_iou=value["iou"][3],
        )
        print(entry, flush=True)
        history.append(entry)
        if value["miou"] > best:
            best = value["miou"]
            torch.save(dict(epoch=epoch, weights=model.state_dict()), cache / "best.pt")
    chosen = torch.load(cache / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(chosen["weights"])
    return dict(
        history=history, best_epoch=chosen["epoch"], counts=counts.tolist(), weights=w.tolist()
    )


@torch.no_grad()
def evaluate(model, table, device, out):
    """Use the same pixels and example IDs as the published Extra Trees run."""
    model.eval()
    baseline = json.loads((ROOT / "results/report.json").read_text())
    wanted = {r["frame"]: r["classes"] for r in baseline["scenes"]}
    with (ROOT / "results/evaluation.csv").open() as f:
        expected = {r["frame"]: r for r in csv.DictReader(f)}
    total = np.zeros((4, 4), np.int64)
    rows, examples = [], []
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    for row in frames(table):
        name = frame_id(row)
        ref = expected.pop(name)
        y = labels(row)
        x = torch.tensor(decode(row["image"]), device=device)[None]
        prob = model(x).float().softmax(1)[0]
        confidence, cls = prob.max(0)
        pred = cls.byte().cpu().numpy()
        pred[y == 255] = 255
        cm = confusion(y, pred)
        support = [sum(int(ref[f"n{i}{j}"]) for j in range(4)) for i in range(4)]
        if cm.sum(axis=1).tolist() != support:
            raise RuntimeError(f"Reference labels changed for {name}")
        total += cm
        record = dict(frame=name, group=group(name), pixels=int(cm.sum()), correct=int(cm.trace()))
        rows.append({**record, **{f"n{i}{j}": int(cm[i, j]) for i in range(4) for j in range(4)}})
        if name in wanted:
            source = ROOT / "results/scenes" / (name + ".bin")
            old = np.fromfile(source, np.uint8).reshape(SIZE, SIZE, 3)
            np.testing.assert_array_equal(old[:, :, 0], y)
            score = np.rint(100 * confidence.cpu().numpy()).astype(np.uint8)
            score[y == 255] = 0
            np.stack((y, pred, score), axis=2).tofile(out / "scenes" / (name + ".bin"))
            examples.append(dict(**record, classes=wanted[name]))
    if expected or len(examples) != len(wanted):
        raise ValueError("Incomplete evaluation")
    write_csv(out / "evaluation.csv", rows)
    return dict(
        model=metrics(total),
        scenes=examples,
        test_frames=len(rows),
        grid=SIZE,
        classes=baseline["classes"],
        colors=baseline["colors"],
    )


def run(cache, out, epochs, batch_size):
    """Train on a CUDA device and export a paired evaluation into a new folder."""
    if not torch.cuda.is_available():
        raise RuntimeError("Select a free CUDA GPU before starting this experiment.")
    if out.exists():
        raise FileExistsError(f"Choose a fresh output folder: {out}")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda")
    gpu = torch.cuda.get_device_name()
    print("GPU", gpu, flush=True)
    prepare(cache)
    data = json.loads((cache / "development.json").read_text())
    train, val = development(cache, data["manifest"], device)
    model = UNet().to(device=device, memory_format=torch.channels_last)
    log = fit(model, train, val, cache, epochs, batch_size)
    out.mkdir(parents=True)
    write_csv(out / "development.csv", data["manifest"])
    results = evaluate(model, get_split(cache, "test"), device, out)
    report = dict(
        **results,
        **log,
        development=data["summary"],
        batch_size=batch_size,
        seed=SEED,
        revision=REVISION,
        gpu=gpu,
        python=platform.python_version(),
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        checkpoint_sha256=hashlib.sha256((cache / "best.pt").read_bytes()).hexdigest(),
    )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    shutil.make_archive(str(out), "zip", out)
    print(json.dumps(report["model"], indent=2))
    print(f"Results in {out}.zip and weights in {cache}/best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("unet-run"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epoch count and batch size must be positive.")
    run(args.cache, args.output, args.epochs, args.batch_size)
