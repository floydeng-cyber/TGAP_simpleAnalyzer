"""Step 3 (all runs): trains the U-Net on the labels that passed QC, every structure, pre- and post-etch.

Wafer config.HOLDOUT_WAFER is left out of training; its labels measure agreement on an unseen wafer, and
Hitachi's values on it stay an independent check of the whole chain. Each batch draws structures and the two
kinds evenly, so the structures with fewer clean labels weigh as much as the others. At most MAX_PER labels
of each structure and kind are loaded (spread over wafers), to bound the memory.

Training runs on the CPU (about 1 s per step): this torch build's MPS backend still fails on convolution
backward on macOS 14.

Writes ROOT_OUT/model/unet.pt and ROOT_OUT/model/train_log.csv.
"""

import csv
import time
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch
import torch.nn.functional as F

import config
from labels import label_path, read_qc
from unet import UNet, model_path, normalize

CROP = 192
BATCH = 8
BASE = 16
SEED = 0
MAX_PER = 240  # labels loaded per structure and kind, for training
VAL_PER = 12  # held-out labels per structure and kind, to measure agreement on


def load_set() -> dict:
    """{"train"|"val": {(structure, kind): [(img, mask), ...]}}"""
    rng = np.random.default_rng(SEED)
    groups: dict = {}
    for r in read_qc():
        if r["ok"] != "True":
            continue
        split = "val" if int(r["wafer"]) == config.HOLDOUT_WAFER else "train"
        groups.setdefault(split, {}).setdefault((r["structure"], r["kind"]), []).append(r)
    data = {"train": {}, "val": {}}
    for split, by in groups.items():
        cap = MAX_PER if split == "train" else VAL_PER
        for key, rows in by.items():
            pick = [rows[i] for i in sorted(rng.choice(len(rows), size=min(cap, len(rows)), replace=False))]
            data[split][key] = [
                (tifffile.imread(Path(r["folder"]) / f"{r['image']}.tif"),
                 cv2.imread(str(label_path(r["structure"], r["wafer"], r["kind"], r["image"])), cv2.IMREAD_GRAYSCALE) > 0)
                for r in pick]
    return data


def augment(img, mask, rng):
    """Random crop, rotation by 90 deg, flip, contrast/brightness and extra noise."""
    y, x = rng.integers(0, 512 - CROP + 1, size=2)
    img, mask = img[y:y + CROP, x:x + CROP], mask[y:y + CROP, x:x + CROP]
    k = rng.integers(4)
    img, mask = np.rot90(img, k), np.rot90(mask, k)
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    img = img.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
    img = img + rng.normal(0, rng.uniform(0, 8), img.shape)
    return np.ascontiguousarray(img, dtype=np.float32), np.ascontiguousarray(mask)


def loss_fn(logits, y):
    """Binary cross-entropy + Dice."""
    p = torch.sigmoid(logits)
    inter = (p * y).sum(dim=(1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1)
    return F.binary_cross_entropy_with_logits(logits, y) + dice.mean()


@torch.no_grad()
def evaluate(model, items) -> float:
    """Mean IoU with the labels on full 512x512 images."""
    model.eval()
    ious = []
    for img, m in items:
        p = (model(normalize(torch.from_numpy(img.astype(np.float32))[None, None]))[0, 0] > 0).numpy()
        ious.append((p & m).sum() / max((p | m).sum(), 1))
    model.train()
    return float(np.mean(ious)) if ious else float("nan")


def main(steps: int = 4000) -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(8)
    rng = np.random.default_rng(SEED)
    data = load_set()
    keys = sorted(data["train"])
    print("train: labels " + ", ".join(f"{s} {k} {len(data['train'][(s, k)])}" for s, k in keys), flush=True)
    model = UNet(base=BASE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps, pct_start=0.1)
    log = csv.writer(open(config.root_out(".work", "model", "train_log.csv"), "w", newline=""))
    vkeys = sorted(data["val"])
    log.writerow(["step", "loss", "seconds"] + [f"val_iou_{s}_{k}" for s, k in vkeys])
    t0, run = time.time(), 0.0
    for step in range(1, steps + 1):
        batch = []
        for _ in range(BATCH):
            items = data["train"][keys[rng.integers(len(keys))]]
            batch.append(items[rng.integers(len(items))])
        imgs, masks = zip(*(augment(img, m, rng) for img, m in batch))
        x = normalize(torch.from_numpy(np.stack(imgs))[:, None])
        y = torch.from_numpy(np.stack(masks).astype(np.float32))[:, None]
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 500 == 0 or step == steps:
            ious = [evaluate(model, data["val"][k]) for k in vkeys]
            log.writerow([step, f"{run:.4f}", f"{time.time() - t0:.0f}"] + [f"{v:.4f}" for v in ious])
            worst = min(zip(ious, vkeys)) if ious else (float("nan"), ("", ""))
            print(f"train: step {step}: loss {run:.4f}, held-out W{config.HOLDOUT_WAFER} IoU mean "
                  f"{np.nanmean(ious):.4f}, lowest {worst[0]:.4f} ({' '.join(worst[1])}) ({time.time() - t0:.0f} s)",
                  flush=True)
            torch.save({"state_dict": model.state_dict(), "base": BASE, "holdout_wafer": config.HOLDOUT_WAFER,
                        "step": step}, config.root_out(".work", "model", "unet.pt"))
    assert model_path() == config.ROOT_OUT / ".work" / "model" / "unet.pt"
