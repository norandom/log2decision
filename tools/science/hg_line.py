"""Train the line encoder on patches or flat byte sequences."""

from __future__ import annotations

import json
import os
import time
import numpy as np

from hg_data import FEATURES, L_MAX, OUTPUT_DIM, PATCH_WIDTH, P_MAX, STRIDE


# --------------------------------------------------------------------------------------
# The patch model, and the flat control
# --------------------------------------------------------------------------------------

def build_patch_model():
    import torch
    from torch import nn

    class LineNet(nn.Module):
        """Convolutions along the patch axis (or, for the flat control, along the byte
        axis), one average over what is left, a 1 x 1 convolution to the vector."""

        def __init__(self, strides: tuple[int, ...], positions: int):
            super().__init__()
            layers, channels = [], FEATURES
            for stride in strides:
                layers += [nn.Conv2d(channels, PATCH_WIDTH, (1, 5), stride=(1, stride), padding=(0, 2)),
                           nn.ReLU()]
                channels = PATCH_WIDTH
                positions = (positions + 4 - 5) // stride + 1
            self.f = nn.Sequential(*layers)
            self.pool = nn.AvgPool2d((1, positions), stride=(1, positions))
            self.head = nn.Conv2d(PATCH_WIDTH, OUTPUT_DIM, 1)
            self.classifier = nn.Linear(OUTPUT_DIM, 1)   # training only (label variant)

        def forward(self, x):
            """`[n, 96, rows, positions]` -> `[n, 128, rows, 1]`."""
            return self.head(self.pool(self.f(x)))

    return LineNet


HIER_STRIDES = (1, 2, 2, 1)   # 128 patches -> 32 positions -> one average
FLAT_STRIDES = (2, 2, 2, 1)   # 1024 bytes -> 128 positions -> one average


def nt_xent(a, b, temperature: float):
    """The normalised-temperature cross-entropy of SimCLR: two views of a line are the
    positives, every other view in the batch a negative."""
    import torch

    z = torch.cat([a, b])
    sim = z @ z.T / temperature
    sim = sim.masked_fill(torch.eye(len(z), dtype=torch.bool), float("-inf"))
    n = len(a)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return torch.nn.functional.cross_entropy(sim, target)


def train_line_model(make_batch, counts, labels, rows_train, rows_val, *, flat: bool, seed: int,
                     epochs: int, batch: int, lr: float, weight_decay: float, temperature: float,
                     mask_rate: float, label_weight: float, objective: str, threads: int, log=print,
                     checkpoint: str | None = None, lengths: np.ndarray | None = None,
                     boundary_drop: float = 0.0):
    """`make_batch(rows)` gives `[b, 96, 1, positions]` float32 (patch features, or byte
    features for the flat control); `counts[row]` is the number of real positions.

    `contrastive`: two views of each line, each with a random `mask_rate` of its patches
    set to zero (flat control: of its 8-byte blocks); NT-Xent on the unit vectors.
    `masked`: one view with masked patches; the line vector, through a small decoder that
    also gets the position, must pick the pooled features of each masked patch among those
    of all masked patches of the batch (InfoNCE). The decoder is training-only.
    Both add mean((length - 1)^2) on the raw vector, as the published model, so that the
    8-bit output range is not set by a few long vectors. `label_weight` > 0 adds a
    binary cross-entropy on a classifier that reads 16 x the unit vector.

    `boundary_drop` > 0 (with `lengths`, the bytes of every patch): each view also
    loses that share of its patch boundaries at random; the two patches beside a dropped
    boundary become one, with the mean of their bytes (`merge_patches`). The vector is
    then trained to stay put when the cut of a line changes a little.

    With `checkpoint`, the state after every epoch is written to that file and a run that
    finds the file goes on from it (a run that was stopped by the host), with the random
    states restored, so that the result is that of an uninterrupted run."""
    import torch
    from torch import nn

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    LineNet = build_patch_model()
    positions = L_MAX if flat else P_MAX
    model = LineNet(FLAT_STRIDES if flat else HIER_STRIDES, positions)
    unit = STRIDE if flat else 1          # positions masked together
    slots = positions // unit
    decoder = None
    params = list(model.parameters())
    if objective == "masked":
        position_table = nn.Embedding(slots, 64)
        decoder = nn.Sequential(nn.Linear(OUTPUT_DIM + 64, 256), nn.ReLU(), nn.Linear(256, FEATURES))
        params += list(position_table.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps = epochs * ((len(rows_train) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    order = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    bce = nn.BCEWithLogitsLoss()

    def masks(rows):
        keep = rng.random((len(rows), slots)) >= mask_rate
        real = np.arange(slots)[None, :] < np.ceil(counts[rows] / unit)[:, None]
        return keep, real

    def expand(keep):
        m = torch.from_numpy(np.repeat(keep, unit, axis=1).astype(np.float32))
        return m[:, None, None, :]

    def step_loss(rows):
        batch_x = make_batch(rows)
        x = torch.from_numpy(batch_x)
        parts = {}
        if objective == "contrastive":
            raw = []
            for _ in range(2):
                keep, _ = masks(rows)
                view = x if boundary_drop <= 0 else torch.from_numpy(
                    merge_patches(batch_x, lengths[rows], rng, boundary_drop))
                raw.append(model(view * expand(keep)).flatten(1))
            e = torch.cat(raw)
            z = torch.nn.functional.normalize(e, dim=1)
            parts["objective"] = nt_xent(z[:len(rows)], z[len(rows):], temperature)
            y = np.concatenate([labels[rows], labels[rows]])
        else:
            keep, real = masks(rows)
            e = model(x * expand(keep)).flatten(1)
            z = torch.nn.functional.normalize(e, dim=1)
            line, slot = np.nonzero(~keep & real)
            if unit == 1:
                target = x[line, :, 0, slot]
            else:
                target = x.reshape(len(rows), FEATURES, slots, unit).mean(3)[line, :, slot]
            query = decoder(torch.cat([z[line], position_table(torch.from_numpy(slot))], dim=1))
            sim = torch.nn.functional.normalize(query, dim=1) @ torch.nn.functional.normalize(target, dim=1).T
            parts["objective"] = torch.nn.functional.cross_entropy(sim / temperature, torch.arange(len(line)))
            y = labels[rows]
        parts["length"] = ((e.norm(dim=1) - 1.0) ** 2).mean()
        loss = parts["objective"] + parts["length"]
        if label_weight > 0:
            parts["label"] = bce(model.classifier(16.0 * z).squeeze(1), torch.from_numpy(y.astype(np.float32)))
            loss = loss + label_weight * parts["label"]
        return loss, parts

    history = []
    extra = [m for m in (decoder, position_table if decoder is not None else None) if m is not None]
    if checkpoint and os.path.exists(checkpoint):
        state = torch.load(checkpoint, weights_only=False)
        model.load_state_dict(state["model"])
        for module, saved in zip(extra, state["extra"]):
            module.load_state_dict(saved)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        order.set_state(state["order"])
        rng.bit_generator.state = state["rng"]
        history = state["history"]
        log(f"    resumed after epoch {len(history)} from {checkpoint}")
    for epoch in range(len(history) + 1, epochs + 1):
        started = time.perf_counter()
        model.train()
        sums, seen = {}, 0
        for index in torch.randperm(len(rows_train), generator=order).split(batch):
            if len(index) < 8:
                continue
            rows = rows_train[index.numpy()]
            loss, parts = step_loss(rows)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            for name, value in parts.items():
                sums[name] = sums.get(name, 0.0) + float(value.detach()) * len(rows)
            seen += len(rows)
        model.eval()
        val_sums, val_seen = {}, 0
        with torch.no_grad():
            for rows in np.array_split(rows_val, max(1, len(rows_val) // batch)):
                _, parts = step_loss(rows)
                for name, value in parts.items():
                    val_sums[name] = val_sums.get(name, 0.0) + float(value) * len(rows)
                val_seen += len(rows)
        row = {"epoch": epoch, "train": {k: v / seen for k, v in sums.items()},
               "validation": {k: v / val_seen for k, v in val_sums.items()},
               "seconds": time.perf_counter() - started}
        history.append(row)
        log(f"    epoch {epoch}: training {json.dumps({k: round(v, 4) for k, v in row['train'].items()})} "
            f"validation {json.dumps({k: round(v, 4) for k, v in row['validation'].items()})} {row['seconds']:.0f} s")
        if checkpoint:
            torch.save({"model": model.state_dict(), "extra": [m.state_dict() for m in extra],
                        "opt": opt.state_dict(), "sched": sched.state_dict(), "order": order.get_state(),
                        "rng": rng.bit_generator.state, "history": history}, checkpoint + ".tmp")
            os.replace(checkpoint + ".tmp", checkpoint)
    model.eval()
    return model, history


def merge_patches(x: np.ndarray, lengths: np.ndarray, rng: np.random.Generator, rate: float) -> np.ndarray:
    """`x` `[b, C, 1, P]` patch features, `lengths` `[b, P]` bytes per patch (0 after the
    last). Drops each patch boundary with probability `rate`; patches that are no longer
    separated become one patch with the mean of their bytes."""
    out = np.zeros_like(x)
    for k in range(len(x)):
        n = int((lengths[k] > 0).sum())
        if n < 2:
            out[k] = x[k]
            continue
        keep = np.concatenate([[True], rng.random(n - 1) >= rate])
        starts = np.flatnonzero(keep)
        weight = lengths[k, :n].astype(np.float32)
        sums = np.add.reduceat(x[k, :, 0, :n] * weight, starts, axis=1)
        out[k, :, 0, :len(starts)] = sums / np.add.reduceat(weight, starts)
    return out


def line_vectors(model, make_batch, count: int) -> np.ndarray:
    """Raw (not normalised) vectors of rows 0..count from the float model."""
    import torch

    out = np.zeros((count, OUTPUT_DIM), dtype=np.float32)
    with torch.no_grad():
        for rows in np.array_split(np.arange(count), max(1, count // 256)):
            out[rows] = model(torch.from_numpy(make_batch(rows))).flatten(1).numpy()
    return out
