"""Library of the stability gate of the entropy-patch encoder (task 2.17).

Development only; the `l2d` tool is Rust and never runs this code. It keeps the layout of
task 2.16 (`hg.py`: a causal convolutional byte model whose next-byte entropy cuts a line
into patches; the byte features of a patch are averaged; a convolutional line model
turns the patches into one vector per line, the whole line read) and changes what 2.16
measured as unstable or flawed:

- The cut of a line is the 8-bit byte graph's (`int8_entropies`, the arithmetic of the
  Rust side, bit for bit): the float path pools its float byte features at the same
  cuts, so float, 8 bits and the NPU cut a line at the same bytes.
- The line graph has convolutions of stride 1 only and gives one output per patch
  position; the mean over the line's real patches is plain arithmetic after the graph
  (`masked_mean`), as the pooling of bytes into patches is before it. 2.16's line graph
  (strided convolutions and an average over all 128 positions, padding included) was
  not the same arithmetic on the NPU as in ONNX Runtime on the CPU.
- The objective (`masked`) is patch-level byte prediction: 30 % of a line's patches
  are blanked; from the unit line vector, an embedding of the patch position and one
  of the byte position inside the patch, a small training-only decoder predicts every
  byte (at most 32) of each blanked patch and of as many visible ones, cross-entropy
  over 256 byte values, no label. (A first version picked pooled patch features by
  InfoNCE among the batch's patches; it collapsed and was replaced, see
  `train_line_model`.) 2.16's contrastive loss stays as the control.
- Every dataset is streamed: the texts are memory-mapped bytes; byte features are never
  stored, only the pooled patch features, appended to a file as they are produced and
  read back memory-mapped by the batch maker. No checkpoint and no resume. Held whole,
  as stated and bounded needs: the vectors of a corpus (`float_vectors`,
  `onnx_vectors`, the evaluation; 25,608 x 128 float32, about 13 MB), the patch starts
  (`PatchBytes`, about 3 MB), and the baseline's sparse feature rows in `refs`.
- Seeds: numpy and torch are seeded per run, deterministic torch algorithms are asked
  for, no DataLoader workers exist, the thread count is fixed and recorded.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

import hg
import l2dsci

from hg17_corpus import (
    CSIC, Corpus, FEATURES, LINE_KERNEL, LINE_LAYERS, L_MAX, Labels, MAX_PATCH, MODELS,
    OUTPUT_DIM, PATCH_WIDTH, PROBES, P_MAX, ROOT, ROWS_BYTE, ROWS_PATCH, TABLE_WIDTH,
    lm_loss, path, read_json, seed_everything, train_byte_model, write_corpus, write_json,
)
from hg17_inference import (
    dequantize_scale, exp_table, fake_quant_entropies, float_entropies, int8_entropies,
    masked_mean, pool, session, starts_jump,
)


# --------------------------------------------------------------------------------------
# Patch features on disk: ragged, appended, read back memory-mapped
# --------------------------------------------------------------------------------------

class PatchWriter:
    def __init__(self, base: str):
        self.base = base
        self.handle = open(base + ".f32", "wb")
        self.counts = []

    def add(self, pooled: np.ndarray) -> None:
        self.handle.write(np.ascontiguousarray(pooled, dtype="<f4").tobytes())
        self.counts.append(len(pooled))

    def close(self) -> None:
        self.handle.close()
        np.array(self.counts, dtype="<i4").tofile(self.base + ".counts.i32")


class PatchBytes:
    """The bytes of each patch of a corpus, from the memory-mapped text bytes and the
    patch starts (`<name>-starts.i32`, ragged, with the patch counts)."""

    def __init__(self, corpus: Corpus, starts_path: str, counts: np.ndarray):
        self.corpus = corpus
        self.starts = np.fromfile(starts_path, dtype="<i4").astype(np.int64)
        self.counts = counts
        self.offsets = np.concatenate([[0], np.cumsum(counts)])

    def get(self, lines: np.ndarray, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`[q, MAX_PATCH]` uint8 bytes (zero after the patch) and `[q]` sizes (at most
        MAX_PATCH; the last patch of a line at the patch limit can hold more)."""
        content = np.zeros((len(lines), MAX_PATCH), dtype=np.uint8)
        sizes = np.zeros(len(lines), dtype=np.int64)
        for q, (line, slot) in enumerate(zip(lines, slots)):
            at = self.offsets[line] + slot
            start = self.starts[at]
            end = self.starts[at + 1] if slot + 1 < self.counts[line] else self.corpus.lens[line]
            n = int(min(end - start, MAX_PATCH))
            base = int(self.corpus.offsets[line] + start)
            content[q, :n] = self.corpus.bytes[base:base + n]
            sizes[q] = n
        return content, sizes


class Patches:
    """Pooled patch features of a corpus, `[total patches, 96]` memory-mapped."""

    def __init__(self, base: str):
        self.counts = np.fromfile(base + ".counts.i32", dtype="<i4").astype(np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.counts)])
        self.values = np.memmap(base + ".f32", dtype="<f4", mode="r", shape=(int(self.offsets[-1]), FEATURES))

    def batch(self, rows: np.ndarray, width: int | None = None) -> np.ndarray:
        """`[b, 96, 1, width]` float32, zero after a line's last patch."""
        width = width or max(1, int(self.counts[rows].max()))
        x = np.zeros((len(rows), FEATURES, 1, width), dtype=np.float32)
        for k, row in enumerate(rows):
            a, b = int(self.offsets[row]), int(self.offsets[row + 1])
            x[k, :, 0, :b - a] = self.values[a:b].T
        return x


# --------------------------------------------------------------------------------------
# The line model: stride 1, one output per patch position, the mean after the graph
# --------------------------------------------------------------------------------------

def build_line_model():
    import torch
    from torch import nn

    class LineNet(nn.Module):
        def __init__(self):
            super().__init__()
            layers, channels = [], FEATURES
            for _ in range(LINE_LAYERS):
                layers += [nn.Conv2d(channels, PATCH_WIDTH, (1, LINE_KERNEL), padding=(0, LINE_KERNEL // 2)), nn.ReLU()]
                channels = PATCH_WIDTH
            self.f = nn.Sequential(*layers)
            self.head = nn.Conv2d(PATCH_WIDTH, OUTPUT_DIM, 1)
            self.classifier = nn.Linear(OUTPUT_DIM, 1)       # training only (label term)

        def positions(self, x):
            """`[n, 96, rows, P]` -> `[n, 128, rows, P]`: what the exported graph gives."""
            return self.head(self.f(x))

        def forward(self, x, counts):
            """`x` `[b, 96, 1, P]`, `counts` `[b]` -> raw line vectors `[b, 128]`."""
            e = self.positions(x)[:, :, 0, :]
            mask = (torch.arange(e.shape[2])[None, :] < counts[:, None]).to(e.dtype)
            return (e * mask[:, None, :]).sum(2) / counts.clamp(min=1)[:, None].to(e.dtype)

    class Graph(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.f, self.head = net.f, net.head

        def forward(self, x):
            return self.head(self.f(x))

    return LineNet, Graph


def nt_xent(a, b, temperature: float):
    return hg.nt_xent(a, b, temperature)


def train_line_model(patches: Patches, labels: np.ndarray, rows_train: np.ndarray, *, seed: int, epochs: int,
                     batch: int, lr: float, weight_decay: float, temperature: float, mask_rate: float,
                     label_weight: float, objective: str, patch_bytes=None, log=print):
    """`masked`: each line is seen with `mask_rate` of its patches set to zero. From the
    unit line vector, a learned embedding of the patch position and one of the byte
    position inside the patch, a small decoder predicts every byte of a queried patch
    (cross-entropy over 256 byte values; `patch_bytes.get` gives the bytes). Queried are
    all masked patches (part `masked`: masked-patch prediction) and as many visible ones
    drawn at random (part `visible`: the vector must hold what the line says). The
    decoder is training-only. A first version predicted the pooled byte features of a
    patch by InfoNCE among the batch's patches; most patches (method, host, path) are
    the same in every line, the loss stayed near chance and the vectors collapsed to one
    direction (smoke run, `logs/smoke-line.log`), so the bytes are the target.
    `contrastive`: 2.16's NT-Xent between two masked views of a line (the control).
    Both add mean((|e| - 1)^2) on the raw vector. `label_weight` > 0 adds a binary
    cross-entropy (part `label`, reported separately)."""
    import torch
    from torch import nn

    LineNet, _ = build_line_model()
    torch.manual_seed(seed)
    model = LineNet()
    params = list(model.parameters())
    position_table = decoder = None
    if objective == "masked":
        position_table = nn.Embedding(P_MAX, 64)
        decoder = nn.ModuleDict({"patch": nn.Sequential(nn.Linear(OUTPUT_DIM + 64, 256), nn.ReLU(), nn.Linear(256, 256)),
                                 "byte_position": nn.Embedding(MAX_PATCH, 256),
                                 "out": nn.Linear(256, 256)})
        params += list(position_table.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    per_epoch = sum(1 for i in range(0, len(rows_train), batch) if len(rows_train[i:i + batch]) >= 8)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * per_epoch, pct_start=0.1)
    order = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    bce = nn.BCEWithLogitsLoss()

    def step_loss(rows):
        counts_np = patches.counts[rows]
        x = torch.from_numpy(patches.batch(rows))
        counts = torch.from_numpy(counts_np)
        width = x.shape[3]
        real = np.arange(width)[None, :] < counts_np[:, None]
        parts = {}
        if objective == "contrastive":
            raw = []
            for _ in range(2):
                keep = rng.random((len(rows), width)) >= mask_rate
                raw.append(model(x * torch.from_numpy(keep.astype(np.float32))[:, None, None, :], counts))
            e = torch.cat(raw)
            z = torch.nn.functional.normalize(e, dim=1)
            parts["objective"] = nt_xent(z[:len(rows)], z[len(rows):], temperature)
            y = np.concatenate([labels[rows], labels[rows]])
        else:
            keep = rng.random((len(rows), width)) >= mask_rate
            masked = ~keep & real
            visible = keep & real
            e = model(x * torch.from_numpy(keep.astype(np.float32))[:, None, None, :], counts)
            z = torch.nn.functional.normalize(e, dim=1)
            m_line, m_slot = np.nonzero(masked)
            v_line, v_slot = np.nonzero(visible)
            take = rng.permutation(len(v_line))[:max(len(m_line), 1)]
            v_line, v_slot = v_line[take], v_slot[take]
            line_np = np.concatenate([m_line, v_line])
            slot_np = np.concatenate([m_slot, v_slot])
            # The bytes of each queried patch (at most MAX_PATCH), predicted from the line
            # vector and the positions alone: patch-level byte prediction.
            content, sizes = patch_bytes.get(rows[line_np], slot_np)
            q_index, k_index = np.nonzero(np.arange(MAX_PATCH)[None, :] < sizes[:, None])
            hidden = decoder["patch"](torch.cat([z[torch.from_numpy(line_np)],
                                                 position_table(torch.from_numpy(slot_np))], dim=1))
            per_byte = torch.relu(hidden[torch.from_numpy(q_index)] + decoder["byte_position"](torch.from_numpy(k_index)))
            logits = decoder["out"](per_byte)
            loss_byte = torch.nn.functional.cross_entropy(
                logits, torch.from_numpy(content[q_index, k_index].astype(np.int64)), reduction="none")
            in_masked = torch.from_numpy(q_index < len(m_line))
            parts["masked"] = loss_byte[in_masked].mean() if bool(in_masked.any()) else loss_byte.sum() * 0
            parts["visible"] = loss_byte[~in_masked].mean()
            parts["objective"] = loss_byte.mean()
            y = labels[rows]
        parts["length"] = ((e.norm(dim=1) - 1.0) ** 2).mean()
        loss = parts["objective"] + parts["length"]
        if label_weight > 0:
            parts["label"] = bce(model.classifier(16.0 * z).squeeze(1), torch.from_numpy(y.astype(np.float32)))
            loss = loss + label_weight * parts["label"]
        return loss, parts

    history = []
    for epoch in range(1, epochs + 1):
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
        row = {"epoch": epoch, "train": {k: v / seen for k, v in sums.items()}, "seconds": time.perf_counter() - started}
        history.append(row)
        log(f"    epoch {epoch}: training {json.dumps({k: round(v, 4) for k, v in row['train'].items()})} {row['seconds']:.0f} s")
    model.eval()
    extra = {"decoder": decoder, "position_table": position_table}

    def held_loss(rows_held):
        """The objective on lines the model never saw (no label read): measured once."""
        sums, seen = {}, 0
        with torch.no_grad():
            for i in range(0, len(rows_held), batch):
                rows = rows_held[i:i + batch]
                if len(rows) < 8:
                    continue
                _, parts = step_loss(rows)
                for name, value in parts.items():
                    if name != "label":
                        sums[name] = sums.get(name, 0.0) + float(value) * len(rows)
                seen += len(rows)
        return {k: v / max(seen, 1) for k, v in sums.items()}

    return model, history, extra, held_loss


def float_vectors(model, patches: Patches, rows: np.ndarray, batch: int = 256) -> np.ndarray:
    """Raw float vectors, every line at the full width of `P_MAX` positions."""
    import torch

    out = np.zeros((len(rows), OUTPUT_DIM), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            x = torch.from_numpy(patches.batch(part, P_MAX))
            out[i:i + len(part)] = model(x, torch.from_numpy(patches.counts[part])).numpy()
    return out


def onnx_vectors(sess, patches: Patches, rows: np.ndarray) -> np.ndarray:
    """Raw 8-bit vectors: the exported line graph on images of `ROWS_PATCH` lines (lines in
    order, rows after the last line zero), then `masked_mean`."""
    rows_per_image = sess.get_inputs()[0].shape[2]
    out = np.zeros((len(rows), OUTPUT_DIM), dtype=np.float32)
    for i in range(0, len(rows), rows_per_image):
        part = rows[i:i + rows_per_image]
        x = patches.batch(part, P_MAX)
        image = np.zeros((1, FEATURES, rows_per_image, P_MAX), dtype=np.float32)
        image[0, :, :len(part), :] = x[:, :, 0, :].transpose(1, 0, 2)
        e = sess.run(None, {"x": image})[0][0, :, :len(part), :].transpose(1, 0, 2)   # [rows, 128, P]
        out[i:i + len(part)] = masked_mean(e, patches.counts[part])
    return out
