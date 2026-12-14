"""Train the causal byte model and compute per-byte features and entropy."""

from __future__ import annotations

import time
import numpy as np

from hg_data import (
    FEATURES, FEATURE_LAYER, LM_KERNEL, LM_LAYERS, LOGIT_FLOOR, L_MAX, Lines,
    NORMALISER_WEIGHT, Split, TABLE_WIDTH,
)


# --------------------------------------------------------------------------------------
# The byte model: a causal convolutional next-byte model
# --------------------------------------------------------------------------------------

def build_byte_model():
    import torch
    from torch import nn

    class ByteLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Embedding(256, TABLE_WIDTH, padding_idx=0)
            self.convs = nn.ModuleList([
                nn.Conv2d(TABLE_WIDTH if i == 0 else FEATURES, FEATURES, (1, LM_KERNEL),
                          padding=(0, LM_KERNEL // 2)) for i in range(LM_LAYERS)])
            self.out = nn.Conv2d(FEATURES, 256, 1)
            mask = torch.zeros(1, 1, 1, LM_KERNEL)
            mask[..., :LM_KERNEL // 2 + 1] = 1.0          # taps t-4 .. t; none to the right
            self.register_buffer("mask", mask)

        def body(self, x):
            """x `[n, 64, rows, L]` -> (byte features, logits)."""
            feature = None
            for i, conv in enumerate(self.convs):
                x = torch.relu(torch.nn.functional.conv2d(
                    x, conv.weight * self.mask, conv.bias, padding=(0, LM_KERNEL // 2)))
                if i + 1 == FEATURE_LAYER:
                    feature = x
            return feature, self.out(x)

        def forward_ids(self, ids):
            """ids `[n, L]` int64 -> (features `[n, 96, L]`, raw logits `[n, 256, L]`)."""
            x = self.table(ids).transpose(1, 2).unsqueeze(2)
            feature, logits = self.body(x)
            return feature.squeeze(2), logits.squeeze(2)

        def outputs_ids(self, ids):
            """What the exported graph gives: (features, relu(logits + LOGIT_FLOOR))."""
            feature, logits = self.forward_ids(ids)
            return feature, torch.relu(logits + LOGIT_FLOOR)

    class ByteGraph(nn.Module):
        """The exported graph: plain convolutions with the masked weights written in."""

        def __init__(self, lm: ByteLM, with_logits: bool):
            super().__init__()
            self.with_logits = with_logits
            layers = LM_LAYERS if with_logits else FEATURE_LAYER
            self.convs = nn.ModuleList()
            for conv in list(lm.convs)[:layers]:
                plain = nn.Conv2d(conv.in_channels, conv.out_channels, (1, LM_KERNEL),
                                  padding=(0, LM_KERNEL // 2))
                plain.weight.data = (conv.weight * lm.mask).detach().clone()
                plain.bias.data = conv.bias.detach().clone()
                self.convs.append(plain)
            self.out = nn.Conv2d(FEATURES, 256, 1)
            self.out.weight.data = lm.out.weight.detach().clone()
            self.out.bias.data = lm.out.bias.detach().clone() + LOGIT_FLOOR

        def forward(self, x):
            feature = None
            for i, conv in enumerate(self.convs):
                x = torch.relu(conv(x))
                if i + 1 == FEATURE_LAYER:
                    feature = x
            if self.with_logits:
                return feature, torch.relu(self.out(x))
            return feature

    return ByteLM, ByteGraph


def length_batches(lens: np.ndarray, rows: np.ndarray, batch: int, rng: np.random.Generator):
    """Batches of rows with similar lengths, in random order."""
    order = rng.permutation(rows)
    batches = []
    for start in range(0, len(order), batch * 50):
        chunk = order[start:start + batch * 50]
        chunk = chunk[np.argsort(lens[chunk], kind="stable")]
        batches += [chunk[i:i + batch] for i in range(0, len(chunk), batch)]
    return [batches[i] for i in rng.permutation(len(batches))]


def lm_loss(model, lines: Lines, rows: np.ndarray):
    """(sum of the cross-entropy in nats, sum of the squared log-normaliser, positions) of
    predicting byte t+1 from the bytes up to t; after the last byte the model predicts
    byte 0 (the padding, as an end mark)."""
    import torch

    width = int(lines.lens[rows].max()) + 1
    width = min(width, L_MAX)
    ids = torch.from_numpy(lines.ids[rows, :width].astype(np.int64))
    _, logits = model.forward_ids(ids)
    target = torch.zeros_like(ids)
    target[:, :-1] = ids[:, 1:]
    lens = torch.from_numpy(lines.lens[rows])
    valid = torch.arange(width)[None, :] < lens[:, None]
    loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    normaliser = torch.logsumexp(logits, dim=1) ** 2
    return (loss * valid).sum(), (normaliser * valid).sum(), int(valid.sum())


def train_byte_model(split: Split, *, seed: int, epochs: int, batch: int, lr: float,
                     weight_decay: float, threads: int, log=print):
    import torch

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    ByteLM, _ = build_byte_model()
    model = ByteLM()
    lines = split.lines
    train_rows = np.flatnonzero(split.train & (lines.lens > 0))
    val_rows = np.flatnonzero(split.val)
    held_rows = np.flatnonzero(split.held)
    rng = np.random.default_rng(seed)
    steps = epochs * ((len(train_rows) + batch - 1) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)

    def bits(rows):
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for part in np.array_split(rows[np.argsort(lines.lens[rows])], max(1, len(rows) // 256)):
                s, _, n = lm_loss(model, lines, part)
                total += float(s)
                count += n
        return total / count / np.log(2)

    history = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for rows in length_batches(lines.lens, train_rows, batch, rng):
            s, z, n = lm_loss(model, lines, rows)
            # The second term keeps the logits near log-probabilities (self-normalisation).
            loss = (s + NORMALISER_WEIGHT * z) / n
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(s.detach())
            count += n
        row = {"epoch": epoch, "train_bits_per_byte": total / count / np.log(2),
               "validation_bits_per_byte": bits(val_rows),
               "held_out_bits_per_byte": bits(held_rows),
               "seconds": time.perf_counter() - started}
        history.append(row)
        log(f"    byte model epoch {epoch}: bits per byte training {row['train_bits_per_byte']:.3f}, "
            f"validation {row['validation_bits_per_byte']:.3f}, held-out endpoints "
            f"{row['held_out_bits_per_byte']:.3f}; {row['seconds']:.0f} s")
    model.eval()
    return model, history


def entropy_nats(logits: np.ndarray) -> np.ndarray:
    """`[n, 256]` logits -> `[n]` entropies of the softmax, natural log (as BLT's `entropy`),
    in float64."""
    z = logits.astype(np.float64)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    total = p.sum(axis=1)
    return np.log(total) - (p * z).sum(axis=1) / total


def float_byte_outputs(model, lines: Lines, log=print):
    """Byte features `[total bytes, 96]` float32 (rows of line i at offsets[i]:offsets[i+1])
    and the entropy per byte position `[total bytes]` float64, from the float model."""
    import torch

    feats = np.zeros((int(lines.offsets[-1]), FEATURES), dtype=np.float32)
    ent = np.zeros(int(lines.offsets[-1]), dtype=np.float64)
    order = np.argsort(lines.lens, kind="stable")
    with torch.no_grad():
        for part in np.array_split(order, max(1, len(order) // 128)):
            width = int(lines.lens[part].max())
            if width == 0:
                continue
            f, y = model.outputs_ids(torch.from_numpy(lines.ids[part, :width].astype(np.int64)))
            f, y = f.numpy(), y.numpy()
            for k, row in enumerate(part):
                n, at = int(lines.lens[row]), int(lines.offsets[row])
                feats[at:at + n] = f[k, :, :n].T
                ent[at:at + n] = entropy_nats(y[k, :, :n].T)
    return feats, ent
