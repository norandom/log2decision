"""Library of the science gate (task 2.1): data, splits, baseline, encoder, export, metrics.

Development only. The `l2d` tool is Rust and never runs this code.

Leakage rules kept here (the reviewer should check these first):
- texts are deduplicated before any split;
- every split is by URL path (the group key of the Rust CSIC adapter): all texts of a path
  are on one side;
- the encoder, its early stopping, the calibration sample of the quantizer, the neighbour
  store, the linear head and its penalty search see fitting-side texts only;
- held-out labels are read in exactly one place: `metrics`.
"""

from __future__ import annotations

import csv
import hashlib
import time
from dataclasses import dataclass

import numpy as np

if __package__:
    from .science_data import (
        BATCH, Dataset, FNV_BASIS, FNV_PRIME, INPUT_BYTES, OUTPUT_DIM, PAD_BYTE, TABLE_WIDTH,
        cv5_fold_of_group, file_sha256, fit_logreg, group_key, hashed_rows, held_out_groups,
        read_csic, split_routing, validation_groups,
    )
    from .science_scoring import group_hash_fold, knn_ratio, l2n, linear_head, metrics
else:
    from science_data import (
        BATCH, Dataset, FNV_BASIS, FNV_PRIME, INPUT_BYTES, OUTPUT_DIM, PAD_BYTE, TABLE_WIDTH,
        cv5_fold_of_group, file_sha256, fit_logreg, group_key, hashed_rows, held_out_groups,
        read_csic, split_routing, validation_groups,
    )
    from science_scoring import group_hash_fold, knn_ratio, l2n, linear_head, metrics


# --------------------------------------------------------------------------------------
# Encoder input
# --------------------------------------------------------------------------------------

def byte_ids(texts: list[str], routing: str) -> tuple[np.ndarray, np.ndarray]:
    """(ids [n, 256] uint8, truncated [n] bool). `keep`: the UTF-8 bytes of the text;
    `strip`: of the payload part only. The first 256 bytes, padded with byte 0."""
    ids = np.full((len(texts), INPUT_BYTES), PAD_BYTE, dtype=np.uint8)
    truncated = np.zeros(len(texts), dtype=bool)
    for row, text in enumerate(texts):
        part = text if routing == "keep" else split_routing(text)[1]
        raw = part.encode("utf-8")
        truncated[row] = len(raw) > INPUT_BYTES
        raw = raw[:INPUT_BYTES]
        ids[row, :len(raw)] = np.frombuffer(raw, dtype=np.uint8)
    return ids, truncated


def table_input(table: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The graph input `[n, 64, 1, 256]` float32: x[n, c, 0, t] = table[ids[n, t], c]."""
    return np.ascontiguousarray(table[ids].transpose(0, 2, 1)[:, :, None, :], dtype=np.float32)


# --------------------------------------------------------------------------------------
# Encoder (architecture v1 of the design, the shape of the NPU spike)
# --------------------------------------------------------------------------------------

def build_modules():
    import torch
    from torch import nn

    class Body(nn.Module):
        """The exported graph. Module names match the spike model (`f`, `head`)."""

        def __init__(self):
            super().__init__()
            plan = [(64, 128, 1), (128, 128, 2), (128, 256, 2), (256, 256, 2), (256, 256, 1)]
            self.f = nn.Sequential(*[
                nn.Sequential(nn.Conv2d(i, o, (1, 5), stride=(1, s), padding=(0, 2)), nn.ReLU())
                for i, o, s in plan])
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Linear(256, OUTPUT_DIM)

        def forward(self, x):
            return self.head(torch.flatten(self.pool(self.f(x)), 1))

    class Trainee(nn.Module):
        """Byte table + body + the training-only layers that are discarded at export."""

        def __init__(self, objective: str):
            super().__init__()
            self.objective = objective
            self.table = nn.Embedding(256, TABLE_WIDTH, padding_idx=PAD_BYTE)
            self.body = Body()
            self.classifier = nn.Linear(OUTPUT_DIM, 1)

        def embed(self, ids):
            x = self.table(ids)                               # [n, 256, 64]
            return self.body(x.transpose(1, 2).unsqueeze(2))  # [n, 64, 1, 256] -> [n, 128]

        def logits(self, e):
            if self.objective.startswith("bce-norm"):
                # The classifier sees what the tool stores: the L2-normalized vector.
                e = 16.0 * torch.nn.functional.normalize(e, dim=1)
            return self.classifier(e).squeeze(1)

    return Body, Trainee


def supcon_loss(e, y, temperature: float = 0.1):
    """Supervised contrastive loss on L2-normalized vectors (Khosla et al. 2020)."""
    import torch

    z = torch.nn.functional.normalize(e, dim=1)
    sim = z @ z.T / temperature
    eye = torch.eye(len(y), dtype=torch.bool)
    sim = sim.masked_fill(eye, float("-inf"))
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    positive = (y[:, None] == y[None, :]) & ~eye
    count = positive.sum(1)
    use = count > 0
    loss = -(log_prob.masked_fill(~positive, 0.0).sum(1)[use] / count[use])
    return loss.mean()


def train_encoder(ids_train, y_train, ids_val, y_val, *, objective: str, seed: int, epochs: int,
                  batch: int, lr: float, weight_decay: float, threads: int, keep_last: bool = False,
                  log=print):
    """Trains on the training part and returns the weights of the epoch with the highest
    ROC AUC on the validation part (both parts are fitting-side). The validation figure is
    the ROC AUC of the 11-nearest-neighbour ratio of the validation vectors over the
    training vectors: the use the tool makes of the vectors."""
    import torch
    from sklearn.metrics import roc_auc_score

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    _, Trainee = build_modules()
    model = Trainee(objective)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * ((len(ids_train) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    x = torch.from_numpy(ids_train.astype(np.int64))
    y = torch.from_numpy(y_train.astype(np.float32))
    xv = torch.from_numpy(ids_val.astype(np.int64))
    order = torch.Generator().manual_seed(seed)
    bce = torch.nn.BCEWithLogitsLoss()
    history, best = [], None
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        total, seen = 0.0, 0
        for index in torch.randperm(len(x), generator=order).split(batch):
            e = model.embed(x[index])
            loss = supcon_loss(e, y[index]) if objective == "supcon" else bce(model.logits(e), y[index])
            if objective == "bce-norm-unit":
                # Keep the length of the raw vector near 1, so that the 8-bit output range
                # is not set by a few long vectors (see the gate document).
                loss = loss + ((e.norm(dim=1) - 1.0) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(index)
            seen += len(index)
        model.eval()
        with torch.no_grad():
            ev = torch.cat([model.embed(part) for part in xv.split(512)])
            et = torch.cat([model.embed(part) for part in x.split(512)])
            score = knn_ratio(l2n(et.numpy()), y_train.astype(bool), l2n(ev.numpy()), 11)[0]
            head = None if objective == "supcon" else model.logits(ev).numpy()
        both = 0 < y_val.sum() < len(y_val)
        val_auc = float(roc_auc_score(y_val, score)) if both else float("nan")
        head_auc = float(roc_auc_score(y_val, head)) if both and head is not None else None
        norms = np.linalg.norm(et.numpy(), axis=1)
        history.append({"epoch": epoch, "train_loss": total / seen, "val_roc_auc": val_auc,
                        "val_roc_auc_training_classifier": head_auc,
                        "vector_norm_p01_p50_p99": [float(v) for v in np.percentile(norms, [1, 50, 99])],
                        "seconds": time.perf_counter() - started})
        log(f"    epoch {epoch}: loss {total / seen:.4f}  validation ROC AUC neighbours {val_auc:.4f}"
            f"  classifier {head_auc if head_auc is None else round(head_auc, 4)}  norms "
            f"{[round(v, 2) for v in history[-1]['vector_norm_p01_p50_p99']]}  {history[-1]['seconds']:.0f} s")
        if keep_last or best is None or val_auc > best[0]:
            best = (val_auc, epoch, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    model.eval()
    return model, {"history": history, "chosen_epoch": best[1], "chosen_val_roc_auc": best[0]}


def float_vectors(model, ids: np.ndarray) -> np.ndarray:
    import torch

    with torch.no_grad():
        parts = [model.embed(torch.from_numpy(p.astype(np.int64))).numpy()
                 for p in np.array_split(ids, max(1, len(ids) // 512))]
    return np.concatenate(parts)


# --------------------------------------------------------------------------------------
# ONNX export, 8-bit QDQ, inference through ONNX Runtime
# --------------------------------------------------------------------------------------

def export_float(model, path: str) -> None:
    """Static shapes of the spike: input `x` [32, 64, 1, 256] float32, output `e` [32, 128]."""
    import torch

    torch.onnx.export(model.body, torch.zeros(BATCH, TABLE_WIDTH, 1, INPUT_BYTES), path,
                      input_names=["x"], output_names=["e"], opset_version=17, dynamo=False,
                      do_constant_folding=True)


def quantize_qdq(float_path: str, int8_path: str, table: np.ndarray, calibration_ids: np.ndarray) -> None:
    """Static 8-bit QDQ with ONNX Runtime's quantizer: uint8 activations, int8 symmetric
    weights, per tensor, min/max calibration over `calibration_ids` (fitting side)."""
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)

    assert len(calibration_ids) % BATCH == 0

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = iter(np.split(calibration_ids, len(calibration_ids) // BATCH))

        def get_next(self):
            ids = next(self.batches, None)
            return None if ids is None else {"x": table_input(table, ids)}

    quantize_static(float_path, int8_path, Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=False, calibrate_method=CalibrationMethod.MinMax)


def onnx_vectors(path: str, table: np.ndarray, ids: np.ndarray, threads: int) -> np.ndarray:
    """Runs a static-batch model on the CPU provider; the last batch is padded with empty
    inputs and the padded outputs are dropped, as `EncoderSession` will do."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    session = ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])
    out = np.empty((len(ids), OUTPUT_DIM), dtype=np.float32)
    for start in range(0, len(ids), BATCH):
        chunk = ids[start:start + BATCH]
        n = len(chunk)
        if n < BATCH:
            chunk = np.concatenate([chunk, np.full((BATCH - n, INPUT_BYTES), PAD_BYTE, np.uint8)])
        out[start:start + n] = session.run(["e"], {"x": table_input(table, chunk)})[0][:n]
    return out
