"""Library of the hierarchical encoder gate (task 2.16): bytes, then patches, then one
vector per log line.

Development only. The `l2d` tool is Rust and never runs this code. It reuses the data
loading, the split and the scoring of the science gate (`l2dsci.py`).

The layout, as two fixed-shape graphs with plain arithmetic between them:

1. byte graph: the byte table's rows of a line as one row of an image
   `[1, 64, rows, 1024]`; causal convolutions (a kernel `[1, 9]` whose taps to the right
   of the centre are zero) give byte features `h` `[1, 96, rows, 1024]` and next-byte
   logits `y` `[1, 256, rows, 1024]` (as relu(logit + 12), see `LOGIT_FLOOR`). `y[t]`
   predicts byte `t + 1`; its entropy is what the entropy patcher reads.
2. between the graphs: the patcher cuts the line into at most 128 patches; the byte
   features of a patch are averaged (`pool`).
3. patch graph: `[1, 96, rows, 128]` patch features to `[1, 128, rows, 1]`, L2-normalised
   outside the graph.

Leakage rules: the byte model and every patch model see the training part of the fitting
side only (no held-out endpoint, no validation path); the label is read only by the
variant that says so, and by the scorers of `triage`, which hold fitting-side labels only.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

import l2dsci

from hg_data import (
    AIT_ENTRIES, AIT_LINES_PER_ENTRY, AIT_ZIP, CSIC, DELIMITERS, FEATURES, FEATURE_LAYER,
    LM_KERNEL, LM_LAYERS, LOGIT_FLOOR, L_MAX, Lines, MAX_PATCH, NORMALISER_WEIGHT,
    OUTPUT_DIM, PATCH_WIDTH, PROBES, P_MAX, ROOT, ROWS_BYTE, ROWS_PATCH, STRIDE, Split,
    TABLE_WIDTH, ait_sample, path, read_probes,
)
from hg_byte import (
    build_byte_model, entropy_nats, float_byte_outputs, length_batches, lm_loss,
    train_byte_model,
)
from hg_patch import (
    IS_DELIMITER, all_starts, calibrate_threshold, finish_starts, pool, pooled,
    starts_delimiter, starts_entropy, starts_fixed,
)
from hg_line import (
    FLAT_STRIDES, HIER_STRIDES, build_patch_model, line_vectors, merge_patches, nt_xent,
    train_line_model,
)


# --------------------------------------------------------------------------------------
# ONNX: export in the image layout, 8-bit QDQ, runs through ONNX Runtime on the CPU
# (the Python 8-bit reference the NPU vectors are compared with)
# --------------------------------------------------------------------------------------

def export_onnx(module, shape: tuple[int, ...], outputs: list[str], onnx_path: str) -> None:
    import torch

    torch.onnx.export(module, torch.zeros(*shape), onnx_path, input_names=["x"],
                      output_names=outputs, opset_version=17, dynamo=False, do_constant_folding=True)


def quantize(float_path: str, int8_path: str, images: list[np.ndarray]) -> None:
    """As `l2dsci.quantize_qdq`: static QDQ, uint8 activations, int8 symmetric weights,
    per tensor, min/max over the calibration images."""
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.images = iter(images)

        def get_next(self):
            image = next(self.images, None)
            return None if image is None else {"x": image}

    quantize_static(float_path, int8_path, Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=False, calibrate_method=CalibrationMethod.MinMax)


def session(onnx_path: str, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    return ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])


def byte_image(table: np.ndarray, ids: np.ndarray, rows: int) -> np.ndarray:
    """`[1, 64, rows, 1024]`: line n of `ids` is row n; rows after the last line are zero."""
    image = np.zeros((1, TABLE_WIDTH, rows, L_MAX), dtype=np.float32)
    image[0, :, :len(ids), :] = table[ids].transpose(2, 0, 1)
    return image


def onnx_byte_outputs(sess, table: np.ndarray, lines: Lines, with_logits: bool, log=print):
    """As `float_byte_outputs`, through an exported byte graph."""
    feats = np.zeros((int(lines.offsets[-1]), FEATURES), dtype=np.float32)
    ent = np.zeros(int(lines.offsets[-1]), dtype=np.float64) if with_logits else None
    rows = sess.get_inputs()[0].shape[2]
    started = time.perf_counter()
    for start in range(0, len(lines), rows):
        part = np.arange(start, min(start + rows, len(lines)))
        outputs = sess.run(None, {"x": byte_image(table, lines.ids[part], rows)})
        for k, row in enumerate(part):
            n, at = int(lines.lens[row]), int(lines.offsets[row])
            feats[at:at + n] = outputs[0][0, :, k, :n].T
            if with_logits:
                ent[at:at + n] = entropy_nats(outputs[1][0, :, k, :n].T)
    log(f"    byte graph over {len(lines)} lines: {time.perf_counter() - started:.0f} s")
    return feats, ent


def onnx_line_vectors(sess, make_batch, count: int) -> np.ndarray:
    """Raw vectors through an exported line graph `[1, 96, rows, positions]` -> `[1, 128, rows, 1]`."""
    rows = sess.get_inputs()[0].shape[2]
    out = np.zeros((count, OUTPUT_DIM), dtype=np.float32)
    for start in range(0, count, rows):
        part = np.arange(start, min(start + rows, count))
        x = make_batch(part)                               # [b, 96, 1, positions]
        image = np.zeros((1, FEATURES, rows, x.shape[3]), dtype=np.float32)
        image[0, :, :len(part), :] = x[:, :, 0, :].transpose(1, 0, 2)
        out[part] = sess.run(None, {"x": image})[0][0, :, :len(part), 0].T
    return out


# --------------------------------------------------------------------------------------
# Triage quality, with the scorers of the science gate
# --------------------------------------------------------------------------------------

def triage(vectors: np.ndarray, split: Split, cv5: bool) -> dict:
    """Linear head and 11-neighbour ratio of `l2dsci`, fitted on the fitting side and
    scored on the three held-out endpoints (`split17`); with `cv5` also the five folds
    grouped by URL path of the science gate, all held-out predictions pooled."""
    from sklearn.metrics import roc_auc_score

    data = split.data
    unit = l2dsci.l2n(vectors)
    mixed = set(data.mixed_groups)

    def score(fit, held):
        store_groups = [g for g, f in zip(data.groups, fit) if f]
        groups = [g for g, h in zip(data.groups, held) if h]
        ratio, _ = l2dsci.knn_ratio(unit[fit], data.bad[fit], unit[held], 11)
        probability, head = l2dsci.linear_head(unit[fit], data.bad[fit], store_groups, unit[held])
        return ratio, probability, groups, head

    def short(block):
        return {"roc_auc": block["cross_endpoint"].get("roc_auc"),
                "average_precision": block["cross_endpoint"].get("average_precision"),
                "per_group": {g: b.get("roc_auc") for g, b in block["per_group"].items()}}

    ratio, probability, groups, head = score(split.fit, split.held)
    out = {"split17": {
        "linear_head": short(l2dsci.metrics(probability, data.bad[split.held], groups, mixed)),
        "knn_k11": short(l2dsci.metrics(ratio, data.bad[split.held], groups, mixed)),
        "head_penalty": head["penalty"]}}
    if cv5:
        fold_of = l2dsci.cv5_fold_of_group(data)
        fold = np.array([fold_of[g] for g in data.groups])
        in_mixed = np.isin(split.groups, sorted(mixed))
        pooled_head = np.zeros(len(unit))
        pooled_knn = np.zeros(len(unit))
        per_fold = []
        for f in range(5):
            held = fold == f
            ratio, probability, groups, _ = score(~held, held)
            pooled_head[held], pooled_knn[held] = probability, ratio
            use = held & in_mixed
            per_fold.append({"fold": f,
                             "linear_head": float(roc_auc_score(data.bad[use], pooled_head[use])),
                             "knn_k11": float(roc_auc_score(data.bad[use], pooled_knn[use]))})
        out["cv5"] = {
            "linear_head_pooled": float(roc_auc_score(data.bad[in_mixed], pooled_head[in_mixed])),
            "knn_k11_pooled": float(roc_auc_score(data.bad[in_mixed], pooled_knn[in_mixed])),
            "linear_head_mean_of_folds": float(np.mean([p["linear_head"] for p in per_fold])),
            "knn_k11_mean_of_folds": float(np.mean([p["knn_k11"] for p in per_fold])),
            "per_fold": per_fold}
    return out
