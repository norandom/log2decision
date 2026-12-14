"""Compute patch boundaries and pooled features from quantized logits."""

from __future__ import annotations

import numpy as np
import hg


# --------------------------------------------------------------------------------------
# ONNX Runtime on the CPU (the Python 8-bit reference)
# --------------------------------------------------------------------------------------

def session(onnx_path: str, threads: int):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.use_deterministic_compute = True
    return ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])


def dequantize_scale(onnx_path: str, tensor: str) -> tuple[float, int]:
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(onnx_path).graph
    constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    (node,) = [n for n in graph.node if n.op_type == "DequantizeLinear" and n.output[0] == tensor]
    return float(constants[node.input[1]]), int(constants[node.input[2]])


def exp_table(scale: float) -> np.ndarray:
    """`[256, 2]` float64: exp(q s) and q exp(q s) for the 256 steps q of an 8-bit logit.
    Written into the NPU fixture, so that the Rust side uses the same numbers."""
    q = np.arange(256, dtype=np.float64)
    e = np.exp(q * np.float64(np.float32(scale)))
    return np.stack([e, q * e], axis=1)


def int8_entropies(y: np.ndarray, scale: float, table: np.ndarray) -> np.ndarray:
    """The entropy (nats) at every position of the 8-bit byte graph's logit output `y`
    `[256, ...]` (relu(logit + 12) in steps of `scale`, zero point 0): the arithmetic of
    `Between::entropies` on the Rust side, per position in the same order (classes 0 to
    255, float64). Returns `y.shape[1:]`."""
    inverse = np.float32(np.float32(1.0) / np.float32(scale))
    total = np.zeros(y.shape[1:], dtype=np.float64)
    weighted = np.zeros(y.shape[1:], dtype=np.float64)
    for c in range(256):
        steps = (y[c] * inverse + np.float32(0.5)).astype(np.int64)
        np.minimum(steps, 255, out=steps)
        total += table[steps, 0]
        weighted += table[steps, 1]
    return np.log(total) - np.float64(np.float32(scale)) * weighted / total


def fake_quant_entropies(raw_logits: np.ndarray, scale: float, table: np.ndarray) -> np.ndarray:
    """The float model's logits `[256, ...]` put on the 8-bit graph's output grid
    (relu(logit + 12), round to the step, at most 255 steps), then `int8_entropies`:
    what a quantization-aware cut would read if only the output were quantized."""
    y = np.maximum(raw_logits + np.float32(hg.LOGIT_FLOOR), 0).astype(np.float32)
    q = np.minimum(np.rint(y / np.float32(scale)), 255).astype(np.float32) * np.float32(scale)
    return int8_entropies(q, scale, table)


def float_entropies(logits: np.ndarray) -> np.ndarray:
    """`[256, n]` raw float logits -> entropy per position (hg.entropy_nats)."""
    return hg.entropy_nats(logits.T)


def starts_jump(ent: np.ndarray, threshold: float) -> np.ndarray:
    return hg.starts_entropy(ent, threshold, "jump")


def pool(feats: np.ndarray, starts: np.ndarray, n: int) -> np.ndarray:
    """`feats` `[C, >= n]` byte features of one line -> `[patches, C]` float32: the mean of
    each patch, float64 sums in byte order, as `Between::pool` on the Rust side."""
    if n == 0:
        return np.zeros((0, feats.shape[0]), dtype=np.float32)
    ends = np.append(starts[1:], n)
    sizes = ends - starts
    acc = np.zeros((len(starts), feats.shape[0]), dtype=np.float64)
    f = feats[:, :n].T.astype(np.float64)
    for k in range(int(sizes.max())):
        use = sizes > k
        acc[use] += f[starts[use] + k]
    return (acc / sizes[:, None]).astype(np.float32)


def masked_mean(e: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """`e` `[rows, D, P]` per-position outputs -> `[rows, D]` float32: the mean over the
    first `counts[row]` positions, float64 sums in position order (the Rust side's)."""
    acc = np.zeros(e.shape[:2], dtype=np.float64)
    for p in range(int(counts.max()) if len(counts) else 0):
        use = counts > p
        acc[use] += e[use, :, p].astype(np.float64)
    out = acc / np.maximum(counts, 1)[:, None]
    return out.astype(np.float32)
