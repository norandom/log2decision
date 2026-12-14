"""Select patch boundaries and pool the byte features in each patch."""

from __future__ import annotations

import numpy as np

from hg_data import DELIMITERS, Lines, MAX_PATCH, P_MAX, STRIDE


# --------------------------------------------------------------------------------------
# Patchers. Each returns the start index of every patch of a line (first is 0).
# --------------------------------------------------------------------------------------

def finish_starts(starts: np.ndarray, n: int) -> np.ndarray:
    """Splits patches longer than `MAX_PATCH` into chunks of that length, then keeps the
    first `P_MAX` starts: the bytes of all later patches fall into the last one, so no
    byte of the line is dropped."""
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    ends = np.append(starts[1:], n)
    if (ends - starts).max() > MAX_PATCH:
        parts = [np.arange(s, e, MAX_PATCH) for s, e in zip(starts, ends)]
        starts = np.concatenate(parts)
    return starts[:P_MAX].astype(np.int64)


def starts_fixed(n: int) -> np.ndarray:
    return finish_starts(np.arange(0, n, STRIDE), n)


IS_DELIMITER = np.zeros(256, dtype=bool)
IS_DELIMITER[list(DELIMITERS)] = True


def starts_delimiter(raw: np.ndarray, min_len: int) -> np.ndarray:
    """A patch ends after a delimiter byte, once it holds at least `min_len` bytes."""
    n = len(raw)
    starts, last = [0], 0
    for t in np.flatnonzero(IS_DELIMITER[raw[:max(n - 1, 0)]]):
        if t + 1 - last >= min_len:
            starts.append(int(t) + 1)
            last = int(t) + 1
    return finish_starts(np.array(starts, dtype=np.int64), n)


def starts_entropy(ent: np.ndarray, threshold: float, rule: str) -> np.ndarray:
    """`ent[t]` is the entropy of the model's prediction of byte t+1. `jump` (BLT's
    monotonic rule): a patch starts at byte t+1 where ent[t] - ent[t-1] > threshold.
    `global`: where ent[t] > threshold."""
    n = len(ent)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if rule == "jump":
        hit = np.flatnonzero(ent[1:n - 1] - ent[:n - 2] > threshold) + 2
    else:
        hit = np.flatnonzero(ent[:n - 1] > threshold) + 1
    return finish_starts(np.concatenate([[0], hit]), n)


def all_starts(lines: Lines, patcher: str, setting, ent: np.ndarray | None = None) -> list[np.ndarray]:
    out = []
    for row in range(len(lines)):
        n = int(lines.lens[row])
        if patcher == "fixed":
            out.append(starts_fixed(n))
        elif patcher == "delimiter":
            out.append(starts_delimiter(lines.raw(row), setting))
        else:
            at = int(lines.offsets[row])
            out.append(starts_entropy(ent[at:at + n], setting, patcher.split("-")[1]))
    return out


def calibrate_threshold(lines: Lines, rows: np.ndarray, ent: np.ndarray, rule: str, target: float) -> float:
    """The threshold at which the mean patch count of `rows` equals `target` (bisection)."""
    def mean_count(threshold):
        return float(np.mean([len(starts_entropy(
            ent[int(lines.offsets[r]):int(lines.offsets[r]) + int(lines.lens[r])], threshold, rule))
            for r in rows]))
    low, high = (-10.0, 10.0) if rule == "jump" else (0.0, 6.0)
    for _ in range(40):
        mid = (low + high) / 2
        if mean_count(mid) > target:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def pool(feats: np.ndarray, starts: np.ndarray, n: int) -> np.ndarray:
    """Mean of the byte features of each patch: `[n, C]` -> `[P_MAX, C]`, zero rows after
    the last patch. float32 sums in byte order, the arithmetic the Rust side repeats."""
    out = np.zeros((P_MAX, feats.shape[1]), dtype=np.float32)
    if n == 0:
        return out
    sums = np.add.reduceat(feats[:n].astype(np.float64), starts, axis=0)
    sizes = np.diff(np.append(starts, n))[:, None]
    out[:len(starts)] = (sums / sizes).astype(np.float32)
    return out


def pooled(lines: Lines, feats: np.ndarray, starts: list[np.ndarray]) -> np.ndarray:
    """`[lines, P_MAX, C]` float32."""
    out = np.zeros((len(lines), P_MAX, feats.shape[1]), dtype=np.float32)
    for row in range(len(lines)):
        n, at = int(lines.lens[row]), int(lines.offsets[row])
        out[row] = pool(feats[at:at + n], starts[row], n)
    return out
