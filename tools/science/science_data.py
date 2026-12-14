"""Read and split CSIC records and fit the hashed-feature baseline."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
import numpy as np


INPUT_BYTES = 256      # bytes per log the encoder reads
TABLE_WIDTH = 64       # values per byte in the byte table
OUTPUT_DIM = 128       # vector dimension
BATCH = 32             # static batch of the ONNX graph
PAD_BYTE = 0           # padding byte id; its table row is fixed at zero


# --------------------------------------------------------------------------------------
# Data: the text layout and group key of `l2d_core::adapters::csic2010`
# --------------------------------------------------------------------------------------

def file_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_routing(text: str) -> tuple[str, str]:
    """(routing, payload): cut at the first `?` or line feed, which belongs to neither."""
    cut = len(text)
    for mark in ("?", "\n"):
        at = text.find(mark)
        if at != -1:
            cut = min(cut, at)
    if cut == len(text):
        return text, ""
    return text[:cut], text[cut + 1:]


def group_key(text: str) -> str:
    routing, _ = split_routing(text)
    target = routing.split(" ", 1)[1] if " " in routing else routing
    if "://" not in target:
        return target
    scheme, rest = target.split("://", 1)
    ok = (scheme[:1].isascii() and scheme[:1].isalpha()
          and all((c.isascii() and c.isalnum()) or c in "+-." for c in scheme))
    if not ok:
        return target
    at = rest.find("/")
    return rest[at:] if at != -1 else "/"


@dataclass
class Dataset:
    path: str
    sha256: str
    records: int
    texts: list[str]          # distinct, in order of first occurrence
    bad: np.ndarray           # bool per distinct text
    groups: list[str]         # URL path per distinct text
    mixed_groups: list[str]   # paths holding both labels, byte order


def read_csic(path: str) -> Dataset:
    """Reads `csic_database.csv` the way the Rust adapter does and deduplicates the texts."""
    seen: dict[str, int] = {}
    labels: list[bool] = []
    records = 0
    with open(path, encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        at = {name: header.index(name) for name in ("Method", "URL", "content", "classification")}
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"row {records + 1}: {len(row)} fields, header has {len(header)}")
            records += 1
            method = row[at["Method"]].strip()
            url = row[at["URL"]].strip()
            head, _, version = url.rpartition(" ")
            if head and version.startswith("HTTP/"):
                url = head
            body = row[at["content"]]
            label = {"0": False, "1": True}[row[at["classification"]].strip()]
            text = f"{method} {url}" if body == "" else f"{method} {url}\n{body}"
            known = seen.get(text)
            if known is None:
                seen[text] = len(labels)
                labels.append(label)
            elif labels[known] != label:
                raise ValueError(f"row {records}: text occurs with both labels")
    texts = list(seen)
    groups = [group_key(t) for t in texts]
    bad = np.array(labels, dtype=bool)
    by_group: dict[str, set] = {}
    for g, b in zip(groups, bad):
        by_group.setdefault(g, set()).add(bool(b))
    mixed = sorted((g for g, s in by_group.items() if len(s) == 2), key=lambda g: g.encode())
    return Dataset(path, file_sha256(path), records, texts, bad, groups, mixed)


# --------------------------------------------------------------------------------------
# Splits by URL path
# --------------------------------------------------------------------------------------

def cv5_fold_of_group(data: Dataset) -> dict[str, int]:
    """Five folds of path groups. The paths that hold both labels are dealt round-robin
    from the largest to the smallest (distinct texts; ties in byte order), so each fold
    holds one of the five large endpoints; three of the eight are tiny (165 to 250 texts,
    2 to 4 of them good) and would give a fold without a usable ROC AUC on their own.
    The single-label paths are dealt round-robin in byte order."""
    size = {g: 0 for g in data.mixed_groups}
    for g in data.groups:
        if g in size:
            size[g] += 1
    mixed = sorted(data.mixed_groups, key=lambda g: (-size[g], g.encode()))
    single = sorted(set(data.groups) - set(mixed), key=lambda g: g.encode())
    fold = {g: i % 5 for i, g in enumerate(mixed)}
    fold.update({g: i % 5 for i, g in enumerate(single)})
    return fold


def held_out_groups(data: Dataset, split: str, fold: int) -> set[str]:
    if split == "split17":
        # The sanity run of task 1.7: every third of the mixed paths in name order,
        # starting at the second; every other path is on the fitting side.
        return set(data.mixed_groups[1::3])
    if split == "cv5":
        return {g for g, f in cv5_fold_of_group(data).items() if f == fold}
    raise ValueError(split)


def validation_groups(data: Dataset, held: set[str], fold: int) -> set[str]:
    """A part of the fitting side, by path, for early stopping: one path with both labels
    (of the fitting-side mixed paths with at least 100 good and 100 bad texts, in byte
    order, entry `fold` modulo their number) and every fifth single-label fitting path."""
    good = {g: 0 for g in data.mixed_groups}
    bad = dict(good)
    for g, b in zip(data.groups, data.bad):
        if g in good:
            (bad if b else good)[g] += 1
    mixed = [g for g in data.mixed_groups if g not in held and min(good[g], bad[g]) >= 100]
    single = sorted(set(data.groups) - set(data.mixed_groups) - held, key=lambda g: g.encode())
    return {mixed[fold % len(mixed)]} | set(single[fold % 5::5])


# --------------------------------------------------------------------------------------
# Baseline: a re-implementation of `l2d-baseline` (hashing.rs, logreg.rs objective)
# --------------------------------------------------------------------------------------

FNV_BASIS = np.uint64(0xCBF29CE484222325)
FNV_PRIME = np.uint64(0x100000001B3)


def hashed_rows(texts: list[str], routing: str, buckets: int = 65_536, ngram_max: int = 3):
    """CSR matrix of the baseline's feature rows: FNV-1a 64 per byte n-gram of length
    1..ngram_max, bucket = low 32 bits mod buckets, sign = parity of the high 32 bits,
    signs summed per bucket, zero sums dropped, row scaled to unit L2 norm."""
    from scipy.sparse import csr_matrix

    indptr, indices, values = [0], [], []
    with np.errstate(over="ignore"):
        for text in texts:
            part = text if routing == "keep" else split_routing(text)[1]
            data = np.frombuffer(part.encode("utf-8"), dtype=np.uint8).astype(np.uint64)
            keys, signs = [], []
            for n in range(1, ngram_max + 1):
                if len(data) < n:
                    break
                h = np.full(len(data) - n + 1, FNV_BASIS, dtype=np.uint64)
                for j in range(n):
                    h = (h ^ data[j:len(data) - n + 1 + j]) * FNV_PRIME
                keys.append(((h & np.uint64(0xFFFFFFFF)) % np.uint64(buckets)).astype(np.int64))
                high = (h >> np.uint64(32)).astype(np.uint32)
                parity = np.bitwise_count(high) & 1
                signs.append(np.where(parity == 0, 1, -1).astype(np.int64))
            if keys:
                sums = np.bincount(np.concatenate(keys), weights=np.concatenate(signs),
                                   minlength=buckets)
                nz = np.flatnonzero(sums)
                if len(nz):
                    v = sums[nz]
                    indices.append(nz)
                    values.append(v / np.sqrt(np.sum(v * v)))
                    indptr.append(indptr[-1] + len(nz))
                    continue
            indptr.append(indptr[-1])
    idx = np.concatenate(indices) if indices else np.zeros(0, dtype=np.int64)
    val = np.concatenate(values) if values else np.zeros(0)
    return csr_matrix((val, idx, np.array(indptr)), shape=(len(texts), buckets))


def fit_logreg(x, y, l2: float):
    """Minimizes sum of log-losses + l2/2 |w|^2 with an unpenalized bias: the objective of
    `l2d_baseline::logreg`. scikit-learn's L-BFGS minimizes C * sum + 1/2 |w|^2, the same
    minimizer for C = 1 / l2."""
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=1.0 / l2, solver="lbfgs", max_iter=5000, tol=1e-6)
    model.fit(x, y)
    return model
