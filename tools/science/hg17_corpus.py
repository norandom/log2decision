"""Stream training corpora and fit the stability gate byte model."""

from __future__ import annotations

import json
import os
import time
import numpy as np
import hg


L_MAX, P_MAX, FEATURES, OUTPUT_DIM = hg.L_MAX, hg.P_MAX, hg.FEATURES, hg.OUTPUT_DIM
TABLE_WIDTH, MAX_PATCH = hg.TABLE_WIDTH, hg.MAX_PATCH
ROWS_BYTE, ROWS_PATCH = hg.ROWS_BYTE, hg.ROWS_PATCH
PATCH_WIDTH = hg.PATCH_WIDTH
LINE_LAYERS = 4
LINE_KERNEL = 5

ROOT = os.environ.get("L2D_HG17_DIR", r"D:\BuildArtifacts\log2decision\task-2.17")
MODELS = os.environ.get("L2D_HG17_MODELS", r"D:\Source\log2decision\models\task-2.17")
CSIC = hg.CSIC
PROBES = hg.PROBES


def path(*parts: str) -> str:
    full = os.path.join(ROOT, *parts)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    return full


def write_json(file_path: str, value) -> None:
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1, ensure_ascii=False)
    os.replace(file_path + ".tmp", file_path)


def read_json(file_path: str):
    with open(file_path, encoding="utf-8") as handle:
        return json.load(handle)


def seed_everything(seed: int, threads: int) -> dict:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends, "mkldnn") and hasattr(torch.backends.mkldnn, "deterministic"):
        torch.backends.mkldnn.deterministic = True
    return {"seed": seed, "threads": threads, "torch_deterministic_algorithms": True,
            "mkldnn_deterministic": bool(getattr(getattr(torch.backends, "mkldnn", None), "deterministic", False)),
            "dataloader_workers": 0, "python_random": seed, "numpy_global": seed, "torch_manual_seed": seed}


# --------------------------------------------------------------------------------------
# The corpus: memory-mapped bytes
# --------------------------------------------------------------------------------------

class Corpus:
    """Texts as one memory-mapped byte file with offsets (each cut at `L_MAX` bytes;
    no CSIC text is longer). `prepare` writes it once."""

    def __init__(self, name: str):
        base = path("data", name)
        self.name = name
        self.offsets = np.fromfile(base + ".offsets.i64", dtype="<i8")
        self.lens = np.diff(self.offsets)
        self.bytes = np.memmap(base + ".bytes.u8", dtype=np.uint8, mode="r") if self.offsets[-1] > 0 else np.zeros(0, np.uint8)
        meta = read_json(base + ".meta.json")
        self.full_bytes = np.array(meta["full_bytes"], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.lens)

    def raw(self, row: int) -> np.ndarray:
        return np.asarray(self.bytes[self.offsets[row]:self.offsets[row + 1]])

    def ids(self, rows: np.ndarray, width: int) -> np.ndarray:
        out = np.zeros((len(rows), width), dtype=np.uint8)
        for k, row in enumerate(rows):
            n = min(int(self.lens[row]), width)
            out[k, :n] = self.bytes[self.offsets[row]:self.offsets[row] + n]
        return out


def write_corpus(name: str, texts: list[str]) -> None:
    base = path("data", name)
    lens, full = [], []
    with open(base + ".bytes.u8", "wb") as handle:
        for text in texts:
            raw = text.encode("utf-8")
            full.append(len(raw))
            handle.write(raw[:L_MAX])
            lens.append(min(len(raw), L_MAX))
    np.concatenate([[0], np.cumsum(lens)]).astype("<i8").tofile(base + ".offsets.i64")
    write_json(base + ".meta.json", {"texts": len(texts), "full_bytes": full})


class Labels:
    """Labels, endpoints and folds of the CSIC corpus (small arrays)."""

    def __init__(self):
        meta = read_json(path("data", "csic.labels.json"))
        self.bad = np.array(meta["bad"], dtype=bool)
        self.groups = meta["groups"]
        self.group_array = np.array(self.groups)
        self.mixed_groups = meta["mixed_groups"]
        self.mixed = np.isin(self.group_array, self.mixed_groups)
        self.fold = np.array(meta["fold"], dtype=np.int64)
        self.sha256 = meta["sha256"]
        self.records = meta["records"]
        self.split17_held = np.isin(self.group_array, meta["split17_held_groups"])

    def fit(self, fold: int) -> np.ndarray:
        return self.fold != fold

    def held(self, fold: int) -> np.ndarray:
        return self.fold == fold


# --------------------------------------------------------------------------------------
# The byte model (hg.py's), trained on a corpus
# --------------------------------------------------------------------------------------

def lm_loss(model, corpus: Corpus, rows: np.ndarray):
    import torch

    width = min(int(corpus.lens[rows].max()) + 1, L_MAX)
    ids = torch.from_numpy(corpus.ids(rows, width).astype(np.int64))
    _, logits = model.forward_ids(ids)
    target = torch.zeros_like(ids)
    target[:, :-1] = ids[:, 1:]
    lens = torch.from_numpy(corpus.lens[rows])
    valid = torch.arange(width)[None, :] < lens[:, None]
    loss = torch.nn.functional.cross_entropy(logits, target, reduction="none")
    normaliser = torch.logsumexp(logits, dim=1) ** 2
    return (loss * valid).sum(), (normaliser * valid).sum(), int(valid.sum())


def train_byte_model(corpus: Corpus, train_rows: np.ndarray, held_rows: np.ndarray, *, seed: int,
                     epochs: int, batch: int, lr: float, weight_decay: float, log=print):
    import torch

    ByteLM, _ = hg.build_byte_model()
    torch.manual_seed(seed)
    model = ByteLM()
    rng = np.random.default_rng(seed)
    steps = epochs * sum(1 for _ in hg.length_batches(corpus.lens, train_rows, batch, np.random.default_rng(0)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)

    def bits(rows):
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            order = rows[np.argsort(corpus.lens[rows], kind="stable")]
            for part in np.array_split(order, max(1, len(order) // 256)):
                s, _, n = lm_loss(model, corpus, part)
                total += float(s)
                count += n
        return total / count / np.log(2)

    history = []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        total, count = 0.0, 0
        for rows in hg.length_batches(corpus.lens, train_rows, batch, rng):
            s, z, n = lm_loss(model, corpus, rows)
            loss = (s + hg.NORMALISER_WEIGHT * z) / n
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(s.detach())
            count += n
        row = {"epoch": epoch, "train_bits_per_byte": total / count / np.log(2), "seconds": time.perf_counter() - started}
        if epoch == epochs:
            row["held_out_bits_per_byte"] = bits(held_rows)
        history.append(row)
        log(f"    byte model epoch {epoch}: bits per byte training {row['train_bits_per_byte']:.3f}"
            + (f", held-out endpoints {row['held_out_bits_per_byte']:.3f}" if "held_out_bits_per_byte" in row else "")
            + f"; {row['seconds']:.0f} s")
    model.eval()
    return model, history
