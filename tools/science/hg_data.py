"""Gate configuration, line datasets and byte-model training splits."""

from __future__ import annotations

import json
import os
import numpy as np
import l2dsci


L_MAX = 1024          # bytes of a line the byte graph reads
P_MAX = 128           # patches of a line the patch graph reads
TABLE_WIDTH = 64      # values per byte in the byte table
FEATURES = 96         # channels of the byte features
OUTPUT_DIM = 128      # vector dimension
STRIDE = 8            # bytes per patch of the fixed-stride patcher: the budget
MAX_PATCH = 32        # no patch is longer (BLT's `max_patch_length`)
LM_LAYERS = 4
LM_KERNEL = 9         # causal: taps t-4 .. t
FEATURE_LAYER = 2     # the byte features are the output of this layer of the byte model
# The graph gives the next-byte logits as relu(logit + LOGIT_FLOOR). The byte model is
# trained so that its logits are close to log-probabilities (`NORMALISER_WEIGHT`), so the
# output lies in about [0, 12] and its 8-bit step is about 0.05 nats; a byte the model
# gives a probability below exp(-12) counts as exp(-12). Without this the min/max range
# of the raw logits was about 160 wide and the 8-bit step 0.63 nats (first run of the
# spike): too coarse for an entropy.
LOGIT_FLOOR = 12.0
NORMALISER_WEIGHT = 0.1
PATCH_WIDTH = 192
ROWS_BYTE = 16        # rows per image of the exported byte graph
ROWS_PATCH = 64       # rows per image of the exported patch graph
DELIMITERS = b" \t\n/?&=:;,|\"'()[]{}<>"

ROOT = os.environ.get("L2D_HG_DIR", r"D:\BuildArtifacts\log2decision\task-2.16")
CSIC = os.environ.get("L2D_CSIC_CSV", r"D:\Source\log2decision\data\csic-2010\csic_database.csv")
AIT_ZIP = os.environ.get("L2D_AIT_ZIP", r"D:\Source\log2decision\data\ait-lds-v2\russellmitchell.zip")
PROBES = os.environ.get("L2D_PROBES", r"D:\BuildArtifacts\log2decision\task-2.15\vectors\probes.jsonl")
AIT_ENTRIES = [
    "gather/mail/logs/horde/horde-access.log",
    "gather/mail/logs/audit/audit.log",
    "gather/inet-dns/logs/dnsmasq.log",
    "gather/cloud_share/logs/auth.log",
    "gather/inet-firewall/logs/suricata/fast.log",
    "gather/vpn/logs/openvpn.log",
    "gather/mail/logs/mail.log",
    "gather/monitoring/logs/logstash/intranet-server/2022-01-21-system.syslog.log",
]
AIT_LINES_PER_ENTRY = 2000


def path(*parts: str) -> str:
    full = os.path.join(ROOT, *parts)
    os.makedirs(os.path.dirname(full), exist_ok=True)
    return full


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

class Lines:
    """Lines as bytes, cut at `L_MAX`, in one padded array."""

    def __init__(self, texts: list[str]):
        self.texts = texts
        raw = [t.encode("utf-8") for t in texts]
        self.full_bytes = np.array([len(r) for r in raw], dtype=np.int64)
        self.lens = np.minimum(self.full_bytes, L_MAX)
        self.ids = np.zeros((len(raw), L_MAX), dtype=np.uint8)
        for row, r in enumerate(raw):
            n = self.lens[row]
            self.ids[row, :n] = np.frombuffer(r[:n], dtype=np.uint8)
        self.offsets = np.concatenate([[0], np.cumsum(self.lens)])

    def __len__(self) -> int:
        return len(self.texts)

    def raw(self, row: int) -> np.ndarray:
        return self.ids[row, :self.lens[row]]


class Split:
    def __init__(self):
        data = l2dsci.read_csic(CSIC)
        groups = np.array(data.groups)
        held_groups = l2dsci.held_out_groups(data, "split17", 0)
        val_groups = l2dsci.validation_groups(data, held_groups, 0)
        self.data = data
        self.groups = groups
        self.held_groups, self.val_groups = held_groups, val_groups
        self.held = np.isin(groups, sorted(held_groups))
        self.val = np.isin(groups, sorted(val_groups))
        self.train = ~self.held & ~self.val
        self.fit = ~self.held
        self.lines = Lines(data.texts)

    def record(self) -> dict:
        mixed = set(self.data.mixed_groups)
        return {
            "data": {"path": CSIC, "sha256": self.data.sha256, "records": self.data.records,
                     "distinct_texts": len(self.data.texts)},
            "split": {"name": "split17", "fold": 0,
                      "held_out_mixed_paths": sorted(self.held_groups & mixed),
                      "held_out_paths": len(self.held_groups), "held_out_logs": int(self.held.sum()),
                      "fitting_logs": int(self.fit.sum())},
            "validation_mixed_paths": sorted(self.val_groups & mixed),
            "validation_logs": int(self.val.sum()), "training_logs": int(self.train.sum()),
        }


def read_probes() -> list[dict]:
    with open(PROBES, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def ait_sample() -> tuple[list[str], list[str]]:
    """(lines, source entry per line): the first `AIT_LINES_PER_ENTRY` lines of a few
    `*.log` entries of the archive, read from the zip without unpacking it; kept as a file
    under the task directory."""
    cache = path("ait", "sample.jsonl")
    if not os.path.exists(cache):
        import zipfile

        with zipfile.ZipFile(AIT_ZIP) as archive, open(cache, "w", encoding="utf-8") as out:
            for entry in AIT_ENTRIES:
                with archive.open(entry) as handle:
                    taken = 0
                    for raw in handle:
                        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                        if not line:
                            continue
                        out.write(json.dumps({"entry": entry, "text": line}, ensure_ascii=False) + "\n")
                        taken += 1
                        if taken == AIT_LINES_PER_ENTRY:
                            break
    with open(cache, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return [r["text"] for r in rows], [r["entry"] for r in rows]
