"""Train and export one patch encoder variant."""

from __future__ import annotations

import hashlib
import json
import os
import time
import numpy as np
import hg
import l2dsci

from hg_features import environment, feature_dir, lm_dir, read_json, sha256_of, write_json


# --------------------------------------------------------------------------------------
# Step 3: one variant
# --------------------------------------------------------------------------------------

def ragged_batches(lines: hg.Lines, feats: np.ndarray):
    def make(rows):
        x = np.zeros((len(rows), hg.FEATURES, 1, hg.L_MAX), dtype=np.float32)
        for k, row in enumerate(rows):
            n, at = int(lines.lens[row]), int(lines.offsets[row])
            x[k, :, 0, :n] = feats[at:at + n].T
        return x
    return make


def pooled_batches(x: np.ndarray):
    return lambda rows: np.ascontiguousarray(x[rows].transpose(0, 2, 1)[:, :, None, :])


def write_export(out: str, split: hg.Split, probe_rows: list[dict], probe_lines: hg.Lines,
                 csic_vectors: np.ndarray, probe_vectors: np.ndarray, csic_patches, probe_patches,
                 record: dict) -> None:
    """The directory layout the qualification scripts read (header of
    `crates/l2d-encoder/tests/npu_embedding_export/main.rs`)."""
    os.makedirs(out, exist_ok=True)
    l2dsci.l2n(csic_vectors).astype("<f4").tofile(os.path.join(out, "csic.f32"))
    l2dsci.l2n(probe_vectors).astype("<f4").tofile(os.path.join(out, "probes.f32"))
    lines = split.lines
    with open(os.path.join(out, "csic.jsonl"), "w", encoding="utf-8") as handle:
        for i, text in enumerate(lines.texts):
            long = bool(lines.full_bytes[i] > hg.L_MAX)
            handle.write(json.dumps({
                "i": i, "text": text, "label": "bad" if split.data.bad[i] else "good", "group": split.data.groups[i],
                "empty": bool(lines.lens[i] == 0), "part_bytes": int(lines.full_bytes[i]),
                "read_bytes": int(lines.lens[i]), "truncated": long, "text_longer_than_input": long,
                "patches": int(csic_patches[i])}, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "probes.jsonl"), "w", encoding="utf-8") as handle:
        for i, row in enumerate(probe_rows):
            long = bool(probe_lines.full_bytes[i] > hg.L_MAX)
            row = dict(row, empty=bool(probe_lines.lens[i] == 0), part_bytes=int(probe_lines.full_bytes[i]),
                       read_bytes=int(probe_lines.lens[i]), truncated=long, text_longer_than_input=long,
                       patches=int(probe_patches[i]))
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(os.path.join(out, "record.json"), record)


def step_variant(args) -> None:
    import torch

    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    name = f"{args.name}-s{args.seed}"
    out = hg.path("variants", name, "x")[:-2]
    log_lines = []

    def log(text):
        print(text, flush=True)
        log_lines.append(text)

    split = hg.Split()
    probe_rows = hg.read_probes()
    sets = {"csic": split.lines, "probes": hg.Lines([r["text"] for r in probe_rows])}
    fdir = feature_dir(args.lm_seed)
    patching = read_json(os.path.join(fdir, "patching.json"))
    flat = args.patcher == "flat"
    setting = None if flat else patching["settings"][args.patcher]
    log(f"variant {name}: patcher {args.patcher} (setting {setting}), objective {args.objective}, label weight {args.label_weight}")

    def load(which: str, precision: str):
        """(batch maker, positions per line) of one set at one precision. The byte
        features stay on disk (memory-mapped); one set's patch features are held at a
        time, so that several variants can train side by side."""
        lines = sets[which]
        feats = np.load(os.path.join(fdir, f"{which}-feat-{precision}.npy"), mmap_mode="r")
        if flat:
            return ragged_batches(lines, feats), np.array(lines.lens)
        ent = np.load(os.path.join(fdir, f"{which}-ent-{precision}.npy"))
        starts = hg.all_starts(lines, args.patcher, setting, ent)
        if which == "csic" and precision == "f32":
            for row, s in enumerate(starts):
                patch_bytes[row, :len(s)] = np.diff(np.append(s, lines.lens[row]))
        return pooled_batches(hg.pooled(lines, feats, starts)), np.array([len(s) for s in starts])

    patch_bytes = np.zeros((len(sets["csic"]), hg.P_MAX), dtype=np.int32)   # bytes per patch, float cut
    make, counts = load("csic", "f32")
    settings = {"patcher": args.patcher, "patcher_setting": setting, "objective": args.objective,
                "label_weight": args.label_weight, "seed": args.seed, "byte_model_seed": args.lm_seed,
                "epochs": args.epochs, "batch": 256, "lr": 1e-3, "weight_decay": 0.01,
                "optimizer": "AdamW, one-cycle schedule (10 % warm-up)", "temperature": args.temperature,
                "mask_rate": args.mask_rate, "boundary_drop": args.boundary_drop, "threads": args.threads, "device": "cpu",
                "routing": "keep (the whole line)", "input_bytes": hg.L_MAX, "patch_limit": hg.P_MAX,
                "strides": list(hg.FLAT_STRIDES if flat else hg.HIER_STRIDES), "width": hg.PATCH_WIDTH,
                "validation": "loss only; the last epoch is kept", "validation_mixed_paths": split.record()["validation_mixed_paths"],
                "validation_logs": int(split.val.sum()), "training_logs": int(split.train.sum()),
                "calibration_texts": 512}
    model, history = hg.train_line_model(
        make, counts, split.data.bad, np.flatnonzero(split.train), np.flatnonzero(split.val), flat=flat,
        seed=args.seed, epochs=args.epochs, batch=256, lr=1e-3, weight_decay=0.01,
        temperature=args.temperature, mask_rate=args.mask_rate, label_weight=args.label_weight,
        objective=args.objective, threads=args.threads, log=log,
        checkpoint=os.path.join(out, "checkpoint.pt"), lengths=patch_bytes, boundary_drop=args.boundary_drop)
    train_seconds = float(sum(row["seconds"] for row in history))
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))

    # Export and 8-bit.
    positions = hg.L_MAX if flat else hg.P_MAX
    rows = 8 if flat else hg.ROWS_PATCH
    float_path, int8_path = os.path.join(out, "line.f32.onnx"), os.path.join(out, "line.int8.onnx")

    class Graph(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.f, self.pool, self.head = net.f, net.pool, net.head

        def forward(self, x):
            return self.head(self.pool(self.f(x)))

    hg.export_onnx(Graph(model).eval(), (1, hg.FEATURES, rows, positions), ["e"], float_path)
    float_results = {"csic": (hg.line_vectors(model, make, len(sets["csic"])), counts)}
    make_p, counts_p = load("probes", "f32")
    float_results["probes"] = (hg.line_vectors(model, make_p, len(sets["probes"])), counts_p)
    del make, make_p
    rng = np.random.default_rng(args.seed)
    calibration = np.sort(rng.choice(np.flatnonzero(split.train), size=512, replace=False))
    make8, counts8 = load("csic", "int8")
    images = []
    for i in range(0, len(calibration), rows):
        x = make8(calibration[i:i + rows])
        image = np.zeros((1, hg.FEATURES, rows, positions), dtype=np.float32)
        image[0, :, :x.shape[0], :] = x[:, :, 0, :].transpose(1, 0, 2)
        images.append(image)
    hg.quantize(float_path, int8_path, images)
    sess = hg.session(int8_path, args.threads)

    record_model = {
        "task": "npu-log-decision 2.16", "variant": name, **{k: v for k, v in split.record().items() if k in ("data", "split")},
        **environment(), "settings": settings,
        "training": {"history": history, "chosen_epoch": args.epochs, "seconds": train_seconds},
        "parameters": {"line_graph": int(sum(p.numel() for n, p in model.named_parameters() if not n.startswith("classifier"))),
                       **read_json(os.path.join(lm_dir(args.lm_seed), "record.json"))["parameters"]},
        "files": {"line_f32_sha256": sha256_of(float_path), "line_int8_sha256": sha256_of(int8_path),
                  "line_int8_bytes": os.path.getsize(int8_path)},
    }
    vectors = {}
    for precision in ("f32", "int8"):
        if precision == "f32":
            result = float_results
        else:
            result = {"csic": (hg.onnx_line_vectors(sess, make8, len(sets["csic"])), counts8)}
            make_p, counts_p = load("probes", "int8")
            result["probes"] = (hg.onnx_line_vectors(sess, make_p, len(sets["probes"])), counts_p)
        vectors[precision] = result
        norms = np.linalg.norm(result["csic"][0], axis=1)
        record_model[f"raw_length_p01_p50_p99_{precision}"] = [float(v) for v in np.percentile(norms, [1, 50, 99])]
        # Kept as a file, so that a run the host stopped does not score twice.
        triage_path = os.path.join(out, f"triage-{precision}.json")
        if not os.path.exists(triage_path):
            write_json(triage_path, {"vectors_sha256": hashlib.sha256(result["csic"][0].tobytes()).hexdigest(),
                                     "triage": hg.triage(result["csic"][0], split, cv5=True)})
        saved = read_json(triage_path)
        assert saved["vectors_sha256"] == hashlib.sha256(result["csic"][0].tobytes()).hexdigest(), \
            f"{triage_path} belongs to other vectors; delete it"
        record_model[f"triage_{precision}"] = saved["triage"]
        t = record_model[f"triage_{precision}"]
        log(f"  {precision}: split17 head {t['split17']['linear_head']['roc_auc']:.4f} neighbours {t['split17']['knn_k11']['roc_auc']:.4f}; "
            f"cv5 pooled head {t['cv5']['linear_head_pooled']:.4f} neighbours {t['cv5']['knn_k11_pooled']:.4f}")
    cosine = np.sum(l2dsci.l2n(vectors["f32"]["csic"][0]) * l2dsci.l2n(vectors["int8"]["csic"][0]), axis=1)
    record_model["float_against_8bit_cosine_min_p01_median"] = [float(cosine.min()), float(np.percentile(cosine, 1)), float(np.median(cosine))]
    record_model["cv5_note"] = ("the encoder was fitted once, on the training part of split17; in the cv5 folds the "
                                "scorers hold no label of the held-out fold, but the encoder has seen unlabelled texts of "
                                "four of the five large endpoints" + ("; this variant also saw their labels" if args.label_weight > 0 else ""))
    record_model["seconds"] = time.perf_counter() - started
    log(f"  float against 8-bit cosine: min {cosine.min():.4f}, p01 {np.percentile(cosine, 1):.4f}, median {np.median(cosine):.4f}")
    for precision in ("f32", "int8"):
        write_export(hg.path("vectors", f"{name}-{precision}", "x")[:-2], split, probe_rows, sets["probes"],
                     vectors[precision]["csic"][0], vectors[precision]["probes"][0],
                     vectors[precision]["csic"][1], vectors[precision]["probes"][1],
                     {"models": [dict(record_model, precision=precision)]})
    write_json(os.path.join(out, "record.json"), record_model)
    with open(os.path.join(out, "train.log"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(log_lines) + "\n")
    log(f"variant {name}: {record_model['seconds']:.0f} s")
