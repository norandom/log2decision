"""Prepare corpora and train the byte and line models for each fold."""

from __future__ import annotations

import hashlib
import json
import os
import platform
from importlib.metadata import version
import numpy as np
import hg
import hg17
import l2dsci
import memguard


VARIANTS = {
    # name: (objective, label weight)
    "mask": ("masked", 0.0),
    "contrastive": ("contrastive", 0.0),
    "mask-label": ("masked", 0.5),
}
LM = {"epochs": 8, "batch": 64, "lr": 2e-3, "weight_decay": 0.01}
LINE = {"epochs": 12, "batch": 256, "lr": 1e-3, "weight_decay": 0.01, "temperature": 0.1, "mask_rate": 0.3}


def sha256_file(file_path: str) -> str:
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def environment() -> dict:
    return {"packages": {n: version(n) for n in ("numpy", "torch", "onnx", "onnxruntime", "scikit-learn", "scipy")},
            "python": platform.python_version(), "host": platform.processor(), "host_memory_at_start": memguard.host_memory()}


def enc_dir(fold: int, seed: int, tag: str = "") -> str:
    return hg17.path("enc", f"f{fold}-s{seed}" + (f"-{tag}" if tag else ""), "x")[:-2]


def model_dir(fold: int, seed: int, tag: str = "") -> str:
    out = os.path.join(hg17.MODELS, f"f{fold}-s{seed}" + (f"-{tag}" if tag else ""))
    os.makedirs(out, exist_ok=True)
    return out


# --------------------------------------------------------------------------------------
# prepare: the corpora as memory-mapped bytes, labels, folds, attack/benign pairs
# --------------------------------------------------------------------------------------

def params_of(text: str):
    routing, payload = l2dsci.split_routing(text)
    items = [kv.split("=", 1) if "=" in kv else [kv, ""] for kv in payload.replace("\n", "&").split("&") if kv]
    return routing.split(" ")[0], tuple(k for k, _ in items), tuple(v for _, v in items)


def step_prepare(args) -> dict:
    # Reading the CSV builds the set of distinct texts (25,608, about 10 MB): the one
    # whole-dataset structure of the spike, needed for deduplication, written to disk at once.
    data = l2dsci.read_csic(hg17.CSIC)
    hg17.write_corpus("csic", data.texts)
    probes = hg.read_probes()
    hg17.write_corpus("probes", [r["text"] for r in probes])
    with open(hg17.path("data", "probes.jsonl"), "w", encoding="utf-8") as handle:
        for row in probes:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    fold_of = l2dsci.cv5_fold_of_group(data)
    fold = [fold_of[g] for g in data.groups]
    # Pairs: an attack and a benign request of the same endpoint, method and parameter
    # names that differ in exactly one parameter value; the control: two benign requests
    # that differ in exactly one value.
    index: dict = {}
    for i, text in enumerate(data.texts):
        method, keys, _ = params_of(text)
        index.setdefault((data.groups[i], method, keys), []).append(i)
    attack, control = [], []
    for rows in index.values():
        goods = [r for r in rows if not data.bad[r]]
        bads = [r for r in rows if data.bad[r]]
        by_rest: dict = {}
        for g in goods:
            values = params_of(data.texts[g])[2]
            for j in range(len(values)):
                key = (j, values[:j] + values[j + 1:])
                if key in by_rest and by_rest[key] != g and len(control) < 200_000:
                    control.append((by_rest[key], g))
                by_rest.setdefault(key, g)
        for b in bads:
            values = params_of(data.texts[b])[2]
            for j in range(len(values)):
                key = (j, values[:j] + values[j + 1:])
                if key in by_rest:
                    attack.append((by_rest[key], b))
                    break
    rng = np.random.default_rng(20261114)
    control = sorted(set(control))
    if len(control) > 5000:
        control = [control[i] for i in sorted(rng.choice(len(control), 5000, replace=False))]
    hg17.write_json(hg17.path("data", "csic.labels.json"), {
        "sha256": data.sha256, "records": data.records, "bad": data.bad.astype(int).tolist(), "groups": data.groups,
        "mixed_groups": data.mixed_groups, "fold": fold, "split17_held_groups": sorted(l2dsci.held_out_groups(data, "split17", 0)),
        "attack_pairs": attack, "control_pairs": control})
    sizes = {f: {"texts": int(sum(1 for x in fold if x == f)),
                 "mixed_paths": sorted(g for g in data.mixed_groups if fold_of[g] == f)} for f in range(5)}
    return {"texts": len(data.texts), "probes": len(probes), "records": data.records, "folds": sizes,
            "attack_pairs": len(attack), "control_pairs": len(control)}


# --------------------------------------------------------------------------------------
# bytes: the byte model of one fold and seed, its 8-bit graph, the cuts, the patch features
# --------------------------------------------------------------------------------------

def step_bytes(args) -> dict:
    import torch

    settings = hg17.seed_everything(args.seed, args.threads)
    corpus, probes, labels = hg17.Corpus("csic"), hg17.Corpus("probes"), hg17.Labels()
    out, mdir = enc_dir(args.fold, args.seed, args.tag), model_dir(args.fold, args.seed, args.tag)
    fit = labels.fit(args.fold)
    train_rows = np.flatnonzero(fit & (corpus.lens > 0))
    held_rows = np.flatnonzero(~fit)
    model, history = hg17.train_byte_model(corpus, train_rows, held_rows, seed=args.seed, **LM)
    torch.save(model.state_dict(), os.path.join(mdir, "byte.pt"))
    table = model.table.weight.detach().numpy().astype("<f4")
    assert not table[0].any()
    table.tofile(os.path.join(mdir, "table.bin"))

    # The exported byte graph with both outputs, and its 8-bit form.
    _, ByteGraph = hg.build_byte_model()
    float_path, int8_path = os.path.join(mdir, "byte.f32.onnx"), os.path.join(mdir, "byte.int8.onnx")
    hg.export_onnx(ByteGraph(model, True).eval(), (1, hg17.TABLE_WIDTH, hg17.ROWS_BYTE, hg17.L_MAX), ["h", "y"], float_path)
    rng = np.random.default_rng(args.seed)
    calibration = np.sort(rng.choice(train_rows, size=256, replace=False))
    images = [hg.byte_image(table, corpus.ids(calibration[i:i + hg17.ROWS_BYTE], hg17.L_MAX), hg17.ROWS_BYTE)
              for i in range(0, len(calibration), hg17.ROWS_BYTE)]
    hg.quantize(float_path, int8_path, images)
    del images
    scale, zero = hg17.dequantize_scale(int8_path, "y")
    assert zero == 0
    exp_table = hg17.exp_table(scale)
    sess = hg17.session(int8_path, args.threads)

    def run_image(c: hg17.Corpus, rows: np.ndarray):
        ids = c.ids(rows, hg17.L_MAX)
        h, y = sess.run(None, {"x": hg.byte_image(table, ids, hg17.ROWS_BYTE)})
        return h[0], y[0]                                    # [96, R, L], [256, R, L]

    # The budget of 2.16: the mean patch count of the fixed stride on the training lines.
    target = float(np.mean([len(hg.starts_fixed(int(n))) for n in corpus.lens[train_rows]]))
    sample = np.sort(np.random.default_rng(args.seed + 1000).choice(train_rows, size=4096, replace=False))
    sample_ent = []
    for i in range(0, len(sample), hg17.ROWS_BYTE):
        rows = sample[i:i + hg17.ROWS_BYTE]
        _, y = run_image(corpus, rows)
        ent = hg17.int8_entropies(y, scale, exp_table)
        sample_ent += [ent[k, :int(corpus.lens[r])] for k, r in enumerate(rows)]
    low, high = -10.0, 10.0
    for _ in range(40):
        mid = (low + high) / 2
        if np.mean([len(hg17.starts_jump(e, mid)) for e in sample_ent]) > target:
            low = mid
        else:
            high = mid
    threshold = (low + high) / 2
    del sample_ent

    # One pass over every text: the 8-bit graph's features and entropies, the cuts, the
    # float model's features pooled at the same cuts; and, for the measurement only, the
    # cuts the float model would make itself (raw, and with its output on the 8-bit grid).
    report = {"lines": {}, "same_cuts_float_model": {}, "same_cuts_float_output_on_8bit_grid": {},
              "patches_mean": {}, "lines_at_patch_limit": {}}
    entropy_diff = []
    with torch.no_grad():
        for c in (corpus, probes):
            w32 = hg17.PatchWriter(os.path.join(out, f"{c.name}-patches-f32"))
            w8 = hg17.PatchWriter(os.path.join(out, f"{c.name}-patches-int8"))
            starts_file = open(os.path.join(out, f"{c.name}-starts.i32"), "wb")
            same_float = same_fq = 0
            for i in range(0, len(c), hg17.ROWS_BYTE):
                rows = np.arange(i, min(i + hg17.ROWS_BYTE, len(c)))
                h, y = run_image(c, rows)
                ent8 = hg17.int8_entropies(y, scale, exp_table)
                width = max(1, int(c.lens[rows].max()))
                f, raw = model.forward_ids(torch.from_numpy(c.ids(rows, width).astype(np.int64)))
                f, raw = f.numpy(), raw.numpy()
                ent_f = hg17.float_entropies(raw.transpose(1, 0, 2).reshape(256, -1)).reshape(len(rows), width)
                ent_fq = hg17.fake_quant_entropies(raw.transpose(1, 0, 2), scale, exp_table)
                for k, row in enumerate(rows):
                    n = int(c.lens[row])
                    starts = hg17.starts_jump(ent8[k, :n], threshold)
                    w8.add(hg17.pool(h[:, k, :], starts, n))
                    w32.add(hg17.pool(f[k], starts, n))
                    starts_file.write(starts.astype("<i4").tobytes())
                    same_float += np.array_equal(starts, hg17.starts_jump(ent_f[k, :n], threshold))
                    same_fq += np.array_equal(starts, hg17.starts_jump(ent_fq[k, :n], threshold))
                    if c is corpus and row % 8 == 0 and n:
                        entropy_diff.append(np.abs(ent8[k, :n] - ent_f[k, :n]))
            w32.close()
            w8.close()
            starts_file.close()
            counts = np.array(w8.counts)
            report["lines"][c.name] = len(c)
            report["same_cuts_float_model"][c.name] = int(same_float)
            report["same_cuts_float_output_on_8bit_grid"][c.name] = int(same_fq)
            report["patches_mean"][c.name] = float(counts.mean())
            report["lines_at_patch_limit"][c.name] = int((counts == hg17.P_MAX).sum())
            hg17.Patches(os.path.join(out, f"{c.name}-patches-int8"))   # readable
    diff = np.concatenate(entropy_diff)
    record = {"task": "npu-log-decision 2.17", "step": "bytes", "fold": args.fold, "seed": args.seed, "tag": args.tag,
              **environment(), "determinism": settings, "settings": {**LM, "optimizer": "AdamW, one-cycle (10 % warm-up)",
              "objective": "next-byte cross-entropy + 0.1 x squared log-normaliser, no label",
              "trained_on": "every CSIC text of the fitting side of the fold (the four other folds)"},
              "training_lines": int(len(train_rows)), "history": history,
              "patching": {"rule": "jump (BLT monotonic)", "threshold": threshold, "budget_patches_per_training_line": target,
                           "calibrated_on": "4,096 training lines, entropies of the 8-bit graph",
                           "logit_scale": scale, **report,
                           "entropy_8bit_minus_float_abs_mean_p99": [float(diff.mean()), float(np.percentile(diff, 99))]},
              "files": {"byte_int8_sha256": sha256_file(int8_path), "byte_f32_sha256": sha256_file(float_path),
                        "byte_pt_sha256": sha256_file(os.path.join(mdir, "byte.pt")),
                        "table_sha256": sha256_file(os.path.join(mdir, "table.bin")),
                        "patches_f32_sha256": sha256_file(os.path.join(out, "csic-patches-f32.f32")),
                        "patches_int8_sha256": sha256_file(os.path.join(out, "csic-patches-int8.f32")),
                        "starts_sha256": sha256_file(os.path.join(out, "csic-starts.i32"))}}
    hg17.write_json(os.path.join(out, "bytes.json"), record)
    print(f"bytes f{args.fold} s{args.seed}{args.tag}: threshold {threshold:.4f}, patches {report['patches_mean']}, "
          f"same cuts float model {report['same_cuts_float_model']}, float output on 8-bit grid {report['same_cuts_float_output_on_8bit_grid']}")
    return record


# --------------------------------------------------------------------------------------
# line: the line model of one fold, seed and variant; its 8-bit graph; the vectors
# --------------------------------------------------------------------------------------

def step_line(args) -> dict:
    import torch

    settings = hg17.seed_everything(args.seed, args.threads)
    objective, label_weight = VARIANTS[args.variant]
    labels = hg17.Labels()
    edir = enc_dir(args.fold, args.seed, args.tag)
    out = os.path.join(edir, args.variant)
    mdir = os.path.join(model_dir(args.fold, args.seed, args.tag), args.variant)
    os.makedirs(out, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)
    p32 = hg17.Patches(os.path.join(edir, "csic-patches-f32"))
    p8 = hg17.Patches(os.path.join(edir, "csic-patches-int8"))
    fit = labels.fit(args.fold)
    rows_train = np.flatnonzero(fit & (p32.counts > 0))
    patch_bytes = hg17.PatchBytes(hg17.Corpus("csic"), os.path.join(edir, "csic-starts.i32"), p32.counts)
    model, history, extra, held_loss = hg17.train_line_model(
        p32, labels.bad, rows_train, seed=args.seed, objective=objective, label_weight=label_weight,
        patch_bytes=patch_bytes, **LINE)
    torch.save({"model": model.state_dict(), **{k: v.state_dict() for k, v in extra.items() if v is not None}},
               os.path.join(mdir, "line.pt"))
    held = held_loss(np.flatnonzero(~fit))
    print(f"  objective on the held-out fold (no label read): {json.dumps({k: round(v, 4) for k, v in held.items()})}")

    _, Graph = hg17.build_line_model()
    float_path, int8_path = os.path.join(mdir, "line.f32.onnx"), os.path.join(mdir, "line.int8.onnx")
    hg.export_onnx(Graph(model).eval(), (1, hg17.FEATURES, hg17.ROWS_PATCH, hg17.P_MAX), ["e"], float_path)
    rng = np.random.default_rng(args.seed)
    calibration = np.sort(rng.choice(rows_train, size=512, replace=False))
    images = []
    for i in range(0, len(calibration), hg17.ROWS_PATCH):
        x = p8.batch(calibration[i:i + hg17.ROWS_PATCH], hg17.P_MAX)
        image = np.zeros((1, hg17.FEATURES, hg17.ROWS_PATCH, hg17.P_MAX), dtype=np.float32)
        image[0, :, :len(x), :] = x[:, :, 0, :].transpose(1, 0, 2)
        images.append(image)
    hg.quantize(float_path, int8_path, images)
    del images
    sess = hg17.session(int8_path, args.threads)
    files = {"line_pt_sha256": sha256_file(os.path.join(mdir, "line.pt")), "line_f32_sha256": sha256_file(float_path),
             "line_int8_sha256": sha256_file(int8_path)}
    for name in ("csic", "probes"):
        f32 = hg17.Patches(os.path.join(edir, f"{name}-patches-f32"))
        i8 = hg17.Patches(os.path.join(edir, f"{name}-patches-int8"))
        rows = np.arange(len(f32.counts))
        for precision, vectors in (("f32", hg17.float_vectors(model, f32, rows)), ("int8", hg17.onnx_vectors(sess, i8, rows))):
            file_path = os.path.join(out, f"{name}-{precision}.f32")
            vectors.astype("<f4").tofile(file_path)
            files[f"{name}_{precision}_sha256"] = sha256_file(file_path)
    a = np.fromfile(os.path.join(out, "csic-f32.f32"), dtype="<f4").reshape(-1, hg17.OUTPUT_DIM)
    b = np.fromfile(os.path.join(out, "csic-int8.f32"), dtype="<f4").reshape(-1, hg17.OUTPUT_DIM)
    cosine = np.sum(l2dsci.l2n(a) * l2dsci.l2n(b), axis=1)
    record = {"task": "npu-log-decision 2.17", "step": "line", "fold": args.fold, "seed": args.seed, "variant": args.variant,
              "tag": args.tag, **environment(), "determinism": settings,
              "settings": {**LINE, "objective": objective, "label_weight": label_weight,
                           "optimizer": "AdamW, one-cycle (10 % warm-up)", "layers": hg17.LINE_LAYERS,
                           "kernel": [1, hg17.LINE_KERNEL], "strides": 1, "width": hg17.PATCH_WIDTH,
                           "input": "float byte features pooled at the 8-bit graph's cuts",
                           "pooling": "mean over the line's real patches, after the graph",
                           "trained_on": "every CSIC text of the fitting side of the fold", "calibration_lines": 512},
              "training_lines": int(len(rows_train)), "history": history, "held_out_fold_objective": held,
              "parameters": int(sum(p.numel() for n, p in model.named_parameters() if not n.startswith("classifier"))),
              "float_against_8bit_cosine_min_p01_median": [float(cosine.min()), float(np.percentile(cosine, 1)), float(np.median(cosine))],
              "raw_length_p01_p50_p99_int8": [float(v) for v in np.percentile(np.linalg.norm(b, axis=1), [1, 50, 99])],
              "files": files}
    hg17.write_json(os.path.join(out, "line.json"), record)
    print(f"line f{args.fold} s{args.seed} {args.variant}{args.tag}: float against 8-bit cosine median {np.median(cosine):.4f}, "
          f"p01 {np.percentile(cosine, 1):.4f}")
    return record
