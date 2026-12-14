"""Fit the byte model and prepare features for the entropy-patch gate."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from importlib.metadata import version
import numpy as np
import hg


def sha256_of(file_path: str) -> str:
    with open(file_path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def environment() -> dict:
    return {"packages": {name: version(name) for name in
                         ("numpy", "torch", "onnx", "onnxruntime", "scikit-learn", "scipy")},
            "python": platform.python_version(), "host": platform.processor()}


def write_json(file_path: str, value) -> None:
    with open(file_path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1, ensure_ascii=False)


def read_json(file_path: str):
    with open(file_path, encoding="utf-8") as handle:
        return json.load(handle)


def lm_dir(seed: int) -> str:
    return hg.path("bytelm", f"s{seed}", "x")[:-2]


def load_byte_model(seed: int):
    import torch

    ByteLM, _ = hg.build_byte_model()
    model = ByteLM()
    model.load_state_dict(torch.load(os.path.join(lm_dir(seed), "model.pt")))
    model.eval()
    return model


# --------------------------------------------------------------------------------------
# Step 1: the byte model
# --------------------------------------------------------------------------------------

def step_bytelm(args) -> None:
    import torch

    started = time.perf_counter()
    split = hg.Split()
    settings = {"seed": args.seed, "epochs": args.epochs, "batch": 64, "lr": 2e-3, "weight_decay": 0.01,
                "optimizer": "AdamW, one-cycle schedule (10 % warm-up)", "threads": args.threads,
                "device": "cpu", "layers": hg.LM_LAYERS, "kernel": [1, hg.LM_KERNEL],
                "causal_taps": hg.LM_KERNEL // 2 + 1, "channels": hg.FEATURES,
                "feature_layer": hg.FEATURE_LAYER, "table_width": hg.TABLE_WIDTH,
                "input_bytes": hg.L_MAX, "objective": "next-byte cross-entropy plus 0.1 x squared log-normaliser, no label",
                "logit_floor": hg.LOGIT_FLOOR, "normaliser_weight": hg.NORMALISER_WEIGHT,
                "trained_on": "training part of the fitting side"}
    model, history = hg.train_byte_model(split, seed=args.seed, epochs=args.epochs, batch=64, lr=2e-3,
                                         weight_decay=0.01, threads=args.threads)
    out = lm_dir(args.seed)
    torch.save(model.state_dict(), os.path.join(out, "model.pt"))
    table = model.table.weight.detach().numpy().astype("<f4")
    assert not table[0].any()
    table.tofile(os.path.join(out, "table.bin"))

    _, ByteGraph = hg.build_byte_model()
    rng = np.random.default_rng(args.seed)
    calibration = np.sort(rng.choice(np.flatnonzero(split.train), size=256, replace=False))
    files = {}
    for name, with_logits, outputs in (("byte-ent", True, ["h", "y"]), ("byte-feat", False, ["h"])):
        float_path = os.path.join(out, f"{name}.f32.onnx")
        int8_path = os.path.join(out, f"{name}.int8.onnx")
        hg.export_onnx(ByteGraph(model, with_logits).eval(),
                       (1, hg.TABLE_WIDTH, hg.ROWS_BYTE, hg.L_MAX), outputs, float_path)
        images = [hg.byte_image(table, split.lines.ids[calibration[i:i + hg.ROWS_BYTE]], hg.ROWS_BYTE)
                  for i in range(0, len(calibration), hg.ROWS_BYTE)]
        hg.quantize(float_path, int8_path, images)
        files[name] = {"f32_sha256": sha256_of(float_path), "int8_sha256": sha256_of(int8_path),
                       "int8_bytes": os.path.getsize(int8_path)}
    record = {"task": "npu-log-decision 2.16", "step": "byte model", **split.record(), **environment(),
              "settings": settings, "history": history,
              "parameters": {"graph": int(sum(p.numel() for n, p in model.named_parameters() if not n.startswith("table"))),
                             "byte_table": int(model.table.weight.numel())},
              "calibration_lines": 256, "files": files, "table_sha256": sha256_of(os.path.join(out, "table.bin")),
              "seconds": time.perf_counter() - started}
    write_json(os.path.join(out, "record.json"), record)
    print(f"byte model seed {args.seed}: {record['parameters']}, {record['seconds']:.0f} s")


# --------------------------------------------------------------------------------------
# Step 2: byte features and entropies (float and 8-bit), the patchers, patch statistics
# --------------------------------------------------------------------------------------

def feature_dir(seed: int) -> str:
    return hg.path("features", f"s{seed}", "x")[:-2]


def patch_stats(lines: hg.Lines, starts: list[np.ndarray]) -> dict:
    counts = np.array([len(s) for s in starts])
    lengths = np.concatenate([np.diff(np.append(s, n)) for s, n in zip(starts, lines.lens) if n > 0])
    uncapped_last = np.array([n - s[-1] for s, n in zip(starts, lines.lens) if n > 0])
    return {"lines": len(lines), "patches_mean": float(counts.mean()),
            "counts_histogram": np.bincount(counts, minlength=hg.P_MAX + 1).tolist(),
            "patches_p50_p95_max": [float(np.percentile(counts, 50)), float(np.percentile(counts, 95)), int(counts.max())],
            "patch_bytes_mean": float(lengths.mean()),
            "patch_bytes_p05_p50_p95_max": [float(v) for v in np.percentile(lengths, [5, 50, 95])] + [int(lengths.max())],
            "lines_at_patch_limit": int((counts == hg.P_MAX).sum()),
            "lines_whose_last_patch_exceeds_max_patch": int((uncapped_last > hg.MAX_PATCH).sum()),
            "lines_longer_than_input": int((lines.full_bytes > hg.L_MAX).sum()),
            "line_bytes_p50_p95_p99_max": [float(v) for v in np.percentile(lines.full_bytes, [50, 95, 99])] + [int(lines.full_bytes.max())]}


def step_features(args) -> None:
    import torch

    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    split = hg.Split()
    model = load_byte_model(args.seed)
    out = feature_dir(args.seed)
    table = np.fromfile(os.path.join(lm_dir(args.seed), "table.bin"), dtype="<f4").reshape(256, hg.TABLE_WIDTH)
    probe_rows = hg.read_probes()
    ait_texts, ait_entries = hg.ait_sample()
    sets = {"csic": split.lines, "probes": hg.Lines([r["text"] for r in probe_rows]), "ait": hg.Lines(ait_texts)}

    ent = {}
    # Computed once; a second call reads the files (delete them to compute again).
    sess = None
    for name, precision in [(n, "f32") for n in sets] + [("csic", "int8"), ("probes", "int8")]:
        feat_path = os.path.join(out, f"{name}-feat-{precision}.npy")
        ent_path = os.path.join(out, f"{name}-ent-{precision}.npy")
        if os.path.exists(feat_path) and os.path.exists(ent_path):
            ent[name, precision] = np.load(ent_path)
            assert len(ent[name, precision]) == int(sets[name].offsets[-1])
            continue
        if precision == "f32":
            feats, ent[name, precision] = hg.float_byte_outputs(model, sets[name])
        else:
            sess = sess or hg.session(os.path.join(lm_dir(args.seed), "byte-ent.int8.onnx"), args.threads)
            feats, ent[name, precision] = hg.onnx_byte_outputs(sess, table, sets[name], True)
        np.save(feat_path, feats)
        np.save(ent_path, ent[name, precision])
        print(f"byte features of {name}, {precision}: {feats.shape}")
        del feats

    # The budget: the mean patch count of the fixed-stride patcher on the training lines.
    train_rows = np.flatnonzero(split.train)
    csic = sets["csic"]
    target = float(np.mean([len(hg.starts_fixed(int(n))) for n in csic.lens[train_rows]]))
    settings = {"fixed": hg.STRIDE}
    for rule in ("jump", "global"):
        settings[f"entropy-{rule}"] = hg.calibrate_threshold(csic, train_rows, ent["csic", "f32"], rule, target)
    means = {m: float(np.mean([len(hg.starts_delimiter(csic.raw(r), m)) for r in train_rows])) for m in range(1, 17)}
    settings["delimiter"] = min(means, key=lambda m: abs(means[m] - target))
    print(f"budget: {target:.2f} patches per training line; settings {settings}; delimiter means {means}")

    report = {"task": "npu-log-decision 2.16", "step": "patching", "seed": args.seed,
              "budget_patches_per_training_line": target, "settings": settings,
              "delimiters": hg.DELIMITERS.decode("ascii"), "delimiter_mean_by_min_len": means,
              "max_patch_bytes": hg.MAX_PATCH, "patch_limit": hg.P_MAX, "input_bytes": hg.L_MAX,
              "ait_entries": hg.AIT_ENTRIES, "ait_lines_per_entry": hg.AIT_LINES_PER_ENTRY, "stats": {}}
    patchers = ("fixed", "delimiter", "entropy-jump", "entropy-global")
    starts = {}
    for name, lines in sets.items():
        for patcher in patchers:
            starts[name, patcher] = hg.all_starts(lines, patcher, settings[patcher], ent[name, "f32"])
            block = patch_stats(lines, starts[name, patcher])
            if name == "csic":
                for part, mask in (("training", split.train), ("held-out", split.held)):
                    block[f"patches_mean_{part}"] = float(np.mean([len(starts[name, patcher][r]) for r in np.flatnonzero(mask)]))
            if name == "ait":
                block["by_entry"] = {}
                for entry in hg.AIT_ENTRIES:
                    rows = [i for i, e in enumerate(ait_entries) if e == entry]
                    counts = np.array([len(starts[name, patcher][i]) for i in rows])
                    sizes = lines.lens[rows]
                    block["by_entry"][entry] = {
                        "lines": len(rows), "bytes_mean": float(sizes.mean()),
                        "patches_mean": float(counts.mean()),
                        "bytes_per_patch": float(sizes.sum() / max(counts.sum(), 1)),
                        "lines_longer_than_input": int((lines.full_bytes[rows] > hg.L_MAX).sum()),
                        "lines_at_patch_limit": int((counts == hg.P_MAX).sum())}
            report["stats"][f"{name}/{patcher}"] = block
            print(f"{name} {patcher}: {block['patches_mean']:.2f} patches per line, {block['patch_bytes_mean']:.2f} bytes per patch, "
                  f"at the patch limit {block['lines_at_patch_limit']}, longer than the input {block['lines_longer_than_input']}")
    # Entropy of the float model per source: how surprised it is.
    report["entropy_nats_mean"] = {name: float(ent[name, "f32"].mean()) for name in sets}
    report["entropy_nats_mean_csic_training"] = float(np.concatenate(
        [ent["csic", "f32"][int(csic.offsets[r]):int(csic.offsets[r + 1])] for r in train_rows]).mean())
    report["entropy_nats_mean_csic_held_out"] = float(np.concatenate(
        [ent["csic", "f32"][int(csic.offsets[r]):int(csic.offsets[r + 1])] for r in np.flatnonzero(split.held)]).mean())
    report["entropy_nats_mean_ait_by_entry"] = {
        entry: float(np.concatenate([ent["ait", "f32"][int(sets["ait"].offsets[i]):int(sets["ait"].offsets[i + 1])]
                                     for i, e in enumerate(ait_entries) if e == entry]).mean())
        for entry in hg.AIT_ENTRIES}
    # 8-bit against float: the same boundaries?
    for rule in ("jump", "global"):
        patcher = f"entropy-{rule}"
        int8 = hg.all_starts(csic, patcher, settings[patcher], ent["csic", "int8"])
        same = sum(np.array_equal(a, b) for a, b in zip(starts["csic", patcher], int8))
        report["stats"][f"csic/{patcher}"]["lines_with_the_same_boundaries_from_the_8bit_graph"] = int(same)
        report["stats"][f"csic/{patcher}"]["patches_mean_from_the_8bit_graph"] = float(np.mean([len(s) for s in int8]))
        print(f"{patcher}: {same} of {len(csic)} CSIC lines have the same boundaries from the 8-bit graph")
    diff = np.abs(ent["csic", "int8"] - ent["csic", "f32"])
    report["entropy_8bit_minus_float_abs_mean_p99"] = [float(diff.mean()), float(np.percentile(diff, 99))]

    # Example lines for the pictures.
    examples = []
    wanted = [("csic", int(np.flatnonzero(split.train & ~split.data.bad & (csic.lens > 90) & (csic.lens < 130))[0])),
              ("csic", int(np.flatnonzero(split.held & split.data.bad & (csic.lens > 110) & (csic.lens < 170))[0]))]
    seen_entries = set()
    for i, entry in enumerate(ait_entries):
        if entry not in seen_entries and 60 < sets["ait"].lens[i] < 190:
            seen_entries.add(entry)
            if entry.endswith(("horde-access.log", "audit.log", "auth.log", "dnsmasq.log")):
                wanted.append(("ait", i))
    for name, row in wanted:
        lines = sets[name]
        at, n = int(lines.offsets[row]), int(lines.lens[row])
        examples.append({"source": name, "entry": ait_entries[row] if name == "ait" else "CSIC 2010",
                         "bytes": lines.raw(row).tolist(), "entropy": ent[name, "f32"][at:at + n].tolist(),
                         "starts": {p: starts[name, p][row].tolist() for p in patchers}})
    report["examples"] = examples
    report["seconds"] = time.perf_counter() - started
    write_json(os.path.join(out, "patching.json"), report)
    print(f"features and patching: {report['seconds']:.0f} s")
