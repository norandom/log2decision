"""Steps of the hierarchical encoder gate (task 2.16). Development only.

    uv run python hg_run.py bytelm   --seed 0
    uv run python hg_run.py features --seed 0
    uv run python hg_run.py variant  --name entropy --patcher entropy-jump --seed 0
    uv run python hg_run.py reference
    uv run python hg_run.py npu-fixture --variant entropy-s0
    uv run python hg_run.py npu-stages  --variant entropy-s0   (after the Rust test ran)
    uv run python hg_run.py npu-compare --variant entropy-s0

Everything is written below `hg.ROOT` (`D:\\BuildArtifacts\\log2decision\\task-2.16`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import time
from importlib.metadata import version

import numpy as np

import hg
import l2dsci

from hg_features import (
    environment, feature_dir, lm_dir, load_byte_model, patch_stats, read_json, sha256_of,
    step_bytelm, step_features, write_json,
)
from hg_variant import pooled_batches, ragged_batches, step_variant, write_export


# --------------------------------------------------------------------------------------
# Step 4: the reference rows (published encoder, random unit vectors, baseline)
# --------------------------------------------------------------------------------------

def step_reference(args) -> None:
    split = hg.Split()
    data = split.data
    published_dir = r"D:\BuildArtifacts\log2decision\task-2.15\vectors"
    with open(os.path.join(published_dir, "csic.jsonl"), encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    assert [r["text"] for r in rows] == data.texts, "the export of task 2.15 is in another order"
    published = np.fromfile(os.path.join(published_dir, "csic.f32"), dtype="<f4").reshape(len(rows), -1)
    rng = np.random.default_rng(20261114)
    random = rng.standard_normal(published.shape).astype(np.float32)
    out = {"published_npu_vectors": hg.triage(published, split, cv5=False),
           "random_unit_vectors": hg.triage(random, split, cv5=True), "baseline": {}}
    mixed = set(data.mixed_groups)
    held_groups = [g for g, h in zip(data.groups, split.held) if h]
    for routing in ("strip", "keep"):
        feature_rows = l2dsci.hashed_rows(data.texts, routing)
        model = l2dsci.fit_logreg(feature_rows[split.fit], data.bad[split.fit], l2=1.0)
        result = l2dsci.metrics(model.predict_proba(feature_rows[split.held])[:, 1], data.bad[split.held], held_groups, mixed)
        out["baseline"][routing] = {"roc_auc": result["cross_endpoint"]["roc_auc"],
                                    "per_group": {g: b.get("roc_auc") for g, b in result["per_group"].items()}}
    write_json(hg.path("reference", "triage.json"), out)
    print(json.dumps(out, indent=1))


# --------------------------------------------------------------------------------------
# Step 5: the files of the NPU test, and the comparison of what it wrote
# --------------------------------------------------------------------------------------

def step_npu_fixture(args) -> None:
    variant = hg.path("variants", args.variant, "x")[:-2]
    record = read_json(os.path.join(variant, "record.json"))
    seed = record["settings"]["byte_model_seed"]
    patcher = record["settings"]["patcher"]
    out = hg.path("npu", args.variant, "x")[:-2]
    byte_graph = "byte-ent" if patcher.startswith("entropy") else "byte-feat"
    shutil.copyfile(os.path.join(lm_dir(seed), f"{byte_graph}.int8.onnx"), os.path.join(out, "byte.int8.onnx"))
    shutil.copyfile(os.path.join(lm_dir(seed), "table.bin"), os.path.join(out, "table.bin"))
    shutil.copyfile(os.path.join(variant, "line.int8.onnx"), os.path.join(out, "line.int8.onnx"))
    split = hg.Split()
    probe_rows = hg.read_probes()
    texts = split.data.texts + [r["text"] for r in probe_rows]
    with open(os.path.join(out, "texts.jsonl"), "w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(json.dumps(text, ensure_ascii=False) + "\n")
    reference = hg.path("vectors", f"{args.variant}-int8", "x")[:-2]
    both = np.concatenate([np.fromfile(os.path.join(reference, f"{which}.f32"), dtype="<f4") for which in ("csic", "probes")])
    both.astype("<f4").tofile(os.path.join(out, "reference.f32"))
    layout = {"variant": args.variant, "patcher": patcher, "patcher_setting": record["settings"]["patcher_setting"],
              "input_bytes": hg.L_MAX, "patch_limit": hg.P_MAX, "max_patch_bytes": hg.MAX_PATCH,
              "stride": hg.STRIDE, "delimiters": hg.DELIMITERS.decode("ascii"),
              "table_width": hg.TABLE_WIDTH, "features": hg.FEATURES, "dimension": hg.OUTPUT_DIM,
              "byte_rows": hg.ROWS_BYTE, "patch_rows": hg.ROWS_PATCH, "texts": len(texts),
              "csic_texts": len(split.data.texts), "byte_outputs": ["h", "y"] if byte_graph == "byte-ent" else ["h"]}
    if byte_graph == "byte-ent":
        # The step of the 8-bit logits: the Rust side takes the exponentials from a table.
        import onnx
        from onnx import numpy_helper

        graph = onnx.load(os.path.join(out, "byte.int8.onnx")).graph
        constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
        (node,) = [n for n in graph.node if n.op_type == "DequantizeLinear" and n.output[0] == "y"]
        layout["logit_scale"] = float(constants[node.input[1]])
        layout["logit_zero_point"] = int(constants[node.input[2]])
    write_json(os.path.join(out, "layout.json"), layout)
    print(f"wrote the NPU fixture of {args.variant} to {out}: {layout}")


def step_npu_compare(args) -> None:
    """Compares the vectors and patch boundaries the Rust test wrote with the Python
    8-bit reference, and writes an export directory of the NPU vectors for the
    qualification scripts."""
    out = hg.path("npu", args.variant, "x")[:-2]
    layout = read_json(os.path.join(out, "layout.json"))
    n, c = layout["texts"], layout["csic_texts"]
    npu = np.fromfile(os.path.join(out, "npu.f32"), dtype="<f4").reshape(n, -1)
    ref = np.fromfile(os.path.join(out, "reference.f32"), dtype="<f4").reshape(n, -1)
    cosine = np.sum(npu.astype(np.float64) * ref.astype(np.float64), axis=1)
    identical = int((npu == ref).all(axis=1).sum())
    print(f"NPU against the Python 8-bit reference, {n} texts: bit-identical vectors {identical}; cosine min {cosine.min():.6f}, "
          f"p01 {np.percentile(cosine, 1):.6f}, median {np.median(cosine):.6f}; below 0.999: {int((cosine < 0.999).sum())}, below 0.99: {int((cosine < 0.99).sum())}")
    reference = hg.path("vectors", f"{args.variant}-int8", "x")[:-2]
    with open(os.path.join(reference, "csic.jsonl"), encoding="utf-8") as handle:
        ref_patches = [json.loads(line)["patches"] for line in handle]
    with open(os.path.join(reference, "probes.jsonl"), encoding="utf-8") as handle:
        ref_patches += [json.loads(line)["patches"] for line in handle]
    npu_patches = np.fromfile(os.path.join(out, "npu-patches.u32"), dtype="<u4")
    same = int((npu_patches == np.array(ref_patches)).sum())
    print(f"lines with the same patch count as the reference: {same} of {n}")
    target = hg.path("vectors", f"{args.variant}-npu", "x")[:-2]
    for file_name in ("csic.jsonl", "probes.jsonl", "record.json"):
        shutil.copyfile(os.path.join(reference, file_name), os.path.join(target, file_name))
    npu[:c].astype("<f4").tofile(os.path.join(target, "csic.f32"))
    npu[c:].astype("<f4").tofile(os.path.join(target, "probes.f32"))
    write_json(os.path.join(out, "compare.json"), {
        "texts": n, "bit_identical_vectors": identical, "cosine_min": float(cosine.min()),
        "cosine_p01": float(np.percentile(cosine, 1)), "cosine_median": float(np.median(cosine)),
        "below_0.999": int((cosine < 0.999).sum()), "below_0.99": int((cosine < 0.99).sum()),
        "same_patch_count": same})


def step_npu_stages(args) -> None:
    """Where do the NPU and ONNX Runtime's CPU run of the same 8-bit graphs part? Reads
    the stage outputs the Rust test wrote (`stage_outputs_for_the_comparison`) for the
    first lines of the fixture and runs the same graphs on the same inputs here."""
    out = hg.path("npu", args.variant, "x")[:-2]
    layout = read_json(os.path.join(out, "layout.json"))
    rows_b, rows_p = layout["byte_rows"], layout["patch_rows"]
    table = np.fromfile(os.path.join(out, "table.bin"), dtype="<f4").reshape(256, hg.TABLE_WIDTH)
    with open(os.path.join(out, "texts.jsonl"), encoding="utf-8") as handle:
        texts = [json.loads(line) for line in handle][:rows_p]
    lines = hg.Lines(texts)
    byte = hg.session(os.path.join(out, "byte.int8.onnx"), args.threads)
    line = hg.session(os.path.join(out, "line.int8.onnx"), args.threads)
    import onnx
    from onnx import numpy_helper

    def step_of(model_path, tensor):
        graph = onnx.load(model_path).graph
        constants = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
        (node,) = [n for n in graph.node if n.op_type == "DequantizeLinear" and n.output[0] == tensor]
        return float(constants[node.input[1]])

    def compare(name, npu, cpu, step):
        steps = np.abs(npu.astype(np.float64) - cpu.astype(np.float64)) / step
        print(f"{name}: {npu.size} values, 8-bit step {step:.5f}; equal {float((steps < 0.01).mean()):.4f}, "
              f"one step apart {float(((steps >= 0.01) & (steps < 1.5)).mean()):.4f}, further {float((steps >= 1.5).mean()):.4f}; "
              f"largest difference {steps.max():.1f} steps, mean {steps.mean():.3f} steps")
        return {"values": int(npu.size), "step": step, "equal": float((steps < 0.01).mean()),
                "one_step": float(((steps >= 0.01) & (steps < 1.5)).mean()), "further": float((steps >= 1.5).mean()),
                "largest_steps": float(steps.max()), "mean_steps": float(steps.mean())}

    report = {}
    cpu = byte.run(None, {"x": hg.byte_image(table, lines.ids[:rows_b], rows_b)})
    valid = np.zeros((1, 1, rows_b, hg.L_MAX), dtype=bool)
    for row in range(rows_b):
        valid[0, 0, row, :lines.lens[row]] = True
    for index, name in enumerate(layout["byte_outputs"]):
        npu = np.fromfile(os.path.join(out, f"npu-stage-{name}.f32"), dtype="<f4").reshape(cpu[index].shape)
        step = step_of(os.path.join(out, "byte.int8.onnx"), name)
        report[f"byte graph, output {name}, all positions"] = compare(f"byte graph, output {name}, all positions", npu, cpu[index], step)
        mask = np.broadcast_to(valid, npu.shape)
        report[f"byte graph, output {name}, positions of the lines"] = compare(
            f"byte graph, output {name}, positions of the lines", npu[mask], cpu[index][mask], step)
    patch_image = np.fromfile(os.path.join(out, "npu-stage-p.f32"), dtype="<f4").reshape(1, hg.FEATURES, rows_p, hg.P_MAX)
    npu_e = np.fromfile(os.path.join(out, "npu-stage-e.f32"), dtype="<f4").reshape(1, hg.OUTPUT_DIM, rows_p, 1)
    cpu_e = line.run(None, {"x": patch_image})[0]
    report["line graph on the NPU's patch image"] = compare(
        "line graph on the NPU's patch image", npu_e, cpu_e, step_of(os.path.join(out, "line.int8.onnx"), "e"))
    cosine = np.sum(l2dsci.l2n(npu_e[0, :, :, 0].T) * l2dsci.l2n(cpu_e[0, :, :, 0].T), axis=1)
    print(f"line graph on the same patch image, NPU against CPU: cosine min {cosine.min():.6f}, median {np.median(cosine):.6f}")
    report["line graph cosine min and median"] = [float(cosine.min()), float(np.median(cosine))]
    write_json(os.path.join(out, "stages.json"), report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["bytelm", "features", "variant", "reference", "npu-fixture", "npu-compare", "npu-stages"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lm-seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--name")
    parser.add_argument("--patcher", choices=["fixed", "delimiter", "entropy-jump", "entropy-global", "flat"])
    parser.add_argument("--objective", choices=["contrastive", "masked"], default="contrastive")
    parser.add_argument("--label-weight", type=float, default=0.0)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--mask-rate", type=float, default=0.3)
    parser.add_argument("--boundary-drop", type=float, default=0.0,
                        help="share of the patch boundaries each view loses at random (not for the flat control)")
    parser.add_argument("--variant")
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 8 if args.step == "bytelm" else 12
    {"bytelm": step_bytelm, "features": step_features, "variant": step_variant, "reference": step_reference,
     "npu-fixture": step_npu_fixture, "npu-compare": step_npu_compare, "npu-stages": step_npu_stages}[args.step](args)


if __name__ == "__main__":
    main()
