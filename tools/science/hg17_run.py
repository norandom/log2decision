"""Steps of the stability gate of the entropy-patch encoder (task 2.17). Development only.

Every step is one process, runs under a memory limit (`--memory-gib`, default 6) as a
Windows job object, takes the project's lock for hungry processes, and records its peak
memory. Run alone on the machine, one step at a time (`hg17_sweep.ps1`).

    uv run python hg17_run.py prepare
    uv run python hg17_run.py bytes   --fold 0 --seed 0 [--tag repeat]
    uv run python hg17_run.py line    --fold 0 --seed 0 --variant mask [--tag repeat]
    uv run python hg17_run.py eval    --fold 0 --seed 0 --variant mask
    uv run python hg17_run.py refs
    uv run python hg17_run.py determinism --fold 0 --seed 0 --variant mask
    uv run python hg17_run.py npu-fixture --fold 0 --seed 0 --variant mask
    uv run python hg17_run.py npu-compare --fold 0 --seed 0 --variant mask
    uv run python hg17_run.py export  --fold 0 --seed 0 --variant mask   (layout of the q-scripts)
    uv run python hg17_run.py summary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import time
from importlib.metadata import version

import numpy as np

import hg
import hg17
import l2dsci
import memguard

from hg17_training import (
    LINE, LM, VARIANTS, enc_dir, environment, model_dir, params_of, sha256_file,
    step_bytes, step_line, step_prepare,
)
from hg17_evaluation import (
    classify, evaluate, folding, pairs, spectrum, step_determinism, step_eval, step_refs,
)


# --------------------------------------------------------------------------------------
# NPU: the fixture of the Rust test, and the comparison of what it wrote
# --------------------------------------------------------------------------------------

def step_npu_fixture(args) -> dict:
    edir = enc_dir(args.fold, args.seed)
    mdir = model_dir(args.fold, args.seed)
    out = hg17.path("npu", f"f{args.fold}-s{args.seed}-{args.variant}", "x")[:-2]
    shutil.copyfile(os.path.join(mdir, "byte.int8.onnx"), os.path.join(out, "byte.int8.onnx"))
    shutil.copyfile(os.path.join(mdir, "table.bin"), os.path.join(out, "table.bin"))
    shutil.copyfile(os.path.join(mdir, args.variant, "line.int8.onnx"), os.path.join(out, "line.int8.onnx"))
    texts = []
    for name in ("csic", "probes"):
        c = hg17.Corpus(name)
        texts += [bytes(c.raw(i)).decode("utf-8") for i in range(len(c))]
    with open(os.path.join(out, "texts.jsonl"), "w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(json.dumps(text, ensure_ascii=False) + "\n")
    both = np.concatenate([np.fromfile(os.path.join(edir, args.variant, f"{n}-int8.f32"), dtype="<f4") for n in ("csic", "probes")])
    both.astype("<f4").tofile(os.path.join(out, "reference-raw.f32"))
    with open(os.path.join(out, "reference-starts.i32"), "wb") as handle:
        for n in ("csic", "probes"):
            handle.write(open(os.path.join(edir, f"{n}-starts.i32"), "rb").read())
    counts = np.concatenate([np.fromfile(os.path.join(edir, f"{n}-patches-int8.counts.i32"), dtype="<i4") for n in ("csic", "probes")])
    counts.astype("<u4").tofile(os.path.join(out, "reference-patches.u32"))
    record = hg17.read_json(os.path.join(edir, "bytes.json"))
    scale, zero = hg17.dequantize_scale(os.path.join(out, "byte.int8.onnx"), "y")
    hg17.exp_table(scale).astype("<f8").tofile(os.path.join(out, "exp-table.f64"))
    layout = {"variant": f"f{args.fold}-s{args.seed}-{args.variant}", "patcher": "entropy-jump",
              "patcher_setting": record["patching"]["threshold"], "input_bytes": hg17.L_MAX, "patch_limit": hg17.P_MAX,
              "max_patch_bytes": hg17.MAX_PATCH, "stride": hg.STRIDE, "delimiters": hg.DELIMITERS.decode("ascii"),
              "table_width": hg17.TABLE_WIDTH, "features": hg17.FEATURES, "dimension": hg17.OUTPUT_DIM,
              "byte_rows": hg17.ROWS_BYTE, "patch_rows": hg17.ROWS_PATCH, "texts": len(texts),
              "csic_texts": len(hg17.Corpus("csic")), "byte_outputs": ["h", "y"], "logit_scale": scale,
              "logit_zero_point": zero, "line_output": "positions"}
    hg17.write_json(os.path.join(out, "layout.json"), layout)
    print(f"NPU fixture in {out}")
    return layout


def step_npu_compare(args) -> dict:
    out = hg17.path("npu", f"f{args.fold}-s{args.seed}-{args.variant}", "x")[:-2]
    layout = hg17.read_json(os.path.join(out, "layout.json"))
    n, c = layout["texts"], layout["csic_texts"]
    npu = np.fromfile(os.path.join(out, "npu-raw.f32"), dtype="<f4").reshape(n, -1)
    ref = np.fromfile(os.path.join(out, "reference-raw.f32"), dtype="<f4").reshape(n, -1)
    cosine = np.sum(l2dsci.l2n(npu).astype(np.float64) * l2dsci.l2n(ref), axis=1)
    identical = int((npu == ref).all(axis=1).sum())
    ref_counts = np.fromfile(os.path.join(out, "reference-patches.u32"), dtype="<u4")
    npu_counts = np.fromfile(os.path.join(out, "npu-patches.u32"), dtype="<u4")
    ref_starts = np.fromfile(os.path.join(out, "reference-starts.i32"), dtype="<i4")
    npu_starts = np.fromfile(os.path.join(out, "npu-starts.u32"), dtype="<u4").astype(np.int64)
    same_cuts = 0
    if len(npu_starts) == len(ref_starts) and (npu_counts == ref_counts).all():
        offsets = np.concatenate([[0], np.cumsum(ref_counts.astype(np.int64))])
        same_cuts = int(sum(np.array_equal(ref_starts[offsets[i]:offsets[i + 1]], npu_starts[offsets[i]:offsets[i + 1]]) for i in range(n)))
    else:
        same_cuts = int((npu_counts == ref_counts).sum())     # an upper bound
    result = {"texts": n, "bit_identical_raw_vectors": identical, "cosine_min": float(cosine.min()),
              "cosine_p01": float(np.percentile(cosine, 1)), "cosine_median": float(np.median(cosine)),
              "lines_with_identical_cuts": same_cuts, "same_patch_count": int((npu_counts == ref_counts).sum())}
    hg17.write_json(os.path.join(out, "compare.json"), result)
    edir = os.path.join(enc_dir(args.fold, args.seed), args.variant)
    npu[:c].astype("<f4").tofile(os.path.join(edir, "csic-npu.f32"))
    npu[c:].astype("<f4").tofile(os.path.join(edir, "probes-npu.f32"))
    print(json.dumps(result, indent=1))
    return result


def step_export(args) -> dict:
    """The layout the qualification scripts read (`hg_run.write_export`), unit vectors."""
    edir = enc_dir(args.fold, args.seed)
    labels = hg17.Labels()
    probe_rows = [json.loads(line) for line in open(hg17.path("data", "probes.jsonl"), encoding="utf-8")]
    corpus, probes = hg17.Corpus("csic"), hg17.Corpus("probes")
    counts = {n: np.fromfile(os.path.join(edir, f"{n}-patches-int8.counts.i32"), dtype="<i4") for n in ("csic", "probes")}
    line_record = hg17.read_json(os.path.join(edir, args.variant, "line.json"))
    written = []
    for precision in ("f32", "int8", "npu"):
        src = os.path.join(edir, args.variant, f"csic-{precision}.f32")
        if not os.path.exists(src):
            continue
        out = hg17.path("vectors", f"f{args.fold}-s{args.seed}-{args.variant}-{precision}", "x")[:-2]
        for n in ("csic", "probes"):
            raw = np.fromfile(os.path.join(edir, args.variant, f"{n}-{precision}.f32"), dtype="<f4").reshape(-1, hg17.OUTPUT_DIM)
            l2dsci.l2n(raw).astype("<f4").tofile(os.path.join(out, f"{n}.f32"))
        with open(os.path.join(out, "csic.jsonl"), "w", encoding="utf-8") as handle:
            for i in range(len(corpus)):
                long = bool(corpus.full_bytes[i] > hg17.L_MAX)
                handle.write(json.dumps({"i": i, "text": bytes(corpus.raw(i)).decode("utf-8"),
                                         "label": "bad" if labels.bad[i] else "good", "group": labels.groups[i],
                                         "empty": bool(corpus.lens[i] == 0), "part_bytes": int(corpus.full_bytes[i]),
                                         "read_bytes": int(corpus.lens[i]), "truncated": long, "text_longer_than_input": long,
                                         "patches": int(counts["csic"][i])}, ensure_ascii=False) + "\n")
        with open(os.path.join(out, "probes.jsonl"), "w", encoding="utf-8") as handle:
            for i, row in enumerate(probe_rows):
                long = bool(probes.full_bytes[i] > hg17.L_MAX)
                handle.write(json.dumps(dict(row, empty=bool(probes.lens[i] == 0), part_bytes=int(probes.full_bytes[i]),
                                             read_bytes=int(probes.lens[i]), truncated=long, text_longer_than_input=long,
                                             patches=int(counts["probes"][i])), ensure_ascii=False) + "\n")
        # The qualification scripts read the held-out endpoints and the validation paths
        # from the record: here the fold's endpoints with both labels; 2.17 has no
        # validation part (the scripts still mark every fifth single-label path so).
        # The counts are the scripts' own partition (q3 checks them): held-out = the
        # fold's mixed endpoints, "validation" = every fifth single-label path in byte
        # order, the rest "training"; labels only, the encoder trained on the whole
        # fitting side of the fold.
        held_mixed = sorted(set(labels.group_array[labels.held(args.fold) & labels.mixed]))
        single = sorted({g for g in labels.groups if g not in set(labels.mixed_groups)}, key=lambda g: g.encode())
        in_held = np.isin(labels.group_array, held_mixed)
        in_val = np.isin(labels.group_array, single[0::5])
        record = dict(line_record, precision=precision,
                      split={"name": "cv5", "fold": args.fold, "held_out_mixed_paths": held_mixed, "held_out_logs": int(in_held.sum())},
                      training={"chosen_epoch": line_record["settings"]["epochs"]})
        record["settings"] = dict(line_record["settings"], validation_mixed_paths=[], validation_logs=int(in_val.sum()),
                                  training_logs=int((~in_held & ~in_val).sum()), routing="keep (the whole line)")
        hg17.write_json(os.path.join(out, "record.json"), {"models": [record]})
        written.append(out)
    return {"written": written}


# --------------------------------------------------------------------------------------
# summary: means and spread over folds and seeds
# --------------------------------------------------------------------------------------

def step_summary(args) -> dict:
    rows = []
    enc_root = hg17.path("enc", "x")[:-2]
    for name in sorted(os.listdir(enc_root)):
        if name.count("-") != 1:
            continue
        fold, seed = int(name.split("-")[0][1:]), int(name.split("-")[1][1:])
        for variant in VARIANTS:
            file_path = os.path.join(enc_root, name, variant, "eval.json")
            if os.path.exists(file_path):
                rows.append((variant, fold, seed, hg17.read_json(file_path)))
    refs = hg17.read_json(hg17.path("refs", "refs.json")) if os.path.exists(hg17.path("refs", "refs.json")) else None

    def stats(values):
        v = np.array(values, dtype=np.float64)
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}

    def pick(block):
        c, s, p = block["classify"], block["spectrum"], block["pairs"]
        return {"unseen_linear": c["unseen"]["linear"], "unseen_boosted": c["unseen"]["boosted"], "unseen_knn11": c["unseen"]["knn11"],
                "seen_linear": c["seen"]["linear"], "seen_boosted": c["seen"]["boosted"],
                "components_95": s["components_95"], "spectrum_entropy_bits": s["spectrum_entropy_bits"],
                "sign_kept_weighted": s["sign_kept_weighted"], "cosine_of_differences": s["cosine_of_differences"],
                "attack_cosine_median": p["all"].get("attack_cosine_median"), "control_cosine_median": p["all"].get("control_cosine_median"),
                "pairs_auc_attack_further": p["all"].get("auc_attack_further"),
                "pairs_auc_attack_further_held_fold": p["held_fold"].get("auc_attack_further"),
                "distinct_vectors": block["folding"]["distinct_vectors"]}

    summary = {}
    for variant in VARIANTS:
        for precision in ("f32", "int8", "npu"):
            picked = [(f, s, pick(r[precision])) for v, f, s, r in rows if v == variant and precision in r]
            if not picked:
                continue
            keys = picked[0][2].keys()
            block = {k: stats([p[k] for _, _, p in picked if p[k] is not None]) for k in keys}
            block["per_fold_unseen_boosted_mean"] = {f"f{f}": float(np.mean([p["unseen_boosted"] for ff, _, p in picked if ff == f]))
                                                      for f in sorted({f for f, _, _ in picked})}
            block["per_fold_unseen_linear_mean"] = {f"f{f}": float(np.mean([p["unseen_linear"] for ff, _, p in picked if ff == f]))
                                                     for f in sorted({f for f, _, _ in picked})}
            # The spread over seeds alone: the standard deviation inside each fold, averaged.
            folds_seen = sorted({f for f, _, _ in picked})
            for name in ("unseen_linear", "unseen_boosted"):
                block[f"{name}_mean_within_fold_sd"] = float(np.mean(
                    [np.std([p[name] for ff, _, p in picked if ff == f], ddof=1) for f in folds_seen]))
            block["spread_note"] = "std is over folds x seeds; *_mean_within_fold_sd is the spread over seeds alone"
            summary[f"{variant}/{precision}"] = block
    if refs:
        # The published encoder's linear head and the baseline do not depend on the seed:
        # one value per fold, so their spread is over the 5 folds (n = 5), not over 15
        # copies. The boosted trees and the seen folds do take the seed; they keep n = 15.
        picked = [pick(v) for v in refs["published"].values()]
        block = {k: stats([p[k] for p in picked if p[k] is not None]) for k in picked[0]}
        for name in ("unseen_linear", "seen_linear", "unseen_knn11", "components_95", "spectrum_entropy_bits",
                     "sign_kept_weighted", "cosine_of_differences", "distinct_vectors"):
            block[name] = stats([pick(refs["published"][f"f{f}-s0"])[name] for f in range(5)])
        block["per_fold_unseen_linear_mean"] = {
            f"f{f}": float(np.mean([refs["published"][f"f{f}-s{s}"]["classify"]["unseen"]["linear"] for s in range(3)])) for f in range(5)}
        block["spread_note"] = "linear, neighbours and geometry: n = 5 folds (seed-free); boosted and seen boosted: n = 15"
        summary["published (NPU vectors of task 2.15)"] = block
        summary["baseline scorer"] = {"unseen": stats([refs["baseline"][f"f{f}-s0"]["unseen"] for f in range(5)]),
                                      "seen": stats([v["seen"] for v in refs["baseline"].values()]),
                                      "per_fold_unseen": {f"f{f}": refs["baseline"][f"f{f}-s0"]["unseen"] for f in range(5)},
                                      "spread_note": "unseen: n = 5 folds (the baseline has no seed); seen: n = 15 (the seed draws the stratified folds)"}
    hg17.write_json(hg17.path("summary", "summary.json"), summary)
    for key, block in summary.items():
        if "unseen_linear" in block:
            print(f"{key}: unseen linear {block['unseen_linear']['mean']:.3f} ± {block['unseen_linear']['std']:.3f}, "
                  f"boosted {block['unseen_boosted']['mean']:.3f} ± {block['unseen_boosted']['std']:.3f}; "
                  f"seen linear {block['seen_linear']['mean']:.3f}, boosted {block['seen_boosted']['mean']:.3f} (n {block['unseen_linear']['n']})")
        else:
            print(f"{key}: unseen {block['unseen']['mean']:.3f} ± {block['unseen']['std']:.3f}, seen {block['seen']['mean']:.3f}")
    return {"written": hg17.path("summary", "summary.json")}


def step_per_endpoint(args) -> dict:
    """ROC AUC per held-out endpoint (paths with both labels), for the scorers fitted on
    the fitting side of each fold: the encoders' 8-bit vectors (linear and boosted, each
    seed), the published encoder's vectors and the baseline scorer. The published
    encoder was trained with the labels of split17's fitting side, so only split17's
    three held-out endpoints (anadir, entrar, vaciar) are unseen by it as well."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score

    labels = hg17.Labels()
    published_dir = r"D:\BuildArtifacts\log2decision\task-2.15\vectors"
    published = l2dsci.l2n(np.fromfile(os.path.join(published_dir, "csic.f32"), dtype="<f4").reshape(len(labels.bad), -1)).astype(np.float64)
    corpus = hg17.Corpus("csic")
    features = l2dsci.hashed_rows([bytes(corpus.raw(i)).decode("utf-8") for i in range(len(corpus))], "keep")
    out = {}

    def per_group(score, held):
        result = {}
        for g in sorted(set(labels.group_array[held & labels.mixed])):
            use = held & (labels.group_array == g)
            result[g] = float(roc_auc_score(labels.bad[use], score[use]))
        return result

    for fold in range(5):
        fit, held = labels.fit(fold), labels.held(fold)
        groups_fit = [labels.groups[i] for i in np.flatnonzero(fit)]
        block = {}
        score = np.zeros(len(labels.bad))
        score[held] = l2dsci.fit_logreg(features[fit], labels.bad[fit], l2=1.0).predict_proba(features[held])[:, 1]
        block["baseline"] = per_group(score, held)
        sources = [("published", 0, published)]
        for variant in ("mask", "contrastive"):
            for seed in (0, 1, 2):
                raw = np.fromfile(os.path.join(enc_dir(fold, seed), variant, "csic-int8.f32"), dtype="<f4").reshape(-1, hg17.OUTPUT_DIM)
                sources.append((f"{variant}-s{seed}", seed, l2dsci.l2n(raw).astype(np.float64)))
        for name, seed, x in sources:
            probability, _ = l2dsci.linear_head(x[fit], labels.bad[fit], groups_fit, x[held])
            score[held] = probability
            block[f"{name}/linear"] = per_group(score, held)
            score[held] = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(x[fit], labels.bad[fit]).predict_proba(x[held])[:, 1]
            block[f"{name}/boosted"] = per_group(score, held)
        out[f"f{fold}"] = block
        print(f"per-endpoint f{fold}: " + json.dumps({k: {g.rsplit('/', 1)[1]: round(v, 3) for g, v in b.items()} for k, b in block.items()}))
    hg17.write_json(hg17.path("refs", "per-endpoint.json"), out)
    return {"written": hg17.path("refs", "per-endpoint.json")}


STEPS = {"per-endpoint": step_per_endpoint, "prepare": step_prepare, "bytes": step_bytes, "line": step_line, "eval": step_eval, "refs": step_refs,
         "determinism": step_determinism, "npu-fixture": step_npu_fixture, "npu-compare": step_npu_compare,
         "export": step_export, "summary": step_summary}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--variant", default="mask", choices=list(VARIANTS))
    parser.add_argument("--tag", default="")
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--memory-gib", type=float, default=6.0)
    parser.add_argument("--busy", choices=("wait", "refuse"), default="refuse")
    parser.add_argument("--lm-epochs", type=int, default=None, help="smoke tests only")
    parser.add_argument("--line-epochs", type=int, default=None, help="smoke tests only")
    args = parser.parse_args()
    if args.lm_epochs:
        LM["epochs"] = args.lm_epochs
    if args.line_epochs:
        LINE["epochs"] = args.line_epochs
    if os.path.splitdrive(os.getcwd())[1] in ("\\", "/", ""):
        raise SystemExit("refusing to run from a drive root")
    memguard.limit(args.memory_gib)
    name = f"{args.step} f{args.fold} s{args.seed} {args.variant} {args.tag}".strip()
    started = time.perf_counter()
    with memguard.hungry(f"task 2.17 {name}", wait=args.busy == "wait") as admission:
        failure = None
        try:
            result = STEPS[args.step](args)
            if args.step == "prepare":
                print(json.dumps(result, indent=1))
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                run = {"step": name, "argv": sys.argv[1:], "seconds": round(time.perf_counter() - started, 1),
                       "status": "completed" if failure is None else "failed",
                       "error": None if failure is None else {"type": type(failure).__name__, "message": str(failure)},
                       "memory": memguard.peaks(), "resource_admission": admission.report(),
                       "host_memory_at_end": memguard.host_memory(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
                with open(hg17.path("runs.jsonl"), "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(run) + "\n")
                print(f"RUN {name}: {run['status']}, {run['seconds']:.0f} s, "
                      f"peak committed {run['memory']['peak_committed_gib']} GiB, "
                      f"peak working set {run['memory']['peak_working_set_gib']} GiB, limit {args.memory_gib} GiB")
            except BaseException as recording_error:
                if failure is None:
                    raise
                print(f"could not finalize resource record for {name}: {recording_error}", file=sys.stderr)


if __name__ == "__main__":
    main()
