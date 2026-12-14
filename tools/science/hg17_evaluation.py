"""Evaluate stability, quality and determinism of the exported vectors."""

from __future__ import annotations

import json
import os
import numpy as np
import hg
import hg17
import l2dsci

from hg17_training import enc_dir, model_dir


# --------------------------------------------------------------------------------------
# eval: what the vectors of one encoder say, on seen and unseen endpoints
# --------------------------------------------------------------------------------------

def classify(x: np.ndarray, labels: hg17.Labels, fold: int, seed: int) -> dict:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    bad, mixed = labels.bad, labels.mixed
    fit, held = labels.fit(fold), labels.held(fold)
    fit_rows = np.flatnonzero(fit)
    groups_fit = [labels.groups[i] for i in fit_rows]
    out = {"unseen": {}, "seen": {}}
    use = held & mixed
    probability, head = l2dsci.linear_head(x[fit], bad[fit], groups_fit, x[held])
    score = np.zeros(len(x))
    score[held] = probability
    out["unseen"]["linear"] = float(roc_auc_score(bad[use], score[use]))
    out["linear_penalty"] = head["penalty"]
    boost = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(x[fit], bad[fit])
    score[held] = boost.predict_proba(x[held])[:, 1]
    out["unseen"]["boosted"] = float(roc_auc_score(bad[use], score[use]))
    ratio, _ = l2dsci.knn_ratio(x[fit], bad[fit], x[held], 11)
    score[held] = ratio
    out["unseen"]["knn11"] = float(roc_auc_score(bad[use], score[use]))
    # Seen: five stratified folds inside the fitting side; every endpoint on both sides.
    oof = {"linear": np.zeros(len(fit_rows)), "boosted": np.zeros(len(fit_rows))}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(fit_rows, bad[fit_rows]):
        ra, rb = fit_rows[a], fit_rows[b]
        oof["linear"][b] = l2dsci.fit_logreg(x[ra], bad[ra], head["penalty"]).predict_proba(x[rb])[:, 1]
        oof["boosted"][b] = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(x[ra], bad[ra]).predict_proba(x[rb])[:, 1]
    m = mixed[fit_rows]
    for name, s in oof.items():
        out["seen"][name] = float(roc_auc_score(bad[fit_rows][m], s[m]))
    return out


def spectrum(x: np.ndarray, labels: hg17.Labels, fold: int) -> dict:
    fit, held = labels.fit(fold), labels.held(fold)
    mean = x[fit].mean(axis=0)
    centred = x[fit] - mean
    values, vectors = np.linalg.eigh(centred.T @ centred / (fit.sum() - 1))
    order = np.argsort(values)[::-1]
    values, vectors = np.maximum(values[order], 0), vectors[:, order]
    share = values / values.sum()
    k95 = int(np.searchsorted(np.cumsum(share), 0.95) + 1)
    nz = share[share > 0]
    # The good/bad difference inside the endpoints that hold both labels.
    p_fit = (x[fit & labels.mixed] - mean) @ vectors
    b_fit = labels.bad[fit & labels.mixed]
    p_held = (x[held & labels.mixed] - mean) @ vectors
    b_held = labels.bad[held & labels.mixed]
    diff = p_fit[b_fit].mean(axis=0) - p_fit[~b_fit].mean(axis=0)
    diff_h = p_held[b_held].mean(axis=0) - p_held[~b_held].mean(axis=0)
    weight = diff ** 2 / (diff ** 2).sum()
    agree = np.sign(diff) == np.sign(diff_h)
    within = 0.5 * (p_fit[b_fit].var(axis=0) + p_fit[~b_fit].var(axis=0))
    fisher = diff ** 2 / np.maximum(within, 1e-30)
    top = np.argsort(fisher)[::-1][:10]
    return {"components_95": k95, "share_top10": [float(s) for s in share[:10]],
            "spectrum_entropy_bits": float(-(nz * np.log2(nz)).sum()),
            "eigenvalues_above_1pct": int((share > 0.01).sum()),
            "sign_kept_weighted": float((weight * agree).sum()),
            "sign_kept_top10_fisher": int(agree[top].sum()),
            "cosine_of_differences": float(diff @ diff_h / (np.linalg.norm(diff) * np.linalg.norm(diff_h) + 1e-30))}


def pairs(x: np.ndarray, labels: hg17.Labels, fold: int, meta: dict) -> dict:
    from sklearn.metrics import roc_auc_score

    attack = np.array(meta["attack_pairs"], dtype=np.int64)
    control = np.array(meta["control_pairs"], dtype=np.int64)
    out = {}
    for part, keep_a, keep_c in (("all", np.ones(len(attack), bool), np.ones(len(control), bool)),
                                 ("held_fold", labels.held(fold)[attack[:, 0]], labels.held(fold)[control[:, 0]])):
        ca = np.sum(x[attack[keep_a, 0]] * x[attack[keep_a, 1]], axis=1)
        cc = np.sum(x[control[keep_c, 0]] * x[control[keep_c, 1]], axis=1)
        block = {"attack_pairs": int(keep_a.sum()), "control_pairs": int(keep_c.sum())}
        if len(ca):
            block["attack_cosine_median"] = float(np.median(ca))
        if len(cc):
            block["control_cosine_median"] = float(np.median(cc))
        if len(ca) and len(cc):
            # Does an attack move a vector further than a benign change of one value?
            block["auc_attack_further"] = float(roc_auc_score(np.r_[np.ones(len(ca)), np.zeros(len(cc))], -np.r_[ca, cc]))
        out[part] = block
    return out


def folding(raw: np.ndarray) -> dict:
    _, inverse, counts = np.unique(raw.view(np.dtype((np.void, raw.dtype.itemsize * raw.shape[1]))).ravel(),
                                   return_inverse=True, return_counts=True)
    return {"distinct_vectors": int(len(counts)), "inputs_that_share_a_vector": int(counts[counts > 1].sum())}


def evaluate(raw: np.ndarray, labels: hg17.Labels, fold: int, seed: int, meta: dict) -> dict:
    x = l2dsci.l2n(raw).astype(np.float64)
    return {"classify": classify(x, labels, fold, seed), "spectrum": spectrum(x, labels, fold),
            "pairs": pairs(x, labels, fold, meta), "folding": folding(raw)}


def step_eval(args) -> dict:
    hg17.seed_everything(args.seed, args.threads)
    labels = hg17.Labels()
    meta = hg17.read_json(hg17.path("data", "csic.labels.json"))
    out = os.path.join(enc_dir(args.fold, args.seed, args.tag), args.variant)
    result = {"fold": args.fold, "seed": args.seed, "variant": args.variant}
    for precision in ("f32", "int8", "npu"):
        file_path = os.path.join(out, f"csic-{precision}.f32")
        if not os.path.exists(file_path):
            continue
        raw = np.fromfile(file_path, dtype="<f4").reshape(-1, hg17.OUTPUT_DIM)
        result[precision] = evaluate(raw, labels, args.fold, args.seed, meta)
        c = result[precision]["classify"]
        print(f"eval f{args.fold} s{args.seed} {args.variant} {precision}: unseen linear {c['unseen']['linear']:.3f} "
              f"boosted {c['unseen']['boosted']:.3f} knn {c['unseen']['knn11']:.3f}; seen linear {c['seen']['linear']:.3f} "
              f"boosted {c['seen']['boosted']:.3f}; sign kept {result[precision]['spectrum']['sign_kept_weighted']:.3f}")
    hg17.write_json(os.path.join(out, "eval.json"), result)
    return result


def step_refs(args) -> dict:
    """The published encoder (its NPU vectors of task 2.15) and the baseline scorer, on
    the same folds; seeds as the encoders (they change only the boosted trees and the
    seen folds)."""
    labels = hg17.Labels()
    meta = hg17.read_json(hg17.path("data", "csic.labels.json"))
    published_dir = r"D:\BuildArtifacts\log2decision\task-2.15\vectors"
    with open(os.path.join(published_dir, "csic.jsonl"), encoding="utf-8") as handle:
        texts = [json.loads(line)["text"] for line in handle]
    corpus = hg17.Corpus("csic")
    assert len(texts) == len(corpus) and all(t.encode("utf-8")[:hg17.L_MAX].__eq__(bytes(corpus.raw(i))) for i, t in enumerate(texts))
    published = np.fromfile(os.path.join(published_dir, "csic.f32"), dtype="<f4").reshape(len(texts), -1)
    out = {"published": {}, "baseline": {}}
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    features = l2dsci.hashed_rows(texts, "keep")
    for fold in range(5):
        for seed in (0, 1, 2):
            out["published"][f"f{fold}-s{seed}"] = evaluate(published, labels, fold, seed, meta)
            fit, held = labels.fit(fold), labels.held(fold)
            model = l2dsci.fit_logreg(features[fit], labels.bad[fit], l2=1.0)
            use = held & labels.mixed
            unseen = float(roc_auc_score(labels.bad[use], model.predict_proba(features[use])[:, 1]))
            fit_rows = np.flatnonzero(fit)
            oof = np.zeros(len(fit_rows))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(fit_rows, labels.bad[fit_rows]):
                oof[b] = l2dsci.fit_logreg(features[fit_rows[a]], labels.bad[fit_rows[a]], l2=1.0).predict_proba(features[fit_rows[b]])[:, 1]
            m = labels.mixed[fit_rows]
            out["baseline"][f"f{fold}-s{seed}"] = {"unseen": unseen, "seen": float(roc_auc_score(labels.bad[fit_rows][m], oof[m]))}
            print(f"refs f{fold} s{seed}: published unseen linear {out['published'][f'f{fold}-s{seed}']['classify']['unseen']['linear']:.3f}, "
                  f"baseline unseen {unseen:.3f} seen {out['baseline'][f'f{fold}-s{seed}']['seen']:.3f}")
    hg17.write_json(hg17.path("refs", "refs.json"), out)
    return {"written": hg17.path("refs", "refs.json")}


# --------------------------------------------------------------------------------------
# (a) determinism
# --------------------------------------------------------------------------------------

def step_determinism(args) -> dict:
    """In this process: the vectors of one encoder computed twice, and in another batch
    composition, against each other and against the files the `line` step wrote in its
    own process. Across trainings: the `repeat` encoder (same fold, seed and variant,
    trained again in new processes) against the first, file by file."""
    import torch

    hg17.seed_everything(args.seed, args.threads)
    edir = enc_dir(args.fold, args.seed)
    out = os.path.join(edir, args.variant)
    mdir = os.path.join(model_dir(args.fold, args.seed), args.variant)
    LineNet, _ = hg17.build_line_model()
    model = LineNet()
    model.load_state_dict(torch.load(os.path.join(mdir, "line.pt"))["model"])
    model.eval()
    sess = hg17.session(os.path.join(mdir, "line.int8.onnx"), args.threads)
    p32 = hg17.Patches(os.path.join(edir, "csic-patches-f32"))
    p8 = hg17.Patches(os.path.join(edir, "csic-patches-int8"))
    rows = np.arange(len(p32.counts))
    saved = {p: np.fromfile(os.path.join(out, f"csic-{p}.f32"), dtype="<f4").reshape(-1, hg17.OUTPUT_DIM) for p in ("f32", "int8")}
    result = {}

    def compare(a, b):
        same = (a == b).all(axis=1)
        cosine = np.sum(l2dsci.l2n(a) * l2dsci.l2n(b), axis=1)
        return {"bit_identical_rows": int(same.sum()), "rows": len(a), "cosine_min": float(cosine.min()),
                "max_abs_difference": float(np.abs(a.astype(np.float64) - b).max())}

    first = hg17.float_vectors(model, p32, rows)
    second = hg17.float_vectors(model, p32, rows)
    shuffled_order = np.random.default_rng(7).permutation(rows)
    other = np.zeros_like(first)
    other[shuffled_order] = hg17.float_vectors(model, p32, shuffled_order, batch=37)
    result["float"] = {"twice_in_one_process": compare(first, second), "against_the_line_step_process": compare(first, saved["f32"]),
                       "other_batch_composition_37_shuffled": compare(first, other)}
    first = hg17.onnx_vectors(sess, p8, rows)
    second = hg17.onnx_vectors(sess, p8, rows)
    other = np.zeros_like(first)
    other[shuffled_order] = hg17.onnx_vectors(sess, p8, shuffled_order)
    result["int8"] = {"twice_in_one_process": compare(first, second), "against_the_line_step_process": compare(first, saved["int8"]),
                      "other_rows_in_the_image_shuffled": compare(first, other)}
    # The byte graph in 8 bits, two runs of the same image and the same text in another row.
    corpus = hg17.Corpus("csic")
    table = np.fromfile(os.path.join(model_dir(args.fold, args.seed), "table.bin"), dtype="<f4").reshape(256, hg17.TABLE_WIDTH)
    bsess = hg17.session(os.path.join(model_dir(args.fold, args.seed), "byte.int8.onnx"), args.threads)
    rows16 = np.arange(16)
    h1, y1 = bsess.run(None, {"x": hg.byte_image(table, corpus.ids(rows16, hg17.L_MAX), 16)})
    h2, y2 = bsess.run(None, {"x": hg.byte_image(table, corpus.ids(rows16[::-1], hg17.L_MAX), 16)})
    result["byte_graph_int8"] = {"reversed_rows_identical_h": bool((h1[0] == h2[0][:, ::-1]).all()),
                                 "reversed_rows_identical_y": bool((y1[0] == y2[0][:, ::-1]).all())}
    # Same-seed training: the `repeat` encoder against the first.
    rdir, rmdir = enc_dir(args.fold, args.seed, "repeat"), model_dir(args.fold, args.seed, "repeat")
    if os.path.exists(os.path.join(rdir, args.variant, "line.json")):
        a_b, b_b = hg17.read_json(os.path.join(edir, "bytes.json")), hg17.read_json(os.path.join(rdir, "bytes.json"))
        a_l = hg17.read_json(os.path.join(out, "line.json"))
        b_l = hg17.read_json(os.path.join(rdir, args.variant, "line.json"))
        result["same_seed_training"] = {
            "bytes": {k: a_b["files"][k] == b_b["files"][k] for k in a_b["files"]},
            "line": {k: a_l["files"][k] == b_l["files"][k] for k in a_l["files"]}}
        sa, sb = torch.load(os.path.join(mdir, "line.pt")), torch.load(os.path.join(rmdir, args.variant, "line.pt"))
        result["same_seed_training"]["line_weights_max_abs_difference"] = max(
            float((sa["model"][k] - sb["model"][k]).abs().max()) for k in sa["model"])
        ba, bb = torch.load(os.path.join(model_dir(args.fold, args.seed), "byte.pt")), torch.load(os.path.join(rmdir, "byte.pt"))
        result["same_seed_training"]["byte_weights_max_abs_difference"] = max(float((ba[k] - bb[k]).abs().max()) for k in ba)
    hg17.write_json(os.path.join(out, "determinism.json"), result)
    print(json.dumps(result, indent=1))
    return result
