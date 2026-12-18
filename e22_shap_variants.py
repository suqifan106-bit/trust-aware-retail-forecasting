"""E22: does the global and local SHAP picture depend on the TreeSHAP variant and on the background sample?

With collinear lag features, SHAP values can depend on how absent features are integrated out.
The paper uses the path-dependent TreeSHAP algorithm (conditional expectations approximated by the training
coverage of the tree paths; no background sample). This script compares it, for the engine at the main origin and
on the same explained rows, with interventional TreeSHAP (absent features drawn from a background sample of training
rows, which breaks feature dependence) under two independent background samples:

  path_dependent | interventional_bg1 | interventional_bg2

Outputs:
  shap_variant_importance  mean |SHAP| and rank of every feature under the three variants, plus group shares
  shap_variant_agreement   pairwise Kendall tau and Spearman rho of the global ranking, top-5 / top-10 Jaccard,
                           share of rows with the same top-1 feature, mean top-3 overlap, agreement of the T3 flag
  shap_variant_exactness   numerical self-checks of the interventional computation (see below)

Large trees. The interventional code path of shap 0.52 indexes tree nodes with 16-bit integers and crashes
(SIGSEGV) as soon as one tree has more than 32767 nodes, which is the case for the deep random forest selected in
run04. A regression tree is the exact sum of smaller trees: for a root-to-node path, keep the path, replace every
subtree that hangs off the path by a leaf of value 0 and keep the subtree below the end of the path unchanged. Every
input reaches a non-zero leaf in exactly one of these pieces, so the pieces add up to the original tree for every
input, and interventional SHAP values are linear in the model for a fixed background sample. The random forest is
therefore handed to shap as the equivalent ensemble of pieces with at most SHAP_SPLIT_MAX_NODES nodes each. Nothing
is approximated. The script verifies this on every run and stops if a check fails:
  (1) on a small forest with the same hyper-parameters apart from size, the decomposed model (forced into many
      pieces) reproduces shap's own interventional values for the unsplit forest;
  (2) on the real model, SHAP values plus the mean background prediction equal the model prediction for every
      explained row and both background samples (efficiency), which also proves that the pieces sum to the forest.
shap accumulates interventional values with single-precision intermediate terms, so its own output matches an exact
enumeration of the Shapley sum only to about 1e-7 relative to the largest value; the tolerance is set accordingly.
"""
import copy
import json
import math
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

from common import config as C
from common.data import load_dataset, split_at_origin
from common.io import Manifest, get_logger, load_table, save_table
from common.shap_utils import jaccard

N_ROWS = int(os.getenv("SHAP_VARIANT_ROWS", "60" if C.SMOKE else "1000"))
N_BG = int(os.getenv("SHAP_VARIANT_BACKGROUND", "20" if C.SMOKE else "100"))
INT16_LIMIT = 32767  # largest tree the interventional code of shap 0.52 can index
MAX_NODES = int(os.getenv("SHAP_SPLIT_MAX_NODES", "30000"))
REL_TOL = float(os.getenv("SHAP_EXACTNESS_RTOL", "1e-5"))  # relative to the largest absolute value compared
if not 16 <= MAX_NODES <= INT16_LIMIT:
    raise SystemExit(f"SHAP_SPLIT_MAX_NODES must lie in [16, {INT16_LIMIT}]")


def split_tree(tree, scale, max_nodes):
    """Exact additive decomposition of one fitted sklearn regression tree into pieces of at most max_nodes nodes.

    Returns a list of trees in shap's dictionary format. Leaf values are multiplied by `scale` (1 / number of trees
    for a random forest, so that the pieces sum to the forest prediction)."""
    left, right, feat, thr = tree.children_left, tree.children_right, tree.feature, tree.threshold
    if tree.value.shape[1] != 1 or tree.value.shape[2] != 1:
        raise ValueError("only single-output regression trees are supported")
    val = tree.value[:, 0, 0] * scale; cover = tree.weighted_n_node_samples.astype(np.float64); n = tree.node_count
    size = np.ones(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):  # sklearn stores nodes depth-first, children always after their parent
        if left[i] != -1:
            size[i] += size[left[i]] + size[right[i]]
    pieces, stack = [], [((), 0)]
    while stack:  # walk down from the root until the remaining subtree plus its path fits
        path, r = stack.pop()
        if size[r] + 2 * len(path) <= max_nodes or left[r] == -1:
            pieces.append((path, r))
        else:
            stack.append((path + ((r, 0),), left[r])); stack.append((path + ((r, 1),), right[r]))
    out = []
    for path, r in pieces:
        sub = np.arange(r, r + size[r])  # the subtree below r occupies a contiguous block of node ids
        m = 2 * len(path) + len(sub)
        if m > INT16_LIMIT:
            raise ValueError(f"piece with {m} nodes; lower SHAP_SPLIT_MAX_NODES")
        cl = -np.ones(m, dtype=np.int32); cr = -np.ones(m, dtype=np.int32); ft = -2 * np.ones(m, dtype=np.int32)
        th = np.zeros(m); v = np.zeros(m); w = np.ones(m)
        for k, (node, went_right) in enumerate(path):  # path node at 2k, zero-valued leaf at 2k+1, next node at 2k+2
            nxt, stub = 2 * k + 2, 2 * k + 1
            cl[2 * k], cr[2 * k] = (stub, nxt) if went_right else (nxt, stub)
            ft[2 * k] = feat[node]; th[2 * k] = thr[node]; v[2 * k] = val[node]; w[2 * k] = cover[node]
            w[stub] = cover[left[node] if went_right else right[node]]
        off = 2 * len(path); shift = off - r
        cl[off:] = np.where(left[sub] == -1, -1, left[sub] + shift); cr[off:] = np.where(right[sub] == -1, -1, right[sub] + shift)
        ft[off:] = feat[sub]; th[off:] = thr[sub]; v[off:] = val[sub]; w[off:] = cover[sub]
        out.append({"children_left": cl, "children_right": cr, "children_default": cl.copy(), "features": ft, "thresholds": th,
                    "values": v.reshape(-1, 1), "node_sample_weight": w})
    return out


def split_forest(model, max_nodes):
    """sklearn forest regressor -> equivalent shap dictionary model whose trees all have at most max_nodes nodes."""
    trees = []
    for est in model.estimators_:
        trees += split_tree(est.tree_, 1.0 / len(model.estimators_), max_nodes)
    # same conventions as shap uses for sklearn forests: inputs compared in float32, x <= threshold goes left
    return {"trees": trees, "input_dtype": np.float32, "internal_dtype": np.float64, "tree_output": "raw_value",
            "objective": "squared_error", "base_offset": 0.0}


def is_sklearn_forest(model):
    return hasattr(model, "estimators_") and all(hasattr(e, "tree_") for e in np.ravel(model.estimators_))


def largest_tree(model):
    """Node count of the largest tree, as shap parses the model (path-dependent parsing has no size limit)."""
    if is_sklearn_forest(model):
        return int(max(e.tree_.node_count for e in model.estimators_))
    import shap
    return int(shap.TreeExplainer(model).model.children_left.shape[1])


def _chunk(model, x, bg):
    import shap
    if bg is None:
        expl = shap.TreeExplainer(model)  # feature_perturbation="tree_path_dependent"
    else:
        expl = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional")
    out = np.asarray(expl.shap_values(x, check_additivity=False))
    return out.reshape(out.shape[0], out.shape[1])


def native_reference_check(model, xtr, ytr, x, bg, log):
    """Check (1): decomposed model versus shap's own interventional values on a forest small enough for shap."""
    from sklearn.base import clone
    small = clone(model).set_params(n_estimators=8, n_jobs=1)
    sub = xtr.sample(min(20000, len(xtr)), random_state=C.SEED + 7)
    small.fit(sub, ytr.loc[sub.index])
    biggest = int(max(e.tree_.node_count for e in small.estimators_))
    if biggest > INT16_LIMIT:
        raise RuntimeError("reference forest too large for the native interventional code")
    xs = x.iloc[:min(40, len(x))]
    native = _chunk(small, xs, bg)
    rows = []
    for cap in (64, max(64, biggest // 3)):
        mdl = split_forest(small, cap); got = _chunk(mdl, xs, bg)
        diff = float(np.abs(got - native).max()); scale = float(np.abs(native).max())
        rows.append({"check": "decomposed_vs_native_small_forest", "background": "interventional_bg1", "rows": len(xs), "trees": len(small.estimators_),
                     "largest_tree_nodes": biggest, "max_nodes_per_piece": cap, "pieces": len(mdl["trees"]),
                     "max_abs_diff": diff, "scale": scale, "rel_diff": diff / scale, "tolerance": REL_TOL, "ok": bool(diff <= REL_TOL * scale)})
        log.info("exactness (1): cap=%d pieces=%d max|diff|=%.3e scale=%.3e", cap, len(mdl["trees"]), diff, scale)
    return rows


def explain(model, x, bg):
    n_jobs = max(1, min(C.N_JOBS, 16))
    size = max(10, math.ceil(len(x) / n_jobs))
    chunks = [x.iloc[i:i + size] for i in range(0, len(x), size)]
    if n_jobs == 1 or len(chunks) == 1:
        return np.vstack([_chunk(model, c, bg) for c in chunks])
    return np.vstack(joblib.Parallel(n_jobs=n_jobs, backend="loky", max_nbytes=None)(joblib.delayed(_chunk)(model, c, bg) for c in chunks))


def main():
    log = get_logger("e22_shap_variants")
    with Manifest("e22_shap_variants", {"rows_explained": N_ROWS, "background_rows": N_BG}) as man:
        engine = json.load(open(C.RESULTS_DIR / "tables" / "best_model.json"))["best_model"]
        if engine not in ("rf", "xgb", "lgbm"):
            raise SystemExit(f"engine {engine} is not a tree ensemble; TreeSHAP variants do not apply")
        b = joblib.load(C.RESULTS_DIR / "models" / f"{engine}_B_{C.MAIN_ORIGIN}.joblib"); model, pre = b["model"], b["pre"]
        df = load_dataset(); train, test = split_at_origin(df, C.MAIN_ORIGIN)
        x = pre.transform(test).sample(min(N_ROWS, len(test)), random_state=C.SEED)
        xtr = pre.transform(train)
        bgs = {"interventional_bg1": xtr.sample(min(N_BG, len(xtr)), random_state=C.SEED), "interventional_bg2": xtr.sample(min(N_BG, len(xtr)), random_state=C.SEED + 1)}
        cols = list(x.columns); sv = {}
        biggest = largest_tree(model); exact = []
        if is_sklearn_forest(model):
            inter = split_forest(model, MAX_NODES)
            pieces = len(inter["trees"]); biggest_piece = int(max(len(t["features"]) for t in inter["trees"]))
            log.info("forest: %d trees, largest %d nodes -> %d pieces, largest %d nodes", len(model.estimators_), biggest, pieces, biggest_piece)
            exact += native_reference_check(model, xtr, train[C.TARGET], x, bgs["interventional_bg1"], log)
        else:  # boosted trees: far below the limit with the tuned depth / leaf settings; refuse instead of crashing otherwise
            if biggest > INT16_LIMIT:
                raise RuntimeError(f"{engine}: a tree has {biggest} nodes, above the limit of shap's interventional code ({INT16_LIMIT})")
            inter = model; pieces = biggest_piece = None
        for name, bg in [("path_dependent", None)] + list(bgs.items()):
            t0 = time.time(); sv[name] = explain(model if bg is None else inter, x, bg)
            log.info("%s: %d rows explained in %.0fs", name, len(x), time.time() - t0)
        fx = np.asarray(model.predict(x), dtype=float)
        for name, bg in bgs.items():  # check (2): efficiency on the real model
            base = float(np.mean(model.predict(bg))); diff = float(np.abs(sv[name].sum(axis=1) + base - fx).max()); scale = float(np.abs(fx).max())
            exact.append({"check": "efficiency_full_model", "background": name, "rows": len(x), "trees": getattr(model, "n_estimators", None),
                          "largest_tree_nodes": biggest, "max_nodes_per_piece": MAX_NODES if pieces else None, "pieces": pieces,
                          "max_abs_diff": diff, "scale": scale, "rel_diff": diff / scale, "tolerance": REL_TOL, "ok": bool(diff <= REL_TOL * scale)})
            log.info("exactness (2) %s: max|sum(phi)+E[f(bg)]-f(x)|=%.3e scale=%.3e", name, diff, scale)
        exact = pd.DataFrame(exact); worst = float(exact["rel_diff"].max())
        for c in ("max_abs_diff", "rel_diff", "tolerance"):  # scientific notation survives the rounding applied to saved tables
            exact[c] = exact[c].map(lambda v: f"{v:.3e}")
        save_table(exact, "shap_variant_exactness")
        if not exact["ok"].all():
            raise RuntimeError("interventional SHAP exactness check failed:\n" + exact.to_string())
        man.add(engine=engine, rows=len(x), background=N_BG, features=len(cols), largest_tree_nodes=biggest, split_max_nodes=MAX_NODES,
                pieces=pieces, largest_piece_nodes=biggest_piece, exactness_max_rel_diff=worst)

        imp = pd.DataFrame({"feature": cols})
        for name, v in sv.items():
            imp[f"mean_abs_{name}"] = np.abs(v).mean(axis=0)
            imp[f"rank_{name}"] = imp[f"mean_abs_{name}"].rank(ascending=False, method="first").astype(int)
        group_of = {f: g for g, fs in C.FEATURE_GROUPS.items() for f in fs}
        imp["group"] = imp["feature"].map(group_of).fillna("other")
        for name in sv:
            imp[f"share_{name}"] = imp[f"mean_abs_{name}"] / imp[f"mean_abs_{name}"].sum()
        imp = imp.sort_values("mean_abs_path_dependent", ascending=False).reset_index(drop=True)
        save_table(imp, "shap_variant_importance")
        grp = imp.groupby("group")[[f"share_{n}" for n in sv]].sum().reset_index(); save_table(grp, "shap_variant_group_share")
        log.info("global importance\n%s", imp.head(12).round(2).to_string()); log.info("group shares\n%s", grp.round(4).to_string())

        cal = load_table("shap_importance_calibration_by_origin"); cal = cal[cal["origin"] == C.MAIN_ORIGIN].sort_values("mean_abs_shap", ascending=False)
        ref5 = set(cal["feature"].head(5))
        top1 = {n: np.array(cols)[np.argmax(np.abs(v), axis=1)] for n, v in sv.items()}
        top3 = {n: [set(np.array(cols)[np.argsort(np.abs(r))[::-1][:3]]) for r in v] for n, v in sv.items()}
        t3 = {n: np.array([t not in ref5 for t in top1[n]]) for n in sv}
        rows = []
        names = list(sv)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, c = names[i], names[j]
                ra = imp.sort_values(f"mean_abs_{a}", ascending=False)["feature"].tolist(); rc = imp.sort_values(f"mean_abs_{c}", ascending=False)["feature"].tolist()
                rows.append({"variant_a": a, "variant_b": c, "rows": len(x),
                             "kendall_tau_global": float(kendalltau(imp[f"mean_abs_{a}"], imp[f"mean_abs_{c}"]).statistic),
                             "spearman_global": float(spearmanr(imp[f"mean_abs_{a}"], imp[f"mean_abs_{c}"]).statistic),
                             "top5_jaccard": jaccard(ra[:5], rc[:5]), "top10_jaccard": jaccard(ra[:10], rc[:10]),
                             "same_top1_feature_share": float((top1[a] == top1[c]).mean()),
                             "mean_top3_overlap": float(np.mean([len(p & q) / 3 for p, q in zip(top3[a], top3[c])])),
                             "t3_flag_rate_a": float(t3[a].mean()), "t3_flag_rate_b": float(t3[c].mean()), "t3_flag_agreement": float((t3[a] == t3[c]).mean()),
                             "pearson_shap_values_all_cells": float(np.corrcoef(sv[a].ravel(), sv[c].ravel())[0, 1])})
        agr = pd.DataFrame(rows); save_table(agr, "shap_variant_agreement")
        log.info("agreement\n%s", agr.round(4).to_string())
        log.info("E22 done")


if __name__ == "__main__":
    main()
