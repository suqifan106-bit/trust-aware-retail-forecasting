"""E17: does the coding of the store and department identifiers change the conclusions?

In the paper, Store and Dept enter every model as integer codes (only store type is one-hot encoded).
For linear models an integer code imposes an ordering that does not exist. This experiment compares

  numeric : identifiers as integer codes (paper)
  onehot  : Store and Dept one-hot encoded; categories and scaling fitted on the training fold only

for OLS and ridge (sets A and B; main origin and all four origins), and for the three tree ensembles with
their frozen set-B parameters (set B, main origin only, as a sensitivity check).
Ridge is re-tuned for the one-hot design with the same protocol as the paper: random search over the same
range, date-block cross-validation on rows before the earliest origin. The cross-validated WMAE of the
one-hot linear models is reported so that the pre-origin engine selection can be re-checked.
Outputs: encoding_metrics, encoding_cv, encoding_summary.
"""
import time

import numpy as np
import pandas as pd

from common import config as C
from common.data import Preprocessor, split_at_origin
from common.io import Manifest, get_logger, save_table
from common.metrics import series_scales, wmae
from common.models import make_model, needs_scaling, sample_params
from common.supp import TREES, fit_metrics, frozen_params, get_dataset, models_to_run, pct, ref_engine

ID_COLS = ["Store", "Dept"]


class OneHotPreprocessor(Preprocessor):
    """Preprocessor that additionally one-hot encodes Store and Dept with categories seen in the fitted data."""

    def fit(self, df):
        self.cats_ = {c: sorted(pd.unique(df[c])) for c in ID_COLS if c in self.features}
        return super().fit(df)

    def _frame(self, df):
        x = super()._frame(df)
        blocks = [x.drop(columns=[c for c in self.cats_ if c in x.columns])]
        for c, cats in self.cats_.items():
            v = df[c].values
            blocks.append(pd.DataFrame({f"{c}_{k}": (v == k).astype(float) for k in cats}, index=x.index))
        return pd.concat(blocks, axis=1)


def date_folds(dates, n_splits):
    """Same folds as E2: expanding window on unique dates, fold k validates on block k+1."""
    u = np.array(sorted(pd.unique(dates)))
    blocks = np.array_split(u, n_splits + 1)
    for k in range(1, n_splits + 1):
        yield np.where(np.isin(dates, np.concatenate(blocks[:k])))[0], np.where(np.isin(dates, blocks[k]))[0]


def cv_score(name, params, feats, df, pre_cls):
    scores = []
    for tr, va in date_folds(df["Date"].values, C.CV_SPLITS):
        dtr, dva = df.iloc[tr], df.iloc[va]
        pre = pre_cls(feats, scale=needs_scaling(name))
        xtr = pre.fit_transform(dtr); xva = pre.transform(dva)
        m = make_model(name, params); m.fit(xtr, dtr[C.TARGET])
        scores.append(wmae(dva[C.TARGET], m.predict(xva), dva["IsHoliday"]))
    return float(np.mean(scores))


def main():
    log = get_logger("e17_encoding")
    with Manifest("e17_encoding") as man:
        df = get_dataset(log)
        tune_df = df[df["Date"] < pd.Timestamp(C.TUNING_CUTOFF)].reset_index(drop=True)
        frozen = {fs: frozen_params(fs) for fs in ["A", "B"]}
        ref = ref_engine()
        lin = models_to_run(["linear", "ridge"]); trees = models_to_run(TREES)
        enc = {"numeric": Preprocessor, "onehot": OneHotPreprocessor}

        # ---- pre-origin cross-validation of the linear models under both codings -----------------
        cv_rows, onehot_params = [], {}
        rng = np.random.default_rng(C.SEED + 17)
        for fs, feats in C.FEATURE_SETS.items():
            for name in lin:
                num_cv = cv_score(name, frozen[fs].get(name, {}), feats, tune_df, Preprocessor)
                cv_rows.append({"feature_set": fs, "model": name, "encoding": "numeric", "params": str(frozen[fs].get(name, {})), "cv_wmae": num_cv, "tuned_here": False})
                if name == "ridge":
                    best_p, best_s = None, np.inf
                    for _ in range(C.N_ITER["ridge"]):
                        p = sample_params("ridge", rng); s = cv_score("ridge", p, feats, tune_df, OneHotPreprocessor)
                        if s < best_s:
                            best_p, best_s = p, s
                    onehot_params[(fs, name)] = best_p
                    cv_rows.append({"feature_set": fs, "model": name, "encoding": "onehot", "params": str(best_p), "cv_wmae": best_s, "tuned_here": True})
                else:
                    onehot_params[(fs, name)] = {}
                    cv_rows.append({"feature_set": fs, "model": name, "encoding": "onehot", "params": "{}", "cv_wmae": cv_score(name, {}, feats, tune_df, OneHotPreprocessor), "tuned_here": False})
                log.info("CV %s/%s numeric=%.1f onehot=%.1f", fs, name, cv_rows[-2]["cv_wmae"], cv_rows[-1]["cv_wmae"])
        cv = pd.DataFrame(cv_rows)
        cv["engine_cv_wmae_reference"] = ref["cv_wmae"]; cv["beats_engine_cv"] = cv["cv_wmae"] < ref["cv_wmae"]
        save_table(cv, "encoding_cv")
        man.add(engine_selection_unchanged=bool(not cv["beats_engine_cv"].any()), reference_engine=ref["best_model"])
        log.info("engine CV-WMAE (reference) = %.1f; a linear model beats it under some coding: %s", ref["cv_wmae"], bool(cv["beats_engine_cv"].any()))

        # ---- test-window evaluation ----------------------------------------------------------------
        rows = []
        for origin in C.ORIGINS:
            train, test = split_at_origin(df, origin); scales = series_scales(train)
            for fs, feats in C.FEATURE_SETS.items():
                if fs == "A" and origin != C.MAIN_ORIGIN:
                    continue
                todo = [(m, e) for m in lin for e in enc]
                if fs == "B" and origin == C.MAIN_ORIGIN:
                    todo += [(m, e) for m in trees for e in enc]
                for name, e in todo:
                    t0 = time.time()
                    p = onehot_params[(fs, name)] if (e == "onehot" and name in lin) else frozen[fs].get(name, {})
                    _, met = fit_metrics(name, p, feats, train, test, scales, enc[e])
                    rows.append({"origin": origin, "feature_set": fs, "model": name, "encoding": e, **met, "fit_seconds": time.time() - t0})
                    log.info("%s %s %-6s %-7s WMAE=%.1f R2=%.3f inputs=%d", origin, fs, name, e, met["WMAE"], met["R2"], met["n_inputs"])
        res = pd.DataFrame(rows); save_table(res, "encoding_metrics")

        w = res.pivot_table(index=["origin", "feature_set", "model"], columns="encoding", values=["WMAE", "R2", "SMAPE"])
        w.columns = [f"{a}_{b}" for a, b in w.columns]
        w["WMAE_pct_onehot_vs_numeric"] = pct(w["WMAE_onehot"], w["WMAE_numeric"])
        w = w.reset_index(); save_table(w, "encoding_summary")
        log.info("coding comparison\n%s", w.round(3).to_string())
        log.info("E17 done")


if __name__ == "__main__":
    main()
