"""Helpers for the run03 supplementary experiments (E14-E18).

run03 re-uses the frozen artefacts of a finished reference run (REF_RUN, default run02): the frozen
hyper-parameters, the selected engine, the decision-review rows and the calibration predictions.
Nothing in the reference run is modified.
"""
import json
import os

import numpy as np
import pandas as pd

from . import config as C
from .data import Preprocessor, build_full_dataset
from .metrics import all_metrics
from .models import make_model, needs_scaling

REF_RUN = os.getenv("REF_RUN", "run02")
REF_DIR = C.RESULTS_DIR.parent / REF_RUN
# run04: a second, read-only reference run with the FULL input variant (run02), used for comparisons only
ALT_REF_RUN = os.getenv("ALT_REF_RUN", "run02")
ALT_REF_DIR = C.RESULTS_DIR.parent / ALT_REF_RUN

EXT = ["Temperature", "Fuel_Price", "CPI", "Unemployment"]
MDA = [f"MarkDown{i}" for i in range(1, 6)]
MDR = [f"MarkDown{i}_recorded" for i in range(1, 6)]
TREES = ["rf", "xgb", "lgbm"]


def ref_table(name, **kw):
    return pd.read_csv(REF_DIR / "tables" / f"{name}.csv", **kw)


def ref_pred(name):
    d = pd.read_parquet(REF_DIR / "predictions" / f"{name}.parquet")
    if "Date" in d.columns:
        d["Date"] = pd.to_datetime(d["Date"])
    return d


def ref_engine():
    return json.load(open(REF_DIR / "tables" / "best_model.json"))


def get_dataset(log=None):
    """Rebuild the feature table from the raw Kaggle files (deterministic; identical to E0)."""
    df = build_full_dataset()
    if C.SMOKE_STORES:
        df = df[df["Store"].isin(C.SMOKE_STORES)].reset_index(drop=True)
    if log:
        log.info("dataset rows=%d cols=%d (SMOKE_STORES=%s)", len(df), df.shape[1], C.SMOKE_STORES)
    return df


def alt_table(name, **kw):
    return pd.read_csv(ALT_REF_DIR / "tables" / f"{name}.csv", **kw)


def alt_pred(name):
    d = pd.read_parquet(ALT_REF_DIR / "predictions" / f"{name}.parquet")
    if "Date" in d.columns:
        d["Date"] = pd.to_datetime(d["Date"])
    return d


def alt_engine():
    return json.load(open(ALT_REF_DIR / "tables" / "best_model.json"))


def lag_external(df):
    """Replace external covariates and markdown fields by the value of the same store seven days earlier (as in E16)."""
    cols = EXT + MDA + MDR
    ext = df[["Store", "Date"] + cols].drop_duplicates(["Store", "Date"]).copy()
    ext["Date"] = ext["Date"] + pd.Timedelta(days=7)
    out = df.drop(columns=cols).merge(ext, on=["Store", "Date"], how="left")
    return out[df.columns]


def frozen_params(feature_set, table=None):
    """Frozen hyper-parameters of the reference run for one tuned feature set ('A' or 'B').

    `table` optionally passes the best_hyperparameters table of another run (e.g. alt_table(...))."""
    best = ref_table("best_hyperparameters") if table is None else table
    out = best[best["feature_set"] == feature_set].set_index("model")["params"].map(json.loads).to_dict()
    if C.SMOKE:  # keep the smoke test fast; the full run uses the frozen values unchanged
        for m in TREES:
            if m in out:
                out[m] = dict(out[m]); out[m]["n_estimators"] = min(int(out[m].get("n_estimators", 100)), 30)
        if "rf" in out:
            out["rf"]["max_depth"] = 10
    return out


def models_to_run(default=None):
    """Optional MODELS_ONLY=rf,ridge restricts the model list (used only for local smoke checks)."""
    default = list(default or C.MODELS)
    only = os.getenv("MODELS_ONLY")
    return [m for m in default if m in only.split(",")] if only else default


def naive_baselines(train, test):
    """Same definition as E1: lag_1 with series-mean fallback; lag_52 with naive-1 fallback; series mean."""
    series_mean = train.groupby(["Store", "Dept"])[C.TARGET].mean().rename("series_mean").reset_index()
    t = test.merge(series_mean, on=["Store", "Dept"], how="left")
    t["series_mean"] = t["series_mean"].fillna(train[C.TARGET].mean())
    t["naive1"] = t["lag_1"].fillna(t["series_mean"])
    t["snaive"] = t["lag_52"].fillna(t["naive1"])
    return t


def fit_predict(name, params, feats, train, test, pre_cls=Preprocessor):
    pre = pre_cls(feats, scale=needs_scaling(name))
    xtr = pre.fit_transform(train); xte = pre.transform(test)
    model = make_model(name, params); model.fit(xtr, train[C.TARGET])
    return model.predict(xte), xtr.shape[1]


def fit_metrics(name, params, feats, train, test, scales, pre_cls=Preprocessor):
    pred, n_inputs = fit_predict(name, params, feats, train, test, pre_cls)
    return pred, {**all_metrics(test, pred, scales), "n_inputs": n_inputs}


def pct(a, b):
    """Percentage change of a relative to b."""
    return (np.asarray(a, float) / np.asarray(b, float) - 1.0) * 100.0
