"""Acceptance check for the supplementary experiments (E14-E18): files, manifests, invariants and reproduction of the reference run.

Writes results/<RUN_ID>/audit/acceptance.json and SHA256SUMS.txt; exits with code 1 if a check fails.
"""
import hashlib
import json
import sys

import pandas as pd

from common import config as C
from common.supp import REF_RUN, ref_table

TABLES = ["review_weekly_rows", "review_weekly_summary", "review_weekly_increment", "review_window_vs_weekly", "review_week_allocation",
          "review_t2_invariance", "review_sensitivity", "review_sensitivity_t3_increment", "review_score_ties",
          "availability_metrics", "availability_summary", "availability_vs_baselines", "availability_baselines", "availability_feature_table",
          "markdown_recorded_share", "encoding_cv", "encoding_metrics", "encoding_summary", "ablation_fixed_hparams", "ablation_fixed_hparams_effects"]
SCRIPTS = ["e14_weekly_review", "e15_review_sensitivity", "e16_availability", "e17_encoding", "e18_fixed_hparam_ablation"]
TOL = 5e-3  # relative WMAE tolerance for reproducing the reference run (threaded tree builders are not bit-identical)


def main():
    R = C.RESULTS_DIR; checks = []
    add = lambda name, ok, detail="": checks.append({"check": name, "ok": bool(ok), "detail": str(detail)})
    if not C.SMOKE:
        TABLES.extend(["availability_repro_check", "ablation_fixed_repro_check"])
    for t in TABLES:
        p = R / "tables" / f"{t}.csv"
        add(f"table {t}", p.exists() and len(pd.read_csv(p)) > 0, p)
    for s in SCRIPTS:
        p = R / "manifests" / f"{s}.json"
        st = json.load(open(p))["status"] if p.exists() else "missing"
        add(f"manifest {s}", st == "ok", st)
    add("figure review_recall_weekly", (R / "figures" / "review_recall_weekly.pdf").exists())
    try:
        inv = pd.read_csv(R / "tables" / "review_t2_invariance.csv")
        add("holiday term leaves weekly selections unchanged", inv["identical_selection"].all(), inv["rows_differing"].tolist())
        # window ranking must reproduce the recall curves of the reference run (tie rule differs, so allow 0.5 points)
        ref = ref_table("review_recall_curves"); new = pd.read_csv(R / "tables" / "review_window_vs_weekly.csv")
        names = {"tier_only (predicted sales)": "predicted_sales", "T1 only (instability ratio)": "T1_only", "T1+T2+T4 score": "T1+T2+T4", "T1+T2+T3+T4 score": "T1+T2+T3+T4"}
        worst = 0.0
        for rn, nn in names.items():
            for b in [0.10, 0.25]:
                a = ref[(ref["scope"] == "pooled_4_origins") & (ref["strategy"] == rn) & (ref["review_rate"].round(2) == b)]["large_error_recall"].iloc[0]
                c = new[(new["scope"] == "pooled_4_origins") & (new["strategy"] == nn) & (new["budget"].round(2) == b)]["recall_window"].iloc[0]
                worst = max(worst, abs(a - c))
        add("window ranking reproduces reference recall curves", worst < 0.005, f"max abs diff {worst:.4f}")
        if not C.SMOKE:
            for t in ["availability_repro_check", "ablation_fixed_repro_check"]:
                d = pd.read_csv(R / "tables" / f"{t}.csv")
                add(f"{t} within tolerance", d["rel_diff"].max() < TOL, f"max rel diff {d['rel_diff'].max():.2e}")
            m = pd.read_csv(R / "tables" / "availability_metrics.csv")
            add("availability: 4 origins x 4 variants + 2 x 5 models", len(m) == (4 * 4 + 2) * 5, len(m))
            e = pd.read_csv(R / "tables" / "ablation_fixed_hparams.csv")
            add("fixed-hparam ablation: 36 fits", len(e) == 4 * 4 * 2 + 4, len(e))
    except Exception as ex:  # a missing table is already reported above
        add("content checks", False, repr(ex))
    (R / "audit").mkdir(parents=True, exist_ok=True)
    ok = all(c["ok"] for c in checks)
    json.dump({"run_id": C.RUN_ID, "ref_run": REF_RUN, "smoke": C.SMOKE, "passed": ok, "checks": checks}, open(R / "audit" / "acceptance.json", "w"), indent=2)
    with open(R / "audit" / "SHA256SUMS.txt", "w") as f:
        for p in sorted(list((R / "tables").glob("*.csv")) + list((R / "figures").glob("*"))):
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(R)}\n")
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"] + (f"  [{c['detail']}]" if not c["ok"] else ""))
    print("ACCEPTANCE:", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
