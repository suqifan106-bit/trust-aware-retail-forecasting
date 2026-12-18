"""E21: do the review queues built from inputs known at issuance select the same forecasts as the queues of the
full-input pipeline?

Because stability of average WMAE under restricted inputs does not by itself imply that the same individual forecasts
would be selected for review, this script compares, on identical test rows,

  known : review rows of the reference run of this run (REF_RUN; engine, SHAP values, calibration and triggers all built
          from inputs known at issuance; T4 uses previous-week markdown records)
  full  : review rows of the full-variant run (ALT_REF_RUN = run02; target-week external covariates and markdowns)

Every strategy is ranked week by week with one shared tie-break key. No model is refitted.
Outputs:
  queue_overlap          per scope x budget x strategy: share of the known queue also in the full queue, Jaccard index,
                         Spearman correlation of the two scores, recall of each queue on its own large-error labels and
                         on the labels of the other pipeline
  queue_overlap_labels   agreement of the large-error labels and of the forecasts themselves
  queue_overlap_triggers agreement of the binary triggers T1, T3, T4
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common import config as C
from common.io import Manifest, get_logger, save_table
from common.review import BUDGETS, base_scores, load_review_rows, select
from common.supp import ALT_REF_RUN, REF_RUN, alt_engine, alt_pred, ref_engine, ref_pred

K = ["origin", "Store", "Dept", "Date"]


def main():
    log = get_logger("e21_queue_overlap")
    with Manifest("e21_queue_overlap", {"ref_run": REF_RUN, "alt_ref_run": ALT_REF_RUN}) as man:
        eng_k, eng_f = ref_engine()["best_model"], alt_engine()["best_model"]
        k = load_review_rows(ref_pred, eng_k); f = load_review_rows(alt_pred, eng_f)
        n_k, n_f = len(k), len(f)
        common = k[K].merge(f[K], on=K, how="inner")
        k = k.merge(common, on=K, how="inner").sort_values(K).reset_index(drop=True)
        f = f.merge(common, on=K, how="inner").sort_values(K).reset_index(drop=True)
        assert len(k) == len(f) and (k[K].astype(str).values == f[K].astype(str).values).all()
        if not C.SMOKE:
            assert len(k) == n_k == n_f, (len(k), n_k, n_f)  # both pipelines must cover exactly the same test rows
        tb = np.random.default_rng(C.SEED).random(len(k)); k["tiebreak"] = tb; f["tiebreak"] = tb
        man.add(engine_known=eng_k, engine_full=eng_f, rows_known=n_k, rows_full=n_f, rows_compared=len(k))
        log.info("engine known=%s full=%s | rows compared=%d (known %d, full %d)", eng_k, eng_f, len(k), n_k, n_f)

        idx_scopes = [(f"origin_{o}", np.where(k["origin"].values == o)[0]) for o in C.ORIGINS]
        idx_scopes += [("pooled_4_origins", np.arange(len(k))), ("pooled_3_origins_without_earliest", np.where(k["origin"].values != C.ORIGINS[0])[0])]
        rows, lab_rows, trig_rows = [], [], []
        for scope, idx in idx_scopes:
            if len(idx) == 0:
                continue
            a = k.iloc[idx].reset_index(drop=True); b = f.iloc[idx].reset_index(drop=True)
            sa, sb = base_scores(a), base_scores(b)
            la, lb = a["large_error"].values.astype(bool), b["large_error"].values.astype(bool)
            lab_rows.append({"scope": scope, "rows": len(a), "large_known": int(la.sum()), "large_full": int(lb.sum()), "large_both": int((la & lb).sum()),
                             "large_only_known": int((la & ~lb).sum()), "large_only_full": int((~la & lb).sum()),
                             "label_jaccard": float((la & lb).sum() / max((la | lb).sum(), 1)), "label_agreement": float((la == lb).mean()),
                             "tier_agreement": float((a["tier"].values == b["tier"].values).mean()),
                             "mean_abs_forecast_difference": float(np.abs(a["pred"].values - b["pred"].values).mean()),
                             "mean_abs_forecast_difference_pct_of_mean_sales": float(100 * np.abs(a["pred"].values - b["pred"].values).mean() / np.abs(a[C.TARGET].values).mean()),
                             "spearman_abs_error": float(spearmanr(a["ae"].values, b["ae"].values).statistic),
                             "mae_known": float(a["ae"].mean()), "mae_full": float(b["ae"].mean())})
            for t in ["T1", "T3", "T4", "any"]:
                ta, tbb = a[t].values.astype(bool), b[t].values.astype(bool)
                trig_rows.append({"scope": scope, "trigger": t, "flag_rate_known": float(ta.mean()), "flag_rate_full": float(tbb.mean()), "both": int((ta & tbb).sum()),
                                  "only_known": int((ta & ~tbb).sum()), "only_full": int((~ta & tbb).sum()), "jaccard": float((ta & tbb).sum() / max((ta | tbb).sum(), 1)),
                                  "precision_known": float(la[ta].mean()) if ta.any() else np.nan, "precision_full": float(lb[tbb].mean()) if tbb.any() else np.nan})
            for name in sa:
                rho = float(spearmanr(sa[name], sb[name]).statistic)
                for bud in BUDGETS:
                    ma = select(a, sa[name], bud, "weekly"); mb = select(b, sb[name], bud, "weekly")
                    rows.append({"scope": scope, "budget": bud, "strategy": name, "reviewed": int(ma.sum()), "in_both_queues": int((ma & mb).sum()),
                                 "overlap_share": float((ma & mb).sum() / max(ma.sum(), 1)), "queue_jaccard": float((ma & mb).sum() / max((ma | mb).sum(), 1)),
                                 "spearman_score": rho,
                                 "recall_known_queue_known_labels": float(la[ma].sum() / max(la.sum(), 1)), "recall_full_queue_full_labels": float(lb[mb].sum() / max(lb.sum(), 1)),
                                 "recall_known_queue_full_labels": float(lb[ma].sum() / max(lb.sum(), 1)), "recall_full_queue_known_labels": float(la[mb].sum() / max(la.sum(), 1))})
        res = pd.DataFrame(rows); save_table(res, "queue_overlap"); save_table(pd.DataFrame(lab_rows), "queue_overlap_labels"); save_table(pd.DataFrame(trig_rows), "queue_overlap_triggers")
        show = res[(res["scope"] == "pooled_4_origins") & (res["budget"].isin([0.10, 0.25]))]
        log.info("queue overlap, known versus full (pooled)\n%s", show.round(4).to_string())
        log.info("labels\n%s", pd.DataFrame(lab_rows).round(4).to_string())
        log.info("triggers (pooled)\n%s", pd.DataFrame(trig_rows).query("scope == 'pooled_4_origins'").round(4).to_string())
        log.info("E21 done")


if __name__ == "__main__":
    main()
