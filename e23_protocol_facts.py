"""E23: dates and weights of the evaluation protocol, written out as tables (no model is fitted).

Tabulates exact date boundaries and row counts used for hyper-parameter / model selection, for fitting the calibration model
and for scoring the calibration window across all four origins (including the earliest origin), together with
the exact holiday weeks that carry the WMAE weight of 5.
Outputs:
  protocol_dates    one row per origin: selection period, cross-validation blocks, training period, calibration fit
                    period, calibration window, test window, and how many calibration weeks lie inside the selection
                    period (and in which cross-validation block)
  protocol_cv_folds the three expanding-window folds on unique dates used for selection
  holiday_weeks     every week with IsHoliday = 1: date, named holiday, rows, WMAE weight, test window that contains it
  holiday_check     IsHoliday rows versus the union of the four named holiday flags
"""
import numpy as np
import pandas as pd

from common import config as C
from common.data import split_at_origin
from common.io import Manifest, get_logger, save_table
from common.supp import get_dataset

D = lambda x: str(pd.Timestamp(x).date())


def main():
    log = get_logger("e23_protocol_facts")
    with Manifest("e23_protocol_facts") as man:
        df = get_dataset(log)
        tune = df[df["Date"] < pd.Timestamp(C.TUNING_CUTOFF)]
        u = np.array(sorted(tune["Date"].unique())); blocks = np.array_split(u, C.CV_SPLITS + 1)
        folds = []
        for k in range(1, C.CV_SPLITS + 1):
            tr = np.concatenate(blocks[:k]); va = blocks[k]
            folds.append({"fold": k, "train_start": D(tr[0]), "train_end": D(tr[-1]), "train_weeks": len(tr), "train_rows": int(tune["Date"].isin(tr).sum()),
                          "validation_start": D(va[0]), "validation_end": D(va[-1]), "validation_weeks": len(va), "validation_rows": int(tune["Date"].isin(va).sum())})
        save_table(pd.DataFrame(folds), "protocol_cv_folds")
        block_of = {pd.Timestamp(d): i + 1 for i, blk in enumerate(blocks) for d in blk}

        rows = []
        for o in C.ORIGINS:
            train, test = split_at_origin(df, o)
            dates = sorted(train["Date"].unique()); cal_dates = dates[-C.CAL_WEEKS:]; pre_dates = dates[:-C.CAL_WEEKS]
            inside = [d for d in cal_dates if pd.Timestamp(d) < pd.Timestamp(C.TUNING_CUTOFF)]
            rows.append({"origin": o, "selection_start": D(u[0]), "selection_end": D(u[-1]), "selection_weeks": len(u), "selection_rows": len(tune),
                         "train_start": D(dates[0]), "train_end": D(dates[-1]), "train_weeks": len(dates), "train_rows": len(train),
                         "calibration_fit_start": D(pre_dates[0]), "calibration_fit_end": D(pre_dates[-1]), "calibration_fit_weeks": len(pre_dates),
                         "calibration_fit_rows": int(train["Date"].isin(pre_dates).sum()),
                         "calibration_window_start": D(cal_dates[0]), "calibration_window_end": D(cal_dates[-1]), "calibration_window_weeks": len(cal_dates),
                         "calibration_window_rows": int(train["Date"].isin(cal_dates).sum()),
                         "test_start": D(test["Date"].min()), "test_end": D(test["Date"].max()), "test_weeks": int(test["Date"].nunique()), "test_rows": len(test),
                         "calibration_weeks_inside_selection_period": len(inside),
                         "cv_blocks_of_those_weeks": "|".join(sorted({str(block_of[pd.Timestamp(d)]) for d in inside})) if inside else "",
                         "calibration_weeks_used_as_cv_validation": int(sum(block_of[pd.Timestamp(d)] >= 2 for d in inside)),
                         "calibration_fit_ends_before_calibration_window": bool(pd.Timestamp(pre_dates[-1]) < pd.Timestamp(cal_dates[0])),
                         "test_holiday_weeks": int(test.loc[test["IsHoliday"] == 1, "Date"].nunique()), "test_holiday_rows": int((test["IsHoliday"] == 1).sum())})
        prot = pd.DataFrame(rows); save_table(prot, "protocol_dates")
        log.info("protocol dates\n%s", prot.T.to_string())

        flags = list(C.HOLIDAY_WEEKS)
        named = df[flags].max(axis=1)
        chk = {"rows": len(df), "IsHoliday_rows": int((df["IsHoliday"] == 1).sum()), "IsHoliday_share": float((df["IsHoliday"] == 1).mean()),
               "named_flag_rows": int((named == 1).sum()), "rows_IsHoliday_without_named_flag": int(((df["IsHoliday"] == 1) & (named == 0)).sum()),
               "rows_named_flag_without_IsHoliday": int(((df["IsHoliday"] == 0) & (named == 1)).sum()), "identical": bool((df["IsHoliday"].values == named.values).all()),
               "holiday_weight": C.HOLIDAY_WEIGHT}
        save_table(pd.DataFrame([chk]), "holiday_check")
        hw = []
        windows = {o: set(split_at_origin(df, o)[1]["Date"].unique()) for o in C.ORIGINS}
        for d, g in df[df["IsHoliday"] == 1].groupby("Date"):
            name = [f for f in flags if g[f].max() == 1]
            hw.append({"Date": D(d), "holiday": "|".join(n.replace("is_", "") for n in name) or "unnamed", "rows": len(g), "wmae_weight": C.HOLIDAY_WEIGHT,
                       "test_window_of_origin": "|".join(o for o in C.ORIGINS if d in windows[o]) or "none (training only)"})
        hw = pd.DataFrame(hw); save_table(hw, "holiday_weeks")
        man.add(holiday_identical=chk["identical"], holiday_weeks=len(hw))
        log.info("holiday check %s\n%s", chk, hw.to_string())
        log.info("E23 done")


if __name__ == "__main__":
    main()
