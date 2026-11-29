# -*- coding: utf-8 -*-
"""
US arm, step 1: series stitching + Serfling-type baseline + weekly percent deviations
====================================================================================
Convention source: spec.md sections 1-3; stitching rules per the download verification
report (us_weekly) and the WONDER stitching report (wonder).

Stitching rules (all-cause):
  Three Socrata tables (kanr 2014-2019 final + muzy 2020-2023-09 provisional + xkkf tail
  gap-fill) stitched with WONDER 2023+ (2026-11-22 snapshot); over the overlap
  2023-01-07..2023-09-16 WONDER wins (WONDER = revised ground truth); the source column is kept.
  Tail truncation: same-week year-over-year diagnostics of the WONDER tail show a gap >7%
  starting 2026-10-31, so the truncation line is week_ending <= 2026-10-24 (gap <=2%).
  The age series and P&I (provisional segment) end at 2023-07-22, per the verification report.
P&I (independent outcome): Socrata UCD only (kanr = J10 2014-2019; muzy = J09-J18
  2020-2023-09), never mixed with the WONDER MCD definition. The two segments have a
  subtype-definition break (J10 vs J09-J18), so the baseline is fit piecewise.
New York: WONDER folds NYC into New York; the Socrata segment merges New York + New York
  City by week to align the definitions.

Baseline (spec section 2, Serfling type, no displacement correction):
  weekly deaths = linear trend + 2 annual harmonics (period 52.18 weeks), OLS;
  time index t = MMWR_Year*53 + MMWR_Week.
  Leave-one-season-out (leakage guard): when computing expected values for weeks inside
  the season-s window, the fit sample excludes
    (i)   the season-s window (NH MMWR W40(year s)-W20(year s+1), window definition
          inherited from the exposure panel);
    (ii)  COVID-period weeks 2020-03-01..2022-12-31;
    (iii) suppressed (NULL) weeks and truncated tail weeks;
    (iv)  epidemic weeks of other seasons (Serfling iteration: residuals > 1.96 x fit SD
          -> flag epidemic week -> remove and refit, <=10 rounds).
  Weeks outside any window (MMWR W21-W39) use the full-sample baseline (which contains all
  season windows; the effect on summer-week deviations is directionally ambiguous and tiny -
  documented in diagnostics).
  Built-in assertions: the season-s fit sample contains no season-s window week; the main
  analysis fit sample contains no COVID weeks.

Series: national_allcause + 6 age bands (y5bj, national Unweighted) + PI (national UCD)
  + all-cause for the 10 largest states.

Outputs (results/us/):
  _stitched_weekly.csv   stitched weekly observations per series (source, truncation /
                         suppression flags)
  _deviations.csv        weekly observed/expected/pct_dev (all series)
  _baseline_diag.csv     per-series x per-fit diagnostics (n / R2 / residual SD /
                         removed epidemic weeks / non-epidemic residual mean)
Writes only this script and its output directory; everything else is read-only.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WEEK_DIR = ROOT / "data" / "us_weekly"
WONDER_DIR = ROOT / "data" / "us_weekly_wonder"
OUT_DIR = ROOT / "results" / "us"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PERIOD = 52.18            # harmonic period (weeks), spec section 1
COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2022-12-31")
TAIL_CUT_ALLCAUSE = pd.Timestamp("2026-10-24")   # all-cause tail truncation (see module docstring)
TAIL_CUT_2023 = pd.Timestamp("2023-07-22")       # age and P&I provisional segment truncation (verification report)
N_HARMONICS = 2
EPIDemic_Z = 1.96
MAX_ITER = 10

STATES = ["California", "Texas", "Florida", "New York", "Pennsylvania", "Illinois",
          "Ohio", "Georgia", "North Carolina", "Michigan"]
AGE_GROUPS = ["Under 25 years", "25-44 years", "45-64 years", "65-74 years",
              "75-84 years", "85 years and older"]

# Season window definition (inherited from the exposure panel _season_panel.csv: NH_W40-W20, implemented on MMWR weeks)
WINDOW_LABEL = "NH_W40-W20"


def first_saturday_on_or_after(d):
    return d + pd.Timedelta(days=(5 - d.weekday()) % 7)


def mmwr_week1_end(year):
    """End of MMWR week 1 = the first Saturday on or after January 4 of the year."""
    return first_saturday_on_or_after(pd.Timestamp(year=year, month=1, day=4))


def mmwr_year_week(we):
    """week_ending (a Saturday) -> (MMWR year, MMWR week)."""
    y = we.year
    w1 = mmwr_week1_end(y)
    if we < w1:
        y -= 1
        w1 = mmwr_week1_end(y)
    return y, int((we - w1).days // 7) + 1


def season_of(we):
    """Assign an MMWR week to an influenza season (NH_W40-W20 rule, matching the exposure panel):
    W40-W52 -> current year, W1-W20 -> previous year. Returns (season, in_window);
    (None, False) otherwise."""
    y, w = mmwr_year_week(we)
    if w >= 40:
        return y, True
    if w <= 20:
        return y - 1, True
    return None, False


# ---------------- stitching ----------------

def stitch_series():
    """Stitch national, 6 age bands, P&I, and the 10 largest states; returns
    dict[series] -> DataFrame (week_ending, observed, source) with truncation and
    suppression flag columns."""
    kanr = pd.read_csv(WEEK_DIR / "3yf8-kanr.csv", parse_dates=["week_ending"])
    muzy = pd.read_csv(WEEK_DIR / "muzy-jte6.csv", parse_dates=["week_ending"])
    xkkf = pd.read_csv(WEEK_DIR / "xkkf-xrst.csv", parse_dates=["week_ending"])
    y5 = pd.read_csv(WEEK_DIR / "y5bj-9g5w.csv", parse_dates=["week_ending"])
    won = pd.read_csv(WONDER_DIR / "wonder_2023plus.csv",
                      parse_dates=["week_ending_date"]).rename(
        columns={"week_ending_date": "week_ending"})

    out = {}

    def socrata_state(df, jur_name):
        s = df[df["jurisdiction"] == jur_name][["week_ending", "allcause"]].rename(
            columns={"allcause": "observed"}).copy()
        s["source"] = "socrata"
        return s

    # --- all-cause: national and 10 states (three Socrata tables -> WONDER covers the overlap) ---
    socrata_nat = socrata_state(kanr, "United States")
    m = socrata_state(muzy, "United States")
    x = socrata_state(xkkf, "United States")
    socrata_nat = pd.concat([socrata_nat, m])
    # xkkf only fills weeks missing from muzy
    have = set(socrata_nat["week_ending"])
    socrata_nat = pd.concat([socrata_nat, x[~x["week_ending"].isin(have)]])
    socrata_nat = socrata_nat.drop_duplicates("week_ending", keep="last")

    won_nat = won[won["jurisdiction"] == "United States"][["week_ending", "allcause"]].rename(
        columns={"allcause": "observed"}).copy()
    won_nat["source"] = "wonder"

    def merge_wonder(soc, won_df, jur=None):
        """Socrata + WONDER; overlapping weeks (WONDER coverage starts 2023-01-07) follow WONDER.
        The stable sort ensures WONDER (concatenated last) overwrites Socrata for the same week."""
        df = pd.concat([soc, won_df]).sort_values("week_ending", kind="stable")
        df = df.drop_duplicates("week_ending", keep="last")   # WONDER is last -> wins the overlap
        return df.reset_index(drop=True)

    nat = merge_wonder(socrata_nat, won_nat)
    nat = nat[nat["week_ending"] <= TAIL_CUT_ALLCAUSE]
    out["national_allcause"] = nat

    for st in STATES:
        soc = socrata_state(kanr, st)
        m1 = socrata_state(muzy, st)
        x1 = socrata_state(xkkf, st)
        soc = pd.concat([soc, m1])
        have = set(soc["week_ending"])
        soc = pd.concat([soc, x1[~x1["week_ending"].isin(have)]]).drop_duplicates(
            "week_ending", keep="last")
        if st == "New York":
            # WONDER folds NYC into New York: merge New York + New York City in the Socrata segment to align
            nyc = pd.concat([socrata_state(kanr, "New York City"),
                             socrata_state(muzy, "New York City"),
                             socrata_state(xkkf, "New York City")])
            have_ny = set(soc["week_ending"])
            nyc = nyc[nyc["week_ending"].isin(have_ny)]
            ny_sum = (soc.merge(nyc, on="week_ending", suffixes=("", "_nyc")))
            ny_sum["observed"] = ny_sum["observed"] + ny_sum["observed_nyc"]
            ny_sum["source"] = ny_sum["source"] + "+nyc"
            soc = ny_sum[["week_ending", "observed", "source"]]
        won_st = won[won["jurisdiction"] == st][["week_ending", "allcause"]].rename(
            columns={"allcause": "observed"}).copy()
        won_st["source"] = "wonder"
        df = merge_wonder(soc, won_st)
        df = df[df["week_ending"] <= TAIL_CUT_ALLCAUSE]
        out[f"state_{st}"] = df.reset_index(drop=True)

    # --- age bands (y5bj, national Unweighted; the jurisdiction column is blank on national rows) ---
    for ag in AGE_GROUPS:
        s = y5[y5["age_group"] == ag][["week_ending", "allcause"]].rename(
            columns={"allcause": "observed"}).copy()
        s["source"] = "socrata_y5bj"
        s = s[s["week_ending"] <= TAIL_CUT_2023]     # verification report: incomplete after 2023-07-22
        out[f"age_{ag}"] = s.reset_index(drop=True)

    # --- P&I (UCD definition, Socrata only): J10 (2014-2019) vs J09-J18 (2020-2023-09)
    #     have a subtype-definition break, so they are two separately fit series;
    #     us_main.py stitches the deviations week by week ---
    pi1 = kanr[kanr["jurisdiction"] == "United States"][["week_ending", "flu_pneu"]].rename(
        columns={"flu_pneu": "observed"})
    pi1["source"] = "socrata_ucd_J10"
    pi1 = pi1.dropna(subset=["observed"]).reset_index(drop=True)
    out["PI_ucd_J10"] = pi1
    pi2 = muzy[muzy["jurisdiction"] == "United States"][["week_ending", "flu_pneu"]].rename(
        columns={"flu_pneu": "observed"})
    pi2["source"] = "socrata_ucd_J09J18"
    pi2 = pi2.dropna(subset=["observed"]).reset_index(drop=True)
    pi2 = pi2[pi2["week_ending"] <= TAIL_CUT_2023]   # provisional tail insufficiently revised; truncate
    out["PI_ucd_J09J18"] = pi2.reset_index(drop=True)

    return out


# ---------------- baseline ----------------

def design_matrix(t, n_harmonics=N_HARMONICS, extra=None):
    cols = [np.ones(len(t)), t - t.mean()]      # intercept + linear trend (centered)
    for k in range(1, n_harmonics + 1):
        ang = 2 * np.pi * k * t / PERIOD
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    if extra is not None and np.size(extra):
        ex = np.asarray(extra)
        if ex.ndim == 1:
            cols.append(ex)
        else:
            cols.extend([ex[:, j] for j in range(ex.shape[1])])
    return np.column_stack(cols)


def fit_serfling(weeks_df, n_harmonics=N_HARMONICS, extra=None):
    """Fit the baseline on a given sample of weeks (Serfling-type iterative removal of
    epidemic weeks, leakage-guarded).
    weeks_df must contain columns t, observed (both already past the truncation /
    suppression filters); extra is an optional additional column aligned with the rows of
    weeks_df (e.g. a post-COVID step dummy).
    Two guards against runaway cascade removal:
      (1) The threshold SD is frozen at the residual SD (SD0) of the first full-sample
          fit - if SD were recomputed each round, removals would shrink SD, lower the
          threshold, and trigger further removals, cascading away most of the sample
          (observed in the first version: 207/298 weeks removed for the 75-84 age group).
      (2) A minimum-kept-sample guard: if after a round kept.sum() < n_params + 5 (short
          samples with higher-order harmonics can overfit a tiny SD0 -> under a fixed
          threshold nearly everything is removed -> cascading to empty; observed with
          3 harmonics on the short PI J09-J18 segment, n_fit=0), removal is aborted and
          the code falls back to the full-sample fit beta0.
    Returns (beta, diag dict)."""
    t = weeks_df["t"].to_numpy(float)
    y = weeks_df["observed"].to_numpy(float)
    ex = None
    if extra is not None:
        ex = np.asarray(extra)
        ex = ex[:, np.newaxis] if ex.ndim == 1 else ex
    X0 = design_matrix(t, n_harmonics, ex)
    beta0, *_ = np.linalg.lstsq(X0, y, rcond=None)
    sd0 = (y - X0 @ beta0).std(ddof=X0.shape[1])
    n_params = X0.shape[1]
    kept = np.ones(len(y), dtype=bool)
    n_removed_total = 0
    aborted = False
    for it in range(MAX_ITER):
        X = design_matrix(t[kept], n_harmonics, ex[kept] if ex is not None else None)
        beta, *_ = np.linalg.lstsq(X, y[kept], rcond=None)
        resid = y - design_matrix(t, n_harmonics, ex) @ beta
        new_kept = ~(resid > EPIDemic_Z * sd0)    # one-sided: only excess mortality counts as an epidemic week
        if int(new_kept.sum()) < n_params + 5:    # minimum-kept guard
            aborted = True
            break
        if (new_kept == kept).all():
            break
        n_removed_total += int((kept & ~new_kept).sum())
        kept = new_kept
    if aborted:
        beta, kept = beta0, np.ones(len(y), dtype=bool)
        n_removed_total = 0
    X = design_matrix(t[kept], n_harmonics, ex[kept] if ex is not None else None)
    beta, *_ = np.linalg.lstsq(X, y[kept], rcond=None)
    resid_kept = y[kept] - X @ beta
    ss_res = float((resid_kept ** 2).sum())
    ss_tot = float(((y[kept] - y[kept].mean()) ** 2).sum())
    diag = {
        "n_eligible": int(len(y)),
        "n_fit": int(kept.sum()),
        "n_epidemic_removed": int(n_removed_total),
        "frac_removed": float(n_removed_total / len(y)),
        "removal_aborted": bool(aborted),
        "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
        "resid_sd0": float(sd0),
        "resid_sd_final": float(resid_kept.std(ddof=X.shape[1])),
        "resid_mean_non_epi": float(resid_kept.mean()),
        "n_harmonics": n_harmonics,
    }
    return beta, diag


# Anti-extrapolation guard tolerance (weeks): if a prediction week's t falls outside the
# fit sample's t range by more than 8 weeks, the expected value is set to NA.
EXTRAP_TOL_WEEKS = 8


def build_baselines(series_map, n_harmonics=N_HARMONICS, exclude_covid=True,
                    post_step=False):
    """Fit each series: a full-sample baseline + a leave-one-season-out baseline per season
    window; outputs weekly expected/pct_dev.
    With post_step=True, a post-COVID step dummy (week_ending >= 2023-01-07 = 1) is added
    to absorb the mortality level shift across the COVID discontinuity (a sensitivity
    variant; documented in diagnostics).
    Anti-extrapolation guard: if a window fit's prediction weeks fall outside the fit
    sample's t range by more than 8 weeks, expected values are set to NA
    (in practice the short PI J09-J18 segment has only 29 weeks in 2023, and extrapolating
    to the winter of 2020 would give absurd values).
    Returns (dev_long, diag_long). Assertions are built in."""
    dev_rows, diag_rows = [], []
    for series, df in series_map.items():
        d = df.dropna(subset=["observed"]).copy().reset_index(drop=True)
        d["season"], d["in_window"] = zip(*d["week_ending"].map(season_of))
        d["mmwr_year"], d["mmwr_week"] = zip(*d["week_ending"].map(mmwr_year_week))
        d["t"] = d["mmwr_year"] * 53 + d["mmwr_week"]
        d["in_covid"] = (d["week_ending"] >= COVID_START) & (d["week_ending"] <= COVID_END)
        d["eligible"] = ~d["in_covid"] if exclude_covid else True
        if post_step:
            d["post1"] = (d["week_ending"] >= pd.Timestamp("2023-01-07")).astype(float)

        def ex_of(mask):
            return d.loc[mask, "post1"].to_numpy() if post_step else None

        windows = sorted({s for s, inw in zip(d["season"], d["in_window"])
                          if s is not None and inw})

        # full-sample baseline (source of expected values for out-of-window W21-W39 weeks;
        # sample = eligible weeks, Serfling iterative removal)
        fit_full = d[d["eligible"]]
        if exclude_covid:   # COVID-exclusion assertion
            assert not fit_full["in_covid"].any()
        beta_full, diag_full = fit_serfling(fit_full, n_harmonics, ex_of(fit_full.index))
        diag_rows.append({"series": series, "fit": "full", **diag_full})

        exp = np.full(len(d), np.nan)
        fit_src = pd.Series(["full"] * len(d))

        # out-of-window weeks (W21-W39) -> full-sample baseline
        off = (d["in_window"] == False).to_numpy()
        exp[off] = design_matrix(d.loc[off, "t"].to_numpy(float), n_harmonics,
                                 ex_of(off)) @ beta_full

        # leave-one-season-out baseline: weeks inside the season-q window
        for q in windows:
            in_q = ((d["season"] == q) & d["in_window"]).to_numpy()
            fit_sample = d[d["eligible"] & ~in_q]
            # ---- leakage assertion: the season-q fit sample contains no season-q window week ----
            # (W21-W39 weeks have season=None, so all weeks with season==q are inside the window)
            assert not (fit_sample["season"] == q).any(), \
                f"LEAKAGE: {series} season {q} fit sample contains own window weeks"
            beta_q, diag_q = fit_serfling(fit_sample, n_harmonics, ex_of(fit_sample.index))
            if diag_q["frac_removed"] > 0.25:
                diag_q["warning"] = "removed>25% of fit sample"
            if diag_q.get("removal_aborted"):
                diag_q["warning"] = "removal aborted (min-kept guard); used full-sample fit"
            # ---- anti-extrapolation guard ----
            t_lo, t_hi = fit_sample["t"].min(), fit_sample["t"].max()
            tq = d.loc[in_q, "t"].to_numpy(float)
            extrap = (tq < t_lo - EXTRAP_TOL_WEEKS) | (tq > t_hi + EXTRAP_TOL_WEEKS)
            pred = design_matrix(tq, n_harmonics, ex_of(d.index[in_q])) @ beta_q
            pred[extrap] = np.nan
            diag_q["n_pred_extrap_na"] = int(extrap.sum())
            diag_rows.append({"series": series, "fit": f"season_{q}", **diag_q})
            exp[in_q] = pred
            fit_src[in_q] = f"season_{q}"

        d["expected"] = exp
        d["fit_used"] = fit_src
        d["pct_dev"] = np.where(
            (d["expected"] > 0) & d["observed"].notna(),
            100.0 * (d["observed"] - d["expected"]) / d["expected"], np.nan)
        # main-spec convention: deviations in COVID-period weeks are NA (COVID weeks never enter the baseline fit anyway)
        d.loc[d["in_covid"], "pct_dev"] = np.nan
        d["series"] = series
        dev_rows.append(d[["week_ending", "mmwr_year", "mmwr_week", "season", "in_window",
                           "series", "observed", "expected", "pct_dev", "source",
                           "in_covid", "fit_used"]])
    dev = pd.concat(dev_rows, ignore_index=True)
    diag = pd.DataFrame(diag_rows)
    return dev, diag


def main():
    print("== 1. Stitching weekly series ==")
    series_map = stitch_series()
    for k, v in series_map.items():
        print(f"   {k}: {len(v)} weeks  {v['week_ending'].min().date()}..{v['week_ending'].max().date()}"
              f"  NA={v['observed'].isna().sum()}")

    print("== 2. Fitting baselines (2 harmonics + trend, leave-one-season-out) ==")
    dev, diag = build_baselines(series_map)
    print(f"   deviation table {len(dev)} rows; fit diagnostics {len(diag)} rows")
    n_leak_assert = "PASS (assertion built into build_baselines)"

    # quick diagnostics
    key = diag[(diag["fit"] == "full")]
    print(key[["series", "n_eligible", "n_fit", "r2", "resid_sd_final",
               "n_epidemic_removed", "resid_mean_non_epi"]].to_string(index=False))

    # ---- write outputs ----
    stitched = []
    for k, v in series_map.items():
        v2 = v.copy()
        v2["series"] = k
        stitched.append(v2)
    stitched = pd.concat(stitched, ignore_index=True)
    stitched.to_csv(OUT_DIR / "_stitched_weekly.csv", index=False)
    dev.to_csv(OUT_DIR / "_deviations.csv", index=False)
    diag.to_csv(OUT_DIR / "_baseline_diag.csv", index=False)

    meta = {
        "tail_cut_allcause": str(TAIL_CUT_ALLCAUSE.date()),
        "tail_cut_2023_series": str(TAIL_CUT_2023.date()),
        "covid_excluded_from_fits": f"{COVID_START.date()}..{COVID_END.date()}",
        "window_label": WINDOW_LABEL,
        "period_weeks": PERIOD,
        "n_harmonics": N_HARMONICS,
        "epidemic_threshold": f"resid > {EPIDemic_Z} x fit SD (one-sided)",
        "leakage_assertion": n_leak_assert,
        "series": {k: int(len(v)) for k, v in series_map.items()},
    }
    (OUT_DIR / "_baseline_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2))
    print(f"== outputs: {OUT_DIR}/_stitched_weekly.csv, _deviations.csv, _baseline_diag.csv ==")


if __name__ == "__main__":
    main()
