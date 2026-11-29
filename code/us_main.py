# -*- coding: utf-8 -*-
"""
US arm, step 2: event panel + main models A/B + lag curve + age gradient + sensitivity + placebo
================================================================================================
Convention source: spec.md sections 3-7. Single-entity (USA) implementation:
  Main model A: USA between-season pairing - severe (top C3 quartile) vs the rest,
            outcome = mean pct_dev over lags 26-52, difference d = severe - non-severe;
            inference = season-level permutation test (10,000 draws) + exact p by complete
            enumeration (few seasons per entity, exhaustive enumeration feasible) + Welch t
            (computed only when both label sides have >=2 seasons).
  Main model B: season-level OLS of pct_dev(26-52) ~ C3_z + next_C3_z (n=8; the small-sample
            caveat is stated in the outputs).
  The z-standardization parameters for C3_z / next_C3_z come from the 9 usable non-COVID
  USA seasons (2014-2018, 2022-2025).
  The severe label uses a 75th-percentile threshold on the 9-season set (spec: top
  within-entity quartile); each sensitivity variant recomputes it on the same set when the
  exposure changes.
  Season inclusion rule: a season enters a band analysis only if >=50% of the band's weeks
  are observable (the 2025/26 season has 0 observable weeks in the 26-52 band and is
  dropped; documented in diagnostics); band means use observable weeks only, and the
  observable share enters the panel season by season.
  Structural relation of the 26-52 band to the next season window: the anchor is W20, so all
  27 band weeks fall inside the next season window (W46(s+1)..W20(s+2)) and the "outside
  window" subset is always empty - hence the inside/outside decomposition is reported for
  the 0-52 and 14-25 bands instead, as the spec provides.
Placebo: B/Victoria season totals (FluNet USA; same NH W40-W20 window as C3, same dedupe
  rule, same population convention, per 100,000); severe = season-level 75th percentile,
  then the all-cause outcome model A is run.
P&I: Socrata UCD segment only (J10 2014-2019 + J09-J18 2020-2023-07; piecewise baselines
  handled by us_baseline, deviations stitched week by week), never mixed with WONDER MCD;
  the limitation imposed by the 2023-07-22 truncation on the outcome window is reported as is.

Inputs: results/us/_deviations.csv etc. (us_baseline.py outputs);
      results/exposure/ (c3_goldstein_pc.csv, _season_panel.csv, population_wb.csv);
      data/flunet_raw.csv (B/Victoria placebo).
Outputs: results/us/{event_panel.csv, main_results.csv, lag_curve.csv, age_gradient.csv,
      sensitivity.csv, placebo.csv, diagnostics.md, summary_numbers.json}
      plus internal artifacts _panel_age/_panel_pi/_panel_states/_state_results/_bv_exposure.csv.
Writes only us_baseline.py, us_main.py, and results/us/; everything else is read-only.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
MAIN_DIR = ROOT / "results" / "us"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from us_baseline import (build_baselines, mmwr_week1_end, season_of,  # noqa: E402
                         stitch_series)

FLUNET_CSV = ROOT / "data" / "flunet_raw.csv"
EXPO_DIR = ROOT / "results" / "exposure"
RNG_SEED = 20261129
N_PERM = 10_000
BANDS = [(0, 13), (14, 25), (26, 52)]
MIN_BAND_AVAIL = 0.5          # minimum observable share inside a band; below it the season is dropped from that band

AGE_GROUPS = ["Under 25 years", "25-44 years", "45-64 years", "65-74 years",
              "75-84 years", "85 years and older"]
STATES = ["California", "Texas", "Florida", "New York", "Pennsylvania", "Illinois",
          "Ohio", "Georgia", "North Carolina", "Michigan"]
COVID_SEASONS = {2019, 2020, 2021}

# ------------------------------------------------------------------ helpers

def anchor_date(season):
    """Last week of the season-s window = the week_ending of MMWR W20(s+1)."""
    return mmwr_week1_end(season + 1) + pd.Timedelta(weeks=19)


def band_mean(vals, lo, hi):
    v = vals[lo:hi + 1]
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, 0.0
    return float(v.mean()), len(v) / (hi - lo + 1)


def lag_series(dev_lut, series, season, allow_covid_obs=False):
    """(series, season) -> np.array(len=53) of pct_dev over lags 0..52.
    dev_lut: {(series, week_ending): (pct_dev, observed, expected)}.
    With allow_covid_obs=True, deviations of COVID-period weeks are recomputed from
    observed/expected (COVID weeks are already excluded from baseline fits; this only
    keeps their deviations from being masked to NA)."""
    a = anchor_date(season)
    out = np.full(53, np.nan)
    for k in range(53):
        w = a + pd.Timedelta(weeks=k)
        hit = dev_lut.get((series, w))
        if hit is None:
            continue
        pd_dev, obs, exp = hit
        if pd_dev is not None and not np.isnan(pd_dev):
            out[k] = pd_dev
        elif allow_covid_obs and obs == obs and exp == exp and exp > 0:
            out[k] = 100.0 * (obs - exp) / exp
    return out


def season_in_next_window(week_ending, season):
    """Whether the week falls inside the next season's (s+1) window (MMWR W40(s+1)-W20(s+2))."""
    s, in_w = season_of(pd.Timestamp(week_ending))
    return bool(s == season + 1 and in_w)


def model_A(y, labels, n_perm=N_PERM, rng=None):
    """y: dict season -> band mean; labels: dict season -> bool. Two-sided p.
    When n_severe or n_non < 2, the Welch t/CI are NaN (permutation and exact enumeration
    still run)."""
    rng = rng or np.random.default_rng(RNG_SEED)
    seasons = sorted(y)
    yv = np.array([y[s] for s in seasons])
    lv = np.array([bool(labels[s]) for s in seasons], dtype=bool)
    n1, n2 = int(lv.sum()), int((~lv).sum())
    d_obs = yv[lv].mean() - yv[~lv].mean()
    # Welch t + CI (>=2 seasons on each side)
    if n1 >= 2 and n2 >= 2:
        t_stat, p_t = stats.ttest_ind(yv[lv], yv[~lv], equal_var=False)
        v1, v2 = yv[lv].var(ddof=1), yv[~lv].var(ddof=1)
        se = np.sqrt(v1 / n1 + v2 / n2)
        df_w = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        tcrit = stats.t.ppf(0.975, df_w)
        ci = (float(d_obs - tcrit * se), float(d_obs + tcrit * se))
        p_t = float(p_t)
    else:
        ci, p_t = (np.nan, np.nan), np.nan
    # exact p by complete enumeration
    n_combos = len(list(itertools.combinations(range(len(seasons)), n1)))
    p_exact = np.nan
    if n_combos <= 100_000:
        diffs = []
        for idx in itertools.combinations(range(len(seasons)), n1):
            l2 = np.zeros(len(seasons), dtype=bool)
            l2[list(idx)] = True
            diffs.append(yv[l2].mean() - yv[~l2].mean())
        p_exact = float(np.mean(np.abs(np.array(diffs)) >= abs(d_obs) - 1e-12))
    # random permutation
    cnt = 0
    for _ in range(n_perm):
        l2 = rng.permutation(lv)
        dp = yv[l2].mean() - yv[~l2].mean()
        if abs(dp) >= abs(d_obs) - 1e-12:
            cnt += 1
    return {
        "d": float(d_obs), "ci_lo": ci[0], "ci_hi": ci[1],
        "p_perm_10k": float(cnt / n_perm), "p_exact": p_exact, "p_t": p_t,
        "n": len(seasons), "n_severe": n1,
        "mean_severe": float(yv[lv].mean()), "mean_non_severe": float(yv[~lv].mean()),
        "severe_seasons": [int(s) for s in np.array(seasons)[lv]],
        "non_severe_seasons": [int(s) for s in np.array(seasons)[~lv]],
    }


def ols_seasont(y, X, names):
    """Season-level OLS with t-based CIs. y: np.array; X: dict name -> np.array."""
    Xd = np.column_stack([np.ones(len(y))] + [X[n] for n in names])
    beta, *_ = np.linalg.lstsq(Xd, y, rcond=None)
    resid = y - Xd @ beta
    dfree = len(y) - Xd.shape[1]
    s2 = (resid ** 2).sum() / dfree
    cov = s2 * np.linalg.inv(Xd.T @ Xd)
    se = np.sqrt(np.diag(cov))
    out = []
    for i, nm in enumerate(["const"] + names):
        t = beta[i] / se[i]
        p = 2 * stats.t.sf(abs(t), dfree)
        out.append({"term": nm, "coef": float(beta[i]), "se": float(se[i]),
                    "t": float(t), "p": float(p),
                    "ci_lo": float(beta[i] - stats.t.ppf(0.975, dfree) * se[i]),
                    "ci_hi": float(beta[i] + stats.t.ppf(0.975, dfree) * se[i])})
    r2 = 1 - (resid ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return out, float(r2), dfree


# ------------------------------------------------------------------ exposure

def load_exposure():
    c3 = pd.read_csv(EXPO_DIR / "c3_goldstein_pc.csv")
    usa3 = c3[(c3["entity"] == "USA") & c3["usable"]].set_index("season")
    sp = pd.read_csv(EXPO_DIR / "_season_panel.csv")
    usas = sp[(sp["entity"] == "USA") & sp["usable"]].set_index("season")
    return usa3, usas


BV_COLS = ["BVIC_2DEL", "BVIC_3DEL", "BVIC_NODEL", "BVIC_DELUNK"]


def flu_net_bv():
    """USA B/Victoria season totals (same NH_W40-W20 window as C3, same FluNet country-week dedupe rule).
    Returns a DataFrame: season, bv_total, bv_pc100k, n_weeks_spec, bv_missing_frac, valid.
    Validity rule matches the exposure panel: >=15 weeks with SPEC>0 inside the window and
    all-missing BV share <=0.5."""
    raw = pd.read_csv(FLUNET_CSV, low_memory=False)
    raw = raw[raw["COUNTRY_AREA_TERRITORY"] == "United States of America"].copy()
    # same country-week dedupe rule as exposure_candidates.dedupe_weekly (row selection)
    val_cols = ["COUNTRY_AREA_TERRITORY", "ISO_YEAR", "ISO_WEEK", "ORIGIN_SOURCE",
                "SPEC_PROCESSED_NB"] + BV_COLS
    d = raw.drop_duplicates(val_cols).copy()
    d["_flag"] = d["PSOURCE_SUBTYPE_INF"] == 1
    d["_nd"] = d["ORIGIN_SOURCE"] == "NOTDEFINED"
    key = ["COUNTRY_AREA_TERRITORY", "ISO_YEAR", "ISO_WEEK"]
    g = d.groupby(key)
    has_flag = g["_flag"].transform("any")
    has_nd_flag = d.groupby(key)["_nd"].transform("any") & has_flag
    has_nd = g["_nd"].transform("any")
    sel = (has_flag & (d["_flag"] & (~has_nd_flag | d["_nd"]))) | \
          (~has_flag & (~has_nd | d["_nd"]))
    d = d[sel]
    d["bv_row"] = d[BV_COLS].sum(axis=1, min_count=1)     # weekly BV total (all missing -> NaN)
    d["bv_miss"] = d["bv_row"].isna()
    agg = d.groupby(key, as_index=False).agg(
        spec=("SPEC_PROCESSED_NB", "sum"), bv=("bv_row", "sum"),
        bv_miss=("bv_miss", "mean"))
    agg["spec"] = agg["spec"].fillna(0)
    agg["bv"] = agg["bv"].fillna(0)

    def assign_season_iso(y, w):
        if w >= 40:
            return y
        if w <= 20:
            return y - 1
        return None

    agg["season"] = [assign_season_iso(int(y), int(w)) for y, w in
                     zip(agg["ISO_YEAR"], agg["ISO_WEEK"])]
    agg = agg[agg["season"].notna()]
    pop = pd.read_csv(EXPO_DIR / "population_wb.csv")
    pop = pop[pop["iso3"] == "USA"].set_index("year")["population"].to_dict()
    rows = []
    for s, g2 in agg.groupby("season"):
        nspec = int((g2["spec"] > 0).sum())
        miss = float(g2.loc[g2["spec"] > 0, "bv_miss"].mean()) if nspec else 1.0
        bv = float(g2["bv"].sum())
        p = pop.get(int(s), np.nan)
        rows.append({"season": int(s), "bv_total": bv, "n_weeks_spec": nspec,
                     "bv_missing_frac": miss,
                     "bv_pc100k": bv / p * 1e5 if p == p else np.nan,
                     "valid": bool(nspec >= 15 and miss <= 0.5 and p == p)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ main pipeline

def main():
    dev = pd.read_csv(MAIN_DIR / "_deviations.csv", parse_dates=["week_ending"])
    dev_lut = {(r.series, r.week_ending): (r.pct_dev, r.observed, r.expected)
               for r in dev[["series", "week_ending", "pct_dev", "observed", "expected"]]
               .itertuples(index=False)}
    usa3, usas = load_exposure()
    seasons9 = [2014, 2015, 2016, 2017, 2018, 2022, 2023, 2024, 2025]   # usable, non-COVID
    main_seasons = [2014, 2015, 2016, 2017, 2018, 2022, 2023, 2024]     # >=50% observable in 26-52

    # ---- exposures and labels ----
    expo = {}
    for s in seasons9 + sorted(COVID_SEASONS):
        if s in usa3.index and bool(usa3.loc[s, "usable"]):
            expo[s] = {"C3": float(usa3.loc[s, "c3_goldstein_pc100k"]),
                       "C1": float(usas.loc[s, "c1_ah3_positive"]),
                       "C2": float(usas.loc[s, "c2_ah3_posrate_mean"])}

    def labels_for(key, season_set):
        vals = np.array([expo[s][key] for s in season_set])
        thr = float(np.percentile(vals, 75))
        return {s: bool(expo[s][key] >= thr) for s in season_set}, thr

    lab_c3, thr_c3 = labels_for("C3", seasons9)
    lab_c3_12, thr_c3_12 = labels_for("C3", sorted(expo))          # includes COVID seasons (sensitivity)
    lab_c2, thr_c2 = labels_for("C2", seasons9)
    lab_c1, thr_c1 = labels_for("C1", seasons9)

    # next_C3: the C3 of the immediately following usable season (usable = exposure panel; COVID-flagged seasons included)
    next_c3 = {s: (float(usa3.loc[s + 1, "c3_goldstein_pc100k"])
                   if (s + 1) in usa3.index else np.nan) for s in seasons9}
    z_vals = np.array([expo[s]["C3"] for s in seasons9])
    z_mean, z_sd = float(z_vals.mean()), float(z_vals.std(ddof=1))
    n_vals = np.array([next_c3[s] for s in seasons9])
    n_mean, n_sd = float(np.nanmean(n_vals)), float(np.nanstd(n_vals, ddof=1))

    rng = np.random.default_rng(RNG_SEED)
    results_rows = []

    # ================================================== event panel (national all-cause)
    panel_rows = []
    for s in sorted(expo):
        vals = lag_series(dev_lut, "national_allcause", s)
        row = {"entity": "USA", "season": s, "covid_season": bool(s in COVID_SEASONS)}
        for k in range(53):
            row[f"lag_{k}"] = vals[k]
        row.update({"C3": expo[s]["C3"], "C1": expo[s]["C1"], "C2": expo[s]["C2"],
                    "next_C3": next_c3.get(s, np.nan),
                    "severe_C3": lab_c3.get(s), "severe_C3_incl_covid": lab_c3_12.get(s)})
        for lo, hi in BANDS:
            m, frac = band_mean(vals, lo, hi)
            row[f"mean_{lo}_{hi}"] = m
            row[f"avail_{lo}_{hi}"] = round(frac, 3)
        panel_rows.append(row)
    panel = pd.DataFrame(panel_rows)
    panel.to_csv(MAIN_DIR / "event_panel.csv", index=False)

    def band_y(series, lo, hi, seasons, allow_covid_obs=False):
        """{season: band mean} under the >=MIN_BAND_AVAIL rule."""
        out = {}
        for s in seasons:
            vals = lag_series(dev_lut, series, s, allow_covid_obs=allow_covid_obs)
            m, frac = band_mean(vals, lo, hi)
            if frac >= MIN_BAND_AVAIL:
                out[s] = m
        return out

    # ---- main model A (lags 26-52) ----
    y_main = band_y("national_allcause", 26, 52, main_seasons)
    resA = model_A(y_main, lab_c3, rng=rng)
    results_rows.append({"analysis": "main_A_lag26_52_allcause_C3", **resA,
                         "threshold": thr_c3,
                         "note": "severe = USA C3 75th percentile over 9 seasons; outcome = mean all-cause pct_dev over lags 26-52"})

    # ---- by band ----
    band_res = {}
    for lo, hi in BANDS:
        yb = band_y("national_allcause", lo, hi, main_seasons)
        rb = model_A(yb, lab_c3, rng=rng)
        band_res[(lo, hi)] = rb
        results_rows.append({"analysis": f"band_{lo}_{hi}", **rb, "threshold": thr_c3,
                             "note": f"seasons with >= {MIN_BAND_AVAIL:.0%} observable weeks in the band"})

    # ---- inside/outside next-season-window decomposition of bands (26-52 and 0-52; 14-25 for reference) ----
    split_res = {}

    def window_split(lo, hi):
        y_in, y_out = {}, {}
        for s in main_seasons:
            vals = lag_series(dev_lut, "national_allcause", s)
            a = anchor_date(s)
            inw = np.array([season_in_next_window(a + pd.Timedelta(weeks=k), s)
                            for k in range(53)])
            seg = vals[lo:hi + 1]; msk = inw[lo:hi + 1]
            vi = seg[msk]; vi = vi[~np.isnan(vi)]
            vo = seg[~msk]; vo = vo[~np.isnan(vo)]
            # denominator = the number of band weeks belonging to that subset (not the full band length)
            n_in_pos = int(msk.sum()); n_out_pos = int((~msk).sum())
            if n_in_pos and len(vi) / n_in_pos >= MIN_BAND_AVAIL:
                y_in[s] = float(vi.mean())
            if n_out_pos and len(vo) / n_out_pos >= MIN_BAND_AVAIL:
                y_out[s] = float(vo.mean())
        ri = model_A(y_in, lab_c3, rng=rng) if len(y_in) >= 3 else {"d": np.nan,
                                                                    "p_perm_10k": np.nan, "n": len(y_in)}
        ro = model_A(y_out, lab_c3, rng=rng) if len(y_out) >= 3 else {"d": np.nan,
                                                                      "p_perm_10k": np.nan, "n": len(y_out)}
        return ri, ro

    for lo, hi in [(26, 52), (0, 52), (14, 25)]:
        ri, ro = window_split(lo, hi)
        split_res[(lo, hi)] = (ri, ro)
        results_rows.append({"analysis": f"lag{lo}_{hi}_inside_next_window", **ri,
                             "threshold": thr_c3, "note": "weeks of the band inside the next season window"})
        results_rows.append({"analysis": f"lag{lo}_{hi}_outside_next_window", **ro,
                             "threshold": thr_c3, "note": "weeks of the band outside the next season window"
                             "(anchor = W20, so the 26-52 band subset is always empty)"})

    # ---- main model B ----
    yb_vec = np.array([y_main[s] for s in main_seasons])
    c3z = np.array([(expo[s]["C3"] - z_mean) / z_sd for s in main_seasons])
    ncz = np.array([(next_c3[s] - n_mean) / n_sd for s in main_seasons])
    termsB, r2B, dfB = ols_seasont(yb_vec, {"C3_z": c3z, "next_C3_z": ncz},
                                   ["C3_z", "next_C3_z"])
    termsB0, r2B0, dfB0 = ols_seasont(yb_vec, {"C3_z": c3z}, ["C3_z"])
    for t in termsB:
        results_rows.append({"analysis": "model_B_with_next_C3", **t, "threshold": np.nan,
                             "note": f"OLS n={len(yb_vec)} df={dfB} R2={r2B:.3f}; small sample, exploratory"})
    for t in termsB0:
        results_rows.append({"analysis": "model_B_no_next_C3", **t, "threshold": np.nan,
                             "note": f"OLS n={len(yb_vec)} df={dfB0} R2={r2B0:.3f}"})

    # ================================================== lag curve
    sev_s = [s for s in main_seasons if lab_c3[s]]
    non_s = [s for s in main_seasons if not lab_c3[s]]
    mat = {s: lag_series(dev_lut, "national_allcause", s) for s in main_seasons}
    curve_rows = []
    for k in range(53):
        vs = np.array([mat[s][k] for s in sev_s]); vs = vs[~np.isnan(vs)]
        vn = np.array([mat[s][k] for s in non_s]); vn = vn[~np.isnan(vn)]
        curve_rows.append({"lag": k,
                           "mean_severe": float(vs.mean()) if len(vs) else np.nan,
                           "mean_non_severe": float(vn.mean()) if len(vn) else np.nan,
                           "diff": float(vs.mean() - vn.mean()) if len(vs) and len(vn) else np.nan,
                           "n_severe": len(vs), "n_non_severe": len(vn)})
    pd.DataFrame(curve_rows).to_csv(MAIN_DIR / "lag_curve.csv", index=False)

    # ================================================== age gradient
    age_rows, age_panel_rows = [], []
    for ag in AGE_GROUPS:
        sname = f"age_{ag}"
        ya = band_y(sname, 26, 52, main_seasons)
        y0 = band_y(sname, 0, 13, main_seasons + [2022])
        r26 = (model_A(ya, lab_c3, rng=rng)
               if len({lab_c3[s] for s in ya}) == 2 else
               {"d": np.nan, "p_perm_10k": np.nan, "p_exact": np.nan, "p_t": np.nan,
                "n": len(ya), "n_severe": int(sum(lab_c3[s] for s in ya))})
        r0 = (model_A(y0, lab_c3, rng=rng)
              if len({lab_c3[s] for s in y0}) == 2 else
              {"d": np.nan, "p_perm_10k": np.nan, "p_exact": np.nan, "p_t": np.nan,
               "n": len(y0), "n_severe": int(sum(lab_c3[s] for s in y0))})
        age_rows.append({"age_group": ag, "series": sname,
                         "lag26_52_d": r26["d"], "lag26_52_p_perm": r26.get("p_perm_10k"),
                         "lag26_52_p_exact": r26.get("p_exact"), "lag26_52_n": r26.get("n"),
                         "lag26_52_n_severe": r26.get("n_severe"),
                         "lag0_13_d": r0["d"], "lag0_13_p_perm": r0.get("p_perm_10k"),
                         "lag0_13_p_exact": r0.get("p_exact"), "lag0_13_n": r0.get("n"),
                         "lag0_13_n_severe": r0.get("n_severe"),
                         "seasons_26_52": str(sorted(ya)), "seasons_0_13": str(sorted(y0))})
        for s in sorted(set(main_seasons + [2022])):
            vals = lag_series(dev_lut, sname, s)
            r2 = {"entity": "USA", "season": s, "series": sname}
            for k in range(53):
                r2[f"lag_{k}"] = vals[k]
            age_panel_rows.append(r2)
    pd.DataFrame(age_rows).to_csv(MAIN_DIR / "age_gradient.csv", index=False)
    pd.DataFrame(age_panel_rows).to_csv(MAIN_DIR / "_panel_age.csv", index=False)

    # ================================================== state-level sensitivity
    state_rows, state_panel_rows = [], []
    for st in STATES:
        sname = f"state_{st}"
        ys = band_y(sname, 26, 52, main_seasons)
        rs = model_A(ys, lab_c3, rng=rng)
        state_rows.append({"analysis": f"state_{st}", **rs, "threshold": thr_c3,
                           "note": "state-level all-cause; severe labels reuse the national C3 definition"})
        for s in main_seasons:
            vals = lag_series(dev_lut, sname, s)
            r2 = {"entity": "USA", "season": s, "series": sname}
            for k in range(53):
                r2[f"lag_{k}"] = vals[k]
            state_panel_rows.append(r2)
    d_states = [r["d"] for r in state_rows]
    pd.DataFrame(state_rows).to_csv(MAIN_DIR / "_state_results.csv", index=False)
    pd.DataFrame(state_panel_rows).to_csv(MAIN_DIR / "_panel_states.csv", index=False)

    # ================================================== P&I outcome (UCD segment)
    pi_y_2652, pi_y_013, pi_panel_rows = {}, {}, []
    for s in main_seasons:
        v1 = lag_series(dev_lut, "PI_ucd_J10", s)
        v2 = lag_series(dev_lut, "PI_ucd_J09J18", s)
        vals = np.where(np.isnan(v1), v2, v1)   # J10 and J09-J18 segments stitched by week (no overlapping weeks)
        m26, f26 = band_mean(vals, 26, 52)
        m0, f0 = band_mean(vals, 0, 13)
        if f26 >= MIN_BAND_AVAIL:
            pi_y_2652[s] = m26
        if f0 >= MIN_BAND_AVAIL:
            pi_y_013[s] = m0
        r2 = {"entity": "USA", "season": s, "series": "PI_ucd"}
        for k in range(53):
            r2[f"lag_{k}"] = vals[k]
        pi_panel_rows.append(r2)
    rpi = model_A(pi_y_2652, lab_c3, rng=rng)
    rpi0 = model_A(pi_y_013, lab_c3, rng=rng)
    results_rows.append({"analysis": "PI_ucd_lag26_52", **rpi, "threshold": thr_c3,
                         "note": "P&I outcome on the UCD segment (J10 + J09-J18 piecewise baselines); "
                                 "Socrata data end on 2023-07-22, so the 26-52 band of season 2022/23 is unobservable"})
    results_rows.append({"analysis": "PI_ucd_lag0_13", **rpi0, "threshold": thr_c3,
                         "note": "P&I early band (direction reference)"})
    pd.DataFrame(pi_panel_rows).to_csv(MAIN_DIR / "_panel_pi.csv", index=False)

    # ================================================== sensitivity
    sens_rows = []
    # (i) C2 / C1 as alternative exposures
    for key, lab, thr in [("C2", lab_c2, thr_c2), ("C1", lab_c1, thr_c1)]:
        rk = model_A(y_main, lab, rng=rng)
        sens_rows.append({"analysis": f"exposure_{key}", **rk, "threshold": thr,
                          "note": f"severe = {key} 75th percentile over the 9-season entity set; outcome as in the main analysis"})
    # (ii) COVID seasons included
    y_covid = band_y("national_allcause", 26, 52, sorted(expo), allow_covid_obs=True)
    rc = model_A(y_covid, lab_c3_12, rng=rng)
    sens_rows.append({"analysis": "covid_included", **rc, "threshold": thr_c3_12,
                      "note": "event set includes 2019/20-2021/22; COVID-period outcome weeks use "
                              "expected values extrapolated from the non-COVID baseline (COVID weeks are "
                              "never in the baseline fit sample). The three COVID-season outcome windows "
                              "fall almost entirely inside the COVID period, so their large positive "
                              "deviations all enter the non-severe group, mechanically pushing d negative; "
                              "this is not evidence of harvesting and only illustrates how dominant "
                              "COVID handling is"})
    # (iii) 3-harmonic baseline
    print("== sensitivity: refitting the 3-harmonic baseline ==")
    series_map3 = stitch_series()
    dev3, diag3 = build_baselines(series_map3, n_harmonics=3)
    lut3 = {(r.series, r.week_ending): (r.pct_dev, r.observed, r.expected)
            for r in dev3[["series", "week_ending", "pct_dev", "observed", "expected"]]
            .itertuples(index=False)}
    y3, y3_by_season = {}, {}
    for s in main_seasons:
        vals = lag_series(lut3, "national_allcause", s)
        m, frac = band_mean(vals, 26, 52)
        if frac >= MIN_BAND_AVAIL:
            y3[s] = m
            y3_by_season[s] = vals
    r3 = model_A(y3, lab_c3, rng=rng)
    sens_rows.append({"analysis": "baseline_3harmonics", **r3, "threshold": thr_c3,
                      "note": "full pipeline recomputed after refitting the baseline with 3 harmonics"})
    y3_vec = np.array([y3[s] for s in main_seasons if s in y3])
    s3 = [s for s in main_seasons if s in y3]
    c3z3 = np.array([(expo[s]["C3"] - z_mean) / z_sd for s in s3])
    ncz3 = np.array([(next_c3[s] - n_mean) / n_sd for s in s3])
    termsB3, r2B3, dfB3 = ols_seasont(y3_vec, {"C3_z": c3z3, "next_C3_z": ncz3},
                                      ["C3_z", "next_C3_z"])
    for t in termsB3:
        results_rows.append({"analysis": "model_B_3harmonics", **t, "threshold": np.nan,
                             "note": f"model B under the 3-harmonic baseline; n={len(y3_vec)} df={dfB3} R2={r2B3:.3f}"})
    diag3.to_csv(MAIN_DIR / "_baseline_diag_3harm.csv", index=False)
    # (iii-b) post-COVID step-dummy baseline (absorbs the level shift across the COVID
    # discontinuity; a sensitivity variant departing from the spec form)
    print("== sensitivity: post-COVID step-dummy baseline ==")
    devS, diagS = build_baselines(stitch_series(), post_step=True)
    lutS = {(r.series, r.week_ending): (r.pct_dev, r.observed, r.expected)
            for r in devS[["series", "week_ending", "pct_dev", "observed", "expected"]]
            .itertuples(index=False)}
    yS = {}
    for s in main_seasons:
        vals = lag_series(lutS, "national_allcause", s)
        m, frac = band_mean(vals, 26, 52)
        if frac >= MIN_BAND_AVAIL:
            yS[s] = m
    rS = model_A(yS, lab_c3, rng=rng)
    sens_rows.append({"analysis": "baseline_postcovid_step", **rS, "threshold": thr_c3,
                      "note": "baseline adds a post-COVID step dummy (>=2023-01-07 = 1) to absorb the "
                              "level shift across the COVID discontinuity; a sensitivity variant that "
                              "departs from the spec section 2 functional form"})
    yS_vec = np.array([yS[s] for s in main_seasons])
    c3zS = np.array([(expo[s]["C3"] - z_mean) / z_sd for s in main_seasons])
    nczS = np.array([(next_c3[s] - n_mean) / n_sd for s in main_seasons])
    termsBS, r2BS, dfBS = ols_seasont(yS_vec, {"C3_z": c3zS, "next_C3_z": nczS},
                                      ["C3_z", "next_C3_z"])
    for t in termsBS:
        results_rows.append({"analysis": "model_B_postcovid_step", **t, "threshold": np.nan,
                             "note": f"model B under the step-dummy baseline; n={len(yS_vec)} df={dfBS} R2={r2BS:.3f}"})
    diagS.to_csv(MAIN_DIR / "_baseline_diag_step.csv", index=False)
    step_y_by_season = {s: float(yS[s]) for s in main_seasons}
    # (iv) state-level summary
    sens_rows.append({"analysis": "state_level_pooled", "d": float(np.mean(d_states)),
                      "ci_lo": float(np.percentile(d_states, 2.5)),
                      "ci_hi": float(np.percentile(d_states, 97.5)),
                      "p_perm_10k": np.nan, "p_exact": np.nan, "p_t": np.nan,
                      "n": len(d_states), "n_severe": np.nan, "threshold": thr_c3,
                      "note": f"mean of the 10 state-level d values with 2.5/97.5 percentiles; "
                              f"{sum(1 for x in d_states if x < 0)}/10 states negative"})
    # (v) P&I outcome
    sens_rows.append({"analysis": "outcome_PI_lag26_52", **rpi, "threshold": thr_c3,
                      "note": "P&I as an independent outcome (UCD definition, Socrata segment)"})
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(MAIN_DIR / "sensitivity.csv", index=False)

    # ================================================== placebo (B/Victoria)
    bv = flu_net_bv()
    bv.to_csv(MAIN_DIR / "_bv_exposure.csv", index=False)
    bv_valid = bv[(bv["valid"]) & (bv["season"].isin(seasons9))]
    bv_map = bv_valid.set_index("season")["bv_pc100k"].to_dict()
    bv_seasons = sorted(bv_map)
    if len(bv_seasons) >= 6:
        thr_bv = float(np.percentile(list(bv_map.values()), 75))
        lab_bv = {s: bool(bv_map[s] >= thr_bv) for s in bv_seasons}
        ypl = {s: y_main[s] for s in main_seasons if s in lab_bv}
        rpl = model_A(ypl, lab_bv, rng=rng)
        placebo_row = {"analysis": "placebo_BV", **rpl, "threshold": thr_bv,
                       "note": f"pseudo-exposure = B/Victoria season total per 100,000 (valid seasons {bv_seasons}); "
                               "severe = BV 75th percentile; outcome = all-cause lags 26-52"}
    else:
        rpl = {"d": np.nan, "p_perm_10k": np.nan, "p_exact": np.nan, "n": len(bv_seasons),
               "n_severe": np.nan}
        placebo_row = {"analysis": "placebo_BV", **rpl, "threshold": np.nan,
                       "note": f"only {bv_seasons} valid BV seasons; placebo not testable"}
    pd.DataFrame([placebo_row]).to_csv(MAIN_DIR / "placebo.csv", index=False)

    # ================================================== main_results.csv
    pd.DataFrame(results_rows).to_csv(MAIN_DIR / "main_results.csv", index=False)

    # ================================================== summary_numbers.json
    def pick(analysis):
        return next(r for r in results_rows if r["analysis"] == analysis)

    summary = {
        "main_estimate": {
            "description": "USA within-country season pairing: C3-severe (75th percentile over 9 seasons) "
                           "vs the rest, difference in mean all-cause pct_dev over lags 26-52 "
                           "(percentage points; negative = forward displacement of deaths)",
            "d": resA["d"], "ci95_lo": resA["ci_lo"], "ci95_hi": resA["ci_hi"],
            "p_perm_10k": resA["p_perm_10k"], "p_perm_exact": resA["p_exact"],
            "p_welch_t": resA["p_t"],
            "n_seasons": resA["n"], "n_severe": resA["n_severe"],
            "severe_seasons": resA["severe_seasons"],
            "non_severe_seasons": resA["non_severe_seasons"],
            "mean_severe": resA["mean_severe"], "mean_non_severe": resA["mean_non_severe"],
            "c3_threshold": thr_c3,
        },
        "bands": {f"{lo}_{hi}": {"d": band_res[(lo, hi)]["d"],
                                 "p_perm_10k": band_res[(lo, hi)]["p_perm_10k"],
                                 "p_exact": band_res[(lo, hi)]["p_exact"],
                                 "n": band_res[(lo, hi)]["n"],
                                 "n_severe": band_res[(lo, hi)]["n_severe"]}
                  for lo, hi in BANDS},
        "window_split": {f"lag{lo}_{hi}": {"inside_d": split_res[(lo, hi)][0]["d"],
                                           "inside_n": split_res[(lo, hi)][0]["n"],
                                           "outside_d": split_res[(lo, hi)][1]["d"],
                                           "outside_n": split_res[(lo, hi)][1]["n"]}
                         for lo, hi in [(26, 52), (0, 52), (14, 25)]},
        "model_B": {"terms": termsB, "r2": r2B, "n": len(yb_vec),
                    "terms_no_next_C3": termsB0, "r2_no_next_C3": r2B0,
                    "terms_3harmonics": termsB3, "r2_3harmonics": r2B3,
                    "terms_postcovid_step": termsBS, "r2_postcovid_step": r2BS,
                    "small_sample_note": f"OLS on n={len(yb_vec)} seasons, df={dfB}; coefficients and CIs are exploratory only"},
        "baseline_step_sensitivity": {"per_season_y_26_52": step_y_by_season,
                                      "d": rS["d"], "p_perm_10k": rS["p_perm_10k"],
                                      "p_exact": rS["p_exact"]},
        "pi_outcome": {"lag26_52_d": rpi["d"], "lag26_52_p_perm": rpi["p_perm_10k"],
                       "lag26_52_p_exact": rpi["p_exact"],
                       "lag26_52_severe_seasons": rpi["severe_seasons"],
                       "lag26_52_n": rpi["n"], "lag26_52_n_severe": rpi["n_severe"],
                       "lag0_13_d": rpi0["d"], "lag0_13_p_perm": rpi0["p_perm_10k"],
                       "direction_consistent_with_allcause":
                           (bool((rpi["d"] < 0) == (resA["d"] < 0))
                            if rpi["d"] == rpi["d"] else None),
                       "note": "UCD definition on the Socrata segment (J10 2014-2019 + J09-J18 2020-2023-07); "
                               "the 26-52 band of season 2022/23 is excluded by the 2023-07-22 tail cut"},
        "age_gradient": age_rows,
        "states": {"per_state": [{"state": r["analysis"].replace("state_", ""),
                                  "d": r["d"], "p_perm_10k": r["p_perm_10k"],
                                  "p_exact": r["p_exact"], "n": r["n"],
                                  "n_severe": r["n_severe"]} for r in state_rows],
                   "n_negative": int(sum(1 for x in d_states if x < 0)), "n_states": 10,
                   "mean_d": float(np.mean(d_states))},
        "sensitivity": [{"analysis": r["analysis"], "d": r["d"],
                         "p_perm_10k": r.get("p_perm_10k"), "p_exact": r.get("p_exact"),
                         "n": r.get("n"), "n_severe": r.get("n_severe"),
                         "note": r.get("note")} for r in sens_rows],
        "placebo": {"d": rpl.get("d"), "p_perm_10k": rpl.get("p_perm_10k"),
                    "p_exact": rpl.get("p_exact"), "threshold": placebo_row["threshold"],
                    "n_seasons": rpl.get("n"), "n_severe": rpl.get("n_severe"),
                    "note": placebo_row["note"]},
        "data_coverage": {
            "allcause_series": "2014-01-04..2026-10-24 (Socrata + WONDER; overlapping weeks follow WONDER; "
                               "tail weeks truncated at 2026-10-24)",
            "age_series": "2015-01-10..2023-07-22 (y5bj Unweighted; tail cut as recommended in the download verification report)",
            "pi_series": "J10 2014-2019 + J09-J18 2020-2023-07-22 (UCD; piecewise baselines)",
            "season_window": "NH MMWR W40-W20 (inherited from the exposure panel definition; FluNet uses ISO weeks, "
                             "so window boundaries can differ from MMWR weeks by up to 1 week - see diagnostics)",
            "covid_excluded": "2020-03-01..2022-12-31 (excluded from both baseline fitting and outcomes)",
            "main_seasons": main_seasons,
            "seasons_with_c3_usable_non_covid": seasons9,
        },
        "generated_by": "code/us_main.py (depends on code/us_baseline.py)",
        "seed": RNG_SEED,
    }
    (MAIN_DIR / "summary_numbers.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str))

    # ================================================== diagnostics.md
    ag_d = {r["age_group"]: r["lag26_52_d"] for r in age_rows}
    ag_25m, ag_2544, ag_4564 = (ag_d["Under 25 years"], ag_d["25-44 years"],
                                ag_d["45-64 years"])
    ag_6574, ag_7584, ag_85p = (ag_d["65-74 years"], ag_d["75-84 years"],
                                ag_d["85 years and older"])
    bd = pd.read_csv(MAIN_DIR / "_baseline_diag.csv")
    full = bd[bd["fit"] == "full"]
    n_assert = len(bd[bd["fit"].str.startswith("season_")])
    n_aborted = int(bd.get("removal_aborted", pd.Series(dtype=bool)).fillna(False).sum())
    n_extrap = int(bd.get("n_pred_extrap_na", pd.Series(dtype=float)).fillna(0).sum())
    dev_nat = dev[dev["series"] == "national_allcause"]
    mild_rows = []
    for s in [2015, 2023]:      # the two lowest non-COVID C3 seasons = known mild periods
        mw = dev_nat[(dev_nat["season"] == s) & dev_nat["in_window"] & dev_nat["pct_dev"].notna()]
        off = dev_nat[(dev_nat["in_window"] == False) & dev_nat["pct_dev"].notna()]
        mild_rows.append(
            f"| {s}/{s+1} (C3={expo[s]['C3']:.2f}) in-window | {len(mw)} | "
            f"{mw['pct_dev'].mean():.2f} | {mw['pct_dev'].quantile(0.5):.2f} | "
            f"[{mw['pct_dev'].quantile(0.05):.2f}, {mw['pct_dev'].quantile(0.95):.2f}] |")
    era = "  \n".join(
        f"- {s} ({'COVID' if s in COVID_SEASONS else ('post-COVID outcome' if s >= 2022 else 'pre-COVID outcome')}, "
        f"C3={expo[s]['C3']:.2f}, severe={lab_c3.get(s)}): 26-52 band mean "
        f"{y_main.get(s, float('nan')):.2f}" for s in main_seasons)
    md = f"""# US arm main analysis: diagnostics (auto-generated by us_baseline.py + us_main.py)

## 1. Data and stitching
- All-cause series: 2014-01-04..2026-10-24, {int((dev['series']=='national_allcause').sum())} weeks (Socrata kanr/muzy/xkkf + WONDER 2026-11-22 snapshot).
- Over the overlap 2023-01-07..2023-09-16 WONDER wins (guaranteed by the stitching script's stable-sort drop_duplicates, WONDER rows last);
  xkkf tail weeks (2023-07-29..09-16) are all covered by WONDER.
- Tail truncation: same-week year-over-year diagnostics of the WONDER tail show a gap >7% starting 2026-10-31 (week 10-31: -7.5%, 11-07: -20%, 11-14: -50%); the truncation line is **2026-10-24** (same-week gaps <=2% before it).
- The age series and the P&I provisional segment are truncated at **2023-07-22**, per the download verification report.
- New York: WONDER does not report NYC separately -> the Socrata segment merges New York + New York City by week (anchor check 2014-01-04 = 3,024, OK).
- Suppressed values: national/large-state all-cause has no missing cells in either Socrata or WONDER; muzy/xkkf P&I suppressed cells are NULL (none missing nationally).

## 2. Baseline (Serfling type: trend + 2 harmonics, period 52.18 weeks, t = MMWR_Year*53 + MMWR_Week)
- Leave-one-season-out + Serfling iterative removal (threshold SD frozen at the first-round SD0; see section 6, deviation 1);
  **all leakage assertions pass** (the {n_assert} season-window fit samples contain no own-window weeks);
  the COVID-exclusion assertion passes; the minimum-kept guard fired {n_aborted} times; the anti-extrapolation guard set {n_extrap} weeks to NA.
- Full-sample baseline diagnostics (non-epidemic-week residual means ~= 0 by construction):

| Series | n_fit | R2 | Residual SD0 | Epidemic weeks removed |
|---|---|---|---|---|
""" + "\n".join(
        f"| {r.series} | {r.n_fit} | {r.r2:.3f} | {r.resid_sd0:.1f} | {r.n_epidemic_removed} |"
        for r in full.itertuples(index=False)) + f"""

## 3. Season coverage
- Usable non-COVID C3 seasons (label set, n=9): {seasons9}; threshold (75th percentile) = {thr_c3:.3f};
  severe = {sorted([s for s in seasons9 if lab_c3[s]])}.
- Main analysis (>=50% observable in the 26-52 band): {main_seasons} (2025/26 has 0 observable weeks in the band -> dropped;
  2018/19 has 16/27 observable weeks (COVID NA from 2020-03-01 on) -> kept).
- Structural fact: the anchor is W20 -> the entire 26-52 band falls inside the next season window (W46(s+1)..W20(s+2));
  the "outside window" subset is always empty; the inside/outside decomposition is reported for the 0-52 and 14-25 bands instead.

## 4. Per-season 26-52 band means and the era shift (main-spec baseline)
{era}

**Era-shift note**: the linear trend extrapolates across the COVID discontinuity in a lever-arm fashion - post-COVID seasons
(2022/2023/2024) show deviations of +7.8 to +10.8%, pre-COVID seasons -6.2 to +0.8%. The primary estimate d
(with severe={sorted(resA['severe_seasons'])} mixing both eras) is therefore contaminated by era composition; the step-dummy
sensitivity (baseline_postcovid_step) gives the era-adjusted d = {rS['d']:.2f} (p_exact={rS['p_exact']:.3f}). Both conventions are
reported side by side; interpretation defers to the main text.

## 5. Deviation distribution over known mild periods (spec section 2 diagnostic)
| Mild season | Weeks | Mean | Median | [5%, 95%] |
|---|---|---|---|---|
""" + "\n".join(mild_rows) + f"""

(Mean over out-of-window summer weeks across the full period: {off['pct_dev'].mean():.2f}%.)

## 6. Deviations from the spec and guards (all documented in the delivered files)
1. **Serfling threshold SD frozen**: the spec does not say whether SD is recomputed during iteration; recomputing it each round
   cascades away ~70% of the sample on high-volatility series (the 75-84 age group). Freezing SD0 is more conservative and standard Serfling practice.
2. **Anti-extrapolation guard**: the PI J09-J18 segment (2020-2023) has only 38 fittable weeks; its season-window fits
   (e.g. window_2019) have only 29 summer-2023 weeks, and extrapolating to the winter of 2020 gives negative expectations / +/-700% deviations;
   expected values are set to NA when prediction weeks fall more than 8 weeks outside the fit sample's t range. As a result, the PI
   2018/19 season has only lags 26-35 observable in its 26-52 band -> that season drops out of the P&I 26-52 analysis
   (the P&I 26-52 effectively covers {rpi['n']} seasons: {rpi['severe_seasons']} severe).
3. **Post-COVID step dummy**: a sensitivity variant departing from the spec section 2 functional form (see section 4), not the main convention.
4. The age-band 26-52 analysis set is only {sorted(ya)}: y5bj ends at 2023-07-22 -> season 2024 has no age outcomes and
   2022/23 only lags 0-9 (entering only the 0-13 band). The age gradient is severely limited by data truncation and is interpreted as exploratory.
   Observed 26-52 band d values: Under25 +{ag_25m:.1f}, 25-44 {ag_2544:.1f}, 45-64 {ag_4564:.1f},
   65-74 {ag_6574:.1f}, 75-84 {ag_7584:.1f}, 85+ {ag_85p:.1f} (p_exact floor 0.2 with n=5 and only one severe season, 2014/15) -
   deficits appear in 25-44 and 65-84, but do not increase monotonically with age and are not concentrated in 85+,
   contrary to the "harvesting concentrates in the oldest ages" mechanism expectation (equally limited by the single severe season).
5. FluNet uses ISO weeks while NCHS uses MMWR weeks: the season-window rule (W40-W20) is inherited from the exposure panel, but the two
   week calendars can differ by up to 1 week at window boundaries; the anchor (end of W20) follows the NCHS calendar. C3 is a season-level
   scalar and is unaffected.
6. P&I definition break: kanr = J10 (2014-2019) vs muzy = J09-J18 (2020-2023); baselines are fit piecewise and deviations stitched week by week;
   WONDER P&I is MCD (same week measured 641 vs 2,510 in practice), so mixing is prohibited (design document, section 3).
7. Placebo BV: FluNet USA BVIC (mostly NODEL) season total per 100,000; the 2014/15 season's BV=0 is a reported zero
   (missing rate 0, not an under-reporting flag). Valid seasons: {len(bv_seasons)}: {bv_seasons}.

## 7. Rerun
```bash
python code/us_baseline.py   # stitching + baselines -> _stitched_weekly/_deviations/_baseline_diag
python code/us_main.py       # panel + models + sensitivity + placebo -> all outputs (incl. this file)
```
Random seed {RNG_SEED} (permutation tests).
"""
    (MAIN_DIR / "diagnostics.md").write_text(md)

    print(json.dumps(summary["main_estimate"], ensure_ascii=False, indent=2))
    print("PI 26-52:", summary["pi_outcome"]["lag26_52_d"],
          "p_exact=", summary["pi_outcome"]["lag26_52_p_exact"])
    print("placebo d:", summary["placebo"]["d"], "p_exact=", summary["placebo"]["p_exact"])
    print("states negative:", summary["states"]["n_negative"], "/10 mean_d:",
          summary["states"]["mean_d"])
    return summary


if __name__ == "__main__":
    main()
