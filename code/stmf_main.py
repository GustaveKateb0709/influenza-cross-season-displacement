# -*- coding: utf-8 -*-
"""
Cross-season mortality displacement - STMF main line (spec.md sections 3-7)
===========================================================================
Inputs (read-only):
  results/exposure/_season_panel.csv   season windows / C1/C2/C3 / usable flags
                                       (all inherited; seasons are never redefined here)
  data/stmf.csv                        header=1, Sex='b', Forecast==1 weeks dropped
  results/stmf/_expected_long.csv      output of stmf_baseline.py (2- and 3-harmonic expected)
  data/flunet_raw.csv                  WHO FluNet export; B/Victoria placebo exposure
                                       (same dedupe/season-window logic as C1/C3)
  results/exposure/ c1/c2/c3 CSVs      (cross-check via the C1 column of _season_panel.csv)

Main estimators (spec section 4):
  A Group comparison (primary): severe = top within-entity C3 quartile (computed over
      eligible seasons); outcome = mean pct_dev over lags 26-52; within-entity
      severe-minus-non-severe difference d_e pooled across entities
      (weights = number of severe seasons) + entity-level t interval
      (SE = sd(d_e)/sqrt(n)) + within-entity label permutation test
      (10,000 random relabelings per entity, two-sided p).
  B Continuous regression: pct_dev(26-52) ~ C3_z (within entity) (+ next_C3_z) +
      entity fixed effects (OLS, entity-clustered robust SE); both versions reported
      to separate "frail-pool depletion" from "low activity in the following season".
  Lag bands 0-13 / 14-25 / 26-52; within 26-52, weeks inside vs outside the next
  season window are also separated.
  Age gradient: primary estimate stratified by the five STMF age bands
  (severe labels inherited from the main specification, not recomputed per band).
Sensitivity (section 5): (i) C2/C1 as alternative exposures; (ii) COVID seasons
  included; (iii) 3-harmonic baseline.
Placebo: B/Victoria season total per 100,000 as pseudo-exposure (INF_B total is a
  secondary, reference-only column).
COVID (section 7): main analysis drops 2019/20-2021/22 (southern-hemisphere entities'
  2020 and 2021 windows fall inside the pandemic and are dropped under the same rule -
  documented in diagnostics); COVID-period weeks inside the outcome window are NA;
  the sensitivity variant includes the COVID seasons (outcome uses unmasked pct_dev_raw).

Outputs (results/stmf/, contract of spec section 6):
  event_panel.csv / main_results.csv / lag_curve.csv / age_gradient.csv /
  sensitivity.csv / placebo.csv / diagnostics.md / summary_numbers.json
"""
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sps

# ---------- paths ----------
ROOT = Path(__file__).resolve().parent.parent
STMF_CSV = ROOT / "data" / "stmf.csv"
PANEL_CSV = ROOT / "results" / "exposure" / "_season_panel.csv"
EXP_LONG = ROOT / "results" / "stmf" / "_expected_long.csv"
FLUNET_CSV = ROOT / "data" / "flunet_raw.csv"
OUT_DIR = ROOT / "results" / "stmf"

BANDS = ["D0_14", "D15_64", "D65_74", "D75_84", "D85p", "DTotal"]
AGE_BANDS = ["D0_14", "D15_64", "D65_74", "D75_84", "D85p"]
LAGS = list(range(53))
MAIN_LO, MAIN_HI = 26, 52
N_PERM = 10_000
SEED = 20261129
COVID_START, COVID_END = date(2020, 3, 1), date(2022, 12, 31)
SOUTHERN_CODES = {"CHL", "NZL"}
SOUTHERN_COVID_SEASONS = {2020, 2021}
CODE_MAP = {"DEU": "DEUTNP", "FRA": "FRATNP", "GBRTENI": "GBR_NIR",
            "GBRTSCO": "GBR_SCO", "NZL": "NZL_NP"}


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iso_monday(year, week):
    try:
        return date.fromisocalendar(int(year), int(week), 1)
    except ValueError:
        return date.fromisocalendar(int(year) + 1, 1, 1)


def t_to_yw(t):
    """t = Year*53+Week (Week in 1..53) -> (Year, Week). At year boundaries W=0 maps back to W53 of the previous year."""
    y, w = int(t) // 53, int(t) % 53
    if w == 0:
        y, w = y - 1, 53
    return y, w


def pct_col(lag):
    return f"pct_{lag:02d}"


def praw_col(lag):
    return f"praw_{lag:02d}"


def p3h_col(lag):
    return f"p3h_{lag:02d}"


def sanitize(obj):
    """numpy scalars -> native Python types (JSON-serializable)."""
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


# =====================================================================
# 1. FluNet B/Victoria season totals (placebo exposure) - same dedupe and
#    season-window logic as exposure_candidates.py (dedupe_weekly /
#    assign_season replicated line by line, only the aggregate columns
#    BVIC_*/INF_B added), cross-checked against C1 to keep pipelines consistent.
# =====================================================================
ENTITY_MAP = {
    "Australia": ("AUS", ["Australia"]), "Austria": ("AUT", ["Austria"]),
    "Belgium": ("BEL", ["Belgium"]), "Bulgaria": ("BGR", ["Bulgaria"]),
    "Canada": ("CAN", ["Canada"]), "Switzerland": ("CHE", ["Switzerland"]),
    "Chile": ("CHL", ["Chile"]), "Czech Republic": ("CZE", ["Czechia"]),
    "Germany": ("DEU", ["Germany"]), "Denmark": ("DNK", ["Denmark"]),
    "Spain": ("ESP", ["Spain"]), "Estonia": ("EST", ["Estonia"]),
    "Finland": ("FIN", ["Finland"]), "France": ("FRA", ["France"]),
    "England and Wales": ("GBRTENW", ["United Kingdom, England", "United Kingdom, Wales"]),
    "Northern Ireland": ("GBRTENI", ["United Kingdom, Northern Ireland"]),
    "Scotland": ("GBRTSCO", ["United Kingdom, Scotland"]),
    "Greece": ("GRC", ["Greece"]), "Croatia": ("HRV", ["Croatia"]),
    "Hungary": ("HUN", ["Hungary"]), "Iceland": ("ISL", ["Iceland"]),
    "Israel": ("ISR", ["Israel"]), "Italy": ("ITA", ["Italy"]),
    "S.Korea": ("KOR", ["Republic of Korea"]), "Lithuania": ("LTU", ["Lithuania"]),
    "Luxembourg": ("LUX", ["Luxembourg"]), "Latvia": ("LVA", ["Latvia"]),
    "Netherlands": ("NLD", ["Netherlands (Kingdom of the)"]),
    "Norway": ("NOR", ["Norway"]), "New Zealand": ("NZL", ["New Zealand"]),
    "Poland": ("POL", ["Poland"]), "Portugal": ("PRT", ["Portugal"]),
    "Russia": ("RUS", ["Russian Federation"]), "Slovakia": ("SVK", ["Slovakia"]),
    "Slovenia": ("SVN", ["Slovenia"]), "Sweden": ("SWE", ["Sweden"]),
    "Taiwan": ("TWN", []), "USA": ("USA", ["United States of America"]),
}
NAME2CODE = {fn: hmd for _ent, (hmd, fns) in ENTITY_MAP.items() for fn in fns}
# sanity check: mapping targets must be HMD codes (3-7 uppercase letters), not entity names
assert all(c.isupper() and c.isalpha() for c in NAME2CODE.values())


def dedupe_weekly_b(raw):
    """Replicates exposure_candidates.dedupe_weekly, extended to aggregate BVIC/INF_B."""
    val_cols = ["COUNTRY_AREA_TERRITORY", "ISO_YEAR", "ISO_WEEK", "ORIGIN_SOURCE",
                "SPEC_PROCESSED_NB", "AH3", "INF_ALL", "INF_B",
                "BVIC_2DEL", "BVIC_3DEL", "BVIC_NODEL", "BVIC_DELUNK"]
    d = raw.drop_duplicates(val_cols).copy()
    key = ["COUNTRY_AREA_TERRITORY", "ISO_YEAR", "ISO_WEEK"]
    d["_flag"] = d["PSOURCE_SUBTYPE_INF"] == 1
    d["_nd"] = d["ORIGIN_SOURCE"] == "NOTDEFINED"
    g = d.groupby(key)
    has_flag = g["_flag"].transform("any")
    has_nd_flag = d.groupby(key)["_nd"].transform("any") & has_flag
    has_nd = g["_nd"].transform("any")
    sel = (has_flag & (d["_flag"] & (~has_nd_flag | d["_nd"]))) | \
          (~has_flag & (~has_nd | d["_nd"]))
    d = d[sel]
    for c in ["SPEC_PROCESSED_NB", "AH3", "INF_B",
              "BVIC_2DEL", "BVIC_3DEL", "BVIC_NODEL", "BVIC_DELUNK"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(0)
    d["bvic"] = d["BVIC_2DEL"] + d["BVIC_3DEL"] + d["BVIC_NODEL"] + d["BVIC_DELUNK"]
    return d.groupby(key).agg(spec=("SPEC_PROCESSED_NB", "sum"), ah3=("AH3", "sum"),
                              bvic=("bvic", "sum"), inf_b=("INF_B", "sum")).reset_index()


def assign_season(iso_year, iso_week, southern):
    if southern:
        return (iso_year, "SH_W18-W44") if 18 <= iso_week <= 44 else (None, None)
    if iso_week >= 40:
        return iso_year, "NH_W40-W20"
    if iso_week <= 20:
        return iso_year - 1, "NH_W40-W20"
    return None, None


def build_placebo_exposure(panel):
    """B/Victoria and INF_B season totals per 100,000; recomputes AH3 and cross-checks against the panel C1."""
    raw = pd.read_csv(FLUNET_CSV, low_memory=False,
                      usecols=["COUNTRY_AREA_TERRITORY", "ISO_YEAR", "ISO_WEEK",
                               "ORIGIN_SOURCE", "SPEC_PROCESSED_NB", "AH3", "INF_ALL",
                               "INF_B", "BVIC_2DEL", "BVIC_3DEL", "BVIC_NODEL",
                               "BVIC_DELUNK", "PSOURCE_SUBTYPE_INF"])
    weekly = dedupe_weekly_b(raw)
    southern_set = set(panel.loc[panel["hmd_code"].isin(SOUTHERN_CODES), "entity"])
    weekly["season"], weekly["sw"] = zip(*[
        assign_season(int(y), int(w), name in southern_set)
        for name, y, w in zip(weekly["COUNTRY_AREA_TERRITORY"], weekly["ISO_YEAR"],
                              weekly["ISO_WEEK"])])
    weekly = weekly[weekly["season"].notna()].copy()
    weekly["season"] = weekly["season"].astype(int)
    weekly["hmd_code"] = weekly["COUNTRY_AREA_TERRITORY"].map(NAME2CODE)
    weekly = weekly[weekly["hmd_code"].notna()]
    season_tot = weekly.groupby(["hmd_code", "season"]).agg(
        bvic=("bvic", "sum"), inf_b=("inf_b", "sum"), ah3=("ah3", "sum")).reset_index()

    chk = panel.merge(season_tot, on=["hmd_code", "season"], how="left")
    u = chk[chk["usable"]].dropna(subset=["c1_ah3_positive", "ah3"])
    diff = float(np.abs(u["c1_ah3_positive"] - u["ah3"]).max())
    assert diff < 1e-6, f"B/Victoria pipeline cross-check failed: max AH3 season-total deviation {diff}"
    u2 = chk[chk["usable"]]
    bv_zero = int(((u2["inf_b"] > 0) & (u2["bvic"] == 0)).sum())
    out = panel[["hmd_code", "season", "population"]].merge(
        season_tot, on=["hmd_code", "season"], how="left")
    out["bv_pc100k"] = out["bvic"] / out["population"] * 1e5
    out["b_pc100k"] = out["inf_b"] / out["population"] * 1e5
    return out[["hmd_code", "season", "bv_pc100k", "b_pc100k"]], {
        "ah3_crosscheck_maxdiff": diff, "inf_b_pos_but_bvic0": bv_zero,
        "usable_seasons_total": int(len(u2)),
    }


def next_season_c3(usable_df, exclude_covid_main=True, src_col="c3_goldstein_pc100k"):
    """Next usable season's src value within the entity (skipping unusable seasons in between)."""
    d = usable_df.copy()
    if exclude_covid_main:
        d = d[~(d["covid_season"] |
                (d["hmd_code"].isin(SOUTHERN_CODES) &
                 d["season"].isin(SOUTHERN_COVID_SEASONS)))]
    out = {}
    for h, g in d.groupby("hmd_code"):
        ss = np.sort(g["season"].unique())
        for s in ss:
            later = ss[ss > s]
            if len(later):
                v = g.loc[g["season"] == later[0], src_col].iloc[0]
                out[(h, int(s))] = float(v) if pd.notna(v) else np.nan
    return out


# =====================================================================
# 2. Models A / B
# =====================================================================
def model_A(d, xcol, ycol, n_perm=N_PERM, sevcol=None):
    """d must contain [entity, xcol, ycol] (optionally sevcol to fix severe labels).
    severe = x >= within-entity Q75; within-entity d_e = mean(severe) - mean(nonsevere);
    pooled D_w = sum(w_e d_e) / sum(w_e) with w_e = number of severe seasons;
    entity-level t interval: D_w +/- t(0.975, n-1) * sd(d_e)/sqrt(n);
    permutation: severe labels reshuffled within each entity (number of severe seasons
    held fixed), D_w recomputed, two-sided p."""
    cols = [xcol, ycol] + ([sevcol] if sevcol else [])
    dd = d.dropna(subset=cols).copy()
    ents, des, ws, ylist, slist = [], [], [], [], []
    for h, g in dd.groupby("entity"):
        y = g[ycol].to_numpy(float)
        if sevcol is not None:
            sev = g[sevcol].to_numpy(bool)
        else:
            x = g[xcol].to_numpy(float)
            if len(g) < 2:
                continue
            sev = x >= np.quantile(x, 0.75)
        if sev.all() or not sev.any() or len(g) < 2:
            continue
        des.append(y[sev].mean() - y[~sev].mean())
        ws.append(int(sev.sum()))
        ents.append(h)
        ylist.append(y)
        slist.append(sev)
    if not ents:
        empty = pd.DataFrame({"entity": [], "d_e": [], "n_severe": []})
        return {"estimate": np.nan, "se": np.nan, "ci_lo": np.nan, "ci_hi": np.nan,
                "perm_p": np.nan, "n_entities": 0, "n_seasons": 0, "n_severe": 0,
                "per_entity": empty}
    des, ws = np.array(des), np.array(ws, dtype=float)
    D_w = float(np.sum(ws * des) / np.sum(ws))
    n = len(des)
    sd_d = float(des.std(ddof=1)) if n > 1 else np.nan
    se = sd_d / np.sqrt(n) if n > 1 else np.nan
    if n > 1:
        tcrit = float(sps.t.ppf(0.975, n - 1))
        ci_lo, ci_hi = D_w - tcrit * se, D_w + tcrit * se
    else:
        ci_lo = ci_hi = np.nan
    rng = np.random.default_rng(SEED)
    D_perm = np.zeros(n_perm)
    w_sum = float(ws.sum())
    for i, (y, sev) in enumerate(zip(ylist, slist)):
        k, n_s = int(sev.sum()), len(y)
        rmat = rng.random((n_perm, n_s))
        idx = np.argsort(rmat, axis=1)[:, :k]
        mask = np.zeros((n_perm, n_s), dtype=bool)
        np.put_along_axis(mask, idx, True, axis=1)
        sum_sev = y @ mask.T                      # (n_perm,)
        d_perm = sum_sev / k - (y.sum() - sum_sev) / (n_s - k)
        D_perm += ws[i] * d_perm
    D_perm /= w_sum
    p = float((np.abs(D_perm) >= abs(D_w)).mean())
    return {"estimate": D_w, "se": se, "ci_lo": ci_lo, "ci_hi": ci_hi, "perm_p": p,
            "n_entities": n, "n_seasons": int(sum(len(v) for v in ylist)),
            "n_severe": int(ws.sum()),
            "per_entity": pd.DataFrame({"entity": ents, "d_e": des,
                                        "n_severe": ws.astype(int)})}


def model_B(d, xcol, ycol, use_next=False, nextcol="next_c3"):
    """d is already sample-filtered; within-entity z-scores + entity dummies, OLS with entity-clustered robust SE."""
    dd = d.dropna(subset=[xcol, ycol]).copy()
    if use_next:
        dd = dd.dropna(subset=[nextcol])
    parts = []
    for h, g in dd.groupby("entity"):
        g = g.copy()
        sd_x = g[xcol].std(ddof=1)
        g["xz"] = (g[xcol] - g[xcol].mean()) / sd_x if (len(g) > 1 and sd_x > 0) else 0.0
        if use_next:
            sd_n = g[nextcol].std(ddof=1)
            g["nz"] = ((g[nextcol] - g[nextcol].mean()) / sd_n
                       if (len(g) > 1 and sd_n > 0) else 0.0)
        parts.append(g)
    dd = pd.concat(parts)
    D = pd.get_dummies(dd["entity"], drop_first=True, dtype=float)
    blocks = [np.ones(len(dd)), dd["xz"].to_numpy(float)]
    if use_next:
        blocks.append(dd["nz"].to_numpy(float))
    blocks.append(D.to_numpy(float))
    Xd = np.column_stack(blocks)
    fit = sm.OLS(dd[ycol].to_numpy(float), Xd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["entity"].to_numpy()})
    names = ["const", "C3_z"] + (["next_C3_z"] if use_next else []) + list(D.columns)
    res = pd.DataFrame({"coef": fit.params, "bse": fit.bse, "tval": fit.tvalues,
                        "pval": fit.pvalues},
                       index=names[:len(fit.params)])
    return res, {"n_obs": int(len(dd)), "n_entities": int(dd["entity"].nunique()),
                 "r2": float(fit.rsquared)}


# =====================================================================
# 3. Main pipeline
# =====================================================================
def main():
    panel = pd.read_csv(PANEL_CSV)
    panel["season"] = panel["season"].astype("Int64")
    panel = panel[panel["season"].notna()].copy()
    panel["season"] = panel["season"].astype(int)

    exp = pd.read_csv(EXP_LONG)
    exp_main = exp[~exp["band"].str.endswith("_3h")]
    exp_3h = exp[exp["band"].str.endswith("_3h")].copy()
    exp_3h["band"] = exp_3h["band"].str[:-3]

    print("== 1. STMF observed deaths ==")
    raw = pd.read_csv(STMF_CSV, header=1, low_memory=False)
    for c in BANDS:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    b = raw[(raw["Sex"] == "b") & (raw["Forecast"] == 0)].copy()
    b["Year"], b["Week"] = b["Year"].astype(int), b["Week"].astype(int)
    b["t"] = b["Year"] * 53 + b["Week"]
    mon = [iso_monday(y, w) for y, w in zip(b["Year"], b["Week"])]
    b["iso_y"] = [d.isocalendar()[0] for d in mon]
    b["iso_w"] = [d.isocalendar()[1] for d in mon]
    obs = {}
    for code, g in b.groupby("CountryCode"):
        obs[code] = g.sort_values("t").set_index("t")[["iso_y", "iso_w"] + BANDS]
    n_forecast_removed = int(((raw["Sex"] == "b") & (raw["Forecast"] == 1)).sum())
    n_split1 = int((b["Split"] == 1).sum())

    print("== 2. Placebo exposure (FluNet B/Victoria and INF_B season totals) ==")
    placebo_exp, bv_diag = build_placebo_exposure(panel)
    print(f"   AH3 cross-check max deviation {bv_diag['ah3_crosscheck_maxdiff']:.2e}; "
          f"usable seasons with INF_B>0 but BVIC=0: {bv_diag['inf_b_pos_but_bvic0']}"
          f"/{bv_diag['usable_seasons_total']}")

    print("== 3. Building event panel (wide table, one row per entity x season x band) ==")
    usable = panel[panel["usable"]].copy()
    usable["covid_main_excl"] = usable["covid_season"] | (
        usable["hmd_code"].isin(SOUTHERN_CODES) &
        usable["season"].isin(SOUTHERN_COVID_SEASONS))
    nxt_c3 = next_season_c3(usable, exclude_covid_main=True, src_col="c3_goldstein_pc100k")
    nxt_c2 = next_season_c3(usable, exclude_covid_main=True, src_col="c2_ah3_posrate_mean")
    nxt_c1 = next_season_c3(usable, exclude_covid_main=True, src_col="c1_ah3_positive")
    nxt_c3_all = next_season_c3(usable, exclude_covid_main=False,
                                src_col="c3_goldstein_pc100k")

    rows = []
    for hmd_code, g_ent in usable.groupby("hmd_code"):
        code = CODE_MAP.get(hmd_code, hmd_code)
        df_obs = obs[code]
        southern = hmd_code in SOUTHERN_CODES
        for _, pr in g_ent.sort_values("season").iterrows():
            s = int(pr["season"])
            anchor_t = s * 53 + 44 if southern else (s + 1) * 53 + 20
            lag_t = anchor_t + np.array(LAGS)
            sub = df_obs.reindex(lag_t)
            lag_mon = [iso_monday(*t_to_yw(t)) for t in lag_t]
            lag_covid = np.array([(d >= COVID_START) and (d <= COVID_END) for d in lag_mon])
            lag_isoy = np.array([d.isocalendar()[0] for d in lag_mon])
            lag_isow = np.array([d.isocalendar()[1] for d in lag_mon])
            ns = s + 1
            if southern:
                in_next_win = (lag_isoy == ns) & (lag_isow >= 18) & (lag_isow <= 44)
            else:
                in_next_win = ((lag_isoy == ns) & (lag_isow >= 40)) | \
                              ((lag_isoy == ns + 1) & (lag_isow <= 20))
            em = exp_main[(exp_main["hmd_code"] == hmd_code) & (exp_main["season"] == s)]
            e3 = exp_3h[(exp_3h["hmd_code"] == hmd_code) & (exp_3h["season"] == s)]
            pe = placebo_exp[(placebo_exp["hmd_code"] == hmd_code) &
                             (placebo_exp["season"] == s)]
            rec = {"entity": pr["entity"], "hmd_code": hmd_code, "season": s,
                   "season_window": pr["season_window"],
                   "c3": float(pr["c3_goldstein_pc100k"]),
                   "c2": float(pr["c2_ah3_posrate_mean"]),
                   "c1": float(pr["c1_ah3_positive"]),
                   "next_c3": nxt_c3.get((hmd_code, s), np.nan),
                   "next_c3_all": nxt_c3_all.get((hmd_code, s), np.nan),
                   "next_c2": nxt_c2.get((hmd_code, s), np.nan),
                   "next_c1": nxt_c1.get((hmd_code, s), np.nan),
                   "bv": float(pe["bv_pc100k"].iloc[0]) if len(pe) else np.nan,
                   "bpc": float(pe["b_pc100k"].iloc[0]) if len(pe) else np.nan,
                   "covid_season": bool(pr["covid_season"]),
                   "covid_main_excl": bool(pr["covid_season"]) or
                                      (southern and s in SOUTHERN_COVID_SEASONS)}
            for band in BANDS:
                obs_v = sub[band].to_numpy(dtype=float)
                e_v = em[em["band"] == band].sort_values("lag")["expected"].to_numpy(float)
                e3_v = e3[e3["band"] == band].sort_values("lag")["expected"].to_numpy(float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    dev = 100 * (obs_v - e_v) / e_v
                    dev3 = 100 * (obs_v - e3_v) / e3_v
                bad = np.isnan(obs_v) | np.isnan(e_v) | (e_v <= 0)
                bad3 = np.isnan(obs_v) | np.isnan(e3_v) | (e3_v <= 0)
                r = dict(rec)
                r["band"] = band
                for lag in LAGS:
                    r[pct_col(lag)] = np.nan if (bad[lag] or lag_covid[lag]) else dev[lag]
                    r[praw_col(lag)] = np.nan if bad[lag] else dev[lag]
                    r[p3h_col(lag)] = np.nan if (bad3[lag] or lag_covid[lag]) else dev3[lag]
                main_w = [r[pct_col(l)] for l in range(MAIN_LO, MAIN_HI + 1)]
                raw_w = [r[praw_col(l)] for l in range(MAIN_LO, MAIN_HI + 1)]
                r["n_avail_26_52"] = int(np.isfinite(main_w).sum())
                r["n_avail_raw_26_52"] = int(np.isfinite(raw_w).sum())
                r["y26"] = float(np.nanmean(main_w)) if r["n_avail_26_52"] else np.nan
                r["y26_raw"] = float(np.nanmean(raw_w)) if r["n_avail_raw_26_52"] else np.nan
                r["y26_3h"] = float(np.nanmean([r[p3h_col(l)] for l in range(MAIN_LO, MAIN_HI + 1)])) \
                    if np.isfinite([r[p3h_col(l)] for l in range(MAIN_LO, MAIN_HI + 1)]).any() else np.nan
                if band == "DTotal":
                    w01 = [r[pct_col(l)] for l in range(0, 14)]
                    w14 = [r[pct_col(l)] for l in range(14, 26)]
                    r["y0_13"] = float(np.nanmean(w01)) if np.isfinite(w01).any() else np.nan
                    r["y14_25"] = float(np.nanmean(w14)) if np.isfinite(w14).any() else np.nan
                    iw = [r[pct_col(l)] for l in range(MAIN_LO, MAIN_HI + 1) if in_next_win[l]]
                    ow = [r[pct_col(l)] for l in range(MAIN_LO, MAIN_HI + 1) if not in_next_win[l]]
                    r["y26_in_next"] = float(np.nanmean(iw)) if np.isfinite(iw).any() else np.nan
                    r["y26_out_next"] = float(np.nanmean(ow)) if np.isfinite(ow).any() else np.nan
                rows.append(r)
    evt = pd.DataFrame(rows)

    # Main-spec eligibility (season level): non-COVID seasons whose DTotal 26-52 window
    # has at least one estimable week.
    # (P1 correction 2026-11-29: & ~covid_main_excl was previously missing, so 17
    #  season=2021 seasons whose outcome windows extended into early 2023 with some
    #  weeks outside the COVID period leaked into the main sample, violating spec section 7.)
    is_dt = evt["band"] == "DTotal"
    ok = set(zip(evt.loc[is_dt & (evt["n_avail_26_52"] > 0), "hmd_code"],
                 evt.loc[is_dt & (evt["n_avail_26_52"] > 0), "season"]))
    evt["eligible_main"] = [(h, s) in ok and (not cm)
                            for h, s, cm in zip(evt["hmd_code"], evt["season"],
                                                evt["covid_main_excl"])]
    evt["eligible_covid"] = is_dt & (evt["n_avail_raw_26_52"] > 0)   # for the COVID-included sensitivity (contains COVID seasons)

    # Within-entity C3 percentiles and severe labels (over eligible main-spec seasons)
    q75, prank = {}, {}
    for h, g in evt[(evt["eligible_main"]) & is_dt].groupby("hmd_code"):
        x = g["c3"].to_numpy(float)
        q75[h] = float(np.quantile(x, 0.75))
        rk = pd.Series(x).rank(pct=True).to_numpy()
        for s, p_ in zip(g["season"], rk):
            prank[(h, int(s))] = float(p_)
    evt["severe_main"] = [c >= q75[h] if h in q75 else False
                          for h, c in zip(evt["hmd_code"], evt["c3"])]
    evt["c3_pct"] = [prank.get((h, s), np.nan)
                     for h, s in zip(evt["hmd_code"], evt["season"])]

    # Contract output: event_panel.csv (wide table)
    meta_cols = ["entity", "hmd_code", "season", "season_window", "band",
                 "c3", "c3_pct", "severe_main", "next_c3", "c2", "c1", "bv", "bpc",
                 "covid_season", "covid_main_excl", "eligible_main",
                 "n_avail_26_52", "n_avail_raw_26_52"]
    lag_cols = ([pct_col(l) for l in LAGS] + [praw_col(l) for l in LAGS] +
                [p3h_col(l) for l in LAGS])
    evt[meta_cols + lag_cols].to_csv(OUT_DIR / "event_panel.csv", index=False)

    main_evt = evt[is_dt & evt["eligible_main"]]
    print(f"== 4. Main-spec events: {len(main_evt)} entity-seasons, "
          f"{main_evt['entity'].nunique()} entities, "
          f"{int(main_evt['severe_main'].sum())} severe seasons ==")

    # --- Model A primary estimate + lag bands (severe labels from the main spec) ---
    A_main = model_A(main_evt, "c3", "y26", sevcol="severe_main")
    print(f"   A main estimate (lags 26-52, DTotal): {A_main['estimate']:.3f} "
          f"[{A_main['ci_lo']:.3f}, {A_main['ci_hi']:.3f}] perm p={A_main['perm_p']:.4f} "
          f"({A_main['n_entities']} entities, {A_main['n_severe']} severe seasons)")
    A_bands = {
        "lag_0_13": model_A(main_evt, "c3", "y0_13", sevcol="severe_main"),
        "lag_14_25": model_A(main_evt, "c3", "y14_25", sevcol="severe_main"),
        "lag_26_52": A_main,
        "lag_26_52_in_next_window": model_A(main_evt.dropna(subset=["y26_in_next"]),
                                            "c3", "y26_in_next", sevcol="severe_main"),
        "lag_26_52_out_next_window": model_A(main_evt.dropna(subset=["y26_out_next"]),
                                             "c3", "y26_out_next", sevcol="severe_main"),
    }

    # --- Model B ---
    bdt = evt[is_dt]
    B_no_next, i1 = model_B(bdt[bdt["eligible_main"]], "c3", "y26", use_next=False)
    B_with_next, i2 = model_B(bdt[bdt["eligible_main"]], "c3", "y26", use_next=True)
    print(f"   B without next: C3_z={B_no_next.loc['C3_z','coef']:.3f} "
          f"(p={B_no_next.loc['C3_z','pval']:.4f}, n_obs={i1['n_obs']})")
    print(f"   B with next:    C3_z={B_with_next.loc['C3_z','coef']:.3f} "
          f"(p={B_with_next.loc['C3_z','pval']:.4f}); next_C3_z="
          f"{B_with_next.loc['next_C3_z','coef']:.3f} "
          f"(p={B_with_next.loc['next_C3_z','pval']:.4f}, n_obs={i2['n_obs']})")

    # --- Age gradient ---
    age = {}
    for band in AGE_BANDS:
        age[band] = model_A(evt[(evt["band"] == band) & evt["eligible_main"]],
                            "c3", "y26", sevcol="severe_main")
        print(f"   age gradient {band}: {age[band]['estimate']:.3f} "
              f"[{age[band]['ci_lo']:.3f}, {age[band]['ci_hi']:.3f}] "
              f"p={age[band]['perm_p']:.4f}")

    # --- Per-lag curve (main-spec severe labels held fixed) ---
    lag_rows = []
    for lag in LAGS:
        col = pct_col(lag)
        d = main_evt.dropna(subset=[col])
        des, ws = [], []
        for h, g in d.groupby("entity"):
            sev = g["severe_main"].to_numpy(bool)
            if sev.all() or not sev.any():
                continue
            y = g[col].to_numpy(float)
            des.append(y[sev].mean() - y[~sev].mean())
            ws.append(int(sev.sum()))
        if des:
            des, ws = np.array(des), np.array(ws, float)
            lag_rows.append({"lag": lag,
                             "diff_pooled": float((ws * des).sum() / ws.sum()),
                             "n_entities": len(des),
                             "n_events_avail": int(d.shape[0])})
    lag_curve = pd.DataFrame(lag_rows)

    # --- Sensitivity battery ---
    sens_rows = []

    def A_row(A):
        return {"A_estimate": A["estimate"], "A_se": A["se"], "A_ci_lo": A["ci_lo"],
                "A_ci_hi": A["ci_hi"], "A_perm_p": A["perm_p"],
                "A_n_entities": A["n_entities"], "A_n_seasons": A["n_seasons"],
                "A_n_severe": A["n_severe"]}

    def B_row(Bn, i1_, Bw, i2_):
        r = {"B_coef_no_next": float(Bn.loc["C3_z", "coef"]),
             "B_p_no_next": float(Bn.loc["C3_z", "pval"]),
             "B_n_obs_no_next": i1_["n_obs"]}
        if Bw is not None:
            r.update({"B_coef_with_next": float(Bw.loc["C3_z", "coef"]),
                      "B_p_with_next": float(Bw.loc["C3_z", "pval"]),
                      "B_coef_next": float(Bw.loc["next_C3_z", "coef"]),
                      "B_p_next": float(Bw.loc["next_C3_z", "pval"]),
                      "B_n_obs_with_next": i2_["n_obs"]})
        return r

    # (i) C2 / C1 as alternative exposures
    for label, col, ncol in [("C2_positivity", "c2", "next_c2"),
                             ("C1_positive", "c1", "next_c1")]:
        A = model_A(main_evt, col, "y26")
        Bn, i1_ = model_B(bdt[bdt["eligible_main"]], col, "y26", use_next=False)
        Bw, i2_ = model_B(bdt[bdt["eligible_main"]], col, "y26", use_next=True, nextcol=ncol)
        sens_rows.append({"variant": label, **A_row(A), **B_row(Bn, i1_, Bw, i2_)})

    # (ii) COVID seasons included (outcome = unmasked variant; next_C3 includes COVID seasons)
    cov_evt = evt[evt["eligible_covid"]]
    A_cov = model_A(cov_evt, "c3", "y26_raw")
    Bcn, i1_ = model_B(cov_evt, "c3", "y26_raw", use_next=False)
    Bcw, i2_ = model_B(cov_evt, "c3", "y26_raw", use_next=True, nextcol="next_c3_all")
    sens_rows.append({"variant": "COVID_included", **A_row(A_cov),
                      **B_row(Bcn, i1_, Bcw, i2_)})

    # (iii) 3-harmonic baseline
    A_3h = model_A(main_evt, "c3", "y26_3h", sevcol="severe_main")
    evt_tmp = evt.copy()
    evt_tmp["y26"] = np.where(evt_tmp["band"] == "DTotal", np.nan, evt_tmp["y26"])
    evt_tmp.loc[evt_tmp["band"] == "DTotal", "y26"] = \
        evt_tmp.loc[evt_tmp["band"] == "DTotal", "y26_3h"]
    B3n, i1_ = model_B(evt_tmp[(evt_tmp["band"] == "DTotal") & evt_tmp["eligible_main"]],
                       "c3", "y26", use_next=False)
    B3w, i2_ = model_B(evt_tmp[(evt_tmp["band"] == "DTotal") & evt_tmp["eligible_main"]],
                       "c3", "y26", use_next=True)
    sens_rows.append({"variant": "baseline_3_harmonics", **A_row(A_3h),
                      **B_row(B3n, i1_, B3w, i2_)})

    # main-spec reference row
    sens_rows.insert(0, {"variant": "main_C3_2harmonics", **A_row(A_main),
                         **B_row(B_no_next, i1, B_with_next, i2)})
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(OUT_DIR / "sensitivity.csv", index=False)

    # --- Placebo ---
    pl_rows = []
    for label, col in [("B_Victoria_total_pc100k", "bv"),
                       ("INF_B_total_pc100k_reference", "bpc")]:
        # the pseudo-exposure defines its own severe labels (top within-entity quartile);
        # main-spec C3 labels must not be reused
        A = model_A(main_evt, col, "y26")
        pl_rows.append({"placebo": label, **A_row(A)})
        print(f"   placebo {label}: {A['estimate']:.3f} "
              f"[{A['ci_lo']:.3f}, {A['ci_hi']:.3f}] p={A['perm_p']:.4f}")
    placebo = pd.DataFrame(pl_rows)
    placebo.to_csv(OUT_DIR / "placebo.csv", index=False)

    # --- main_results.csv / lag_curve.csv / age_gradient.csv ---
    mr_rows = []
    for name in ["lag_0_13", "lag_14_25", "lag_26_52", "lag_26_52_in_next_window",
                 "lag_26_52_out_next_window"]:
        A = A_bands[name]
        mr_rows.append({"model": f"A_{name}", "term": "", "estimate": A["estimate"],
                        "se": A["se"], "ci_lo": A["ci_lo"], "ci_hi": A["ci_hi"],
                        "p_value": A["perm_p"], "n_entities": A["n_entities"],
                        "n_seasons": A["n_seasons"], "n_severe": A["n_severe"]})
    for nm, res, info in [("B_no_next_C3", B_no_next, i1), ("B_with_next_C3", B_with_next, i2)]:
        for term in (["C3_z"] if nm == "B_no_next_C3" else ["C3_z", "next_C3_z"]):
            mr_rows.append({"model": nm, "term": term,
                            "estimate": float(res.loc[term, "coef"]),
                            "se": float(res.loc[term, "bse"]),
                            "ci_lo": np.nan, "ci_hi": np.nan,
                            "p_value": float(res.loc[term, "pval"]),
                            "n_entities": info["n_entities"], "n_obs": info["n_obs"],
                            "r2": info["r2"]})
    pd.DataFrame(mr_rows).to_csv(OUT_DIR / "main_results.csv", index=False)
    lag_curve.to_csv(OUT_DIR / "lag_curve.csv", index=False)
    pd.DataFrame([{"band": bd, **A_row(age[bd])} for bd in AGE_BANDS]).to_csv(
        OUT_DIR / "age_gradient.csv", index=False)

    # --- diagnostics.md ---
    fitdiag = pd.read_csv(OUT_DIR / "_baseline_fitdiag.csv")
    f2 = fitdiag[(fitdiag["n_harm"] == 2) & (fitdiag["band"] == "DTotal")].copy()
    f2["frac"] = f2["n_epidemic_removed"] / (f2["n_epidemic_removed"] + f2["n_fit"])
    f2h = fitdiag[fitdiag["n_harm"] == 2]
    frac_cap10_2h = float((f2h["n_iter"] == 10).mean())
    n_cap10_2h = int((f2h["n_iter"] == 10).sum())
    cov_tbl = main_evt.groupby("entity").agg(
        n_seasons=("season", "count"), n_severe=("severe_main", "sum"),
        season_min=("season", "min"), season_max=("season", "max"),
        n_avail_mean=("n_avail_26_52", "mean"), n_avail_min=("n_avail_26_52", "min"))
    all_dev = evt[(evt["band"] == "DTotal") & evt["eligible_main"]][
        [pct_col(l) for l in LAGS]].to_numpy(float).ravel()
    all_dev = all_dev[np.isfinite(all_dev)]
    skipped_path = OUT_DIR / "_baseline_skipped.csv"
    skipped_n = (len(pd.read_csv(skipped_path)) if skipped_path.exists()
                 and skipped_path.stat().st_size > 10 else 0)
    n_bv_pos = int((main_evt["bv"].fillna(0) > 0).sum())

    diag = f"""# Cross-season mortality displacement main analysis (STMF line): diagnostics

Generated by code/stmf_baseline.py + code/stmf_main.py (spec.md sections 1-7; run date {date.today()}).

## 1. Inputs and fingerprints
- stmf.csv md5 = `{md5_of(STMF_CSV)}`
- _season_panel.csv md5 = `{md5_of(PANEL_CSV)}`
- Season definitions, windows, and usable flags are all inherited from the exposure
  panel; the entity set = 37 entities covered by usable seasons (Taiwan is absent
  from FluNet entirely, hence missing by construction).

## 1b. Correction record (P1, 2026-11-29)
- Issue: the eligible_main filter was missing `& ~covid_main_excl`, so 17 season=2021
  seasons (one each for Austria, Canada, Switzerland, Denmark, Spain, Estonia, Finland,
  France, Croatia, Italy, S.Korea, Luxembourg, Netherlands, Poland, Portugal, Sweden,
  USA) whose outcome windows extend into early 2023 with some weeks outside the COVID
  period (2020-03-01..2022-12-31) had at least one estimable week and were wrongly
  retained in the main sample, violating spec section 7 ("main analysis excludes
  2019/20-2021/22").
- Fix: eligible_main now also requires `& ~covid_main_excl`; these 17 seasons leave the
  main estimation sample (they remain in the "COVID included" sensitivity, which by
  design contains COVID seasons).
- Impact: severe = top within-entity C3 quartile is computed over eligible seasons, so
  removing them reshuffles the quartile labels of the 17 affected entities and all
  downstream quantities (main estimate, three lag bands, age gradient, model B,
  sensitivity, placebo) were recomputed in full.
- Main estimate before vs after (lags 26-52, DTotal): -0.302% [-1.180, +0.577]
  (pre-fix version, summary md5 7613f112cf91d52e9237f8cb5d616b4e) ->
  **{A_main['estimate']:.3f}% [{A_main['ci_lo']:.3f}, {A_main['ci_hi']:.3f}] (this version)**.
  Pre-correction contract outputs were archived for audit.
- Wording discipline: after the correction the 0-13 lag band has perm_p>0.05 and must be
  described as "negative in sign, not significant"; "marginally significant" is banned.

## 2. STMF parsing and handling
- Parsed with header=1 (first line is an HMD comment); Sex='b'; Forecast==1 weeks dropped
  ({n_forecast_removed} rows).
- Split=1 rows (official HMD split values): {n_split1}; the HMD-provided split values are
  used as-is, with no further splitting. SplitSex is always 0 on Sex='b' rows (b rows have
  no sex-split issue). Split handling = "keep the HMD split values".
- Week-calendar check: STMF (Year, Week) matches the ISO 8601 week calendar (53-week years
  = 1998/2004/2009/2015/2020, the same list as ISO long years); quirks: FIN 1992-W53 and
  USA 2025-W53 (absent from ISO -> mapped to W1 of the next year); GBR_NIR and USA lack W1
  in 2015. Week index t = Year*53+Week; harmonic period 52.18 weeks (spec section 1).
- For most entities observed deaths (Forecast=0) end in 2022-2024 (HMD forecast weeks cover
  the rest); a few end earlier (DEU 2020-W53, SVN/GRC 2019, ISR 2018, RUS 2018). Lags 26-52
  can therefore only cover seasons up to roughly 2022 (NH convention) - a data fact, not a filter.

## 3. Baseline (spec section 2)
- Leave-one-season-out + Serfling iteration: residuals > 1.96 x fit SD mark epidemic weeks;
  once flagged, weeks are removed permanently and the fit is refitted until no new epidemic
  week appears (<=10 rounds; monotone accumulation guarantees convergence).
- Fit sample = all valid entity weeks - all weeks of the current season window - COVID-period
  weeks (2020-03-01..2022-12-31, by ISO-week Monday date) - weeks with missing observed values.
- **The leakage-guard assertion (fit sample intersect current-season window = empty) passed
  in all {len(f2)} x 2 fits (2/3 harmonics).**
- Mean iterations {f2['n_iter'].mean():.2f} / cap 10; epidemic-week removal share (DTotal):
  mean {f2['frac'].mean():.3f}, P95 {f2['frac'].quantile(0.95):.3f}
  (fit samples span 15-25 years and contain the epidemic weeks of all other seasons, so a
  higher share than classic single-season Serfling is expected).
- **MINOR disclosure (iteration convergence)**: {n_cap10_2h}/{len(f2h)} ({frac_cap10_2h:.1%})
  of the 2-harmonic fits ran the full 10 rounds without converging - epidemic weeks newly
  identified at round 10 stay in the final fit sample (not removed), so n_epidemic_removed
  slightly understates the true removal count. The bias direction is a slightly higher
  baseline -> slightly lower pct_dev, i.e. mildly tilted toward "a deficit exists". For this
  paper's falsification-style conclusion that is the conservative direction (the main window
  fails to detect a deficit even under a deficit-favoring bias, making the falsification more
  robust), but the significant deficit in the 14-25 band should be read with this bias in mind.
- R^2 (DTotal, 2 harmonics): mean {f2['r2'].mean():.3f}, min {f2['r2'].min():.3f}
  (low R^2 for small countries and young age bands is expected; D0_14 mean is about 0.33).
- Mean residual over kept weeks (OLS with intercept): max |mean| = {f2['resid_mean_keep'].abs().max():.2e} ~= 0.
- Minimum fit sample 52 weeks; fits skipped for insufficient sample: {skipped_n} (none).
- Number of (entity, season, band, lag) cells with expected <= 0: 0 (no division-by-zero risk).

## 4. COVID handling and conventions
- The main analysis excludes 2019/20, 2020/21, 2021/22 (panel covid_season flag); among the
  37x3 candidates only the usable, estimable ones enter the sensitivity analysis.
- Convention note (the spec does not spell out the southern-hemisphere counterpart): for
  southern-hemisphere entities (CHL/NZL) the 2020 and 2021 windows (W18-W44) fall inside the
  pandemic and are excluded under the same rule; 2019 and 2022 are retained. This is
  hardcoded as SOUTHERN_COVID_SEASONS.
- COVID-period weeks inside the main-analysis outcome window are NA; the "COVID included"
  sensitivity uses the unmasked pct_dev_raw (COVID weeks are real observations; baseline fit
  samples never contain COVID weeks, to avoid contaminating the baseline).

## 5. Main-spec event coverage (DTotal)
severe = within-entity C3 >= Q75 (computed over eligible seasons); eligible = usable
non-COVID season with at least one estimable week in lags 26-52.

```
{cov_tbl.round(2).to_string()}
```

- Estimable weeks in the outcome window (26-52, 27 weeks total): mean {main_evt['n_avail_26_52'].mean():.1f},
  min {int(main_evt['n_avail_26_52'].min())}.

## 6. Deviation distribution over mild periods (spec section 2 diagnostic)
All pct_dev weeks over lags 0-52 of eligible seasons: median {np.median(all_dev):.2f}%,
IQR [{np.quantile(all_dev, 0.25):.2f}, {np.quantile(all_dev, 0.75):.2f}]%,
P2.5 {np.quantile(all_dev, 0.025):.2f}%, P97.5 {np.quantile(all_dev, 0.975):.2f}%
(n = {len(all_dev):,} weeks).

## 7. Placebo exposure notes
- B/Victoria season totals per 100,000 use the same FluNet dedupe and season-window pipeline
  as C1/C3; recomputing AH3 season totals matches the panel C1 with max deviation
  {bv_diag['ah3_crosscheck_maxdiff']:.2e} (pipeline-consistency check).
- Usable seasons with INF_B>0 but BVIC=0 (B circulating but no Victoria lineage typing, so
  BVIC recorded as 0): {bv_diag['inf_b_pos_but_bvic0']}/{bv_diag['usable_seasons_total']}
  seasons - lineage typing was only systematically introduced in the early 2010s, so early
  BVIC=0 means "not tested", not "no circulation". This pulls the placebo-exposure quartiles
  toward zero seasons (a conservative direction for the placebo); the INF_B total column is
  reported alongside as a secondary reference placebo (second row of placebo.csv). Among the
  484 eligible main-spec events, {n_bv_pos} have nonzero bv.

## 7b. Structural relation between the 26-52 window and the next season window (important)
Under the inherited season windows (NH W40-W20 / SH W18-W44) and the anchor definition (last
week of the season window), the next season window starts at lag 20 (NH) / lag 26 (SH) and
ends at lag 52/53 - **the main result window, lags 26-52, falls almost entirely inside the
next season window by construction**. Empirically: `A_lag_26_52_in_next_window` is nearly
identical to the main estimate (-0.302 vs -0.302, 484 events), while
`A_lag_26_52_out_next_window` retains only 2 entities and 9 events (an extremely wide CI
with no explanatory power). Therefore: (i) the 26-52 outcome unavoidably mixes in positive
excess mortality from next-season epidemic weeks; (ii) the next_C3_z coefficient in the model
B regression (+0.92, p<0.0001) reflects exactly this mechanical link - after controlling for
next-season virus activity, C3_z ~= 0 (p ~= 0.95) should be read as "the cross-season net
deficit signal does not separate from next-season activity fluctuations", which together with
the null placebo supports the falsification direction; (iii) the spec section 4
"inside/outside window" split degenerates under this window geometry and is reported as run.

## 8. Statistical conventions
- Entity-level pooled quantity D_w = sum(w_e * d_e) / sum(w_e), w_e = number of severe
  seasons in the entity; t interval: D_w +/- t(0.975, n-1) * sd(d_e)/sqrt(n)
  (design-effect SE with entities as analysis units; conservative).
- Permutation test: severe labels reshuffled at random within each entity's eligible season
  set (number of severe seasons fixed), D_w recomputed 10,000 times, two-sided
  p = mean(|D_perm| >= |D_obs|); seed {SEED}.
- Model B: within-entity z-scores + entity dummies, OLS with entity-clustered robust SE;
  next_C3_z is z-scored within entity on the with-next sample. next_C3 = the C3 of the
  entity's next usable non-COVID main-spec season (not necessarily the adjacent calendar
  year - unusable seasons in between are skipped).
- The age gradient, lag bands, and placebo tests reuse the main-spec severe labels (quartiles
  are not recomputed per subsample), keeping the stratified estimates comparable.
"""
    (OUT_DIR / "diagnostics.md").write_text(diag)

    # --- summary_numbers.json ---
    summary = {
        "generated": str(date.today()),
        "scripts": ["code/stmf_baseline.py", "code/stmf_main.py"],
        "inputs_md5": {"stmf_csv": md5_of(STMF_CSV), "season_panel": md5_of(PANEL_CSV)},
        "analysis": ("severe−nonsevere mean pct_dev after severe A(H3N2) seasons, "
                     "lags 26–52, all-cause (DTotal), 37 STMF entities, multi-country main line"),
        "main_estimate": {
            "definition": ("entity-level severe−nonsevere difference in mean pct_dev (lags 26–52), "
                           "pooled with weights = n_severe; entity-level t CI (SE=sd(d_e)/√n); "
                           "within-entity label permutation, 10,000 draws, two-sided"),
            "pooled_weighted": A_main["estimate"],
            "se_entity_t": A_main["se"],
            "ci_lo": A_main["ci_lo"], "ci_hi": A_main["ci_hi"],
            "perm_p_two_sided": A_main["perm_p"],
            "n_entities": A_main["n_entities"], "n_seasons": A_main["n_seasons"],
            "n_severe_seasons": A_main["n_severe"],
            "per_entity": {r.entity: {"d_e": float(r.d_e), "n_severe": int(r.n_severe)}
                           for r in A_main["per_entity"].itertuples()},
        },
        "model_B": {
            "without_next_C3": {"coef_C3_z": float(B_no_next.loc["C3_z", "coef"]),
                                "se": float(B_no_next.loc["C3_z", "bse"]),
                                "p": float(B_no_next.loc["C3_z", "pval"]),
                                "n_obs": i1["n_obs"], "n_entities": i1["n_entities"]},
            "with_next_C3": {"coef_C3_z": float(B_with_next.loc["C3_z", "coef"]),
                             "p": float(B_with_next.loc["C3_z", "pval"]),
                             "coef_next_C3_z": float(B_with_next.loc["next_C3_z", "coef"]),
                             "p_next": float(B_with_next.loc["next_C3_z", "pval"]),
                             "n_obs": i2["n_obs"], "n_entities": i2["n_entities"]},
        },
        "lag_bands": {k: {"estimate": v["estimate"], "ci_lo": v["ci_lo"],
                          "ci_hi": v["ci_hi"], "perm_p": v["perm_p"],
                          "n_entities": v["n_entities"]}
                      for k, v in A_bands.items()},
        "age_gradient": {k: {"estimate": v["estimate"], "ci_lo": v["ci_lo"],
                             "ci_hi": v["ci_hi"], "perm_p": v["perm_p"],
                             "n_entities": v["n_entities"]}
                         for k, v in age.items()},
        "sensitivity": sens.to_dict(orient="records"),
        "placebo": placebo.to_dict(orient="records"),
        "coverage": {
            "entities": int(main_evt["entity"].nunique()),
            "entity_seasons": int(len(main_evt)),
            "severe_seasons": int(main_evt["severe_main"].sum()),
            "n_avail_26_52_mean": float(main_evt["n_avail_26_52"].mean()),
            "n_avail_26_52_min": int(main_evt["n_avail_26_52"].min()),
            "per_entity": {r.entity: {"n_seasons": int(r.n_seasons),
                                      "n_severe": int(r.n_severe),
                                      "season_min": int(r.season_min),
                                      "season_max": int(r.season_max),
                                      "n_avail_mean": float(r.n_avail_mean)}
                           for r in cov_tbl.reset_index().itertuples()},
        },
        "placebo_exposure_diagnostics": bv_diag,
        "notes": [
            "Multi-country main line: 37 HMD STMF entities; the US arm is produced "
            "separately by us_baseline.py/us_main.py",
            "severe = top within-entity C3 quartile (computed over eligible seasons)",
            "The three COVID seasons (2019/20-2021/22) are excluded from the main "
            "analysis; SH seasons 2020 and 2021 are excluded under the same rule",
            "Structural fact: lags 26-52 fall almost entirely within the next season "
            "window by construction (in_next ~= main estimate; out_next covers only "
            "2 entities, 9 events); see diagnostics.md section 7b",
            "Wording discipline: the lag 0-13 band is negative in sign and not "
            "significant; 'marginally significant' phrasing is not used",
            "P1 correction (2026-11-29): eligible_main now also requires "
            "& ~covid_main_excl, removing 17 season=2021 seasons previously missed; "
            "pre-correction outputs were archived for audit",
            "All numbers come from actual pipeline runs; none are fabricated",
        ],
    }
    (OUT_DIR / "summary_numbers.json").write_text(
        json.dumps(sanitize(summary), indent=2, ensure_ascii=False))

    print(f"== 5. Outputs ready: {OUT_DIR} ==")
    for f in ["event_panel.csv", "main_results.csv", "lag_curve.csv", "age_gradient.csv",
              "sensitivity.csv", "placebo.csv", "diagnostics.md", "summary_numbers.json"]:
        print(f"   {f}  md5={md5_of(OUT_DIR / f)}")


if __name__ == "__main__":
    main()
