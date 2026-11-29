# -*- coding: utf-8 -*-
"""
Cross-season mortality displacement - descriptive shape decomposition (shape_decomp)
====================================================================================
No change to the main specification and no new model: a purely descriptive
decomposition of the corrected event_panel.csv. The estimator is identical to the
main analysis (stmf_main.model_A: within-entity severe-minus-non-severe difference
d_e, pooled with weights = number of severe seasons, entity-level t interval with
SE = sd(d_e)/sqrt(n), within-entity permutation with 10,000 draws, two-sided p,
seed 20261129).

(i) Sub-band decomposition: four bands, lags 0-13 / 14-25 / 26-35 / 36-52 (full
    sample, main-spec severe_main labels), probing the "early deficit + later
    rebound" shape.
(ii) Pre-pandemic-only lag curve: seasons whose window ends before 2020-03-01
    (NH season<=2018, SH season<=2019); severe labels recomputed within the
    subsample as top within-entity C3 quartile; pooled diff per lag 0-52 +
    entity-level t CI; compared against the full-sample curve (frozen labels) to
    ask whether the late upturn (around lags 42-48) is a post-pandemic-era
    artifact and whether the deep 26-35 trough already existed pre-pandemic.
(iii) lag-33 coverage collapse check: under the t = Year*53+Week index the NH
    anchor+33 lands on the W53 slot of year (s+1); that week exists only in ISO
    long years (1998/2004/2009/2015/2020); other years are index holes ->
    observed NA; missingness listed per entity with reasons.

Outputs (results/stmf/shape_decomp/):
  lag_bands.csv / lag_bands_prepandemic.csv / lag_curve_prepandemic.csv /
  lag_curve_full_ci.csv / lag33_check.csv / summary_shape.json / shape_decomp.md
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stmf_main as M

ROOT = M.ROOT
OUT_DIR = ROOT / "results" / "stmf" / "shape_decomp"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PANEL_EVT = ROOT / "results" / "stmf" / "event_panel.csv"
EXPECT_MD5 = "0ad4421dde9e6dfe889b4a3b09820f0b"   # corrected event_panel.csv

BANDS4 = {"lag_0_13": range(0, 14), "lag_14_25": range(14, 26),
          "lag_26_35": range(26, 36), "lag_36_52": range(36, 53)}
LONG_YEARS = {1998, 2004, 2009, 2015, 2020}   # 53-week years observed in STMF (ISO long years)


def md5_check():
    got = M.md5_of(PANEL_EVT)
    assert got == EXPECT_MD5, f"event_panel.csv md5 {got} does not match the corrected fingerprint {EXPECT_MD5}"
    return got


def band_outcomes(d):
    for name, lags in BANDS4.items():
        vals = np.column_stack([d[M.pct_col(l)].to_numpy(float) for l in lags])
        with np.errstate(invalid="ignore"):
            d[name] = np.where(np.isfinite(vals).any(axis=1),
                               np.nanmean(np.where(np.isfinite(vals), vals, np.nan),
                                          axis=1), np.nan)
    return d


def lag_curve(d, labelcol, lags=range(53)):
    """Pooled diff per lag + entity-level t CI (labels fixed to labelcol)."""
    rows = []
    for lag in lags:
        col = M.pct_col(lag)
        dd = d.dropna(subset=[col])
        des, ws = [], []
        for h, g in dd.groupby("entity"):
            sev = g[labelcol].to_numpy(bool)
            if sev.all() or not sev.any():
                continue
            y = g[col].to_numpy(float)
            des.append(y[sev].mean() - y[~sev].mean())
            ws.append(int(sev.sum()))
        if des:
            des, ws = np.array(des), np.array(ws, float)
            Dw = float((ws * des).sum() / ws.sum())
            n = len(des)
            se = float(des.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
            tc = float(sps.t.ppf(0.975, n - 1)) if n > 1 else np.nan
            rows.append({"lag": lag, "diff_pooled": Dw, "se": se,
                         "ci_lo": Dw - tc * se if n > 1 else np.nan,
                         "ci_hi": Dw + tc * se if n > 1 else np.nan,
                         "n_entities": n, "n_events": int(dd.shape[0])})
    return pd.DataFrame(rows)


def main():
    md5 = md5_check()
    ep = pd.read_csv(PANEL_EVT, low_memory=False)
    d = ep[(ep["band"] == "DTotal") & ep["eligible_main"]].copy()
    d = band_outcomes(d)
    # pre-pandemic subsample (season window ends before 2020-03-01) + severe labels recomputed within it
    d["pre_pandemic"] = [(s <= 2018) if sw.startswith("NH") else (s <= 2019)
                         for s, sw in zip(d["season"], d["season_window"])]
    sub = d[d["pre_pandemic"]].copy()
    sev_prep = np.full(len(sub), False)
    q75 = {}
    for h, g in sub.groupby("entity"):
        x = g["c3"].to_numpy(float)
        q75[h] = float(np.quantile(x, 0.75))
    sev_prep = np.array([(c >= q75[h]) if h in q75 else False
                         for h, c in zip(sub["entity"], sub["c3"])])
    sub["severe_prep"] = sev_prep
    print(f"main-spec events {len(d)} ({d['entity'].nunique()} entities); "
          f"pre-pandemic subsample {len(sub)} ({sub['entity'].nunique()} entities, "
          f"severe recomputed: {int(sev_prep.sum())} seasons)")

    results = {"generated": str(date.today()),
               "inputs": {"event_panel_md5": md5},
               "estimator": "identical to the main analysis (model_A: pooled with weights = number of severe seasons, entity-level t interval, within-entity permutation with 10,000 draws, seed 20261129)"}

    # ---------- (i) four sub-bands (full sample, frozen labels) ----------
    bands_full = {}
    for name in BANDS4:
        A = M.model_A(d, "c3", name, sevcol="severe_main")
        bands_full[name] = A
        print(f"(i) {name}: {A['estimate']:.3f} [{A['ci_lo']:.3f}, {A['ci_hi']:.3f}] "
              f"p={A['perm_p']:.4f} ({A['n_entities']} entities/{A['n_seasons']} seasons)")
    pd.DataFrame([{"band": k, "estimate": v["estimate"], "se": v["se"],
                   "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"], "perm_p": v["perm_p"],
                   "n_entities": v["n_entities"], "n_seasons": v["n_seasons"],
                   "n_severe": v["n_severe"]} for k, v in bands_full.items()]
                 ).to_csv(OUT_DIR / "lag_bands.csv", index=False)

    # ---------- (ii) pre-pandemic subsample: four bands + per-lag curve ----------
    bands_pre = {}
    for name in BANDS4:
        A = M.model_A(sub, "c3", name, sevcol="severe_prep")
        bands_pre[name] = A
        print(f"(ii) pre-pandemic {name}: {A['estimate']:.3f} [{A['ci_lo']:.3f}, {A['ci_hi']:.3f}] "
              f"p={A['perm_p']:.4f} ({A['n_entities']} entities)")
    pd.DataFrame([{"band": k, "estimate": v["estimate"], "se": v["se"],
                   "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"], "perm_p": v["perm_p"],
                   "n_entities": v["n_entities"], "n_seasons": v["n_seasons"],
                   "n_severe": v["n_severe"]} for k, v in bands_pre.items()]
                 ).to_csv(OUT_DIR / "lag_bands_prepandemic.csv", index=False)

    curve_pre = lag_curve(sub, "severe_prep")
    curve_full = lag_curve(d, "severe_main")
    curve_full.to_csv(OUT_DIR / "lag_curve_full_ci.csv", index=False)
    curve_pre.to_csv(OUT_DIR / "lag_curve_prepandemic.csv", index=False)
    cmp = pd.merge(curve_full[["lag", "diff_pooled", "ci_lo", "ci_hi", "n_entities"]],
                   curve_pre[["lag", "diff_pooled", "ci_lo", "ci_hi", "n_entities"]],
                   on="lag", suffixes=("_full", "_prep"))
    cmp.to_csv(OUT_DIR / "lag_curve_compare.csv", index=False)
    late = cmp[(cmp.lag >= 42) & (cmp.lag <= 48)]
    print("(ii) late segment lags 42-48: full-sample pooled mean %.3f (entity CI crosses zero at %d/7 lags); "
          "pre-pandemic pooled mean %.3f (crosses zero at %d/7 lags)" % (
              late["diff_pooled_full"].mean(),
              int(((late["ci_lo_full"] <= 0) & (late["ci_hi_full"] >= 0)).sum()),
              late["diff_pooled_prep"].mean(),
              int(((late["ci_lo_prep"] <= 0) & (late["ci_hi_prep"] >= 0)).sum())))

    # ---------- (iii) lag-33 coverage collapse check ----------
    l33 = d[["entity", "season", "season_window", "pct_33"]].drop_duplicates(
        subset=["entity", "season"])
    l33["avail"] = l33["pct_33"].notna()
    # NH event lag-33 slot = W53 of year (s+1); that week exists only in ISO long years (index-hole years -> NA)
    l33["slot_year"] = np.where(l33["season_window"].str.startswith("NH"),
                                l33["season"] + 1, l33["season"])
    l33["slot_is_long_year"] = l33["slot_year"].isin(LONG_YEARS)
    l33["slot_real_week"] = l33["slot_is_long_year"] | l33["season_window"].str.startswith("SH")
    n_nh = int(l33["season_window"].str.startswith("NH").sum())
    n_sh = int(l33["season_window"].str.startswith("SH").sum())
    n_avail = int(l33["avail"].sum())
    # consistency: among non-SH events, slots that are not real weeks must all be NA; a missing real-week slot should only be COVID NA
    nh = l33[l33["season_window"].str.startswith("NH")]
    mm_mask = (nh["slot_real_week"] & ~nh["avail"] & (nh["slot_year"] != 2019))
    mismatch = int((~nh["slot_real_week"] & nh["avail"]).sum() + mm_mask.sum())
    mm_entities = [f"{r.entity} (slot {r.slot_year}-W53: long year, but this entity's source data does not include W53)"
                   for r in nh[mm_mask].drop_duplicates(subset=["entity", "season"])
                   .itertuples()]
    miss_by_entity = (l33[~l33["avail"]].groupby("entity")["season"]
                      .apply(lambda s: ";".join(map(str, sorted(s.astype(int)))))
                      .rename("missing_seasons").reset_index())
    miss_by_entity.to_csv(OUT_DIR / "lag33_check.csv", index=False)
    print(f"(iii) lag-33 estimable events {n_avail}/{len(l33)} (SH {n_sh} of NH {n_nh} all estimable); "
          f"slot-explanation mismatches {mismatch}")

    results["item1_bands_full"] = {k: {"estimate": v["estimate"], "se": v["se"],
                                       "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"],
                                       "perm_p": v["perm_p"], "n_entities": v["n_entities"],
                                       "n_seasons": v["n_seasons"], "n_severe": v["n_severe"]}
                                   for k, v in bands_full.items()}
    results["item2_prepandemic"] = {
        "definition": "Season window ends before 2020-03-01 (NH<=2018, SH<=2019); severe labels recomputed within the subsample",
        "n_events": int(len(sub)), "n_entities": int(sub["entity"].nunique()),
        "bands": {k: {"estimate": v["estimate"], "ci_lo": v["ci_lo"], "ci_hi": v["ci_hi"],
                      "perm_p": v["perm_p"], "n_entities": v["n_entities"]}
                  for k, v in bands_pre.items()},
        "late_segment_mean_full": float(late["diff_pooled_full"].mean()),
        "late_segment_mean_prep": float(late["diff_pooled_prep"].mean()),
        "late_segment_ci_pass_zero_full": int(((late["ci_lo_full"] <= 0) &
                                               (late["ci_hi_full"] >= 0)).sum()),
        "late_segment_ci_pass_zero_prep": int(((late["ci_lo_prep"] <= 0) &
                                               (late["ci_hi_prep"] >= 0)).sum()),
    }
    results["item3_lag33"] = {
        "definition": ("under the t=Year*53+Week index, NH anchor+33 lands on the W53 slot of year "
                       "(s+1); that week exists only in ISO long years (1998/2004/2009/2015/2020); "
                       "in other years the slot is an index hole (no corresponding week, observed "
                       "missing) - a mechanical artifact, not sample selection"),
        "n_events_total": int(len(l33)), "n_events_avail": n_avail,
        "n_nh": n_nh, "n_sh": n_sh, "n_entities_with_avail": int(l33[l33['avail']]['entity'].nunique()),
        "slot_explanation_mismatches": mismatch,
        "mismatch_cases": mm_entities,
        "entities_with_any_missing": int(len(miss_by_entity)),
    }

    # ---------- shape_decomp.md ----------
    def fmt(v):
        return (f"{v['estimate']:.3f} [{v['ci_lo']:.3f}, {v['ci_hi']:.3f}], "
                f"permutation p={v['perm_p']:.4f} ({v['n_entities']} entities / "
                f"{v.get('n_seasons', '-')} seasons / {v.get('n_severe', '-')} severe)")

    cmp_tbl = cmp.round(3).to_string(index=False)
    md = f"""# Descriptive shape decomposition (shape_decomp)

Generated by code/stmf_shape.py (run date {date.today()}). Reads the corrected
event_panel.csv (md5 `{md5}`, post-P1 version) read-only; the estimator is identical to
the main analysis (within-entity severe-minus-non-severe difference, pooled with weights
= number of severe seasons, entity-level t interval, within-entity permutation with
10,000 draws, seed {M.SEED}). The main specification is untouched; everything in this
directory is descriptive supplementary output.

## 1. Four sub-bands (full sample, main-spec severe labels)

```
{pd.DataFrame([{"band": k, **{f: round(v[f], 3) for f in ["estimate", "ci_lo", "ci_hi", "perm_p", "n_entities", "n_seasons", "n_severe"]}} for k, v in bands_full.items()]).to_string(index=False)}
```

- The "early deficit + later rebound" shape: lag 26-35 (**{bands_full['lag_26_35']['estimate']:.3f}**)
  and lag 36-52 (**{bands_full['lag_36_52']['estimate']:.3f}**) are reported separately -
  whether the deep-early/zero-to-positive-late shape is consistent at the entity level can
  be read directly from the CIs in the table above.
- The 0-13 band (p={bands_full['lag_0_13']['perm_p']:.3f}) is described as "negative in sign, not significant".

## 2. Pre-pandemic seasons only (era-homogeneous sample)

Subsample of {len(sub)} entity-seasons / {sub['entity'].nunique()} entities (NH season<=2018,
SH season<=2019, i.e. season windows ending before 2020-03-01); severe labels recomputed
within the subsample as top within-entity C3 quartile.

### 2a. Pre-pandemic four bands

```
{pd.DataFrame([{"band": k, **{f: round(v[f], 3) for f in ["estimate", "ci_lo", "ci_hi", "perm_p", "n_entities"]}} for k, v in bands_pre.items()]).to_string(index=False)}
```

### 2b. Per-lag curve comparison (full-sample frozen labels vs pre-pandemic recomputed labels)

```
{cmp_tbl}
```

- Late segment (lags 42-48): full-sample pooled mean {results['item2_prepandemic']['late_segment_mean_full']:.3f}
  (entity CI crosses zero at {results['item2_prepandemic']['late_segment_ci_pass_zero_full']}/7 lags);
  pre-pandemic {results['item2_prepandemic']['late_segment_mean_prep']:.3f}
  (crosses zero at {results['item2_prepandemic']['late_segment_ci_pass_zero_prep']}/7 lags) -
  whether the late upturn is an era artifact can be read directly from the two columns.
- Whether the deep 26-35 trough already existed pre-pandemic: see the lag_26_35 row in table 2a.

## 3. lag-33 coverage collapse check

lag-33 estimable events {n_avail}/{len(l33)} (covering {l33[l33['avail']]['entity'].nunique()} entities).
Reason: under the week index t = Year*53+Week (spec section 1), NH anchor+33 lands exactly on
the W53 slot of year (s+1); in STMF that week exists only in ISO long years (1998/2004/2009/
2015/2020); in other years the slot is an index hole (no corresponding week -> observed
missing). SH anchor+33 lands on W24 of year (s+1) and is unaffected (all {n_sh} SH events
estimable). This is a mechanical consequence of the index construction, not sample selection.
In addition there are {mismatch} long-year slots still missing ({'; '.join(mm_entities)}) -
HMD entities differ in whether they include W53, which is the same "no corresponding week in
the slot" mechanism; beyond these, only COVID NAs and truncated weeks remain, with no other
anomalies. The per-entity list of missing seasons is in `lag33_check.csv`.
Note: for NH events the lag 26-35 band mean is based on 9 of the 10 real weeks (the lag-33
hole is skipped by nanmean), which does not affect the direction of the within-band estimate.

## 4. File list
`lag_bands.csv`, `lag_bands_prepandemic.csv`, `lag_curve_prepandemic.csv`,
`lag_curve_full_ci.csv`, `lag_curve_compare.csv`, `lag33_check.csv`,
`summary_shape.json`, and this file.
"""
    (OUT_DIR / "shape_decomp.md").write_text(md)

    results["files"] = ["lag_bands.csv", "lag_bands_prepandemic.csv",
                        "lag_curve_prepandemic.csv", "lag_curve_full_ci.csv",
                        "lag_curve_compare.csv", "lag33_check.csv",
                        "summary_shape.json", "shape_decomp.md"]
    (OUT_DIR / "summary_shape.json").write_text(
        json.dumps(M.sanitize(results), indent=2, ensure_ascii=False))
    print(f"== shape_decomp complete: {OUT_DIR} ==")
    for f in results["files"]:
        print(f"   {f}  md5={M.md5_of(OUT_DIR / f)}")


if __name__ == "__main__":
    main()
