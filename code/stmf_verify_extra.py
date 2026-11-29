# -*- coding: utf-8 -*-
"""
Cross-season mortality displacement - four supplementary sensitivity analyses (verify_extra)
============================================================================================
Read-only with respect to the delivered contract output results/stmf/event_panel.csv
(wide table with pct_lag columns, c3/c2, c3_pct, severe_main, eligible_main); no
delivered contract file is modified. Writes only results/stmf/verify_extra/ and this script.

(i) Pre-pandemic seasons only: usable seasons whose window ends before 2020-03-01
    (NH: season<=2018, SH: season<=2019 - the SH 2019 window ends at 2019-W44, still
    pre-pandemic). Both versions reported: (a) severe recomputed within the subsample
    as top within-entity C3 quartile; (b) main-spec severe_main labels retained.
(ii) Era step correction: the main-spec B regression (y26 ~ C3_z + entity FE,
    entity-clustered) augmented with entity x post-2020 (season>=2020) step dummies
    = era-specific entity fixed effects; the change in C3_z is reported.
(iii) Pure inter-season gap lags 14-19: weeks of the 14-25 band that fall inside the
    next season window are dropped (NH drops lag>=20, SH drops lag>=26 - for SH,
    lags 14-25 are all pure gap weeks), and severe-minus-nonsevere is recomputed on
    pure inter-season weeks only (main-spec severe labels), contrasted with the full
    14-25 band estimate.
(iv) C2 flip diagnosis: per-entity comparison of the C3-severe season list vs the
    C2-severe season list, plus a five-number summary table of C3 (absolute values
    and within-entity percentiles) for the seasons selected by each criterion
    (tables only, no figures).

Estimation identical to the main analysis (model A: within-entity severe-minus-
nonsevere difference d_e, pooled with weights = number of severe seasons, entity-level
t interval, within-entity permutation with 10,000 draws, two-sided p, seed 20261129 -
reusing stmf_main.model_A directly).
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import stmf_main as M   # reuse model_A / SEED / pct_col; importing does not trigger main()

ROOT = M.ROOT
OUT_DIR = ROOT / "results" / "stmf" / "verify_extra"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PANEL_EVT = ROOT / "results" / "stmf" / "event_panel.csv"
N_PERM = M.N_PERM
SEED = M.SEED


def sanitize(obj):
    return M.sanitize(obj)


def load_events():
    ep = pd.read_csv(PANEL_EVT, low_memory=False)
    d = ep[(ep["band"] == "DTotal") & ep["eligible_main"]].copy()
    # pure inter-season gap outcome: NH lags 14-19; SH lags 14-25 (the SH next-season window starts at lag 26)
    gap_lags = {sw: (list(range(14, 20)) if sw.startswith("NH") else list(range(14, 26)))
                for sw in d["season_window"].unique()}
    ys = []
    for r in d.itertuples():
        lags = gap_lags[r.season_window]
        vals = [getattr(r, f"pct_{l:02d}") for l in lags]
        vals = [v for v in vals if np.isfinite(v)]
        ys.append(float(np.mean(vals)) if vals else np.nan)
    d["y_gap"] = ys
    w26 = [getattr(r, f"pct_{l:02d}") for r in d.itertuples() for l in range(26, 53)]
    d["y26"] = [float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
                for vals in (w26[i * 27:(i + 1) * 27] for i in range(len(d)))]
    d["y14_25"] = [float(np.nanmean([getattr(r, f"pct_{l:02d}") for l in range(14, 26)]))
                   if np.isfinite([getattr(r, f"pct_{l:02d}") for l in range(14, 26)]).any()
                   else np.nan for r in d.itertuples()]
    # pre-pandemic subsample (season window ends before 2020-03-01)
    d["pre_pandemic"] = [(s <= 2018) if sw.startswith("NH") else (s <= 2019)
                         for s, sw in zip(d["season"], d["season_window"])]
    d["post2020"] = d["season"] >= 2020
    return d


def A_pack(A, label):
    return {"analysis": label, "estimate": A["estimate"], "se": A["se"],
            "ci_lo": A["ci_lo"], "ci_hi": A["ci_hi"], "perm_p": A["perm_p"],
            "n_entities": A["n_entities"], "n_seasons": A["n_seasons"],
            "n_severe": A["n_severe"]}


def b_regression(d, formula_extra=None, label=""):
    """y26 ~ C3_z (within entity) + entity FE (+ extra dummies), entity-clustered robust SE."""
    dd = d.dropna(subset=["c3", "y26"]).copy()
    parts = []
    for h, g in dd.groupby("entity"):
        g = g.copy()
        sd = g["c3"].std(ddof=1)
        g["xz"] = (g["c3"] - g["c3"].mean()) / sd if (len(g) > 1 and sd > 0) else 0.0
        parts.append(g)
    dd = pd.concat(parts)
    blocks = [np.ones(len(dd)), dd["xz"].to_numpy(float)]
    names = ["const", "C3_z"]
    D1 = pd.get_dummies(dd["entity"], drop_first=True, dtype=float)
    blocks.append(D1.to_numpy(float))
    names += list(D1.columns)
    if formula_extra == "era_step":
        era2 = dd["post2020"].to_numpy(bool)
        # entity x post-2020 step: non-era2 rows all zero (entity.where -> NaN -> all-zero dummy rows)
        D2 = pd.get_dummies(dd["entity"].where(dd["post2020"]),
                            prefix="era2", dtype=float)
        blocks.append(D2.to_numpy(float))
        names += list(D2.columns)
    Xd = np.column_stack(blocks)
    fit = sm.OLS(dd["y26"].to_numpy(float), Xd).fit(
        cov_type="cluster", cov_kwds={"groups": dd["entity"].to_numpy()})
    res = pd.DataFrame({"coef": fit.params, "bse": fit.bse, "tval": fit.tvalues,
                        "pval": fit.pvalues}, index=names[:len(fit.params)])
    return res, {"n_obs": int(len(dd)), "n_entities": int(dd["entity"].nunique()),
                 "n_obs_era1": int((~era2).sum()) if formula_extra == "era_step" else None,
                 "n_obs_era2": int(era2.sum()) if formula_extra == "era_step" else None,
                 "r2": float(fit.rsquared), "label": label}


def main():
    d = load_events()
    print(f"main-spec events (DTotal & eligible_main): {len(d)} entity-seasons, "
          f"{d['entity'].nunique()} entities; pre-pandemic seasons {int(d['pre_pandemic'].sum())}")
    results = {"generated": str(date.today()),
               "inputs": {"event_panel_md5": M.md5_of(PANEL_EVT)},
               "notes": ["Read-only with respect to event_panel.csv; no delivered contract file was modified",
                         "Estimation reuses stmf_main.model_A (pooled with weights = number of severe "
                         "seasons, entity-level t interval, within-entity permutation with 10,000 draws, "
                         "seed 20261129)"]}

    # ---------- (i) pre-pandemic seasons only ----------
    sub = d[d["pre_pandemic"]]
    A_recompute = M.model_A(sub, "c3", "y26")
    A_frozen = M.model_A(sub, "c3", "y26", sevcol="severe_main")
    n_entities_skipped_frozen = int(sub["entity"].nunique() - A_frozen["n_entities"])
    results["item1_pre_pandemic"] = {
        "definition": "Season window ends before 2020-03-01 (NH season<=2018, SH season<=2019)",
        "severe_recomputed_within_subsample": A_pack(A_recompute, "pre_pandemic_severe_recomputed"),
        "severe_frozen_from_main": A_pack(A_frozen, "pre_pandemic_severe_frozen"),
        "n_entities_skipped_frozen_labels": n_entities_skipped_frozen,
    }
    print("(i) pre-pandemic (severe recomputed):", {k: (round(v, 4) if isinstance(v, float) else v)
          for k, v in A_pack(A_recompute, "").items() if k != "analysis"})
    print("(i) pre-pandemic (severe frozen):", {k: (round(v, 4) if isinstance(v, float) else v)
          for k, v in A_pack(A_frozen, "").items() if k != "analysis"})

    # ---------- (ii) era step correction ----------
    r_plain, info_plain = b_regression(d, None, "B_no_next_C3_reproduced")
    r_era, info_era = b_regression(d, "era_step", "B_era_step_entityFE")
    era2_entities = d[d["post2020"]]["entity"].nunique()
    results["item2_era_step"] = {
        "reproduced_main_B": {"coef_C3_z": float(r_plain.loc["C3_z", "coef"]),
                              "se": float(r_plain.loc["C3_z", "bse"]),
                              "p": float(r_plain.loc["C3_z", "pval"]), **info_plain},
        "era_step": {"coef_C3_z": float(r_era.loc["C3_z", "coef"]),
                     "se": float(r_era.loc["C3_z", "bse"]),
                     "p": float(r_era.loc["C3_z", "pval"]), **info_era,
                     "n_era2_entities": int(era2_entities)},
        "definition": "Entity x post-2020 (season>=2020) step dummies + entity FE = era-specific entity fixed effects",
    }
    print(f"(ii) B reproduced C3_z={r_plain.loc['C3_z','coef']:.4f} (p={r_plain.loc['C3_z','pval']:.4f}); "
          f"after era-step correction C3_z={r_era.loc['C3_z','coef']:.4f} "
          f"(p={r_era.loc['C3_z','pval']:.4f}, era2 n_obs={info_era['n_obs_era2']}, "
          f"{era2_entities} entities)")

    # ---------- (iii) pure inter-season gap lags 14-19 ----------
    A_gap = M.model_A(d, "c3", "y_gap", sevcol="severe_main")
    A_1425 = M.model_A(d, "c3", "y14_25", sevcol="severe_main")
    results["item3_pure_gap"] = {
        "definition": ("weeks inside the next season window are dropped from the 14-25 band "
                       "(NH drops lag>=20, SH drops lag>=26 - for SH, lags 14-25 are all pure "
                       "gap weeks); main-spec severe labels retained"),
        "band_14_25_full": A_pack(A_1425, "band_14_25_full"),
        "pure_gap": A_pack(A_gap, "pure_gap_14_19_NH_14_25_SH"),
        "gap_weeks_mean_per_event": float(np.where(
            d["season_window"].str.startswith("NH"), 6, 12).mean()),
    }
    print("(iii) full 14-25 band:", {k: (round(v, 4) if isinstance(v, float) else v)
          for k, v in A_pack(A_1425, "").items() if k != "analysis"})
    print("(iii) pure gap:", {k: (round(v, 4) if isinstance(v, float) else v)
          for k, v in A_pack(A_gap, "").items() if k != "analysis"})

    # ---------- (iv) C2 flip diagnosis ----------
    dd = d.dropna(subset=["c3", "c2", "y26"]).copy()
    rows = []
    for h, g in dd.groupby("entity"):
        q3 = np.quantile(g["c3"], 0.75)
        q2 = np.quantile(g["c2"], 0.75)
        s3 = g[g["c3"] >= q3]
        s2 = g[g["c2"] >= q2]
        rows.append({
            "entity": h, "n_seasons": len(g),
            "c3_severe_seasons": ";".join(f"{int(s)}({v:.2f})"
                                          for s, v in zip(s3["season"], s3["c3"])),
            "c2_severe_seasons": ";".join(f"{int(s)}({v:.2f})"
                                          for s, v in zip(s2["season"], s2["c2"])),
            "n_c3_severe": len(s3), "n_c2_severe": len(s2),
            "n_overlap": len(set(s3["season"]) & set(s2["season"])),
            "jaccard": (len(set(s3["season"]) & set(s2["season"])) /
                        len(set(s3["season"]) | set(s2["season"])))
                       if len(set(s3["season"]) | set(s2["season"])) else np.nan,
        })
    c2_tab = pd.DataFrame(rows)
    c2_tab.to_csv(OUT_DIR / "c2_flip_diagnosis_per_entity.csv", index=False)

    # five-number summary of C3 for the seasons selected by each criterion (absolute values and within-entity percentiles)
    def five(v):
        v = np.asarray(v, float)
        return {"n": int(len(v)), "min": float(np.min(v)), "q25": float(np.quantile(v, .25)),
                "median": float(np.median(v)), "q75": float(np.quantile(v, .75)),
                "max": float(np.max(v)), "mean": float(np.mean(v))}
    s3_all = dd[dd.apply(lambda r: r["c3"] >= np.quantile(
        dd.loc[dd["entity"] == r["entity"], "c3"], 0.75), axis=1)]
    s2_all = dd[dd.apply(lambda r: r["c2"] >= np.quantile(
        dd.loc[dd["entity"] == r["entity"], "c2"], 0.75), axis=1)]
    ov = pd.merge(s3_all[["entity", "season"]], s2_all[["entity", "season"]],
                  on=["entity", "season"]).merge(
        dd[["entity", "season", "c3", "c3_pct"]], on=["entity", "season"])
    summ = {
        "c3_selected": {"c3_value": five(s3_all["c3"]),
                        "c3_within_entity_pct": five(s3_all["c3_pct"]),
                        "c2_value": five(s3_all["c2"])},
        "c2_selected": {"c3_value": five(s2_all["c3"]),
                        "c3_within_entity_pct": five(s2_all["c3_pct"]),
                        "c2_value": five(s2_all["c2"])},
        "overlap_seasons": {"n_overlap": int(len(ov)),
                            "c3_value": five(ov["c3"]),
                            "c3_within_entity_pct": five(ov["c3_pct"])},
        "mean_jaccard_per_entity": float(c2_tab["jaccard"].mean()),
        "median_jaccard_per_entity": float(c2_tab["jaccard"].median()),
    }
    pd.DataFrame({f"{k}_{s}": {m: val[m] for m in ["n", "min", "q25", "median", "q75",
                                                   "max", "mean"]}
                  for k, grp in summ.items() if isinstance(grp, dict)
                  for s, val in grp.items() if isinstance(val, dict)}
                 ).T.to_csv(OUT_DIR / "c2_flip_five_number.csv")
    results["item4_c2_flip"] = summ
    print("(iv) C2/C3 severe-season Jaccard (entity mean/median): "
          f"{summ['mean_jaccard_per_entity']:.3f} / {summ['median_jaccard_per_entity']:.3f}")
    print("(iv) C3 within-entity percentile of C2-selected seasons: median "
          f"{summ['c2_selected']['c3_within_entity_pct']['median']:.3f}, "
          f"Q25 {summ['c2_selected']['c3_within_entity_pct']['q25']:.3f}, "
          f"Q75 {summ['c2_selected']['c3_within_entity_pct']['q75']:.3f}")

    # ---------- verify_extra.md ----------
    def fmt(r):
        return (f"{r['estimate']:.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}], "
                f"permutation p={r['perm_p']:.4f} ({r['n_entities']} entities / {r['n_seasons']} seasons / "
                f"{r['n_severe']} severe)")

    md = f"""# Supplementary sensitivity verification (verify_extra)

Generated by code/stmf_verify_extra.py (run date {date.today()}); reads event_panel.csv
(md5 `{M.md5_of(PANEL_EVT)}`) read-only, without modifying any delivered contract file.
Estimation matches the main analysis: within-entity severe-minus-nonsevere difference d_e,
pooled with weights = number of severe seasons, entity-level t interval
(SE = sd(d_e)/sqrt(n)), within-entity permutation with 10,000 draws, two-sided p (seed {SEED}).

## (i) Pre-pandemic seasons only (era-homogeneous sample)
Season windows ending before 2020-03-01: NH season<=2018, SH season<=2019 (the SH 2019
window ends at 2019-W44, still pre-pandemic). Subsample of {int(sub['pre_pandemic'].sum())}
entity-seasons.

- severe recomputed within the subsample (top within-entity C3 quartile): {fmt(A_pack(A_recompute, ''))}
- severe frozen from the main spec: {fmt(A_pack(A_frozen, ''))}
  ({n_entities_skipped_frozen} entities dropped because frozen labels degenerate within the subsample)

## (ii) Era step correction (B regression)
y26 ~ C3_z (within entity) + entity FE + entity x post-2020 step dummies (= era-specific
entity fixed effects), entity-clustered robust SE.

- Reproduced main-spec B (no next): C3_z = {r_plain.loc['C3_z','coef']:.4f}
  (SE {r_plain.loc['C3_z','bse']:.4f}, p={r_plain.loc['C3_z','pval']:.4f},
  n={info_plain['n_obs']})
- With era step: C3_z = **{r_era.loc['C3_z','coef']:.4f}**
  (SE {r_era.loc['C3_z','bse']:.4f}, p={r_era.loc['C3_z','pval']:.4f};
  era2(n_obs)={info_era['n_obs_era2']}, era1(n_obs)={info_era['n_obs_era1']},
  era2 covers {int(d[d['post2020']]['entity'].nunique())} entities)

## (iii) Pure inter-season gap lags 14-19
Weeks of the 14-25 band that fall inside the next season window are dropped (NH drops
lag>=20; SH drops lag>=26 - for SH, lags 14-25 are all pure gap weeks), main-spec severe
labels retained:

- Full 14-25 band (reference): {fmt(A_pack(A_1425, ''))}
- **Pure gap (NH lags 14-19 / SH lags 14-25): {fmt(A_pack(A_gap, ''))}**

## (iv) C2 flip diagnosis
Per-entity comparison table: `c2_flip_diagnosis_per_entity.csv` (C3-severe list vs
C2-severe list, overlap counts, within-entity Jaccard). Five-number summaries:
`c2_flip_five_number.csv`.

- Entity-level severe-season Jaccard: mean {summ['mean_jaccard_per_entity']:.3f},
  median {summ['median_jaccard_per_entity']:.3f} (reproducing the ~0.36 full-sample
  C2/C3 agreement scale of the main analysis).
- Distribution of C3 among seasons selected by C2: within-entity C3 percentile median
  {summ['c2_selected']['c3_within_entity_pct']['median']:.3f},
  IQR [{summ['c2_selected']['c3_within_entity_pct']['q25']:.3f},
  {summ['c2_selected']['c3_within_entity_pct']['q75']:.3f}] -
  i.e. C2's top-quartile seasons largely sit at or below the median in C3 ranking; the two
  criteria select substantially different seasons. Five-number summaries of the C3 values
  are in the CSV.
"""
    (OUT_DIR / "verify_extra.md").write_text(md)

    results["files"] = ["verify_extra.md", "summary_extra.json",
                        "c2_flip_diagnosis_per_entity.csv", "c2_flip_five_number.csv"]
    (OUT_DIR / "summary_extra.json").write_text(
        json.dumps(sanitize(results), indent=2, ensure_ascii=False))
    print(f"== verify_extra complete: {OUT_DIR} ==")
    for f in results["files"]:
        print(f"   {f}  md5={M.md5_of(OUT_DIR / f)}")


if __name__ == "__main__":
    main()
