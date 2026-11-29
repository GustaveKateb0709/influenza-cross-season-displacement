# -*- coding: utf-8 -*-
"""
Cross-season mortality displacement - STMF baseline (spec.md section 2)
=======================================================================
Serfling-type weekly baseline by country (STMF entity) x age band x season:
  deaths ~ linear trend t + annual harmonics sin/cos(2*pi*k*t/52.18), k=1,2
  (the sensitivity variant adds k=1,2,3)
  t = Year*53 + Week (spec section 1: 53-week years enter the regression by index)

Leave-one-season-out (leakage guard, crucial): when computing expected values for
season s, the fit sample excludes:
  (i)   all weeks inside the season-s window (identical to
        results/exposure/_season_panel.csv, inherited verbatim);
  (ii)  COVID-period weeks 2020-03-01..2022-12-31 (by ISO-week Monday date);
  (iii) Forecast==1 weeks (dropped at load); NULL/truncated weeks belong to the US
        arm and do not concern this script;
  (iv)  "epidemic weeks" of other seasons - Serfling iteration: fit -> residuals
        > 1.96 x fit SD mark epidemic weeks -> remove and refit -> iterate to
        stability (<=10 rounds).
The code asserts that the season-s fit sample contains no season-s window week.

STMF week calendar: matches the ISO 8601 week calendar (the 53-week years observed
in the data = ISO long years 1998/2004/2009/2015/2020; quirks: FIN 1992-W53 and
USA 2025-W53 do not exist in ISO and map to W1 of the next year; GBR_NIR 2015 and
USA 2015 lack W1 - recorded in diagnostics).

Outputs (results/stmf/, all reproducible):
  _expected_long.csv      expected deaths per entity x season x band x lag (0..52),
                          2-harmonic and 3-harmonic variants
  _baseline_fitdiag.csv   per-fit diagnostics (n_fit / iterations / epidemic weeks /
                          R2 / fit SD / residual mean)
  _baseline_skipped.csv   fits skipped because the fit sample had <52 weeks
Inputs (read-only):
  data/stmf.csv (header=1), results/exposure/_season_panel.csv
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from datetime import date

# ---------- paths ----------
ROOT = Path(__file__).resolve().parent.parent
STMF_CSV = ROOT / "data" / "stmf.csv"
PANEL_CSV = ROOT / "results" / "exposure" / "_season_panel.csv"
OUT_DIR = ROOT / "results" / "stmf"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- constants ----------
BANDS = ["D0_14", "D15_64", "D65_74", "D75_84", "D85p", "DTotal"]
PERIOD = 52.18          # annual harmonic period (weeks)
N_LAGS = 53             # outcome window, lags 0..52
MIN_FIT_WEEKS = 52      # minimum fit-sample size (season x harmonic combos below it are skipped, logged)
SERFLING_Z = 1.96
SERFLING_MAX_ITER = 10
COVID_START, COVID_END = date(2020, 3, 1), date(2022, 12, 31)

# STMF CountryCode <- exposure-panel hmd_code (the panel uses HMD web codes, the STMF pool file uses pool codes)
CODE_MAP = {"DEU": "DEUTNP", "FRA": "FRATNP", "GBRTENI": "GBR_NIR",
            "GBRTSCO": "GBR_SCO", "NZL": "NZL_NP"}


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iso_monday(year, week):
    """STMF (Year, Week) -> Monday date of that ISO week. Weeks absent from the year (quirk W53) map to W1 of the next year."""
    try:
        return date.fromisocalendar(year, week, 1)
    except ValueError:
        return date.fromisocalendar(year + 1, 1, 1)


def harm_design(t_vals, n_harm):
    """Baseline design matrix: intercept + linear trend + n_harm annual harmonics (period 52.18 weeks)."""
    cols = [np.ones(len(t_vals)), np.asarray(t_vals, dtype=float)]
    for k in range(1, n_harm + 1):
        cols += [np.sin(2 * np.pi * k * np.asarray(t_vals, float) / PERIOD),
                 np.cos(2 * np.pi * k * np.asarray(t_vals, float) / PERIOD)]
    return np.column_stack(cols)


def main():
    print("== 1. Loading exposure panel (season definitions/usable flags inherited verbatim) ==")
    panel = pd.read_csv(PANEL_CSV)
    panel["season"] = panel["season"].astype("Int64")
    panel = panel[panel["season"].notna()].copy()
    panel["season"] = panel["season"].astype(int)
    usable = panel[panel["usable"]].copy()
    ent_panel = usable.groupby("hmd_code").agg(
        entity=("entity", "first"),
        n_usable_seasons=("season", "nunique"),
        has_sh=("season_window", lambda s: bool((s == "SH_W18-W44").any())),
    ).reset_index()
    print(f"   usable entity-seasons {len(usable)}; entities {len(ent_panel)}")
    assert "TWN" not in ent_panel["hmd_code"].values, "Taiwan should have no usable seasons"

    print("== 2. Loading STMF (header=1, Sex='b', Forecast==1 dropped) ==")
    raw = pd.read_csv(STMF_CSV, header=1, low_memory=False)
    for c in BANDS:
        raw[c] = pd.to_numeric(raw[c], errors="coerce")
    b = raw[(raw["Sex"] == "b") & (raw["Forecast"] == 0)].copy()
    b["Year"], b["Week"] = b["Year"].astype(int), b["Week"].astype(int)
    b["t"] = b["Year"] * 53 + b["Week"]
    mon = [iso_monday(y, w) for y, w in zip(b["Year"], b["Week"])]
    b["iso_y"] = [d.isocalendar()[0] for d in mon]
    b["iso_w"] = [d.isocalendar()[1] for d in mon]
    b["in_covid"] = [(d >= COVID_START) and (d <= COVID_END) for d in mon]
    split_stats = {
        "b_rows_total": int((raw["Sex"] == "b").sum()),
        "forecast1_removed": int(((raw["Sex"] == "b") & (raw["Forecast"] == 1)).sum()),
        "split1_rows_kept": int((b["Split"] == 1).sum()),
        "split_sex_values_b": sorted(raw[(raw["Sex"] == "b")]["SplitSex"].unique().tolist()),
    }
    print(f"   Sex='b' rows {split_stats['b_rows_total']} -> {len(b)} after dropping Forecast weeks; "
          f"COVID-period weeks {int(b['in_covid'].sum())}")

    obs = {}
    for code, g in b.groupby("CountryCode"):
        obs[code] = g.sort_values("t")[["t", "iso_y", "iso_w", "in_covid"] + BANDS].reset_index(drop=True)

    print("== 3. Baseline fits per entity x season x band (leave-one-season-out + Serfling iteration) ==")
    exp_rows, fit_rows, skipped = [], [], []
    for _, er in ent_panel.iterrows():
        code = CODE_MAP.get(er["hmd_code"], er["hmd_code"])
        southern = bool(er["has_sh"])
        df = obs[code]
        seas_list = usable.loc[usable["hmd_code"] == er["hmd_code"], "season"].unique()
        for s in sorted(seas_list):
            # current-season window (ISO convention, consistent with FluNet/exposure panel, inherited)
            if southern:
                win_mask = ((df["iso_y"] == s) & (df["iso_w"].between(18, 44))).to_numpy()
            else:
                win_mask = (((df["iso_y"] == s) & (df["iso_w"] >= 40)) |
                            ((df["iso_y"] == s + 1) & (df["iso_w"] <= 20))).to_numpy()
            win_t = set(df.loc[win_mask, "t"].tolist())
            anchor_t = s * 53 + 44 if southern else (s + 1) * 53 + 20
            lag_t = anchor_t + np.arange(N_LAGS)
            for band in BANDS:
                y_all = df[band].to_numpy(dtype=float)
                # fit sample: all valid entity weeks - (i) this season's window - (ii) COVID period;
                # weeks with missing observed values are also unusable
                fit_mask = (~win_mask) & (~df["in_covid"].to_numpy()) & ~np.isnan(y_all)
                assert not (set(df.loc[fit_mask, "t"]) & win_t), \
                    f"leakage assertion failed: {er['hmd_code']} season {s} fit sample contains own window weeks"
                for n_harm in (2, 3):
                    if fit_mask.sum() < MIN_FIT_WEEKS:
                        skipped.append({"hmd_code": er["hmd_code"], "season": s,
                                        "band": band, "n_harm": n_harm,
                                        "n_fit": int(fit_mask.sum())})
                        continue
                    X = harm_design(df.loc[fit_mask, "t"], n_harm)
                    y = y_all[fit_mask]
                    epi_any = np.zeros(len(y), dtype=bool)
                    beta, sd, n_iter = None, np.nan, 0
                    for it in range(1, SERFLING_MAX_ITER + 1):
                        keep = ~epi_any
                        beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
                        resid = y - X @ beta
                        sd = resid[keep].std(ddof=1)
                        epi = resid > SERFLING_Z * sd
                        if not (epi & keep).any() or (epi == epi_any).all():
                            n_iter = it
                            break
                        epi_any |= epi      # monotone accumulation: once flagged, an epidemic week is removed permanently, guaranteeing convergence
                        n_iter = it
                    resid_keep = (y - X @ beta)[keep]
                    ss_res = float(np.sum(resid_keep ** 2))
                    ss_tot = float(np.sum((y[keep] - y[keep].mean()) ** 2))
                    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
                    fit_rows.append({
                        "hmd_code": er["hmd_code"], "season": s, "band": band,
                        "n_harm": n_harm, "n_fit": int(keep.sum()),
                        "n_iter": n_iter, "n_epidemic_removed": int((~keep).sum()),
                        "r2": r2, "resid_sd": float(sd),
                        "resid_mean_keep": float(resid_keep.mean()),
                    })
                    expected = harm_design(lag_t, n_harm) @ beta
                    band_out = band if n_harm == 2 else band + "_3h"
                    for lag, ev in enumerate(expected):
                        exp_rows.append((er["entity"], er["hmd_code"], s, band_out,
                                         lag, float(ev), anchor_t))

    exp = pd.DataFrame(exp_rows, columns=["entity", "hmd_code", "season", "band",
                                          "lag", "expected", "anchor_t"])
    fits = pd.DataFrame(fit_rows)
    exp.to_csv(OUT_DIR / "_expected_long.csv", index=False)
    fits.to_csv(OUT_DIR / "_baseline_fitdiag.csv", index=False)
    pd.DataFrame(skipped).to_csv(OUT_DIR / "_baseline_skipped.csv", index=False)

    print("== 4. Baseline diagnostics summary (2 harmonics) ==")
    g2 = fits[fits.n_harm == 2]
    print(f"   fits {len(fits)}; skipped {len(skipped)} (fit sample <{MIN_FIT_WEEKS} weeks)")
    print(g2.groupby("band").agg(r2_mean=("r2", "mean"), r2_min=("r2", "min"),
                                 r2_max=("r2", "max"),
                                 epi_mean=("n_epidemic_removed", "mean"),
                                 epi_p95=("n_epidemic_removed",
                                          lambda x: float(np.quantile(x, 0.95))))
          .round(3).to_string())
    print(f"   residual mean (kept weeks, OLS with intercept should be ~=0): max|mean| = "
          f"{float(g2['resid_mean_keep'].abs().max()):.2e}")
    print(f"   outputs: _expected_long.csv ({len(exp)} rows), _baseline_fitdiag.csv ({len(fits)} rows)")
    print(f"   stmf.csv md5 = {md5_of(STMF_CSV)}")
    print(f"   Split/SplitSex handling: {split_stats}")


if __name__ == "__main__":
    main()
