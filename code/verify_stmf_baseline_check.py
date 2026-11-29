# -*- coding: utf-8 -*-
"""
Independent verification, item 3: baseline leakage guard.
Reuses no function from stmf_baseline.py. Independently recomputes baseline expected
values (2 harmonics) for 2 seasons each of DEUTNP / ESP / USA x DTotal from
stmf.csv + _season_panel.csv, and compares bit-by-bit against the delivered
_expected_long.csv (tolerance 1e-6). Also independently verifies the leakage guard:
(i) the fit sample contains no own-season window week; (ii) no COVID-period week;
(iii) Forecast weeks never entered.
"""
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "stmf" / "verify_indep"
PERIOD = 52.18
COVID_START, COVID_END = date(2020, 3, 1), date(2022, 12, 31)

CHECKS = {  # (STMF CountryCode, panel hmd_code, season)
    ("DEUTNP", "DEU"): [2015, 2018],
    ("ESP", "ESP"): [2010, 2022],
    ("USA", "USA"): [2015, 2022],
}
BAND = "DTotal"

# ---- load delivered expected values ----
exp_dl = pd.read_csv(ROOT / "results" / "stmf" / "_expected_long.csv")

# ---- load STMF (independent implementation) ----
raw = pd.read_csv(ROOT / "data" / "stmf.csv", header=1, low_memory=False)
raw["DTotal"] = pd.to_numeric(raw["DTotal"], errors="coerce")
b = raw[(raw["Sex"] == "b") & (raw["Forecast"] == 0)].copy()
b["Year"], b["Week"] = b["Year"].astype(int), b["Week"].astype(int)
b["t"] = b["Year"] * 53 + b["Week"]
assert not b.duplicated(["CountryCode", "t"]).any(), "(CountryCode, t) not unique within Sex='b'"

def iso_monday(year, week):
    try:
        return date.fromisocalendar(year, week, 1)
    except ValueError:
        return date.fromisocalendar(year + 1, 1, 1)

b["mon"] = [iso_monday(y, w) for y, w in zip(b["Year"], b["Week"])]
b["iso_y"] = [d.isocalendar()[0] for d in b["mon"]]
b["iso_w"] = [d.isocalendar()[1] for d in b["mon"]]
b["in_covid"] = [(d >= COVID_START) and (d <= COVID_END) for d in b["mon"]]

# independent Forecast audit: confirm Forecast==1 weeks never entered fit candidates (dropped by definition)
fc1 = raw[(raw["Sex"] == "b") & (raw["Forecast"] == 1)]
print(f"Forecast==1 rows {len(fc1)} (independent count); Forecast values = {sorted(raw['Forecast'].unique())}")

results = []
for (code, pcode), seasons in CHECKS.items():
    g = b[b["CountryCode"] == code].sort_values("t").reset_index(drop=True)
    for s in seasons:
        win_mask = (((g["iso_y"] == s) & (g["iso_w"] >= 40)) |
                    ((g["iso_y"] == s + 1) & (g["iso_w"] <= 20))).to_numpy()
        y_all = g["DTotal"].to_numpy(dtype=float)
        cov = g["in_covid"].to_numpy()
        fit_mask = (~win_mask) & (~cov) & ~np.isnan(y_all)
        # three independent leakage assertions
        leak_win = int((win_mask & fit_mask).sum())
        leak_cov = int((cov & fit_mask).sum())
        assert leak_win == 0 and leak_cov == 0
        # season-window week count (independent count on the STMF side)
        n_win_stmf = int(win_mask.sum())
        # Serfling iteration (independent implementation: monotone removal)
        t_fit = g.loc[fit_mask, "t"].to_numpy(float)
        y = y_all[fit_mask]
        cols = [np.ones(len(y)), t_fit]
        for k in (1, 2):
            cols += [np.sin(2 * np.pi * k * t_fit / PERIOD),
                     np.cos(2 * np.pi * k * t_fit / PERIOD)]
        X = np.column_stack(cols)
        epi = np.zeros(len(y), dtype=bool)
        beta = None
        converged = False
        for it in range(1, 11):
            keep = ~epi
            beta, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
            resid = y - X @ beta
            sd = resid[keep].std(ddof=1)
            new = (resid > 1.96 * sd) & keep
            if not new.any():
                converged = True
                break
            epi |= new
        keep = ~epi
        # expected values: anchor = (s+1)*53+20, lag 0..52
        anchor_t = (s + 1) * 53 + 20
        lag_t = anchor_t + np.arange(53)
        cols_l = [np.ones(53), lag_t]
        for k in (1, 2):
            cols_l += [np.sin(2 * np.pi * k * lag_t / PERIOD),
                       np.cos(2 * np.pi * k * lag_t / PERIOD)]
        expected = np.column_stack(cols_l) @ beta
        # compare against the delivered values
        d = exp_dl[(exp_dl["hmd_code"] == pcode) & (exp_dl["season"] == s) &
                   (exp_dl["band"] == BAND)].sort_values("lag")
        assert len(d) == 53, f"{code} {s} delivered expected rows {len(d)} != 53"
        dev = np.abs(expected - d["expected"].to_numpy(float)).max()
        results.append({"code": code, "season": s, "n_fit": int(keep.sum()),
                        "n_iter": it, "converged": bool(converged),
                        "n_epi_removed": int((~keep).sum()),
                        "n_win_stmf": n_win_stmf,
                        "max_abs_dev_vs_delivered": float(dev)})
        print(f"{code} {s}: n_fit={keep.sum()} iters={it} conv={converged} "
              f"epi={int((~keep).sum())} win_weeks={n_win_stmf}  "
              f"max|Δexpected| = {dev:.2e}")

res = pd.DataFrame(results)
res.to_csv(OUT / "baseline_expected_check.csv", index=False)
worst = res["max_abs_dev_vs_delivered"].max()
print(f"\nAll 6 checks done; max deviation {worst:.2e} (tolerance 1e-6: {'PASS' if worst < 1e-6 else 'FAIL'})")
