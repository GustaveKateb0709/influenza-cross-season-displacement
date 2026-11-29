# -*- coding: utf-8 -*-
"""
Independent verification, P0 issue quantification: eligible_main did not explicitly
exclude covid_season, so 2021/22 seasons leaked into the main sample.
Re-estimates the primary estimate and the three lag bands under the correct spec
section 7 convention (eligible = usable & ~covid_season & DTotal & n_avail_26_52>0,
with severe percentiles recomputed on the corrected set) and quantifies the impact
against the delivered numbers.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "results" / "stmf"
N_PERM = 10_000
SEED = 777

summary = json.loads((MAIN / "summary_numbers.json").read_text())
evt = pd.read_csv(MAIN / "event_panel.csv", low_memory=False)
dt = evt[evt["band"] == "DTotal"].copy()

# which covid seasons leaked in?
cov_in = dt[dt["eligible_main"] & dt["covid_season"]]
print("COVID seasons present in the main sample:")
print(cov_in.groupby(["entity", "season"]).agg(
    n_avail=("n_avail_26_52", "first"), y26=("c3", "first")).to_string())
print(f"\nTotal {len(cov_in)} entity-seasons (DTotal); season distribution = {cov_in['season'].value_counts().to_dict()}")

# corrected specification
dt["eligible_ok"] = dt["eligible_main"] & (~dt["covid_season"])
main_ok = dt[dt["eligible_ok"]].copy()
q75 = main_ok.groupby("hmd_code")["c3"].quantile(0.75)
main_ok["sev"] = [c >= q75[h] for h, c in zip(main_ok["hmd_code"], main_ok["c3"])]
print(f"\nCorrected spec: events {len(main_ok)} (delivered {int(dt['eligible_main'].sum())}); "
      f"severe {int(main_ok['sev'].sum())} (delivered 138)")

# severe label changes (vs delivered labels)
m = main_ok.merge(dt[["hmd_code", "season", "severe_main"]].drop_duplicates(),
                  on=["hmd_code", "season"], how="left",
                  suffixes=("", "_dl"))
flip = int((m["sev"] != m["severe_main_dl"]).sum())
print(f"severe label flips (corrected vs delivered): {flip} seasons")

for name, lo, hi in [("y26", 26, 52), ("y0_13", 0, 13), ("y14_25", 14, 25)]:
    cols = [f"pct_{l:02d}" for l in range(lo, hi + 1)]
    W = main_ok[cols].to_numpy(float)
    n_av = np.isfinite(W).sum(axis=1)
    main_ok[name] = np.where(n_av > 0, np.nanmean(W, axis=1), np.nan)

def model_A(df, ycol):
    des, ws = [], []
    for h, g in df.dropna(subset=[ycol]).groupby("entity"):
        y = g[ycol].to_numpy(float)
        sev = g["sev"].to_numpy(bool)
        if sev.all() or not sev.any() or len(g) < 2:
            continue
        des.append(y[sev].mean() - y[~sev].mean())
        ws.append(int(sev.sum()))
    des, ws = np.array(des), np.array(ws, float)
    D_w = float((ws * des).sum() / ws.sum())
    n = len(des)
    se = float(des.std(ddof=1) / np.sqrt(n))
    tc = float(sps.t.ppf(0.975, n - 1))
    rng = np.random.default_rng(SEED)
    D_perm = np.zeros(N_PERM)
    for y, sev, w in zip([g[ycol].to_numpy(float) for _, g in df.dropna(subset=[ycol]).groupby("entity")],
                         [g["sev"].to_numpy(bool) for _, g in df.dropna(subset=[ycol]).groupby("entity")], ws):
        k, n_s = int(sev.sum()), len(y)
        idx = np.argsort(rng.random((N_PERM, n_s)), axis=1)[:, :k]
        mask = np.zeros((N_PERM, n_s), dtype=bool)
        np.put_along_axis(mask, idx, True, axis=1)
        s_sev = y @ mask.T
        D_perm += w * (s_sev / k - (y.sum() - s_sev) / (n_s - k))
    D_perm /= ws.sum()
    p = float((np.abs(D_perm) >= abs(D_w)).mean())
    return {"D_w": D_w, "se": se, "ci": [D_w - tc * se, D_w + tc * se],
            "p": p, "n_ent": n, "n_sev": int(ws.sum())}

tgt_map = {"y26": ("lag_bands", "lag_26_52", "estimate", "perm_p"),
           "y0_13": ("lag_bands", "lag_0_13", "estimate", "perm_p"),
           "y14_25": ("lag_bands", "lag_14_25", "estimate", "perm_p")}
out = {}
for ycol, (sec, key, ke, kp) in tgt_map.items():
    r = model_A(main_ok, ycol)
    t = summary[sec][key]
    out[ycol] = r
    print(f"\n{ycol}: corrected D_w = {r['D_w']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}] "
          f"p={r['p']:.4f} ({r['n_ent']} entities, {r['n_sev']} severe)")
    print(f"        delivered = {t[ke]:.4f} [{t['ci_lo']:.4f}, {t['ci_hi']:.4f}] "
          f"p={t[kp]:.4f}  dD_w = {r['D_w'] - t[ke]:+.4f}")

(MAIN / "verify_indep" / "covid_excl_correction.json").write_text(
    json.dumps(out, indent=2, ensure_ascii=False))
print("\nWritten: verify_indep/covid_excl_correction.json")
