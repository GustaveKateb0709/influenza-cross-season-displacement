# -*- coding: utf-8 -*-
"""
Independent verification, items 4/5: event_panel.csv integrity audit + convention-inheritance audit.
  4a. Row composition: 4,452 = 742 usable seasons x 6 bands; entity count, seasons-per-entity distribution.
  4b. Severe season count 138 (eligible DTotal).
  4c. Lag NA pattern consistency with the COVID-period/truncation rules (lag calendar rebuilt independently to verify NAs).
  4d. pct_dev units and sign: 5 rows recomputed by hand as 100*(observed-expected)/expected.
  5.  Convention inheritance: 50 rows compared against _season_panel.csv
      (season window / C1 / C2 / C3 / usable / covid).
"""
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "stmf" / "verify_indep"
BANDS = ["D0_14", "D15_64", "D65_74", "D75_84", "D85p", "DTotal"]
COVID_START, COVID_END = date(2020, 3, 1), date(2022, 12, 31)

evt = pd.read_csv(ROOT / "results" / "stmf" / "event_panel.csv", low_memory=False)
panel = pd.read_csv(ROOT / "results" / "exposure" / "_season_panel.csv")
panel["season"] = panel["season"].astype("Int64")
panel = panel[panel["season"].notna()].copy()
panel["season"] = panel["season"].astype(int)

print("== 4a. Row composition ==")
print(f"event_panel rows = {len(evt)} (expected 4452: {'OK' if len(evt) == 4452 else 'MISMATCH'})")
n_key = evt.groupby(["hmd_code", "season"]).size()
print(f"entity-season combinations {len(n_key)}; bands-per-combination distribution = {n_key.value_counts().to_dict()}")
print(f"entities = {evt['entity'].nunique()} (expected 37)")
usable = panel[panel["usable"]]
print(f"usable entity-seasons = {len(usable)} (x6 = {len(usable)*6})")
per_ent = evt.groupby("entity")["season"].nunique().sort_values()
print(f"seasons per entity: min {per_ent.min()} / median {per_ent.median():.0f} / max {per_ent.max()}")

print("\n== 4b. severe season count ==")
dt = evt[evt["band"] == "DTotal"]
sev_n = int(dt[dt["eligible_main"]]["severe_main"].sum())
print(f"eligible DTotal events {int(dt['eligible_main'].sum())}; severe seasons {sev_n} (expected 138)")

print("\n== 4c. lag NA pattern consistency (calendar rebuilt independently) ==")
raw = pd.read_csv(ROOT / "data" / "stmf.csv", header=1, low_memory=False)
for c in BANDS:
    raw[c] = pd.to_numeric(raw[c], errors="coerce")
b = raw[(raw["Sex"] == "b") & (raw["Forecast"] == 0)].copy()
b["t"] = b["Year"].astype(int) * 53 + b["Week"].astype(int)
obs_idx = b.set_index(["CountryCode", "t"])["DTotal"]

def iso_monday(year, week):
    try:
        return date.fromisocalendar(int(year), int(week), 1)
    except ValueError:
        return date.fromisocalendar(int(year) + 1, 1, 1)

def t_to_yw(t):
    y, w = int(t) // 53, int(t) % 53
    if w == 0:
        y, w = y - 1, 53
    return y, w

SOUTHERN = {"CHL", "NZL"}
mismatch_na, mismatch_val = 0, 0
n_checked = 0
rng = np.random.default_rng(42)
# audit the NA pattern of all 484 eligible DTotal events + 60 random non-eligible events
dt_el = dt[dt["eligible_main"]]
dt_ne = dt[~dt["eligible_main"]]
sample_ne = dt_ne.sample(min(60, len(dt_ne)), random_state=42)
for _, r in pd.concat([dt_el, sample_ne]).iterrows():
    code = r["hmd_code"]
    s = int(r["season"])
    southern = code in SOUTHERN
    anchor_t = s * 53 + 44 if southern else (s + 1) * 53 + 20
    for lag in range(53):
        t = anchor_t + lag
        y, w = t_to_yw(t)
        mon = iso_monday(y, w)
        covid_week = (mon >= COVID_START) and (mon <= COVID_END)
        key = ({"DEU": "DEUTNP", "FRA": "FRATNP", "GBRTENI": "GBR_NIR",
                "GBRTSCO": "GBR_SCO", "NZL": "NZL_NP"}.get(code, code), t)
        obs_v = obs_idx.get(key, np.nan)
        expected_na = bool(np.isnan(obs_v) or covid_week)
        got = r[f"pct_{lag:02d}"]
        got_na = bool(pd.isna(got))
        n_checked += 1
        if got_na != expected_na:
            mismatch_na += 1
        elif not got_na:
            pass  # value check in 4d
print(f"NA pattern checked on {n_checked} (event, lag) cells; mismatches {mismatch_na}")

print("\n== 4d. pct_dev hand recomputation (5 rows) ==")
exp_dl = pd.read_csv(ROOT / "results" / "stmf" / "_expected_long.csv")
rows_check = []
for _, r in dt_el.drop_duplicates(["hmd_code"]).sample(5, random_state=7).iterrows():
    code_smf = {"DEU": "DEUTNP", "FRA": "FRATNP", "GBRTENI": "GBR_NIR",
                "GBRTSCO": "GBR_SCO", "NZL": "NZL_NP"}.get(r["hmd_code"], r["hmd_code"])
    s = int(r["season"])
    southern = r["hmd_code"] in SOUTHERN
    anchor_t = s * 53 + 44 if southern else (s + 1) * 53 + 20
    lags = [26, 30, 40, 52]
    for lag in lags:
        t = anchor_t + lag
        obs_v = obs_idx.get((code_smf, t), np.nan)
        e_v = exp_dl[(exp_dl["hmd_code"] == r["hmd_code"]) & (exp_dl["season"] == s) &
                     (exp_dl["band"] == "DTotal") & (exp_dl["lag"] == lag)]["expected"].iloc[0]
        y, w = t_to_yw(t)
        mon = iso_monday(y, w)
        if np.isnan(obs_v) or ((mon >= COVID_START) and (mon <= COVID_END)):
            ok = pd.isna(r[f"pct_{lag:02d}"])
            manual = None
        else:
            manual = 100 * (obs_v - e_v) / e_v
            ok = abs(manual - r[f"pct_{lag:02d}"]) < 1e-9
        rows_check.append({"entity": r["entity"], "season": s, "lag": lag,
                           "obs": obs_v, "expected": e_v,
                           "manual_pct": manual, "panel_pct": r[f"pct_{lag:02d}"],
                           "match": bool(ok)})
chk = pd.DataFrame(rows_check)
print(chk.round(6).to_string(index=False))
print(f"hand recomputation matches on {chk['match'].sum()}/{len(chk)}")
chk.to_csv(OUT / "pctdev_handcheck.csv", index=False)

print("\n== 5. Convention inheritance audit (all eligible DTotal rows vs exposure panel) ==")
m = dt_el.merge(
    panel[["hmd_code", "season", "season_window", "c1_ah3_positive",
           "c2_ah3_posrate_mean", "c3_goldstein_pc100k", "covid_season", "usable"]],
    on=["hmd_code", "season"], how="left", suffixes=("", "_p"))
assert (m["season_window"] == m["season_window_p"]).all(), "season window mismatch"
d_c3 = (m["c3"] - m["c3_goldstein_pc100k"]).abs().max()
d_c2 = (m["c2"] - m["c2_ah3_posrate_mean"]).abs().max()
d_c1 = (m["c1"] - m["c1_ah3_positive"]).abs().max()
assert (m["covid_season"] == m["covid_season_p"]).all(), "covid_season mismatch"
assert m["usable"].all(), "non-usable rows entered the panel"
print(f"All eligible DTotal rows compared: season_window identical; c3 max dev={d_c3:.2e}; "
      f"c2 max dev={d_c2:.2e}; c1 max dev={d_c1:.2e}; covid_season identical; usable all True")
# C3 cross-checked against the independent source c3_goldstein_pc.csv
c3src = pd.read_csv(ROOT / "results" / "exposure" / "c3_goldstein_pc.csv")
m2 = dt_el.merge(c3src[["hmd_code", "season", "c3_goldstein_pc100k"]],
                 on=["hmd_code", "season"], how="left", suffixes=("", "_s"))
print(f"vs c3_goldstein_pc.csv: max dev = {(m2['c3'] - m2['c3_goldstein_pc100k']).abs().max():.2e}")

# lag NA vs COVID-season consistency: main-spec eligible seasons should contain no covid_season
print(f"eligible_main rows with covid_season=True = {int((dt_el['covid_season']).sum())} (expected 0)")
print(f"eligible_main rows for southern 2020/2021 seasons = "
      f"{int((dt_el['hmd_code'].isin(['CHL','NZL']) & dt_el['season'].isin([2020,2021])).sum())} (expected 0)")
