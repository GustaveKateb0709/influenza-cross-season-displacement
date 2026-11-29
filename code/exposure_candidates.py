# -*- coding: utf-8 -*-
"""
Three candidate severity-exposure measures for "severe influenza seasons" (C1/C2/C3)
====================================================================================
Season definition: northern hemisphere = ISO W40 of the year through ISO W20 of the next
year; southern-hemisphere entities (Chile/New Zealand) = W18-W44 of the same year.
If a week belonged to two season windows it would be assigned by the peak week of each
window (NH and SH windows do not overlap in this data; the rule is kept for generality).

FluNet within-country-week dedupe rule (observed: at most 3 rows per country-week,
ORIGIN_SOURCE = SENTINEL/NONSENTINEL/NOTDEFINED):
  1. If any row of the country-week has PSOURCE_SUBTYPE_INF == 1 (the WHO-flagged stream
     usable for subtype/positivity-rate calculations): use only those rows; among them, if
     NOTDEFINED rows exist (87 country-weeks where a NOTDEFINED row coexists with the other
     streams - suspected aggregate rows, kept to avoid double counting) -> use only the
     NOTDEFINED row; otherwise sum SENTINEL + NONSENTINEL rows (complementary streams,
     country-week totals).
  2. If the week has no PSOURCE==1 rows at all (the dominant situation before 2013, and all
     single-row NOTDEFINED): use all rows of that week (the PSOURCE flag only became
     routinely reported around 2013, so filtering on it would discard all pre-2013 data);
     defensive handling: drop exact duplicates first, use the NOTDEFINED row if present,
     otherwise sum.

Three candidates (one value per entity-season):
  C1 = seasonal total of A(H3N2) positive specimens (AH3 summed over the deduped weeks;
      missing weeks count as 0, with the missing share recorded)
  C2 = seasonal mean of the A(H3N2) positivity rate (mean over weeks of AH3/SPEC_PROCESSED_NB;
      the season-aggregate rate sum(AH3)/sum(SPEC) is included as a reference column)
  C3 = Goldstein-type subtype-specific activity index (adapted):
       original formula (Goldstein 2012 Epidemiology 23(6):829-38, 10.1097/EDE.0b013e31826c2dda):
         weekly subtype incidence proxy = ILI consultation rate x subtype positivity
         proportion (population-weighted);
       Nielsen 2018 FluMOMO (10.1111/irv.12564) uses and recommends the same index.
       FluNet has no ILI/ARI field (ILI_ACTIVITY is a graded label only), so the original
       formula cannot be constructed.
       Adapted implementation: C3 = seasonal sum of AH3 positives / that year's total
       population x 100,000 (positives per 100,000, seasonal total).
       Equivalent assumption chain: the sampling share of sentinel/all-stream testing within
       ILI consultations is roughly stable within a country across years, and the tested
       population approximates the national population (in Goldstein's original, ILI% x
       positive% approximates "positives / total population" when the sampling share is
       constant; see his Methods discussion of proxy linearity).
       Population source: World Bank SP.POP.TOTL (api.worldbank.org, retrieved 2026-11-28);
       the three UK entities share GBR population (their population series track each other
       closely, so within-entity rankings are unaffected).

Inclusion rule (entity-season validity): at least 15 weeks with SPEC_PROCESSED_NB>0 inside
the window AND AH3 missing-week share <= 0.5.
COVID-disrupted seasons (2019/20, 2020/21, 2021/22) carry a covid_season flag: excluded from
the main analysis, admissible in sensitivity analyses.
Incomplete seasons (window end later than the last FluNet week in the archive, 2026-W48) are
flagged incomplete and excluded from severity rankings.

Outputs: results/exposure/
  c1_ah3_positive.csv / c2_ah3_positivity.csv / c3_goldstein_pc.csv  (one per candidate)
  population_wb.csv (population cache)
"""
import json
import math
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- paths ----------
import sys
ROOT = Path(__file__).resolve().parent.parent
FLUNET_CSV = ROOT / "data" / "flunet_raw.csv"
STMF_HTML = ROOT / "data" / "stmf_page.html"   # archived HMD STMF "Data Availability" page
OUT_DIR = ROOT / "results" / "exposure"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------- HMD STMF 38 entities: name -> HMD code / FluNet country names ----------
# (entity list and week coverage parsed from the Data Availability table of the archived
#  stmf_page.html; name mapping fixed manually; the 4 UK entities appear as separate
#  FluNet rows.)
ENTITY_MAP = {
    "Australia":         ("AUS", ["Australia"]),
    "Austria":           ("AUT", ["Austria"]),
    "Belgium":           ("BEL", ["Belgium"]),
    "Bulgaria":          ("BGR", ["Bulgaria"]),
    "Canada":            ("CAN", ["Canada"]),
    "Switzerland":       ("CHE", ["Switzerland"]),
    "Chile":             ("CHL", ["Chile"]),
    "Czech Republic":    ("CZE", ["Czechia"]),
    "Germany":           ("DEU", ["Germany"]),
    "Denmark":           ("DNK", ["Denmark"]),
    "Spain":             ("ESP", ["Spain"]),
    "Estonia":           ("EST", ["Estonia"]),
    "Finland":           ("FIN", ["Finland"]),
    "France":            ("FRA", ["France"]),
    "England and Wales": ("GBRTENW", ["United Kingdom, England", "United Kingdom, Wales"]),
    "Northern Ireland":  ("GBRTENI", ["United Kingdom, Northern Ireland"]),
    "Scotland":          ("GBRTSCO", ["United Kingdom, Scotland"]),
    "Greece":            ("GRC", ["Greece"]),
    "Croatia":           ("HRV", ["Croatia"]),
    "Hungary":           ("HUN", ["Hungary"]),
    "Iceland":           ("ISL", ["Iceland"]),
    "Israel":            ("ISR", ["Israel"]),
    "Italy":             ("ITA", ["Italy"]),
    "S.Korea":           ("KOR", ["Republic of Korea"]),
    "Lithuania":         ("LTU", ["Lithuania"]),
    "Luxembourg":        ("LUX", ["Luxembourg"]),
    "Latvia":            ("LVA", ["Latvia"]),
    "Netherlands":       ("NLD", ["Netherlands (Kingdom of the)"]),
    "Norway":            ("NOR", ["Norway"]),
    "New Zealand":       ("NZL", ["New Zealand"]),
    "Poland":            ("POL", ["Poland"]),
    "Portugal":          ("PRT", ["Portugal"]),
    "Russia":            ("RUS", ["Russian Federation"]),
    "Slovakia":          ("SVK", ["Slovakia"]),
    "Slovenia":          ("SVN", ["Slovenia"]),
    "Sweden":            ("SWE", ["Sweden"]),
    "Taiwan":            ("TWN", []),          # no FluNet data for Taiwan -> complete gap
    "USA":               ("USA", ["United States of America"]),
}
WB_ISO3 = {  # ISO3 codes for World Bank population lookups (the three UK entities share GBR; Taiwan is not in the WB and stays a gap)
    "AUS": "AUS", "AUT": "AUT", "BEL": "BEL", "BGR": "BGR", "CAN": "CAN", "CHE": "CHE",
    "CHL": "CHL", "CZE": "CZE", "DEU": "DEU", "DNK": "DNK", "ESP": "ESP", "EST": "EST",
    "FIN": "FIN", "FRA": "FRA", "GBRTENW": "GBR", "GBRTENI": "GBR", "GBRTSCO": "GBR",
    "GRC": "GRC", "HRV": "HRV", "HUN": "HUN", "ISL": "ISL", "ISR": "ISR", "ITA": "ITA",
    "KOR": "KOR", "LTU": "LTU", "LUX": "LUX", "LVA": "LVA", "NLD": "NLD", "NOR": "NOR",
    "NZL": "NZL", "POL": "POL", "PRT": "PRT", "RUS": "RUS", "SVK": "SVK", "SVN": "SVN",
    "SWE": "SWE", "TWN": None, "USA": "USA",
}
SOUTHERN = {"CHL", "NZL"}          # southern-hemisphere entities
COVID_SEASONS = {2019, 2020, 2021} # 2019/20, 2020/21, 2021/22 (NH convention)

MIN_WEEKS_SPEC = 15                # minimum weeks with valid testing inside the window
MAX_AH3_MISSING = 0.5              # maximum AH3 missing-week share
LAST_FLUNET_YEAR, LAST_FLUNET_WEEK = 2026, 48   # last observed week in the archive (for the incomplete-season flag)


def parse_stmf_entities():
    """Extract the 38 entities and their week coverage from the archived page."""
    html = Path(STMF_HTML).read_text()
    table = re.findall(r"<table.*?</table>", html, re.S)[0]
    rows = re.findall(r"<tr.*?</tr>", table, re.S)
    ent = {}
    for r in rows[1:]:
        cells = [re.sub(r"<[^>]+>", "", c).strip()
                 for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
        if len(cells) >= 3 and cells[0] in ENTITY_MAP:
            m = re.match(r"(\d+)\.(\d{4})", cells[1])
            ent[cells[0]] = {"hmd_code": ENTITY_MAP[cells[0]][0],
                             "first_week": cells[1], "last_week": cells[2]}
    assert len(ent) == 38, f"parsed STMF entities {len(ent)} != 38"
    return ent


def load_population():
    """World Bank SP.POP.TOTL, cached in the output directory (reused when present)."""
    cache = OUT_DIR / "population_wb.csv"
    if cache.exists() and cache.stat().st_size > 1000:
        df = pd.read_csv(cache)
        return df.set_index(["iso3", "year"])["population"].to_dict()
    need = sorted({v for v in WB_ISO3.values() if v})
    recs = []
    for iso3 in need:
        url = (f"https://api.worldbank.org/v2/country/{iso3}/indicator/SP.POP.TOTL"
               f"?format=json&per_page=100&date=1990:2026")
        with urllib.request.urlopen(url, timeout=60) as r:
            data = json.loads(r.read().decode())
        for row in data[1] or []:
            if row["value"] is not None:
                recs.append({"iso3": iso3, "year": int(row["date"]),
                             "population": float(row["value"])})
        print(f"  WB population: {iso3} done ({len(recs)} records so far)")
    df = pd.DataFrame(recs).drop_duplicates(["iso3", "year"])
    df.attrs["complete"] = True
    df.to_csv(cache, index=False)
    return df.set_index(["iso3", "year"])["population"].to_dict()


def dedupe_weekly(df):
    """Collapse multi-row country-weeks into one row per the FluNet dedupe rule (vectorized)."""
    val_cols = ["COUNTRY_AREA_TERRITORY", "ISO_YEAR", "ISO_WEEK", "ORIGIN_SOURCE",
                "SPEC_PROCESSED_NB", "AH3", "INF_ALL"]
    d = df.drop_duplicates(val_cols).copy()               # drop exact duplicate rows (84 cases of same-week double SENTINEL etc.)
    key = ["COUNTRY_AREA_TERRITORY", "ISO_YEAR", "ISO_WEEK"]
    d["_flag"] = d["PSOURCE_SUBTYPE_INF"] == 1
    d["_nd"] = d["ORIGIN_SOURCE"] == "NOTDEFINED"
    g = d.groupby(key)
    has_flag = g["_flag"].transform("any")                # does the week contain WHO-flagged rows?
    has_nd_flag = d.groupby(key)["_nd"].transform("any") & has_flag
    has_nd = g["_nd"].transform("any")
    # row selection for the week:
    #  flagged -> use flagged rows only; if a NOTDEFINED flagged row exists -> use it only
    #  unflagged (dominant before 2013, usually a single row) -> use all rows; if a NOTDEFINED row exists -> use it only
    sel = (has_flag & (d["_flag"] & (~has_nd_flag | d["_nd"]))) | (~has_flag & (~has_nd | d["_nd"]))
    d = d[sel]
    agg = d.groupby(key).agg(
        spec=("SPEC_PROCESSED_NB", "sum"),
        ah3=("AH3", "sum"),
        inf_all=("INF_ALL", "sum"),
        ah3_missing=("AH3", lambda s: s.isna().all()),
    ).reset_index()
    agg["spec"] = agg["spec"].fillna(0)
    agg["ah3"] = agg["ah3"].fillna(0)
    agg["inf_all"] = agg["inf_all"].fillna(0)
    return agg


def assign_season(year, week, southern):
    """Returns (season_year, season_window); (None, None) if outside all windows."""
    if southern:
        if 18 <= week <= 44:
            return year, "SH_W18-W44"
        return None, None
    if week >= 40:
        return year, "NH_W40-W20"
    if week <= 20:
        return year - 1, "NH_W40-W20"
    return None, None


def main():
    print("== 1. Parsing the 38 STMF entities ==")
    entities = parse_stmf_entities()
    print(f"   entities: {len(entities)}")

    print("== 2. Loading FluNet and deduplicating by country-week ==")
    raw = pd.read_csv(FLUNET_CSV, low_memory=False)
    weekly = dedupe_weekly(raw)
    print(f"   raw rows {len(raw)} -> deduped country-week rows {len(weekly)}")

    print("== 3. World Bank population ==")
    pop = load_population()
    print(f"   population records {len(pop)}")

    print("== 4. Aggregating to seasons per entity ==")
    recs = []
    for ent_name, meta in entities.items():
        code, fnames = ENTITY_MAP[ent_name]
        southern = code in SOUTHERN
        sub = weekly[weekly["COUNTRY_AREA_TERRITORY"].isin(fnames)]
        if not len(fnames) or not len(sub):
            recs.append({"entity": ent_name, "hmd_code": code, "country_flunet": ";".join(fnames),
                         "season": np.nan, "season_window": None, "c1_ah3_positive": np.nan,
                         "c2_ah3_posrate_mean": np.nan, "c2_ah3_posrate_agg": np.nan,
                         "c3_goldstein_pc100k": np.nan, "n_weeks_window": np.nan,
                         "n_weeks_spec": 0, "spec_total": np.nan, "ah3_total": np.nan,
                         "ah3_missing_frac": np.nan, "population": np.nan,
                         "valid": False, "incomplete": False, "covid_season": False,
                         "note": "No FluNet data for this entity"})
            continue
        wk = sub.copy()
        wk["season"], wk["season_window"] = zip(
            *wk.apply(lambda r: assign_season(int(r["ISO_YEAR"]), int(r["ISO_WEEK"]), southern),
                      axis=1))
        wk = wk[wk["season"].notna()]
        wk["season"] = wk["season"].astype(int)
        for s, g in wk.groupby("season"):
            n_weeks_window = 33 if not southern else 27
            nspec = int((g["spec"] > 0).sum())
            miss = float(g.loc[g["spec"] > 0, "ah3_missing"].mean()) if nspec else 1.0
            spec_t, ah3_t = float(g["spec"].sum()), float(g["ah3"].sum())
            rate_w = g.loc[g["spec"] > 0, "ah3"] / g.loc[g["spec"] > 0, "spec"]
            popv = pop.get((WB_ISO3[code], s), np.nan)
            last_year, last_week = (s, 44) if southern else (s + 1, 20)
            incomplete = (last_year > LAST_FLUNET_YEAR) or (
                last_year == LAST_FLUNET_YEAR and last_week > LAST_FLUNET_WEEK)
            recs.append({
                "entity": ent_name, "hmd_code": code, "country_flunet": ";".join(fnames),
                "season": s, "season_window": "SH_W18-W44" if southern else "NH_W40-W20",
                "c1_ah3_positive": ah3_t,
                "c2_ah3_posrate_mean": float(rate_w.mean()) if nspec else np.nan,
                "c2_ah3_posrate_agg": ah3_t / spec_t if spec_t > 0 else np.nan,
                "c3_goldstein_pc100k": ah3_t / popv * 1e5 if popv == popv else np.nan,
                "n_weeks_window": n_weeks_window, "n_weeks_spec": nspec,
                "spec_total": spec_t, "ah3_total": ah3_t, "ah3_missing_frac": miss,
                "population": popv,
                "valid": bool(nspec >= MIN_WEEKS_SPEC and miss <= MAX_AH3_MISSING),
                "incomplete": bool(incomplete),
                "covid_season": bool(s in COVID_SEASONS) if not southern else False,
                "note": "",
            })
    season_df = pd.DataFrame(recs)

    # only complete and valid seasons count as official observations
    season_df["usable"] = season_df["valid"] & (~season_df["incomplete"]) & season_df["c1_ah3_positive"].notna()

    print("== 5. Writing the three candidate CSVs ==")
    base_cols = ["entity", "hmd_code", "country_flunet", "season", "season_window",
                 "n_weeks_window", "n_weeks_spec", "spec_total", "ah3_total",
                 "ah3_missing_frac", "population", "valid", "incomplete",
                 "covid_season", "usable"]
    out1 = season_df[base_cols + ["c1_ah3_positive"]].copy()
    out2 = season_df[base_cols + ["c2_ah3_posrate_mean", "c2_ah3_posrate_agg"]].copy()
    out3 = season_df[base_cols + ["c3_goldstein_pc100k"]].copy()
    out1.to_csv(OUT_DIR / "c1_ah3_positive.csv", index=False)
    out2.to_csv(OUT_DIR / "c2_ah3_positivity.csv", index=False)
    out3.to_csv(OUT_DIR / "c3_goldstein_pc.csv", index=False)

    # intermediate file reused by the comparison script
    season_df.to_csv(OUT_DIR / "_season_panel.csv", index=False)
    print(f"   entity-season records {len(season_df)}; usable {int(season_df['usable'].sum())}")
    print(f"   output directory: {OUT_DIR}")


if __name__ == "__main__":
    main()
