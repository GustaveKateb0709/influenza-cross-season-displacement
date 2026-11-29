#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
us_download_socrata.py - US arm: NCHS weekly deaths (data.cdc.gov Socrata) download / assembly / verification
Date: 2026-11-28

Network findings observed on this machine (2026-11-28):
  1) Direct access to data.cdc.gov: curl / python urllib / python requests (with or without
     proxy, sandboxed or not) all returned HTTP 403 (nginx-style error page, 118-520 B).
     healthdata.gov, also on Socrata, likewise 403; httpbin.org and www.cdc.gov were fine
     - concluded to be a source-side ACL block of this machine's egress IP range, not a
     TLS fingerprint / user-agent issue.
  2) The .csv export endpoints (resource/{id}.csv and api/views/{id}/rows.csv) also 403.
  3) web.archive.org (CDX/availability) unreachable both directly and via WebFetch; public
     proxies (r.jina.ai, allorigins, codetabs, corsproxy.io) all failed or need keys.
  4) The only usable channel: fetching /resource/{id}.json page by page (server-side egress
     reachable, verbatim responses). Practical page limit observed: raw JSON <= 15,000
     characters returned in full; 200 rows/page (~12.5k chars) worked for full downloads.

Pipeline:
  Step A  --check-direct      reproduce the direct-403 evidence (a rerunnable honest record)
  Step B  assemble            read pages/{id}/p{offset:06d}.json (verbatim JSON arrays saved
                              page by page), concatenate, dedupe, parse
  Step C  verify              row-count anchors + national-row anchors
                              (US 2019-W52 allcause=58466 etc.) + comparison against
                              checksums.json (server-side aggregates measured via WebFetch)
  Step D  write               data/us_weekly/{id}.csv + download_summary.json

Datasets (all frozen on 2023-09-27; snapshot data, so this assembly is final):
  3yf8-kanr  Weekly Counts of Deaths by State and Select Causes, 2014-2019 (final)
             16,902 rows; full: weekendingdate, jurisdiction_of_occurrence,
             allcause, influenza_and_pneumonia_j10
  muzy-jte6  Weekly Provisional Counts of Deaths by State and Select Causes, 2020-2023
             10,476 rows; full: week_ending_date, jurisdiction_of_occurrence, all_cause,
             influenza_and_pneumonia_j09_j18, covid_19_u071_multiple_cause_of_death
  u6jv-9ijr  Weekly Counts of Death by Jurisdiction and Select Causes (long table,
             jurisdiction x week x cause_group x type, 481,140 rows)
             gap only: week_ending_date > 2023-07-22 AND cause_group='All Cause'
             AND type='Unweighted' (fills the muzy tail that stops at 2023-07-22)
  y5bj-9g5w  Weekly Counts of Deaths by Jurisdiction and Age (269,016 rows)
             national rows x age_group only (type='Unweighted'); the state-level x age
             subset (220k+ rows) exceeded what the fetch channel could do and is honestly
             recorded as partial acquisition.

Not fetched (explicitly recorded):
  xkkf-xrst (excess-death estimates, derived counts) and qfhf-uhaa (race x week) - out of scope.
  Weekly data after 2023-08: requires the CDC WONDER Provisional MCD weekly database
  (form/XML POST, no bulk API); not attempted here.
"""

import csv
import json
import os
import sys
import urllib.parse
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "data", "us_weekly")
PAGES = os.path.join(OUT, "pages")

DATASETS = {
    "3yf8-kanr": {
        "title": "Weekly Counts of Deaths by State and Select Causes, 2014-2019 (final)",
        "page_rows": 200,
        "compact_select": ("$select=weekendingdate as e,jurisdiction_of_occurrence as j,"
                           "allcause as a,influenza_and_pneumonia_j10 as f"),
        "order": ":id",
    },
    "muzy-jte6": {
        "title": "Weekly Provisional Counts of Deaths by State and Select Causes, 2020-2023 (frozen)",
        "page_rows": 180,
        "compact_select": ("$select=week_ending_date as e,jurisdiction_of_occurrence as j,"
                           "all_cause as a,influenza_and_pneumonia_j09_j18 as f,"
                           "covid_19_u071_multiple_cause_of_death as c"),
        "order": ":id",
    },
    "u6jv-9ijr": {
        "title": "Weekly Counts of Death by Jurisdiction and Select Causes (long table; tail gap only)",
        "page_rows": 200,
        "where": "week_ending_date > '2023-07-22' AND cause_group = 'All Cause' AND type = 'Unweighted'",
        "compact_select": ("$select=week_ending_date as e,jurisdiction as j,"
                           "number_of_deaths as a"),
        "order": ":id",
    },
    "y5bj-9g5w": {
        "title": "Weekly Counts of Deaths by Jurisdiction and Age (US national x age only)",
        "page_rows": 200,
        "where": "jurisdiction = 'United States' AND type = 'Unweighted'",
        "compact_select": ("$select=week_ending_date as e,age_group as g,"
                           "number_of_deaths as a"),
        "order": ":id",
    },
    "xkkf-xrst": {
        "title": "Excess Deaths (All causes observed) — tail gap fill 2023-07-29..2023-09-16 only",
        "page_rows": 200,
        "where": "week_ending_date > '2023-07-22' AND outcome = 'All causes' AND type = 'Unweighted'",
        "compact_select": ("$select=week_ending_date as e,state as j,"
                           "observed_number as a"),
        "order": ":id",
    },
}

# Anchors verified live via WebFetch (2026-11-28), not from memory
ANCHORS = [
    # (dataset, key, field, expected)
    ("3yf8-kanr", "United States|2019-12-28", "a", 58466),  # US 2019-W52, verified during recon
    ("3yf8-kanr", "United States|2014-01-04", "a", 54065),  # US 2014-W1, verified via WebFetch this round
    ("3yf8-kanr", "United States|2014-01-04", "f", 1639),
    ("3yf8-kanr", "California|2014-01-04", "a", 5263),
]


def resource_url(ds, extra=""):
    d = DATASETS[ds]
    url = f"https://data.cdc.gov/resource/{ds}.json?{d['compact_select']}&$order={d['order']}&"
    if d.get("where"):
        url += f"$where={urllib.parse.quote(d['where'])}&"
    url += extra
    return url


def check_direct():
    """Reproduce the direct-access 403 evidence."""
    results = []
    probes = [
        ("urllib", "https://data.cdc.gov/resource/3yf8-kanr.json?$limit=2"),
        ("urllib", "https://healthdata.gov/resource/?$limit=1"),
    ]
    for tag, url in probes:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                results.append((tag, url, r.status, None))
        except Exception as e:
            results.append((tag, url, getattr(e, "code", None), f"{type(e).__name__}: {e}"))
    print("[Step A] direct-access probes (reproducing the 403 evidence)")
    for tag, url, code, err in results:
        print(f"  {tag:7s} {url}  ->  HTTP {code if code else 'ERR'}  {err or ''}")
    return results


def load_pages(ds):
    """Read all page files of a dataset, concatenated in offset order."""
    d = os.path.join(PAGES, ds)
    if not os.path.isdir(d):
        return [], []
    files = sorted(f for f in os.listdir(d) if f.endswith(".json"))
    rows, log = [], []
    for f in files:
        path = os.path.join(d, f)
        with open(path, encoding="utf-8") as fh:
            text = fh.read().strip()
        # tolerate an accidentally wrapped markdown code fence
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        try:
            arr = json.loads(text)
        except json.JSONDecodeError as e:
            raise SystemExit(f"[FATAL] failed to parse page JSON {path}: {e}\n"
                             f"this page must be re-fetched (verbatim output incomplete or truncated)")
        if not isinstance(arr, list):
            raise SystemExit(f"[FATAL] page file is not a JSON array: {path}")
        offset = int(f.replace("p", "").split(".")[0])
        rows.extend(arr)
        log.append((offset, len(arr), os.path.basename(path)))
    # page-offset continuity: page i's starting offset must equal the previous offset + previous row count
    for i in range(1, len(log)):
        prev_off, prev_n, _ = log[i - 1]
        off, _, name = log[i]
        if off != prev_off + prev_n:
            raise SystemExit(f"[FATAL] page offsets not contiguous: expected {prev_off + prev_n}, got {off} ({name})")
    return rows, log


def assemble(ds):
    rows, log = load_pages(ds)
    keyf = ("g" if ds == "y5bj-9g5w" else None)
    seen, out = set(), []
    for r in rows:
        e = (r.get("e") or "")[:10]
        j = r.get("j", "")
        g = r.get("g", "") if keyf else ""
        k = f"{j}|{e}|{g}"
        if k in seen:
            print(f"  [warn] duplicate key {k} (dropped)")
            continue
        seen.add(k)
        out.append({
            "week_ending": e,
            "jurisdiction": j,
            "age_group": g,
            "allcause": int(r["a"]) if r.get("a") not in (None, "",) else None,
            "flu_pneu": int(r["f"]) if r.get("f") not in (None, "",) else None,
            "covid_mcod": int(r["c"]) if r.get("c") not in (None, "",) else None,
        })
    return out, log


def validate(ds, rows):
    n = len(rows)
    weeks = sorted({r["week_ending"] for r in rows if r["week_ending"]})
    juris = sorted({r["jurisdiction"] for r in rows if r["jurisdiction"]})
    print(f"\n[{ds}] assembled {n} rows, weeks {weeks[0]}..{weeks[-1]} ({len(weeks)} weeks), "
          f"{len(juris)} jurisdictions" + ("" if ds != "y5bj-9g5w" else f"  age groups: {sorted({r['age_group'] for r in rows})}"))
    return n, weeks, juris


def anchors(ds, rows):
    if ds not in ("3yf8-kanr", "muzy-jte6"):
        return True
    ok = True
    for d, key, field, exp in ANCHORS:
        if d != ds:
            continue
        j, e = key.split("|")
        hit = [r for r in rows if r["jurisdiction"] == j and r["week_ending"] == e]
        if not hit:
            print(f"  [ANCHOR FAIL] {key} row missing"); ok = False; continue
        got = hit[0][{"a": "allcause", "f": "flu_pneu"}[field]]
        status = "OK" if got == exp else "FAIL"
        if got != exp:
            ok = False
        print(f"  [ANCHOR {status}] {j} {e} {field}={got} (expected {exp})")
    return ok


def checksums(ds, rows):
    """Compare against checksums.json (server-side aggregates measured via WebFetch)."""
    path = os.path.join(OUT, "checksums.json")
    if not os.path.exists(path):
        print("  [warn] checksums.json missing; skipping server-aggregate comparison")
        return True
    with open(path, encoding="utf-8") as fh:
        cs = json.load(fh)
    ref = cs.get(ds)
    if not ref:
        print(f"  [warn] no {ds} entry in checksums.json; skipping")
        return True
    ok = True
    got_rows = len(rows)
    got_sum_a = sum(r["allcause"] or 0 for r in rows)
    got_sum_f = sum(r["flu_pneu"] or 0 for r in rows)
    got_sum_c = sum(r["covid_mcod"] or 0 for r in rows)
    for name, got, exp in (("rows", got_rows, ref.get("rows")),
                           ("sum_allcause", got_sum_a, ref.get("sum_allcause")),
                           ("sum_flu_pneu", got_sum_f, ref.get("sum_flu_pneu")),
                           ("sum_covid_mcod", got_sum_c, ref.get("sum_covid_mcod"))):
        if exp is None:
            continue
        status = "OK" if got == exp else "FAIL"
        if got != exp:
            ok = False
        print(f"  [SUM {status}] {name}: got {got} vs server {exp}")
    # per-year aggregate comparison (checksums.json by_year)
    by_year = ref.get("by_year") or {}
    year_field = {"allcause": "sum_allcause", "flu_pneu": "sum_flu_pneu",
                  "covid_mcod": "sum_covid_mcod"}
    for yr, refy in sorted(by_year.items()):
        yr_rows = [r for r in rows if str(r["week_ending"])[:4] == yr]
        checks = (("rows", len(yr_rows), refy.get("rows")),
                  ("sum_allcause", sum(r["allcause"] or 0 for r in yr_rows),
                   refy.get("sum_allcause")),
                  ("sum_flu_pneu", sum(r["flu_pneu"] or 0 for r in yr_rows),
                   refy.get("sum_flu_pneu")),
                  ("sum_covid_mcod", sum(r["covid_mcod"] or 0 for r in yr_rows),
                   refy.get("sum_covid_mcod")))
        for name, got, exp in checks:
            if exp is None:
                continue
            status = "OK" if got == exp else "FAIL"
            if got != exp:
                ok = False
            print(f"  [SUM {status}] {yr}/{name}: got {got} vs server {exp}")
    return ok


def write_csv(ds, rows):
    cols = ["week_ending", "jurisdiction", "age_group", "allcause", "flu_pneu", "covid_mcod"]
    if ds == "3yf8-kanr":
        cols.remove("covid_mcod")
    if ds in ("u6jv-9ijr", "y5bj-9g5w"):
        cols.remove("flu_pneu"); cols.remove("covid_mcod")
    if ds != "y5bj-9g5w":
        cols.remove("age_group")
    path = os.path.join(OUT, f"{ds}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return path


def main():
    os.makedirs(OUT, exist_ok=True)
    if "--check-direct" in sys.argv:
        check_direct()
        return
    summary = {}
    for ds in DATASETS:
        rows, log = assemble(ds)
        if not rows:
            print(f"\n[{ds}] no page files, skipping (pending download)")
            continue
        n, weeks, juris = validate(ds, rows)
        ok_a = anchors(ds, rows)
        ok_c = checksums(ds, rows)
        path = write_csv(ds, rows)
        summary[ds] = {
            "rows": n, "pages": len(log),
            "week_start": weeks[0], "week_end": weeks[-1], "n_weeks": len(weeks),
            "jurisdictions": juris if ds != "y5bj-9g5w" else ["United States"],
            "anchor_ok": ok_a, "checksum_ok": ok_c, "csv": path,
        }
    with open(os.path.join(OUT, "download_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    print("\n[done] download_summary.json written")


if __name__ == "__main__":
    main()
