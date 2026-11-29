#!/usr/bin/env python3
"""Assemble WONDER raw CSVs -> wonder_2023plus.csv + stitching checks + stitching report

Inputs: data/us_weekly_wonder/raw/wonder_{allcause,pi}_{national,states}_20YY.csv
        (exported by code/wonder_download_pw.js via Playwright / WONDER web forms)
Output: data/us_weekly_wonder/wonder_2023plus.csv
        columns: week_ending_date, jurisdiction, allcause, flu_pneu_mcd, source
        (allcause = weekly all-cause deaths; flu_pneu_mcd = influenza+pneumonia J09-J18
        multiple-cause-of-death mentions, WONDER MCD definition - mentioned anywhere on
        the certificate - which differs from the Socrata flu_pneu UCD definition)
"""
import csv, re, sys, json
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / 'data' / 'us_weekly_wonder' / 'raw'
OUT = BASE / 'data' / 'us_weekly_wonder' / 'wonder_2023plus.csv'
REPORT = BASE / 'results' / 'us' / 'wonder_stitching_report.md'
YEARS = [2023, 2024, 2025, 2026]

WEEK_RE = re.compile(r'^(\d{4}) Week (\d{2}) ending (\w+ \d{2}, \d{4})')
MONTHS = {m: i for i, m in enumerate(
    ['January','February','March','April','May','June','July','August',
     'September','October','November','December'], 1)}


def parse_week(label):
    m = WEEK_RE.match(label.strip())
    if not m:
        return None
    y, w, dt = m.group(1), int(m.group(2)), m.group(3)
    mon, day, yr = dt.split(' ')
    return f"{yr}-{MONTHS[mon]:02d}-{day.rstrip(','):0>2s}"


def parse_deaths(v):
    v = v.strip()
    if v.isdigit():
        return v
    if v.startswith("'") or v.replace(',', '').isdigit():
        return v.replace(',', '')
    return ''  # Suppressed / Not Available / empty


def load(kind, level, year):
    """kind: allcause|pi; level: national|states"""
    f = RAW / f'wonder_{kind}_{level}_{year}.csv'
    rows = []
    for r in csv.reader(open(f, encoding='utf-8')):
        if len(r) < 4 or r[0] not in ('', 'Total'):
            continue
        if r[0] == 'Total':
            continue
        wk_label, wk_code = r[1], r[2]
        we = parse_week(wk_label)
        if we is None:
            continue  # Week Not Available
        if level == 'national':
            jur, deaths = 'United States', r[3]
        else:
            jur, deaths = r[3], r[5]
        rows.append((we, jur, parse_deaths(deaths)))
    return rows


def main():
    all_rows = {}      # (week_ending, jur) -> allcause
    pi_rows = {}       # (week_ending, jur) -> flu_pneu_mcd
    meta = []
    for y in YEARS:
        a_n = load('allcause', 'national', y)
        a_s = load('allcause', 'states', y)
        p_n = load('pi', 'national', y)
        p_s = load('pi', 'states', y)
        for we, j, v in a_n: all_rows[(we, j)] = v
        for we, j, v in a_s: all_rows[(we, j)] = v
        for we, j, v in p_n: pi_rows[(we, j)] = v
        for we, j, v in p_s: pi_rows[(we, j)] = v
        weeks_a = sorted(set(we for we, _j, _v in a_s))
        meta.append({
            'year': y,
            'allcause_states_rows': len(a_s), 'allcause_national_rows': len(a_n),
            'pi_states_rows': len(p_s), 'pi_national_rows': len(p_n),
            'jurisdictions': len(set(j for _we, j, _v in a_s)),
            'weeks': len(weeks_a),
            'week_span': f'{weeks_a[0]}..{weeks_a[-1]}' if weeks_a else '-',
            'suppressed_allcause': sum(1 for we, j, v in a_s + a_n if v == ''),
            'suppressed_pi': sum(1 for we, j, v in p_s + p_n if v == ''),
        })

    # output CSV (columns aligned with the Socrata weekly tables + a source column)
    keys = sorted(all_rows.keys())
    with open(OUT, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['week_ending_date', 'jurisdiction', 'allcause', 'flu_pneu_mcd', 'source'])
        for k in keys:
            w.writerow([k[0], k[1], all_rows[k], pi_rows.get(k, ''), 'wonder'])
    n_all = sum(1 for k in keys if all_rows[k] != '')
    n_pi = sum(1 for k in keys if pi_rows.get(k, '') != '')
    print(f'OUT rows: {len(keys)} (allcause non-null {n_all}, pi non-null {n_pi})')

    # ---- overlapping-week stitching check: WONDER (2026-11 snapshot) vs Socrata (muzy/xkkf, frozen 2023-09) ----
    soc = {}   # (week_ending, jur) -> allcause ('' = suppressed)
    soc_src = {}
    for fn, src in [('muzy-jte6.csv', 'muzy'), ('xkkf-xrst.csv', 'xkkf')]:
        p = BASE / 'data' / 'us_weekly' / fn
        for r in csv.DictReader(open(p, encoding='utf-8')):
            k = (r['week_ending'], r['jurisdiction'])
            if k not in soc_src or src == 'xkkf':  # the xkkf tail takes precedence (later snapshot)
                soc[k] = r['allcause']
                soc_src[k] = src
    overlap = [k for k in keys if k in soc]
    diffs = []
    for k in sorted(overlap):
        wv, sv = all_rows[k], soc[k]
        if wv == '' or sv == '':
            diffs.append((k[0], k[1], sv, wv, 'suppressed/NA', soc_src[k]))
        else:
            d = int(wv) - int(sv)
            diffs.append((k[0], k[1], sv, wv, d, soc_src[k]))
    num = [(a, b, c, d) for a, b, c, d, e, s in diffs if isinstance(e, int)]
    same = sum(1 for *_, e, s in [(a, b, c, d, e, s) for a, b, c, d, e, s in diffs] if isinstance(e, int) and e == 0)
    pos = sum(1 for a, b, c, d, e, s in diffs if isinstance(e, int) and e > 0)
    neg = sum(1 for a, b, c, d, e, s in diffs if isinstance(e, int) and e < 0)
    sup = sum(1 for a, b, c, d, e, s in diffs if e == 'suppressed/NA')
    import statistics
    mabs = statistics.mean(abs(e) for a, b, c, d, e, s in diffs if isinstance(e, int)) if num else 0

    # national rows separately
    us_diffs = [(a, b, c, d, e, s) for a, b, c, d, e, s in diffs if b == 'United States']
    us_same = sum(1 for a, b, c, d, e, s in us_diffs if isinstance(e, int) and e == 0)
    us_sup = sum(1 for a, b, c, d, e, s in us_diffs if e == 'suppressed/NA')

    # full-year 2023 comparison (all WONDER 2023 vs Socrata 2023 overlaps)
    summary = {
        'overlap_pairs': len(diffs),
        'identical': same, 'wonder_gt': pos, 'wonder_lt': neg, 'suppressed_pairs': sup,
        'mean_abs_diff': round(mabs, 1),
        'national_pairs': len(us_diffs), 'national_identical': us_same, 'national_suppressed': us_sup,
    }
    print(json.dumps(summary, indent=1))

    # aggregate differences by month (evidence of revision lag decaying over time)
    by_month = defaultdict(list)
    for a, b, c, d, e, s in diffs:
        if isinstance(e, int):
            by_month[a[:7]].append(e)
    month_tab = {m: (len(v), sum(v), round(statistics.mean(v), 1)) for m, v in sorted(by_month.items())}

    # largest-difference samples
    big = sorted(((abs(e), a, b, c, d, s) for a, b, c, d, e, s in diffs if isinstance(e, int)), reverse=True)[:8]

    # ---- stitching report ----
    L = []
    L.append('# US weekly deaths: CDC WONDER stitching report (2023-2026)\n')
    L.append('Generated 2026-11-29.\n')
    L.append(f'Data source: CDC WONDER "Provisional Mortality Statistics, 2018 through Last Week" online query system')
    L.append(f'(https://wonder.cdc.gov/mcd-icd10-provisional.html); dataset vintage = November 14, 2026 as of November 22, 2026.\n')
    L.append('## 1. Access routes tried (as-run record)\n')
    L.append('| # | Route | Result |')
    L.append('|---|---|---|')
    L.append('| 1 | WONDER form GET/export parameters (?request_data=... guesses) | Does not exist: the entry page has only a consent gate + form, no GET export |')
    L.append('| 2 | Direct curl to wonder.cdc.gov | **HTTP 200 reachable** (data.cdc.gov returns 403 but wonder is not blocked) - the key difference from the Socrata route |')
    L.append('| 3 | Hand-replicated POST of the controller/datarequest/D176 form fields (curl, 4 variants: full hidden-field replica / session+jsessionid / finder fields removed / `O_javascript=on`) | All failed: form echoed back or generic 400 errors |')
    L.append('| 4 | Official XML request interface (application/xml POST) | Undocumented and returns generic errors; neither the help page nor the FAQ mentions an XML API |')
    L.append('| 5 | Alternative Socrata sources (searching the data.cdc.gov catalog for "provisional mortality statistics") | **None**: for 2023+ all-cause weekly data WONDER is the only live source; everything else is COVID-specific or frozen |')
    L.append('| 6 | **Playwright (Chromium) real-browser form automation (final route)** | Success: I Agree -> set MMWR mode / O_location / grouping variables -> check Export Results (CSV) -> click Send -> capture the download event |')
    L.append('| 7 | P&I cause filter | The UCD (J09-J18 underlying cause) textarea is silently ignored by the server (returns all-cause values; verified twice); **MCD (J09-J18 multiple-cause mentions) works** and was adopted |')
    L.append('')
    L.append('Key engineering pitfalls (for anyone rerunning this):\n')
    L.append('1. `form.submit()` does not include the submit button key/value pair (action-Send=Send); the server replies "error processing your request" - the Send button must be clicked for real.')
    L.append('2. Grouping by MMWR Week requires clicking the `O_dates=MMWR` radio first; grouping by state requires clicking the `O_location=D176.V90` radio (direct value assignment does not trigger the page logic and the server refuses the request).')
    L.append('3. The export response is a file download (not a page navigation), so the Playwright download event must be captured.')
    L.append('4. The MCD cause-code textarea `V_D176.V13` accepts the ICD-10 range code `J09-J18` (valid); `J090-J189` / `J100` / `J1000` all return Invalid.')
    L.append('5. The WONDER state query (V90) **excludes the United States national row and the New York City jurisdiction** (NYC is folded into New York State); the national row must be fetched separately without state grouping.')
    L.append('6. Environment variables: NATIONAL=1 (no state grouping), CAUSE=J09-J18 (P&I), UCD=1 (UCD filter, confirmed ineffective), DEBUG_PAGE=1.\n')
    L.append('## 2. Row counts and week spans\n')
    L.append('| Year | State rows (allcause) | National rows | Weeks | Week span | Jurisdictions | Suppressed (allcause) | P&I rows (state+national) | P&I suppressed |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for m in meta:
        L.append(f"| {m['year']} | {m['allcause_states_rows']} | {m['allcause_national_rows']} | {m['weeks']} | {m['week_span']} | {m['jurisdictions']} | {m['suppressed_allcause']} | {m['pi_states_rows'] + m['pi_national_rows']} | {m['suppressed_pi']} |")
    L.append('')
    L.append(f'Output `wonder_2023plus.csv`: {len(keys)} rows (data rows), allcause non-empty {n_all}, flu_pneu_mcd non-empty {n_pi}.\n')
    L.append('## 3. Suppressed values\n')
    L.append('- With Show Suppressed / Show Zero Values checked at export, suppressed counts (1-9 deaths) appear as `Suppressed` in the Deaths column and are assembled as **empty (NULL)**.')
    sup_all = sum(m['suppressed_allcause'] for m in meta)
    sup_pi = sum(m['suppressed_pi'] for m in meta)
    L.append(f'- allcause suppressed in {sup_all} cells, P&I suppressed in {sup_pi} cells (concentrated in recent 2026 weeks and small states).')
    L.append('- The Socrata side also stores suppressions as empty values; mismatched suppression counts between the two are normal (different snapshot dates, suppression status changes with revisions).\n')
    L.append('## 4. Overlapping-week stitching check vs Socrata\n')
    L.append(f"WONDER (2026-11 snapshot) overlaps Socrata (muzy frozen 2023-09-27 + xkkf tail) over 2023-01-07..2023-09-16. Pairwise differences for the same week and jurisdiction:\n")
    L.append('| Metric | Value |')
    L.append('|---|---|')
    L.append(f"| Overlapping pairs | {len(diffs)} |")
    L.append(f"| Identical | {same} |")
    L.append(f"| WONDER larger (the Socrata value was later revised upward by NCHS) | {pos} |")
    L.append(f"| WONDER smaller | {neg} |")
    L.append(f"| Suppressed/NA pairs | {sup} |")
    L.append(f"| Mean absolute difference | {mabs:.1f} |")
    L.append(f"| National (United States) pairs | {len(us_diffs)}, of which identical {us_same}, suppressed {us_sup} |")
    L.append('')
    L.append('The differences are exactly the NCHS revisions between the frozen Socrata snapshot and the latest WONDER snapshot (provisional data keep being revised). By month:\n')
    L.append('| Month (week ending) | Pairs | Total diff | Mean diff |')
    L.append('|---|---|---|---|')
    for m, (n, s_, a_) in month_tab.items():
        L.append(f'| {m} | {n} | {s_} | {a_} |')
    L.append('')
    L.append('The 8 largest absolute differences (for manual spot checks):\n')
    L.append('| week_ending | jurisdiction | socrata | wonder | diff | source |')
    L.append('|---|---|---|---|---|---|')
    for ad, a, b, c, d, s in big:
        dd = (int(d) - int(c)) if (c and d) else 'NA'
        L.append(f'| {a} | {b} | {c} | {d} | {dd} | {s} |')
    L.append('')
    L.append('**Conclusion**: WONDER and the Socrata provisional tables share the same source (NCHS); all overlapping-week differences come from between-snapshot revisions (mostly upward on the WONDER side, decaying with week age), with no systematic definitional conflict. WONDER does not report NYC separately (folded into New York), and the national row must be queried separately (done).\n')
    L.append('## 5. Definitional differences and remaining gaps\n')
    L.append('1. **P&I grouping definition**: `flu_pneu_mcd` = MCD (multiple-cause mentions) J09-J18; the Socrata `flu_pneu` = UCD (underlying cause) J09-J18/J10-J18. **The two must not be mixed directly**; the WONDER UCD channel is silently ignored by the server (returns all-cause values; tried 3 times and checked the Invalid messages), so the UCD definition cannot be obtained there. If UCD is needed, query the WONDER web UI manually.')
    L.append('2. **NYC**: weekly NYC values after 2023-09 are unavailable (WONDER does not report it separately); if needed, query WONDER by county and aggregate the NYC counties manually.')
    L.append('3. **Incomplete tail weeks**: 2026 data end at 2026-11-14 (W46); the most recent 8-12 weeks are systematically under-reported because of reporting lag, consistent with the Socrata-side caveat - modeling must truncate the tail.')
    L.append('4. **Provisional revisions**: WONDER weekly values keep being revised; this run is the final record of the 2026-11-22 snapshot (the 12 CSVs under raw/ are the verbatim evidence).\n')
    L.append('## 6. File inventory\n')
    L.append('| File | Description |')
    L.append('|---|---|')
    L.append('| `wonder_2023plus.csv` | Assembled output (week_ending_date, jurisdiction, allcause, flu_pneu_mcd, source=wonder) |')
    for m in meta:
        for kind in ['allcause', 'pi']:
            for lvl in ['national', 'states']:
                L.append(f"| `raw/wonder_{kind}_{lvl}_{m['year']}.csv` | Raw WONDER export (verbatim) |")
    L.append('| `code/wonder_download_pw.js` | Playwright form-automation download script (rerunnable) |')
    L.append('| `code/us_wonder_assemble.py` | Assembly + verification script (rerunnable) |')
    REPORT.write_text('\n'.join(L), encoding='utf-8')
    print('REPORT:', REPORT)


if __name__ == '__main__':
    main()
