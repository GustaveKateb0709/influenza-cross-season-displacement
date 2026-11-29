# Does a severe influenza season displace deaths across seasons?

This repository reproduces the analysis of a study testing whether severe A(H3N2)
influenza seasons are followed by *below-baseline* all-cause mortality in the following
months to year - the mortality-displacement ("harvesting") hypothesis at the seasonal
scale. The target estimand is the difference in weekly all-cause mortality percent
deviations from a season-specific baseline at lags 26-52 weeks after the end of severe vs
mild influenza seasons, across 37 countries in the Human Mortality Database Short-term
Mortality Fluctuations (STMF) series, with a US arm (national, age bands, states, and
Pneumonia & Influenza deaths).

The analysis specification (`spec.md`) fixes the estimand, baseline, sample, and models.
Confirmation *and* refutation are both treated as publishable outcomes; the pipeline
reports either honestly.

## Data sources and how to obtain them

Raw data are **not** redistributed in this repository; each source has its own access
terms. Download the inputs into `data/` (paths are repo-relative and can be overridden by
editing the constants at the top of each script).

| File | Source | Notes |
|---|---|---|
| `data/stmf.csv` | Human Mortality Database, STMF (weekly deaths), https://www.mortality.org | input file `stmf.csv` (header row 1), all countries, both sexes. Free registration required; obey the HMD license |
| `data/flunet_raw.csv` | WHO FluNet epidemiological data export, https://www.who.int/tools/flunet | full country-week export with columns `COUNTRY_AREA_TERRITORY, ISO_YEAR, ISO_WEEK, ORIGIN_SOURCE, SPEC_PROCESSED_NB, AH3, INF_ALL, INF_B, BVIC_2DEL, BVIC_3DEL, BVIC_NODEL, BVIC_DELUNK, PSOURCE_SUBTYPE_INF` |
| `data/stmf_page.html` | HMD STMF "Data availability" page (archived HTML) | used only to enumerate the 38 entities and their week coverage |
| `data/us_weekly/*.csv` | CDC/NCHS weekly deaths via data.cdc.gov (Socrata): `3yf8-kanr`, `muzy-jte6`, `u6jv-9ijr`, `xkkf-xrst`, `y5bj-9g5w` | public Socrata datasets; `code/us_download_socrata.py --help` documents the queries. US data: no copyright restriction (CDC) |
| `data/us_weekly_wonder/raw/*.csv` | CDC WONDER "Provisional Mortality Statistics, 2018 through Last Week", https://wonder.cdc.gov/mcd-icd10-provisional.html | exported via `code/wonder_download_pw.js` (Playwright form automation); 2023+ weeks |

World Bank population data (`SP.POP.TOTL`, api.worldbank.org) are fetched automatically
and cached in `results/exposure/population_wb.csv` (redistributed here for convenience;
World Bank data are open under CC BY 4.0).

`results/` contains the derived contract outputs (CSV/JSON) produced by the pipeline from
these inputs; they are included so the published numbers can be inspected without
re-downloading the sources.

## Repository layout

```
code/     pipeline scripts (run in the order below)
results/  derived contract outputs (exposure panel, event panels, estimates, sensitivity)
figures/  PNG previews of the 5 publication figures + manifest.json
spec.md   analysis specification (single shared convention)
data/     (gitignored) raw inputs you download
```

## Reproduction

Environment: Python 3.11+ (tested on 3.13), see `requirements.txt` for the tested
versions.

```bash
pip install -r requirements.txt

# 1. Exposure panel (season windows, C1/C2/C3 severity measures, usable flags)
python code/exposure_candidates.py
python code/exposure_compare.py           # optional: C1/C2/C3 comparison report

# 2. STMF main line (37 entities)
python code/stmf_baseline.py              # Serfling baselines -> results/stmf/_expected_long.csv
python code/stmf_main.py                  # event panel + models A/B + sensitivity + placebo
python code/stmf_shape.py                 # descriptive shape decomposition
python code/stmf_verify_extra.py          # supplementary sensitivity analyses
python code/verify_stmf_recompute.py      # independent recomputation of the main estimate
python code/verify_stmf_baseline_check.py # independent baseline leakage audit
python code/verify_stmf_panel_audit.py    # event-panel integrity audit
python code/verify_stmf_covid_excl.py     # COVID-season exclusion audit

# 3. US arm (requires data/us_weekly + data/us_weekly_wonder)
python code/us_download_socrata.py        # assembles data/us_weekly from fetched JSON pages
node  code/wonder_download_pw.js          # per-year WONDER exports (see script header)
python code/us_wonder_assemble.py         # assembles data/us_weekly_wonder/wonder_2023plus.csv
python code/us_baseline.py                # stitched series + baselines
python code/us_main.py                    # event panel + models + sensitivity + placebo

# 4. Figures
python code/figs_21.py                    # 5 figures x (TIF/PDF/PNG) + manifest.json
```

The scripts read inputs from repo-relative `data/` paths and write to repo-relative
`results/` paths. All scripts are parameterized only through those constants (top of
file); there are no command-line arguments except `--check-direct` in
`us_download_socrata.py` and the positional year/output arguments of
`wonder_download_pw.js` (which additionally takes the `playwright-core` module path via
the `PLAYWRIGHT_CORE_PATH` environment variable).

Permutation tests use fixed seeds (20261129 / 777 for the independent verifier), so all
estimates are bit-for-bit reproducible; `results/stmf/verify_indep/recompute_A.json`
records the independent cross-check of the primary estimate.

## Citation

If you use this code, please cite the associated manuscript (citation to be added on
publication).

## License

MIT (see `LICENSE`). Data files obtained from HMD, WHO, CDC/NCHS, and the World Bank are
governed by the respective providers' terms and are not redistributed here.
