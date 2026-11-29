# Analysis specification v1 (finalized 2026-11-29) - cross-season mortality displacement

> This file is the single analysis convention shared by the STMF main line and the US arm.
> Any deviation must be documented in the corresponding diagnostics output.

## 0. Target estimand (one sentence)

Are weekly all-cause mortality percent deviations at lags 26-52 weeks *after* severe
influenza seasons (C3 top quartile within entity) significantly negative relative to mild
seasons (= forward displacement of deaths, i.e. harvesting)? Confirming or refuting are
both valid conclusions.

## 1. Data preparation

- Week index unified as `Year*53 + Week` (53-week years enter the regression by index;
  harmonic period 52.18).
- STMF: Sex='b'; drop `Forecast==1` weeks; the handling of `Split`/`SplitSex` is documented
  in the diagnostics.
- US arm stitching: continuous all-cause series 2014-2026-11; over the overlap
  (2023-01-07..2023-09-16) **WONDER wins** (revised ground truth), with the source column
  retained; the last 8-12 weeks (incomplete) are truncated. P&I uses only the Socrata
  segment (UCD definition, 2014-2023-09) and is **never mixed with the WONDER MCD
  definition**.

## 2. Baseline (entity x age band, Serfling type, no displacement correction - the baseline itself is the object under test)

- Form: weekly deaths = linear trend + 2 annual harmonics (sin/cos of 2*pi*k*t/52.18,
  k=1,2), OLS.
- **Leave-one-season-out (leakage guard, crucial)**: when computing expected values for
  season s, the fit sample must exclude:
  1. all weeks inside the season-s window (identical to the exposure panel
     `_season_panel.csv`, inherited verbatim, never redefined);
  2. COVID-period weeks 2020-03-01..2022-12-31;
  3. Forecast weeks (US arm: suppressed NULL weeks and truncated tail weeks);
  4. "epidemic weeks" of *other* seasons - Serfling iteration: fit on the remaining
     sample -> weeks with residuals > 1.96 x fit SD are marked epidemic -> remove and
     refit -> iterate to stability (<=10 rounds).
- The code must contain a built-in assertion: the season-s fit sample contains no
  season-s window week.
- Diagnostics required: baseline R2 per entity x band, residual mean over non-epidemic
  weeks (should be ~0), and the deviation distribution over known mild periods.

## 3. Outcomes and the event panel

- Anchor = last week of the season-s window; the following 0..52 weeks form the outcome
  window.
- Weekly percent deviation `pct_dev = 100*(observed-expected)/expected`; COVID-period
  weeks and Forecast/truncated weeks are NA.
- One panel row = (entity, season, age band, pct_dev at lags 0..52, C3, within-entity C3
  percentile, next_C3 = C3 of the entity's next usable season).
- Age bands: the five STMF bands (D0_14/D15_64/D65_74/D75_84/D85p); US national six bands
  per y5bj-9g5w.

## 4. Main models (both run)

- **A Group comparison (primary estimate)**: severe = top within-entity C3 quartile;
  outcome = mean pct_dev over lags 26-52; within-entity severe-minus-non-severe difference
  d_e -> pooled at the entity level (weights = number of severe seasons) + entity-level t
  interval + **within-group permutation test** (severe labels reshuffled randomly within
  each entity 10,000 times, two-sided p; single-entity arm: season-level permutation).
- **B Continuous regression (channel decomposition)**: `pct_dev(26-52) ~ C3_z (within
  entity) + next_C3_z + entity fixed effects` (OLS, entity-clustered); the version without
  next_C3 is also reported - separating "frail-pool depletion" (still negative after
  controlling for next-season virus activity) from "low virus activity next season".
- Reported by lag band: 0-13 / 14-25 / 26-52; within 26-52, weeks inside vs outside the
  next season window are additionally separated.
- Age gradient: primary estimate stratified by band (if harvesting is real, the deficit
  should concentrate in 85+/75-84).

## 5. Sensitivity and placebo

1. C2 / C1 as alternative exposures; 2. the three COVID seasons included; 3. 3-harmonic
baseline; 4. **B/Victoria season totals as pseudo-exposure** (placebo: if the cross-season
deficit were really driven by frail-pool depletion after severe H3 seasons, the BV
pseudo-exposure should show no signal); 5. US arm additions: state-level panel (>=10 large
states) and P&I (UCD segment) outcomes.

## 6. Output contract

- `code/`: `stmf_baseline.py`, `stmf_main.py`, `us_baseline.py`, `us_main.py` (all rerunnable).
- `results/stmf/` and `results/us/` each contain: `event_panel.csv`, `main_results.csv`,
  `lag_curve.csv`, `age_gradient.csv`, `sensitivity.csv`, `placebo.csv`, `diagnostics.md`,
  `summary_numbers.json`.
- **summary_numbers.json must be self-contained**: primary estimate, CI, permutation p,
  entity count, season count, severe-season count - every number quoted in the manuscript
  must come from this file.
- No fabrication: every number comes from an actual run; failures or data anomalies are
  documented honestly in diagnostics.

## 7. COVID handling

The main analysis drops seasons 2019/20, 2020/21, 2021/22; weeks of the outcome window
falling in 2020-03-01..2022-12-31 are NA; the sensitivity analysis includes these three
seasons (COVID deaths documented separately).
