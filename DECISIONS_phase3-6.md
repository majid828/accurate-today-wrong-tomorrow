# Decisions for Phases 3-6 (draft)

Status: **draft**. This file is completed while the code is written and frozen by a commit before any
CAMELS-US out-of-distribution result is computed (plan, Phase 3b registration). Until then sections may
change; after the freeze, changes go in the change log with date and reason. Gate 1 has its own file,
`synthetic/DECISIONS.md`.

## 1. Model zoo (all phases)

- **Families and sizes** (`zoo/models.py`): LSTM (64 / 128 units, as NeuralHydrology's cudalstm, which it
  matches exactly with the same weights); causal Transformer with ALiBi recency bias (d = 32 / 64, 2
  blocks, 4 heads); S4D state-space model (d = 64 / 128, 2 layers, N = 64); TCN (32 / 64 channels, 9 levels,
  receptive field 2,045 steps); MLP on lagged inputs (128 / 256 units; the last 30 steps, then 10-step and
  30-step means back to step 720). S4D, not Mamba: it needs no CUDA build and runs anywhere.
  The Transformer uses ALiBi instead of absolute positions because with absolute positions it did not
  learn even a 5-step moving average in a CPU check (held-out error unchanged), and learned it with ALiBi.
- **Training** (`zoo/train.py`): the Gate 1 set-up for every family: windows of 730 steps ending on every
  training step, NSE loss with NeuralHydrology's site weights, Adam at a constant rate, gradient norm 1,
  batch 256, at most 30 epochs, early stopping on validation loss (patience 5 after 5 epochs), weights
  every epoch; the epoch used is the one with the best median validation NSE.
- **Learning rate** (`zoo/sweep.py`): per family, the small size with seed 1 at 1e-4, 3e-4 and 1e-3; the
  rate with the highest best-epoch median validation NSE (ties: the smaller) for both sizes and all seeds.
- **Zoo**: 5 families x 2 sizes x 5 seeds (1-5) = 50 regional models.

## 2. Synthetic zoo (Phase 3a)

- Data, periods, inputs, attributes, noise level (primary), shifts, constants and placements as Gate 1.
- **Levels** (`zoo/analyse_zoo.py`):
  - zoo: all 50 models per catchment; equally accurate within 0.02 validation NSE of the best (all if
    fewer than 10); S, S_P and S_nm as rank-means across them;
  - architecture: the 10 configurations; a configuration's family violation is the mean over its seeds,
    its validation and future NSE the median over seeds;
  - ensemble (H1b): each configuration's 5-seed mean flow; S_ens is the rank-mean of the ensemble's own
    violations (every 5th placement); compared with the ensemble's validation NSE, and with the
    deep-ensemble disagreement (mean across-seed SD of the future flow over its mean, uses future inputs).
- Statistics as Gate 1 (within-pair Spearman, crossed bootstrap over units and catchments, 2,000
  replicates, the Gate 1 interval level); claim A or B from S_nm pooled over S1 and S2 at each level.

## 3. CAMELS-US (Phases 3b-3c)

- **Data** (`camels/data.py`): 531 basins (Newman et al. 2017 criteria: area below 2,000 km2, GAGES-II and
  geospatial-fabric areas within 10%; or the published list if given), Daymet inputs prcp, srad, tmax,
  tmin, vp; the 27 standard static attributes; water years 1981-2014; NeuralHydrology's own file readers.
- **Splits** (`camels/splits.py`), per-basin day masks; every 4th training-pool year (time order) validates:
  - dsst (zoo split): per basin, years scored z(T) - z(P); the 17 lowest form the training pool, the 10
    highest the test years;
  - humid_arid: aridity < 1 trains (water years 1981-2001, validation 2002-2005), aridity >= 1 is tested
    (1981-2014);
  - extremes: years with a day above the basin's 99th-percentile flow are test years;
  - prepost (zoo split): training pool 1981-1999, test 2006-2014.
- **Constraints** (`camels/validity.py`), from each basin's training days only: runoff ratio, pulse sizes,
  recession time scale, horizon; split-half validity check on odd against even training years (A20);
  c_max = runoff ratio x (1 + m), m the smallest of 0.1, 0.2, 0.3, 0.5, 1.0 with the held-out runoff
  ratio below c_max in at least 95% of basins; failing (basin, family) pairs excluded; placements from
  the basin's training days. T1 uses c_max (not the physical bound used in synthetic worlds).
- **humid_arid scoring:** the arid test basins have no training data, so the score, validation NSE and the
  training-data baselines are the model's values over the humid training basins (mean violations, median
  NSE), the same at every test basin; S uses no input of the test basins.
- **Pairings (S_nm):** dsst and humid_arid leave out T6 and T7; extremes leaves out T8 and uses T3 and T4 on
  small pulses only; prepost leaves out T7.
- **Seed sets:** LSTM configuration A (64 units, lr 1e-3, the zoo trainer) with 40 seeds per split.
- **Gate 2** (`camels/analyse_gate2.py`): H2 holds in a split if delta rho >= 0.2 and its one-sided
  bootstrap p-value, Holm-adjusted over the 4 splits, is below (1 - level)/2; the gate passes with H2 in
  at least 2 splits. Claim A if S_nm beats validation NSE with its CI above 0, pooled over the H2 splits
  (seeds aligned by seed number); under claim B the NMI track needs S to beat the elasticity baseline,
  pooled over the same splits. "Beats current practice" if S beats the elasticity baseline in at least 2
  splits.
- **Baselines** per split, with Holm: water balance, input gradient, elasticity, ensemble deviation,
  ALine-D (`zoo/aline.py`; not in humid_arid, which has no in-distribution labels at the test basins) and
  MC-dropout spread (20 dropout passes on the test inputs); S_P against validation NSE.
- **Zoo** on dsst and prepost: 50 models each; the learning rates from one 15-run sweep on dsst.

## 4. Remedy (Phase 4)

- **Where it runs (A23):** synthetic worlds, LSTM, every arm (learning rate from the synthetic zoo sweep);
  CAMELS-US LSTM on dsst and extremes, every arm (learning rate from the dsst sweep); CAMELS-US Transformer
  and S4D on dsst, stress against none only. Ablations (stress without one family at a time, 5 seeds) on
  the synthetic worlds only.
- **Stress penalty** (`zoo/remedy.py`), the plan's design: soft hinges on the battery's tests with the
  battery's tolerances; T1 against the data-derived c_max with the split's margin (CAMELS-US) or the same
  validity build run on the synthetic training record (synthetic worlds); paired passes with dropout off;
  start days from each site's training days, eligible by the battery's rules, at least 15 days from any
  evaluation start day. 90% of updates: one pulse (alpha and 2 alpha, alpha the site's median wet day, 90th
  or 99th percentile, snow-free start days) with T1, T4 and T8 on exact partial sums over H' = 30 or 90
  days, and one dry spell of H' days with T6. 10% of updates, the full 730-day horizon, alternately T3
  (any of the four pulse sizes, any T4 start day) and T7 (+3 C for 10 days, snow-free or snowy), on a fixed
  lag grid (the T3 grid daily to 90 days and for the last 30, every 10th day between; the T7 grid daily to
  60 days, every 5th after; sums weighted by the days each lag stands for). Pairs failing the split-half
  check are not penalised. Input roles (`zoo/setup.py`): synthetic, rain prcp, temperature tmean, radiation srad
  (extraterrestrial, MJ); CAMELS-US, rain prcp, temperatures tmax and tmin, radiation srad x 0.0864 (the hybrid's
  PET scale absorbs the daylight fraction).
- **Weight:** lambda = multiplier x lambda_0, lambda_0 = mean data loss / mean raw penalty on 20 batches
  after epoch 1 (measured again after epoch 2 if zero; 1 if still zero, logged). Warm-up of 2 epochs; for
  every arm, the selected epoch is the best after the warm-up (epoch 3 on).
- **Lambda rule (every arm with a strength):** multipliers 0.01, 0.1, 1, 10 at seeds 1-3, with none at
  seeds 1-3 as lambda = 0; the largest multiplier whose mean validation NSE is at least none's minus the
  tolerance, max(0.01, across-seed SD of none's validation NSE); then seeds 11-15 at that multiplier and for
  none. The plan's "matched validation NSE" for the controls is met by giving them the same rule (the plan's
  compute line counted them untuned; this adds 48 runs per CAMELS-US split).
- **Controls:** Jacobian penalty (squared Frobenius norm of the gradient of the prediction with respect
  to the normalised input window, 32 windows per batch, Hoffman et al. 2019); weight decay (AdamW,
  decoupled decay 0.01 x multiplier); the same pulses with a plain response-size penalty, sum (r / alpha)^2.
- **Domain comparators** (seeds 11-15, the LSTM's learning rate): MC-LSTM and NeuralHydrology's hybrid model
  (LSTM-set SHM), ported into the zoo trainer (`zoo/comparators.py`); MC-LSTM normalises its fed-back cell
  state per sequence instead of per batch; the hybrid computes Oudin PET inside and has a ninth parameter
  scaling it (0.5-3). Both are trained sequence-to-sequence on the last 365 steps of each window, at most
  500 updates an epoch, and predicted with windows every 365 steps. Elasticity penalty: squared distance
  between the model's rainfall elasticity of flow (+10% rain on 16 windows of a site) and the site's
  observed one (interannual regression, training years), with the lambda rule. Extreme augmentation
  (`zoo/augment.py`): one copy per site with rain above the 95th percentile of wet training days multiplied
  by U[1.5, 3], target = observed flow + the response of SHM (calibrated per site, KGE) to the added rain.
  This is our construction; Baste et al. (2025) did not train on synthetic extremes, so the plan's citation
  for it is replaced by a description of the method.
- **Outcomes (H5)** (`zoo/analyse_remedy.py`), on the final seeds: OOD error = 1 - test NSE; per basin the
  mean over seeds; reduction = 1 - median(stress) / median(none) >= 0.10; validation within the tolerance;
  spread (median across-seed SD) ratio <= 0.75; the three controls beaten with the basin-bootstrap interval of
  the difference above 0; top-1% error (mean |sim - obs| / mean obs on days at or above the basin's 99th
  percentile) no worse than none by more than the tolerance, upper one-sided 95% bound (extremes split);
  training time (sum of epoch times) ratio <= 2. The trade-off curve over the grid is reported.

## 5. Electricity demand (Phase 5)

- **Data** (`power/download.py`, `power/temperature.py`, `power/data.py`): EIA-930 hourly demand from
  PUDL's `out_eia930__hourly_operations` (demand_reported_mwh; hours PUDL's screening flags are missing,
  never imputed); 1 Jan 2016 - 31 Dec 2025 UTC, cut to the data at hand. Population-weighted ERA5 2 m
  temperature: counties per authority from EIA-861 (PUDL, report year 2020 or nearest), each county at its
  2020 Census centre of population, weighted by its 2020 population, at the nearest 0.25-degree point.
- **Exclusions:** outage-like drops (at least 6 hours below 70% of the same-hour median of the surrounding
  28 days, padded by 24 hours) and the documented emergencies in `power/data.py` EVENTS (ERCOT, SPP and MISO
  February 2021; CAISO August 2020; TVA and Duke December 2022; windows padded). Authorities: median demand
  at least 500 MWh and at least 85% of hours with demand after exclusions. **Before the freeze, the EVENTS
  dates are checked against the cited FERC-NERC and CAISO reports.**
- **Inputs:** temperature; local hour, weekday (sin, cos), federal holiday, day of year (sin, cos); the time
  zone of the authority's main state. Statics from inputs only: temperature mean and SD, population centre,
  log10 population. **Target:** demand over a log-linear trend fitted on the split's training days
  (held-out authorities: their record mean).
- **Shifts** (`power/splits.py`): extreme seasons (primary): per authority, the summer with the most
  cooling degree-days and the winter with the most heating degree-days (base 18 C, complete seasons with
  demand on 90% of hours); each authority-season is a pair. Held-out regions (secondary, never cut): the
  coldest and warmest fifth of authorities by mean temperature are tested. Validation: every 4th pool year.
- **Models:** the five families, 336-hour windows (the MLP's lags: the last 24 hours, 6-hour means to 168 h,
  24-hour means to 336 h); per shift a 20-seed LSTM set (small, lr 1e-3 as on CAMELS-US) and the 50-model zoo,
  with learning rates from one 15-run sweep on extreme seasons (`power/setup.py`).
- **Tests** (`power/ist_power.py`): change-point balance points (daily means); relaxation time = the time
  constant (6-120 h) of the smoothed temperature that best fits the hourly demand anomaly; heat and cold spells
  of 3 and 6 C for 72 hours above T_c + 2 or below T_h - 2 (daily-mean rule); mild windows with every 24-hour
  mean between T_h + 2 and T_c - 2 from 72 hours before to 24 after; 50 start hours per authority and kind,
  spread over the months, from training hours whose next 336 hours train too. T7 (sign), T8 (6 C against
  3 C), T3 (decay to within twice the relaxation time's own decay after 4 tau, capped at 240 h, and no
  regrowth after the spell), T6 (no rise for +-2 C when mild). Split-half validity as in the module.
- **Informativeness:** a model violates a family if at least 5% of its placements violate one of its tests;
  the family enters the scores if at least 10% of the first 10 seeds of the extreme-seasons set violate it.
  S over T3, T6, T7, T8; S_heat over T3 and T6; fewer than two of these two kept: claim A "not testable".
- **Gate 3** (`power/analyse_gate3.py`): H2 at a level if delta rho >= 0.2 with the interval above 0; pass if
  H2 holds on extreme seasons at zoo or architecture level, and at seed level too when the median
  across-seed SD of OOD NSE is at least 0.05. Claim A if S_heat beats validation NSE (interval above 0) at a
  passing level, claim B otherwise; no claim if no level passes. Held-out regions is reported. Baselines at
  seed level with Holm: input gradient, temperature-sensitivity plausibility, MC dropout, ensemble deviation,
  ALine-D.

## 6. Consequence (Phase 6)

- **Statistics** (`consequence/analyse.py`): mean flow, Q5 (5th percentile of daily flow) and Q95 (95th).
  Projected change of one model at one site: synthetic worlds, its test-year value under the shifted climate
  minus that under the historical climate, against the same difference of the noise-free truth; CAMELS-US
  hindcasts (dsst and prepost seed sets), its test-year value minus its training-year value with observed
  forcing, against the observed change. Hindcast pairs count only where the observed change is significant:
  95% block bootstrap over water years (1,000 resamples within the training and within the test years)
  excludes 0. A statistic needs at least 30 finite days.
- **Rules**, from each site's equally accurate seeds (within 0.02 validation NSE of the best; all if fewer
  than 10): stress-top-5 (lowest S), accuracy-top-5 (highest validation NSE), the ensemble of all equally
  accurate seeds, the stress-weighted ensemble (weights N + 1 - rank of S), the remedy (mean of the
  stress-trained final seeds, where run) and random-5 (1,000 draws, the null). A rule's change is the mean of
  its models' changes.
- **Outcomes:** per rule and statistic, sign accuracy (pairs with zero truth left out) and median absolute
  error; random-5 as the 5th, mean and 95th percentile of sign accuracy over its draws. Every rule is reported.
- **H7:** synthetic worlds, stress-top-5 gets the sign of Q5 change right at least 0.15 more often than
  accuracy-top-5 and above random-5's 95th percentile (regional configuration A, all three shifts);
  hindcasts, stress-top-5 minus accuracy-top-5 sign accuracy for Q5 above 0 with its basin-bootstrap 95%
  interval (2,000 resamples) above 0, per split.
- **CMIP6 disagreement (cut-list item 4):** the analysis is coded (share of sites where at least 20% of the
  equally accurate models take the minority sign, for all of them, for stress-top-5 and for random-5); the
  extraction of CMIP6 forcing is not, and is done only if time allows.

## 7. Figures and the manuscript

- One script per display item (`figures/fig*.py`) reads only the results tree laid out in
  `figures/layout.py`; `figures/fill_manuscript.py` writes `paper/results.tex`, whose numbers come only from
  that tree. Fig. 1b-d shows two seeds chosen by the rule in `figures/exemplar.py` (fixed before the runs).
  Figures and filled text never select or drop a result: a missing result shows as an empty panel or a grey
  placeholder.

## Change log

- 21 Dec 2026: first draft (sections 1-2).
- 21 Dec 2026: sections 3 (CAMELS-US) and 4 (remedy) drafted.
- 21 Dec 2026: sections 5 (electricity), 6 (consequence) and 7 (figures) drafted.
