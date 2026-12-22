# Gate 1 decisions, fixed before any model is trained

Majid Hussain Shah, 21 December 2026.

These are the rules for Gate 1 (seed-level test on synthetic catchments). They were fixed after the Phase 0
checks on the true generator and the simulation of the decision rule, and before any stage-A model was
trained or any stage-A outcome was seen. It was committed together with the code listed at the end in
commit `dbc21e863c018e0b64f5ce3e7fc592190dd5b9a5` (short `dbc21e8`), the first commit of this repository. A change after this date goes in the change log at the bottom, with
its date and reason, and only before the stage-A outcomes are looked at.

## 1. Data

- 100 synthetic HBV catchments (generator seed 2027), daily 1980–2019. Training 1983–2004,
  validation 2005–2009, test 2010–2019.
- Shifts: S1 (precipitation × 0.85, temperature + 3 °C), S2 (wet days above the training 90th
  percentile × 1.2), S3 (seasons shifted by 30 days).
- **Noise: the primary level decides.** Precipitation log-normal error SD 0.15, 10% of wet days moved one
  day later; temperature error SD 1 °C; streamflow log-normal error SD 0.10; static attributes with
  20% error; BETA and PERC hidden from the models.
- The half-noise level is a sensitivity check only: regional configuration A, 40 seeds, analysed with the
  same rule and reported, never used for the decision.
- Models see the noisy inputs. The stress tests use the same noisy historical inputs. The outcome is
  NSE against the noisy streamflow (true flow plus the same streamflow error) in 2010–2019 under each
  shift.
- Data are rebuilt with `prepare_phase0.py` (placement seed 1, 50 placements per catchment and test).
- The full-size decision-rule simulation writes `results/oc_full.csv` and `results/oc_full_summary.csv`;
  the analysis reads the summary.

## 2. Models

One-layer LSTM in NeuralHydrology:
- Configuration A has 64 units; configuration B has 128.
- Sequence 730 days, NSE loss, Adam with learning rate 1e-3, batch 256, output dropout 0.4, at most 30
  epochs, early stopping with patience 5.
- The epoch is chosen by median validation NSE.
- Regional models use all 100 catchments with 10 static attributes. Local models use the five catchments
  in `basins_local5.txt` (syn010, syn030, syn054, syn060, syn094).

**Seeds: 40** (seeds 1–40). With 20 seeds the simulation gave stage-A power below 0.8 at a true Δρ of 0.3
(0.445 in the worst setting).

## 3. Scored tests

A test is scored only if the true generator passes it at 99% of placements or more
(`results/validity_check.csv`).

| Item | Test | Pass if | Truth passes |
|---|---|---|---|
| 1 | T1 conservation, small snow-free pulse | returned fraction ≤ 1.001 (physical bound) | 100% |
| 2 | T4 rain sign, four pulse sizes | negative response mass / pulse ≤ 0.01 | 100% |
| 3 | T6_snowfree, 120-day dry spell, flow receding, no day ≤ 1 °C in the previous 90 days | rise above running minimum ≤ 0.01 × mean flow | 100% |
| 4 | T3_end fading memory, four pulse sizes | mean \|r\| over days 701–730 ≤ 0.05 × peak \|r\| | 100% |
| 5 | T8 magnitude, pulse pair at the 90th percentile | max(0, R(α) − R(2α))/α ≤ 0 | 100% |
| 6 | T7 warm spell, +3 °C for 10 days | snow-free: total ≤ 0; snowy: total ≤ 0.02 × mean annual flow | 100% / 99.85% |

Not scored, because the true generator fails them:
- T1 against the runoff ratio plus a calibrated margin: 72% in the worst catchment.
- T3_growth (39.2%) and T3_tail (51.3%).
- T6 with 30 days above freezing (98.86%, 14 snowmelt catchments).

T3_end and T6_snowfree replace T3 and T6. Both were defined from the true generator alone.

## 4. Scores

- **S:** for each catchment, each item's mean violation is ranked across the seeds of one configuration
  (mid-ranks, 1 = fewest violations), and the ranks of items 1–6 are averaged. Lower is better.
- **S_P:** items 1–5.
- **S_nm** depends on the shift:
  - S1: items 1, 2, 4 and 5.
  - S2: items 1, 2, 3, 4 and 6, with items 2 and 4 on small pulses only.
  - S3: all items.

## 5. Decision rule

- **Equally accurate:** seeds within 0.02 validation NSE of the best, per configuration and catchment.
  All seeds are used if fewer than 10 qualify.
- **Correlations:** Spearman within each catchment–shift pair, oriented so larger is better
  (ρ(S) is minus the correlation of S with future NSE).
- **Δρ** is the mean over pairs of ρ(S) − ρ(val).
- **Interval:** crossed bootstrap over seeds and catchments, 2,000 replicates, mid-ranks, bootstrap seed
  2027.
- **Interval level:** 95% if the full-size simulation (500 replicates × 1,000 draws) gives coverage
  ≥ 0.93 in every setting at 40 seeds. Otherwise, the smaller of 97.5% and 99% whose coverage is ≥ 0.95.
  The chosen level's false-pass rate at Δρ = 0 must be ≤ 0.05. The reduced run gave coverage of 0.935
  at 95% and 0.965 at 97.5%. The full-size run must finish before any stage-A outcome is analysed.
- **Pass:** for regional configuration A, Δρ ≥ 0.2, the interval above 0, and ρ(S) > ρ(val) in at least
  60% of pairs. Configuration B must confirm with Δρ > 0 and its interval above 0.
- **Fail:** the interval includes 0, or Δρ < 0.1.
- **Inconclusive:** anything else. Then run stage B once, and apply the same rule to stages A and B pooled:
  - Regional seeds 41–80, for both configurations.
  - Local models for the 15 further catchments in `basins_stageB_new15.txt`, seeds 1–40, both sizes.
  - Inconclusive after stage B counts as not passed.
- **Claim A** if S_nm, pooled over the S1 and S2 pairs, has Δρ > 0 with its interval above 0. Otherwise
  claim B.

The rule is implemented in `analyse_gate1.py`, using `oc_simulation.analyse` and `oc_simulation.decide`.

## 6. Reported, not deciding

- Local models and the half-noise runs.
- Spread (H1), for local and regional models:
  - the median across pairs of the across-seed SD of future NSE (threshold 0.05);
  - the median across catchments of the across-seed coefficient of variation of the water returned by
    a small pulse (threshold 0.2).
  - If both fall below their thresholds, regional seeds do not differ enough, and architecture and zoo
    levels carry the claim.
- Secondary baselines and ensembles of five: water-balance error, input-gradient norm, elasticity, distance
  from the seed median, and ensembles by stress, accuracy and at random. They are computed later and
  compared one at a time with Holm correction.

### 6a. Secondary definitions (added 21 Dec 2026, before any outcome was computed)

Implemented in `gate1_pipeline/secondary_gate1.py`, from the outputs of `evaluate_shifts.py`,
`run_baselines.py`, `decompose.py` and `analyse_gate1.py`. Every comparison uses the primary rule's
equally accurate seeds, within-pair Spearman correlations and crossed bootstrap (2,000 replicates,
bootstrap seed 2028) at the primary rule's interval level, and every baseline is oriented so that
larger is better.

- **Water balance:** minus the absolute relative error of total flow over the training years
  (1983-2004), model against noisy observations.
- **Input-gradient norm:** minus the mean, over 100 days drawn once from the training years (seed 2027,
  the same days for every model and catchment), of the Frobenius norm of the gradient of the day's
  normalised prediction with respect to its normalised 730-day input window.
- **Elasticity plausibility:** the model's precipitation elasticity of mean flow (rain x 1.1 over the
  training years) and temperature sensitivity (temperature + 1 C, fraction per C), against the values
  from interannual variability of the noisy record (water years Oct 1983 - Sep 2004, OLS of relative
  annual flow anomalies on relative rain and temperature anomalies). Baseline: minus the Euclidean
  distance of the two differences, each divided by the OLS standard error of the observed value.
- **Ensemble deviation:** minus the RMSE between a model's future-period flow and the daily median of the
  equally accurate seeds' flows, divided by the SD of that median. It uses unlabelled future inputs.
- **Compute-matched selections:** per pair, the future NSE of the mean flow of the stress top 5 (lowest S;
  ties to higher validation NSE), the accuracy top 5 (highest validation NSE; ties to lower S),
  1,000 random fives (seed 2028) and all equally accurate seeds. Tested: stress top 5 minus accuracy top 5;
  the stress top 5's percentile among the random fives minus 0.5; stress top 5 minus all seeds
  (bootstrap over catchments).
- **Violation decomposition:** the battery is run on the mean of all the configuration's evaluated seeds,
  at every 5th placement of each catchment and test (10 of 50); its violations are the shared part, and
  the mean member violation at the same placements minus it is the seed-specific part. Tested: each part
  greater than 0 (one-sided, bootstrap over catchments).
- **Holm family**, per configuration: S against each of the four baselines, S_P against validation NSE,
  the three selection tests and the two decomposition tests (two-sided bootstrap p-values, one-sided for
  the decomposition).
- **Secondary outcomes**, a second Holm family: S against validation NSE with the outcome replaced by
  KGE, RMSE, or the absolute error in the projected change of mean flow or of the 5th percentile of daily
  flow (model change from the historical to the shifted test period, minus the noise-free generator's,
  over the generator's historical value).
- **Also reported:** H1 per shift; a mixed model OOD error ~ S + ID error + shift with a random intercept
  per catchment (1 - NSE, kept seeds, S standardised); regret of choosing the top 1 and top 5 by S or by
  validation NSE; AUROC of S and of validation NSE for catastrophic failure (test NSE in the historical
  period minus future NSE above 0.2), pooled over kept seeds and pairs.
- **Flow percentiles:** "Q5" is the 5th percentile of daily flow (low flow) and "Q95" the 95th (high flow).

## 7. Known limit, stated now

When seed effects are strongly shared across catchments (shared variance 0.5 in the simulation), the rule
fails a true Δρ of 0.3 at stage A in 17% of replicates even with 40 seeds (97.5% level). How strongly
seed effects are shared in real regional LSTMs is not known in advance.

## 8. Code

Registered by commit `dbc21e8` (`git show dbc21e8:synthetic/DECISIONS.md` prints the registered version).
Paths are relative to `synthetic/`.

SHA-256 prefixes of the files this file refers to, at registration:

| SHA-256 (first 16) | File |
|---|---|
| a94cd9a8b69412f2 | generator.py |
| cec2d1c0a8db3c3f | stress_tests.py |
| b574c36774b9a45c | oc_simulation.py |
| 21106e39102c1549 | prepare_phase0.py |
| 70817285cf62fd8a | gate1_pipeline/make_configs.py |
| 72fa268d9a9dac75 | gate1_pipeline/evaluate_shifts.py |
| 258cb16f8e42956d | gate1_pipeline/nh_wrapper.py |
| e0bac61332c801a9 | gate1_pipeline/run_battery.py |
| 661d1d7028216fe5 | gate1_pipeline/analyse_gate1.py |
| e29c1a345911d193 | tests/test_phase0.py |
| 0b4a6b0b70efa8cc | tests/test_analyse_gate1.py |

## Change log

- 21 Dec 2026: first version.
- 21 Dec 2026, clerical: the registration is identified by commit `dbc21e8` instead of the tag
  `gate1-prereg`, which could not be pushed. No rule changed.
- 21 Dec 2026, operational: added `gate1_pipeline/run_queue.py` (runs the jobs on one machine with several
  GPUs, without Slurm; new file f718152200e97bc7). `evaluate_shifts.py` gained a single-run mode
  and now takes the noise level of the shifted data from the run's own config, so half-noise runs are scored
  on half-noise shifts (1854e2ed83524253); `run_battery.py` likewise takes the run's
  own noise level and writes its table only when complete (169208988c231f43). No model
  had been trained. No rule changed.
- 21 Dec 2026, operational: NeuralHydrology 1.13.0 turns on its plateau learning-rate scheduler whenever
  early stopping is on, and then requires `patience_dynamic_learning_rate` and
  `factor_dynamic_learning_rate`; without them every training stopped at start-up. `make_configs.py`
  now sets the patience to 30, the epoch limit, so the scheduler can never lower the rate and training
  keeps the registered constant learning rate of 1e-3 (04ce914d4ac19068). New test
  `tests/test_configs.py` checks the configs against NeuralHydrology (b36e5ef9a964a15b).
  `run_queue.py` prints the end of the log of the first failed jobs (355d86f3e6590ede). No model had
  been trained. No rule changed.
- 21 Dec 2026, addition (secondary, not deciding): section 6a fixes the definitions of the secondary
  analyses before any outcome was computed. New: `gate1_pipeline/secondary_gate1.py` (cfcfbe785b04561b),
  `run_baselines.py` (f665f7a7a7bc18d8), `decompose.py` (ca7c238f3c2376e5), tests
  `tests/test_secondary_gate1.py` (1c278fc2e3efd481). `evaluate_shifts.py` (5b248c540d8e0217) also
  writes RMSE, KGE, flow statistics, the training-years water-balance error and each run's daily
  simulations; it clips simulated flow at zero as NeuralHydrology does before its NSE, so test NSE is
  unchanged. `nh_wrapper.py` (8a3112c71014c7dd) gains whole-period runs, input gradients and an
  ensemble model; `run_queue.py` (42eaf24a97ce6018) gains the baselines and decompose steps.
  `analyse_gate1.py`, `stress_tests.py` and the primary rule are unchanged.
- 21 Dec 2026, operational: `ist.py` (d385a064772f9547), the domain-general battery and data-derived
  recipes for later phases; `tests/test_ist.py` (999e8394d049f5c5) checks that it reproduces
  `stress_tests.run_battery` exactly. Not used by Gate 1.
- 21 Dec 2026, operational: `ist.py` (721695a445b413fc) gains per-site start-day masks for placements
  (`allowed`, `sites`), used by the CAMELS-US splits and the remedy, and loses two unused variables;
  `tests/test_ist.py` still shows that it reproduces `stress_tests.run_battery` exactly. Not used by Gate 1.
- 21 Dec 2026, operational: during Gate 1 training the shared system disk of dualearth1 filled, and
  trainings that started then failed (nine logs show "No space left on device"; the queue's list of
  failed jobs also holds earlier failures). After space was freed, every training without a finish
  marker was rerun unchanged, with its registered config and seed; the final pass ran 122 trainings
  with no failure, and all 480 finished. No outcome had been computed, failed attempts' folders are
  ignored (runs are taken from the finish markers), and no rule changed.
- 22 Dec 2026, operational: the first battery timing on dualearth1 ran out of GPU memory at 8,192
  windows per forward pass (about 30 GB per pass). `run_queue.py` now passes 2,048 by default and asks
  PyTorch for expandable memory segments; `run_battery.sbatch` uses 2,048 too. The batch size only splits
  independent windows into chunks, so the battery is unchanged. No outcome had been analysed, and no rule
  changed.
- 22 Dec 2026, bug fix (secondary, not deciding): the mixed model of section 6a returned an error on the
  real runs instead of a fit: a local variable named `C` (the number of catchments) in
  `secondary_gate1.mixed_model` hid patsy's `C()` in the formula `ood_err ~ S_z + id_err + C(shift)`.
  The variable is renamed; the model, its data and its formula are unchanged. New test
  `test_mixed_model_fits`. The primary decision does not use the mixed model.
