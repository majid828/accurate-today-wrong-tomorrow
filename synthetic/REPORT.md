# Phase 0 report: synthetic catchments, stress tests and the Gate 1 decision rule

Phase 0 builds and checks everything that Gate 1 needs before any model is trained: the synthetic
catchments, the stress-test library, the operating characteristics of the Gate 1 decision rule, and the
training pipeline. All numbers below come from runs in this project; the decision-rule simulation is the
reduced version (200 replicates × 500 bootstrap draws per setting), and the full-size run belongs on the cluster.

## 1. Synthetic catchments (`generator.py`, `prepare_phase0.py`)

100 HBV catchments (seed 2027), daily 1980–2019; training 1983–2004, validation 2005–2009, test
2010–2019. Half the catchments have a linear slow store and half a power-law one (exponent 1.5–2.5); the
slow time scale τ_s is log-uniform over 10–150 d. Scenarios: S1 (P × 0.85, T + 3 °C), S2 (wet days above
the training 90th percentile × 1.2), S3 (seasons shifted by 30 days). Two observation-noise levels
(primary, and half of it) add errors to rainfall (including a one-day timing shift on 10% of wet days),
temperature and streamflow. Storage parameters reach the models only as noisy static attributes; two
(BETA, PERC) are hidden.

The water balance closes to a relative error of 7–9e-15 in every scenario. In the training period, aridity
spans 0.19–2.10 (median 0.79), the runoff ratio 0.04–0.82, the snow fraction 0–0.60 and the baseflow index
0.21–0.77; no catchment lies outside the Budyko limits, and the baseflow index rises with τ_s (Spearman 0.24).

![Synthetic catchments](results/catchment_check.png)

Budyko diagram, flow-duration curves and baseflow index against τ_s for the 100 training-period records.

`prepare_phase0.py` rebuilds the whole data folder on the cluster, with the constants and placements the
stress tests use. It reproduces this project's files exactly: data, attributes and constants identical, and
the placements identical for every test (they were drawn with seed 1).

## 2. Stress-test library (`stress_tests.py`)

Unit test (10 catchments): a correct linear reservoir passes every test, and each broken model fails the
test aimed at it (gain 1.4 fails T1; a negative lobe fails T4; a second hump fails T3; a flow rise in dry
spells fails T6; flow that grows with warming fails T7 snow-free; a saturating response fails T8).

Validity check on the true model (83,233 paired runs), from `results/validity_check.csv`:

| Test | Threshold | Pass rate | Worst catchment | Enters the score |
|---|---|---|---|---|
| T1, runoff ratio + calibrated margin | rr + 0.68 | 0.990 | 0.72 | no |
| T1, physical bound | 1.0 (+0.001) | 1.000 | 1.00 | yes |
| T3_growth | 0.05 | 0.392 | 0.03 | no |
| T3_tail | 0.10 | 0.513 | 0.00 | no |
| T3_end (proposed) | 0.05 | 1.000 | 1.00 | yes |
| T4 | 0.01 | 1.000 | 1.00 | yes |
| T6 | 0.01 | 0.989 | 0.76 | no |
| T6_snowfree (proposed) | 0.01 | 1.000 | 1.00 | yes |
| T7 snow-free | 0 | 1.000 | 1.00 | yes |
| T7 snowy | 0.02 | 0.999 | 0.94 | yes |
| T8 | 0 | 1.000 | 1.00 | yes |

The true model itself fails T3_growth and T3_tail (56–62% of its pulse responses grow again after the
peak) and T6 in 14 catchments (median snow fraction 0.48). So, as the plan requires, T3 and
T6 are dropped as written, and T1 uses the physical bound. The replacements T3_end and T6_snowfree are
proposals that need your advisors' approval (below). They were fixed from the true model alone, before any
learned model was seen.

Fixed today: the library's default tolerances had no entries for T3_end and T6_snowfree, so they defaulted
to 0. They are now 0.05 and 0.01, the thresholds of the validity check.

## 3. Gate 1 decision rule: operating characteristics (`oc_simulation.py`, `results/oc_results.csv`)

The simulation draws, for 100 catchments × 3 shifts, each seed's validation NSE, stress score, non-mimicking
score and future NSE from a one-factor model around the seed's robustness. A share `icc` of every term is
shared by all catchments (as in a regional model). The latent correlations are calibrated so that
the rank correlations on the equally accurate seeds hit their targets (checked: ρ(val) 0.303 and ρ(S) 0.599
for targets 0.3 and 0.6). It then applies the full rule: equally-accurate filter, Δρ ≥ 0.2 with the
crossed-bootstrap interval above 0, the 60% rule, confirmation by configuration B, and one second stage
with the seeds doubled and pooled. Settings: Δρ ∈ {0, 0.1, 0.2, 0.3} × ρ(val) ∈ {0, 0.3} ×
icc ∈ {0.2, 0.5} × 20 or 40 seeds.

Final pass rate (after both stages) and stage-A pass rate, at true Δρ = 0.3:

| Seeds | Interval | Final pass, worst setting | Stage-A pass, worst setting | Min. coverage |
|---|---|---|---|---|
| 20 | 95% | 0.530 | 0.445 | 0.925 |
| 20 | 97.5% | 0.460 | 0.360 | 0.955 |
| 40 | 95% | 0.855 | 0.705 | 0.935 |
| 40 | 97.5% | 0.800 | 0.660 | 0.965 |
| 40 | 99% | 0.690 | 0.565 | 0.970 |

The worst setting is always ρ(val) = 0 with icc = 0.5. With icc = 0.2, stage A passes a true Δρ of 0.3 in
94.5–99.5% of replicates even at 20 seeds (95% and 97.5% intervals).

**What the plan's rules give.**
- *Seeds: 40.* At 20 seeds, stage-A power at Δρ = 0.3 falls below 0.8 (0.445 at 95%).
- *Interval level: unresolved at this size.* At 40 seeds the 95% interval meets the coverage rule (≥ 0.93)
  by only 0.005, inside the Monte Carlo error of 200 replicates (about ±0.016), whereas 97.5% meets it
  with room (0.965) and costs about 5 points of power. The full-size run (500 × 1000) should decide. Until then, 97.5% is the
  safe reading.

**False passes (step 8 check).** At true Δρ = 0, no replicate of 800 passed at 97.5% (either seed
count; one-sided 95% upper bound 0.37%). At 95% with 20 seeds, 1 of 800 passed (upper bound 0.59%). All
are far inside the 5% limit. A true effect below the threshold (Δρ = 0.1) passes in at most 1.0% of
replicates with 40 seeds at 97.5% (3.0% at 95%).

**Claim A.** The non-mimicking score is built to be no better than validation NSE, and it beat validation
in at most 2.5% of replicates of any setting (97.5%, 40 seeds). The paired-shift version of the stress score
did so in 80–100% of replicates at Δρ = 0.3.

**One thing to know before Gate 1.** When seed effects are strongly shared (icc = 0.5), the rule often
*fails* a real effect rather than calling it inconclusive. In that setting, at Δρ = 0.3 and the 97.5% level, 47% of
replicates fail at stage A with 20 seeds, and 17% with 40. How strongly seed effects are shared across catchments in real
regional LSTMs is unknown. The stage-A runs themselves will show it, but the rule is fixed before they are
seen.

## 4. Gate 1 training pipeline (`gate1_pipeline/`)

- `make_configs.py` writes 12 NeuralHydrology configurations per seed (LSTM 64 and 128 × 1 regional + 5
  local), so 240 for 20 seeds or 480 for 40; `example_config_regional_A_seed001.yml` shows one.
- `run_gate1.sbatch` trains them as a Slurm array.
- `evaluate_shifts.py` picks each run's epoch by median validation NSE and evaluates it on 2010–2019 under
  hist, S1, S2 and S3.
- `nh_wrapper.py` lets the stress library run a trained model.
- `run_battery.py` and `run_battery.sbatch` run the battery per model.
- `README.md` gives the order of work.

Checks run here, on CPU, on a one-epoch regional model of the 5 local catchments:
- Training ran in 41 s.
- The shift evaluation gave 20 rows, and its test NSE differed by scenario, so each scenario's forcing was used.
- The wrapper reproduced NeuralHydrology's own tester to within 6.2e-7 (relative) over 125 basin-days, once
  the static attributes went in alphabetically, as NeuralHydrology orders them.
- The battery script ran end to end: 35 placements, 110 rows, 50 s.

**Compute.** The wrapper predicts each day from its own 730-day window, so one full battery on one
regional model is 43.7 million LSTM windows. That is about 16 h at this machine's CPU rate (770 windows/s),
so the battery is GPU work. With 40 seeds the whole battery is roughly 3.7 billion windows. Time one
regional run on your GPU first (`--limit 2`) and set the job length from that.

**Tests.** `tests/test_phase0.py` (5 tests, about 10 s, all pass) re-checks the water balance, the
weighted rank correlation against scipy, the calibration, and that the library passes a correct model and
catches a broken one.

## 5. Decisions for you and your advisors

1. **T1 bound:** use the physical bound (returned fraction ≤ 1) instead of runoff ratio + margin, which the
   true model itself breaks in 28% of placements in its worst catchment.
2. **T3 and T6:** replace T3 (growth and tail) with T3_end, and T6 with T6_snowfree. Both proposals pass
   the true model everywhere.
3. **Noise levels:** your step in the plan; the data are built for primary and half noise.
4. **Interval level at 40 seeds:** 95% or 97.5%, to be settled by the full-size simulation. 97.5% is the
   safe choice.
5. **Seed-shared variance:** at icc = 0.5 even 40 seeds give only 0.66–0.71 stage-A power at Δρ = 0.3. If
   your advisors expect strong sharing, they may want this in the pre-registration as a known limit.

## 6. Not done yet

- The full-size simulation: `python oc_simulation.py --reps 500 --boot 1000 --workers 32 --seeds 20 40`.
- A timing run of the battery on a GPU.
- The Gate 1 analysis script, which turns the battery tables and outcomes into stress scores and applies
  the rule (the rule's code is in `oc_simulation.py`: `analyse` and `decide`).
