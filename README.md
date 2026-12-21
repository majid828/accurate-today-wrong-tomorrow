# Accurate today, wrong tomorrow

Code, pre-registered decision rules, results and manuscript for the paper *Accurate today, wrong tomorrow:
label-free stress tests predict which learned dynamical models fail under shift* (in preparation for
*Nature Machine Intelligence*).

**The question.** Many learned models of a dynamical system fit the historical record equally well, yet
behave differently once conditions change. We probe each trained model with controlled inputs (a pulse of
rain, a dry spell, a warm spell) and check whether its responses respect constraints the real system obeys:
conservation, sign, fading memory and magnitude. The violations form a stress score that needs no future
data. We test whether, among equally accurate models, the stress score predicts failure under distribution
shift better than validation accuracy and other label-free estimators.

## Status

| Stage | What | Status |
|---|---|---|
| Phase 0 | Synthetic catchments, stress-test library, validity check on the truth, simulation of the decision rule, training pipeline | done |
| Gate 1 | Seed-level test on 100 synthetic catchments (40 seeds, 2 LSTM sizes, 3 shifts) | rules registered; runs to do |
| Gate 2 | 531 CAMELS-US basins, four out-of-distribution splits | to do |
| Gate 3 | Hourly electricity demand | to do |

## Layout

```
synthetic/            Phase 0 and Gate 1 (synthetic catchments)
  DECISIONS.md        the registered Gate 1 rules (fixed before any model was trained)
  REPORT.md           Phase 0 results
  generator.py        HBV catchments, stochastic weather, shifts, observation error
  stress_tests.py     the interventional stress tests and their scoring
  oc_simulation.py    simulation of the Gate 1 decision rule (its operating characteristics)
  prepare_phase0.py   rebuilds the data, constants and test placements on any machine
  gate1_pipeline/     NeuralHydrology configs, Slurm scripts, evaluation, battery, decision
  tests/              7 tests (pytest)
  results/            Phase 0 result tables and the catchment figure
paper/                manuscript (LaTeX + BibTeX)
docs/research_plan.tex   the full research plan
```

## Running Gate 1 on a GPU cluster

```bash
git clone https://github.com/majid828/<this-repo>.git
cd <this-repo>
conda env create -f environment.yml        # or: pip install -r requirements.txt
conda activate stress-tests
cd synthetic
python -m pytest tests -q                  # 7 tests, under a minute
python prepare_phase0.py --out /scratch/$USER/phase0_data
```

Then follow `synthetic/gate1_pipeline/README.md`: decision-rule simulation, configs, training,
shift evaluation, stress battery and the decision. On a Slurm cluster use the `.sbatch` scripts; on a single
multi-GPU machine use `run_queue.py`, which spreads the jobs over the GPUs and can be stopped and resumed. Install the PyTorch build that matches the cluster's
CUDA version before `neuralhydrology` if the default one does not see the GPU.

## Pre-registration

`synthetic/DECISIONS.md` fixes the scored tests, the scores, the decision rule, the seed count and the rule
that sets the confidence level. It was registered in commit `dbc21e8` (21 December 2026), before any model
was trained; `git show dbc21e8:synthetic/DECISIONS.md` prints that version. Any later change is recorded in
its change log, with date and reason, before stage-A outcomes are analysed.

## Building the paper

```bash
cd paper
pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```

## Author

Majid Hussain Shah, Department of Geological Sciences, The University of Alabama.
