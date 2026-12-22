# Running the whole study on dualearth1

Every command the paper needs, in the order the gates allow. Each stage writes its results into one tree,
`results/` at the repository root (`figures/layout.py` lists every file), from which `figures/` draws the
figures and fills the manuscript. Nothing here changes a registered rule.

**Gating.** Gate 1's rules are frozen (`synthetic/DECISIONS.md`, tag `gate1-prereg`). The rules of Phases 3-6
(`DECISIONS_phase3-6.md`) must be frozen by a commit **before any CAMELS-US or electricity out-of-distribution
result is computed**: stage 2 below ends with that commit. Training and in-distribution evaluation may start
earlier; `camels.analyse_gate2`, `power.analyse_gate3`, `zoo.analyse_remedy` on CAMELS-US and the hindcasts may
not.

**Timing.** Each GPU stage starts with a timing run (`--first N`); multiply its time per job by the number of
jobs before launching the rest. The dry runs on this repository's stand-in data (2 CPU cores) took minutes per
chain; they show that every step runs, not how long the real ones take.

```bash
export REPO=~/accurate-today-wrong-tomorrow R=$REPO/results
export PHASE0=/scratch/$USER/phase0_data CAMELS=/path/to/CAMELS_US     # NeuralHydrology's CAMELS-US folder
cd $REPO && git pull
pip install statsmodels cma pyarrow cdsapi                               # new since Gate 1
for t in synthetic/tests theory/tests camels/tests zoo/tests power/tests consequence/tests figures/tests; do
  python -m pytest $t -q; done
```

## 1. Gate 1 (synthetic catchments, running)

Follow `synthetic/gate1_pipeline/README.md` (training, outcomes, battery, decision, secondary analyses), with
these output folders:

```bash
cd $REPO/synthetic/gate1_pipeline
python analyse_gate1.py --outcomes gate1_outcomes.csv --battery battery/ --oc ../results/oc_full_summary.csv \
    --out $R/gate1/primary
python secondary_gate1.py --primary $R/gate1/primary --outcomes gate1_outcomes.csv --battery battery/ \
    --baselines baselines/ --sims sims/ --decomp decomp/ --phase0 $PHASE0 --out $R/gate1/secondary
cp gate1_outcomes.csv $R/gate1/outcomes.csv
mkdir -p $R/oc && cp ../results/oc_full_summary.csv ../results/oc_full_calibration.csv $R/oc/
cd $REPO && python -m figures.exemplar --scores $R/gate1/primary/gate1_scores.csv --runs synthetic/gate1_pipeline/runs \
    --sims synthetic/gate1_pipeline/sims --phase0 $PHASE0 --kind nh --out $R/gate1/exemplar.npz --device cuda:0
LEVEL=$(python -c "import json; print(json.load(open('$R/gate1/primary/gate1_decision.json'))['level'])")
```

## 2. Before the freeze (CPU)

```bash
python synthetic/oc_gates23.py gate2 --reps 200 --boot 1000 --workers 64 --out $R/oc/oc_gate2.csv
python -m power.download pudl --out ~/power_raw && python -m power.download census --out ~/power_raw
python -m power.download era5 --out ~/power_raw --workers 4                # needs ~/.cdsapirc (Copernicus account)
python -m power.setup --raw ~/power_raw --root ~/power_runs                # prints the authorities kept
mkdir -p $R/power/constraints && cp ~/power_runs/constraints/{info_*.json,exclusions_*.csv,const_*.csv} $R/power/constraints/
python synthetic/oc_gates23.py gate3 --reps 200 --boot 1000 --workers 64 --authorities <kept> --out $R/oc/oc_gate3.csv
```

Then, in `DECISIONS_phase3-6.md`: check the `EVENTS` dates in `power/data.py` against the FERC-NERC and CAISO
reports; add the Gate 2 and 3 operating characteristics (`$R/oc/oc_gate*_summary.csv`); change "Status: draft"
to "frozen"; and commit and push (`git commit -m "Freeze Phases 3-6 rules"`). Record the hash in the manuscript's
pre-registration paragraph.

## 3. Theory (CPU, plus two trained models)

```bash
python -m theory.linear_suite --out $R/theory --models 200
python -m theory.certificates --run synthetic/gate1_pipeline/runs/<one regional A run> --kind nh --phase0 $PHASE0 \
    --out $R/theory/certificates_lstm.csv --device cuda:0
python -m theory.certificates --run ~/zoo_runs/runs/syzoo_transformer_small_seed001 --kind zoo --phase0 $PHASE0 \
    --out $R/theory/certificates_transformer.csv --device cuda:0         # after stage 4
```

## 4. Phase 3a: synthetic model zoo

```bash
python -m zoo.setup synthetic-zoo --phase0 $PHASE0 --root ~/zoo_runs
python -m zoo.queue train --experiment ~/zoo_runs/exp_sweep.json --gpus 0 1 --per-gpu 4     # 15 sweep runs
python -m zoo.sweep zoo --base ~/zoo_runs/base.json --prefix syzoo --runs ~/zoo_runs/runs --out ~/zoo_runs/configs_zoo
for s in train evaluate battery decompose; do
  python -m zoo.queue $s --experiment ~/zoo_runs/exp.json --gpus 0 1 --per-gpu 4; done
python -m zoo.analyse_zoo --experiment ~/zoo_runs/exp.json --level $LEVEL
mkdir -p $R/zoo/synthetic && cp ~/zoo_runs/out/zoo_result.json $R/zoo/synthetic/
```

## 5. Gate 2: CAMELS-US

```bash
python -m camels.setup --camels $CAMELS --root ~/camels_runs --workers 64
mkdir -p $R/camels/constraints && cp ~/camels_runs/constraints/margin_*.json $R/camels/constraints/
for split in dsst humid_arid extremes prepost; do
  for s in train evaluate battery baselines mcdropout; do
    python -m zoo.queue $s --experiment ~/camels_runs/exp_$split.json --gpus 0 1 --per-gpu 4; done; done
# zoo on dsst and prepost (rates from one sweep on dsst)
python -m zoo.queue train --experiment ~/camels_runs/zoo_sweep.json --gpus 0 1 --per-gpu 4
for split in dsst prepost; do
  python -m zoo.sweep zoo --base ~/camels_runs/zoo_base_$split.json --prefix camzoo_$split --sweep-prefix camzoo \
      --runs ~/camels_runs/runs --out ~/camels_runs/configs_zoo_$split
  for s in train evaluate battery; do python -m zoo.queue $s --experiment ~/camels_runs/zoo_$split.json --gpus 0 1; done
done
# only after the freeze commit:
python -m camels.analyse_gate2 --experiments ~/camels_runs/exp_*.json --level $LEVEL --out $R/camels/gate2
for split in dsst prepost; do
  python -m zoo.analyse_zoo --experiment ~/camels_runs/zoo_$split.json --level $LEVEL
  mkdir -p $R/camels/zoo_$split && cp ~/camels_runs/out_zoo_$split/zoo_result.json $R/camels/zoo_$split/; done
```

One sweep sets the rates of both zoos (`--sweep-prefix camzoo`); each zoo has its own prefix, so their runs
do not share names.

## 6. Gate 3: electricity demand

```bash
for split in extreme_seasons held_out_regions; do
  for s in train evaluate battery baselines mcdropout; do
    python -m zoo.queue $s --experiment ~/power_runs/exp_${split}_seeds.json --gpus 0 1 --per-gpu 4; done; done
python -m zoo.queue train --experiment ~/power_runs/zoo_sweep.json --gpus 0 1 --per-gpu 4
for split in extreme_seasons held_out_regions; do
  python -m zoo.sweep zoo --base ~/power_runs/zoo_base_$split.json --prefix pwzoo_$split --sweep-prefix pwzoo \
      --runs ~/power_runs/runs --out ~/power_runs/configs_zoo_$split
  for s in train evaluate battery; do python -m zoo.queue $s --experiment ~/power_runs/zoo_$split.json --gpus 0 1; done
done
# only after the freeze commit:
python -m power.analyse_gate3 --seeds ~/power_runs/exp_extreme_seasons_seeds.json --zoo ~/power_runs/zoo_extreme_seasons.json \
    --seeds-regions ~/power_runs/exp_held_out_regions_seeds.json --zoo-regions ~/power_runs/zoo_held_out_regions.json \
    --level $LEVEL --out $R/power/gate3
```

## 7. Phase 4: training with the tests

```bash
python -m zoo.setup remedy --phase0 $PHASE0 --zoo-root ~/zoo_runs --camels-root ~/camels_runs --root ~/remedy_runs
for e in synthetic_lstm camels_dsst_lstm camels_extremes_lstm camels_dsst_transformer camels_dsst_s4d; do
  X=~/remedy_runs/$e
  python -m zoo.remedy setup --exp $X/exp.json --workers 32
  case $e in *_lstm) python -m zoo.augment --exp $X/exp.json --roles "$(python -c "import json;print(json.dumps(json.load(open('$X/base.json'))['roles']))")";; esac
  python -m zoo.queue train --experiment $X/exp.json --gpus 0 1 --per-gpu 4                       # the grid
  FLAGS=$(python -c "import json;r=json.load(open('$X/exp.json'))['remedy'];print(' '.join(['--families',r['family'],'--kinds',*r['kinds']]+(['--comparators'] if r['comparators'] else [])+(['--ablations'] if r['ablations'] else [])))")
  python -m zoo.remedy_sweep final --base $X/base.json --exp $X/exp.json --prefix rem_$e --runs $X/runs \
      --out $X/configs_final --grid-list $X/configs_grid/list.txt $FLAGS
  python -c "import json,sys;p='$X/exp.json';e=json.load(open(p));e['configs']='$X/configs_final/all.txt';json.dump(e,open(p,'w'),indent=2)"
  python -m zoo.queue train --experiment $X/exp.json --gpus 0 1 --per-gpu 4
  python -m zoo.queue evaluate --experiment $X/exp.json --gpus 0 1 --per-gpu 4
  python -m zoo.analyse_remedy --experiment $X/exp.json --choices $X/configs_final/choices.json --out $R/remedy/$e
done
```

The CAMELS-US experiments' analysis waits for the freeze commit, like Gate 2.

## 8. Phase 6: consequence

```bash
python -m consequence.analyse synthetic --scores $R/gate1/primary/gate1_scores.csv --outcomes $R/gate1/outcomes.csv \
    --out $R/consequence/synthetic --remedy-outcomes ~/remedy_runs/synthetic_lstm/out/outcomes.csv   # stress, seeds 11-15
for split in dsst prepost; do
  python -m consequence.analyse hindcast --experiment ~/camels_runs/exp_$split.json --out $R/consequence/camels \
      $( [ $split = dsst ] && echo --remedy-experiment ~/remedy_runs/camels_dsst_lstm/exp.json ); done
```

## 9. Figures and the manuscript

```bash
python -m figures.make_all --results $R --out paper/figures
python -m figures.fill_manuscript --results $R --paper paper
cd paper && pdflatex manuscript && bibtex manuscript && pdflatex manuscript && pdflatex manuscript
```

A panel whose results are missing is drawn as a labelled empty box and a missing number stays a grey
placeholder, so the paper can be rebuilt after every stage. Commit `results/`, `paper/figures/` and
`paper/results.tex` with the release.
