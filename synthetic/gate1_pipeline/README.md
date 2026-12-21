# Gate 1 pipeline (synthetic catchments)

Order of work on the cluster. Run everything from the `synthetic/` folder unless a step says otherwise.
`$PHASE0` is a scratch folder for the generated data (a few GB), for example `/scratch/$USER/phase0_data`.
The rules every step follows are in `../DECISIONS.md`.

0. **Tests** (CPU, under a minute): `python -m pytest tests -q`. All 7 must pass.
1. **Data** (CPU, about 10 s): `python prepare_phase0.py --out $PHASE0`
   writes the NeuralHydrology datasets (primary and half noise × hist, S1, S2, S3), the basin lists
   (including `basins_local20.txt` and `basins_stageB_new15.txt` for stage B), the catchment constants
   `const_<noise>.csv` and the placements `placements_<noise>.pkl`. It is seeded (catchments 2027,
   placements 1) and reproduces the Phase 0 files exactly. No CAMELS data are needed for Gate 1.
2. **Decision-rule simulation** (CPU, about half an hour on 32 cores):
   `python oc_simulation.py --reps 500 --boot 1000 --workers 32 --seeds 20 40 --out results/oc_full.csv`.
   It sets the confidence level (`../DECISIONS.md`, section 5) and must finish before any stage-A outcome is
   analysed. It can run while the models train.
3. **Configs**: `cd gate1_pipeline && python make_configs.py --data-dir $PHASE0 --out configs --seeds 40`
   gives 480 configurations: LSTM A (64 units) and B (128) × (1 regional model on 100 catchments with static
   attributes + 5 local models, one per catchment in `basins_local5.txt`), seeds 1–40. Training 1983–2004,
   validation 2005–2009 with early stopping (patience 5), sequence 730 d, NSE loss, Adam 1e-3.
   The half-noise sensitivity runs (reported only): `python make_configs.py --data-dir $PHASE0 --out
   configs_half --seeds 40 --noise half --what regional`, then train only the `_A_` (64-unit) files.
4. **Training** (GPU): `sbatch --array=1-$(wc -l < configs/all_configs.txt)%20 run_gate1.sbatch`.
   Edit the partition, account, time and environment lines first. (`nh-run` comes with
   `pip install neuralhydrology`; `python -m neuralhydrology.nh_run` also works.)
5. **Outcomes**: `python evaluate_shifts.py --runs runs --data-dir $PHASE0 --out gate1_outcomes.csv`
   picks each run's epoch by median validation NSE and evaluates it on 2010–2019 under hist, S1, S2, S3.
6. **Stress battery** (GPU): time one regional run first,
   `python run_battery.py --run runs/<one regional run> --phase0 $PHASE0 --outcomes gate1_outcomes.csv
   --device cuda:0 --limit 2 --out battery_timing.csv`, and set `--time` in `run_battery.sbatch` from it.
   Then `ls -d runs/*/ > runs.txt` and `PHASE0=$PHASE0 sbatch --array=1-$(wc -l < runs.txt)%20 run_battery.sbatch`.
   One full regional battery is 43.7 million 730-day LSTM windows (about 16 h on a 2-core CPU), so it needs
   the GPU.
7. **Decision**: `python analyse_gate1.py --outcomes gate1_outcomes.csv --battery battery/
   --oc ../results/oc_full_summary.csv --out gate1_result/` applies the registered rule and writes
   `gate1_decision.json`, `gate1_pairs.csv` and `gate1_scores.csv`. If the verdict is inconclusive, run stage B
   once (commands at the top of `make_configs.py`) and rerun this step on all runs.

## On one machine without Slurm (dualearth1: 2 × RTX 6000 Ada, 128 cores)

Steps 0–3 as above. Then, from `synthetic/gate1_pipeline` and inside `tmux` or `screen` (so a closed
terminal does not stop the queue):

```bash
# timing first: 2 regional and 10 local trainings
python run_queue.py train --gpus 0 1 --per-gpu 4 --first 12
# then all of them (the 12 already done are skipped)
python run_queue.py train --gpus 0 1 --per-gpu 4
python run_queue.py evaluate --phase0 $PHASE0 --gpus 0 1 --per-gpu 4
# battery timing on a few runs, in its own folder, then the full battery
python run_queue.py battery --phase0 $PHASE0 --gpus 0 1 --per-gpu 2 --first 2 --limit 2 --battery-dir battery_timing
python run_queue.py battery --phase0 $PHASE0 --gpus 0 1 --per-gpu 2
python analyse_gate1.py --outcomes gate1_outcomes.csv --battery battery/ --oc ../results/oc_full_summary.csv --out gate1_result/
# secondary analyses (reported, not deciding; DECISIONS.md section 6a)
python run_queue.py baselines --phase0 $PHASE0 --gpus 0 1 --per-gpu 4
python run_queue.py decompose --phase0 $PHASE0 --gpus 0 1 --per-gpu 1
python secondary_gate1.py --primary gate1_result/ --outcomes gate1_outcomes.csv --battery battery/ \
    --baselines baselines/ --sims sims/ --decomp decomp/ --phase0 $PHASE0 --out gate1_secondary/
```

Each job gets one GPU (`CUDA_VISIBLE_DEVICES`); `--per-gpu` jobs share it. The queue prints each job as it
ends with an estimate of the time left, writes one log per job in `logs/<step>/`, lists failures in
`logs/<step>/failed.txt`, and skips finished jobs when started again, so Ctrl+C is safe. If the GPUs are not
busy (`nvidia-smi`), raise `--per-gpu`; if memory runs short, lower it.

`nh_wrapper.NHModel` predicts each day from the 730 days ending on it, from a zero state, as
NeuralHydrology's tester does (checked against the tester: largest relative difference 6.2e-7 over 125
basin-days). Static attributes go in alphabetically, as NeuralHydrology feeds them.
