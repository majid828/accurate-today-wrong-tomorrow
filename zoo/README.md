# Model zoo (Phases 3-6)

One PyTorch trainer for the five model families of the plan, used for the synthetic zoo, CAMELS-US, the
remedy and electricity demand. Gate 1 keeps its NeuralHydrology pipeline (`synthetic/gate1_pipeline`).

| File | What it does |
|---|---|
| `data.py` | multi-site records and NeuralHydrology-style normalisation |
| `models.py` | LSTM, causal Transformer (ALiBi), S4D, TCN, lagged MLP; two sizes each |
| `train.py` | training (NSE loss, early stopping, weights every epoch), best epoch, prediction |
| `wrapper.py` | a trained run with the stress-test interface of `synthetic/ist.py`; ensembles |
| `sweep.py` | the learning-rate rule (3 rates, small size, seed 1) and the 50-run zoo |
| `adapters.py` | what a dataset provides to the jobs (synthetic catchments here) |
| `jobs.py`, `queue.py` | evaluate, battery, baselines and decompose per run, on several GPUs |
| `analyse_zoo.py` | zoo-, architecture- and ensemble-level (H1b) tests |
| `setup_synthetic.py` | writes the synthetic zoo's configs and experiment files |
| `check_against_nh.py` | trains the LSTM with NeuralHydrology and with this trainer, and compares |
| `dryrun.py` | a small CPU run of the whole chain |

## Synthetic zoo on dualearth1

```bash
cd ~/accurate-today-wrong-tomorrow
python -m zoo.setup_synthetic --phase0 ~/phase0_data --root ~/synzoo
python -m zoo.queue train --experiment ~/synzoo/sweep.json --gpus 0 1 --per-gpu 4        # 15 runs
python -m zoo.sweep zoo --base ~/synzoo/base.json --prefix synzoo --runs ~/synzoo/runs --out ~/synzoo/configs_zoo
python -m zoo.queue train     --experiment ~/synzoo/zoo.json --gpus 0 1 --per-gpu 4      # 50 runs
python -m zoo.queue evaluate  --experiment ~/synzoo/zoo.json --gpus 0 1 --per-gpu 4
python -m zoo.queue battery   --experiment ~/synzoo/zoo.json --gpus 0 1 --per-gpu 2
python -m zoo.queue decompose --experiment ~/synzoo/zoo.json --gpus 0 1 --per-gpu 1
python -m zoo.analyse_zoo --experiment ~/synzoo/zoo.json --level <level from gate1_decision.json>
```

Tests: `python -m pytest zoo/tests -q` (about a minute on a CPU).
