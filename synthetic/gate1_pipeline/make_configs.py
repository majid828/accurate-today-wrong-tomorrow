"""Write NeuralHydrology configurations for Gate 1 (stage A or B).

    python make_configs.py --data-dir /path/to/phase0_data --out configs/ --seeds 20 [--start-seed 1]

Configurations: LSTM A (64 units) and B (128 units); local (one model per catchment, 5 catchments listed
in basins_local5.txt) and regional (all catchments, static attributes as inputs). Every run trains on
1983-2004, validates on 2005-2009 with early stopping, and keeps the weights of every epoch so that
evaluate_shifts.py can use the epoch with the best validation NSE.
Stage B (only if Gate 1 is inconclusive; DECISIONS.md):
    python make_configs.py --data-dir D --out configs_B_reg --what regional --seeds 40 --start-seed 41
    python make_configs.py --data-dir D --out configs_B_loc --what local --local-file basins_stageB_new15.txt --seeds 40
Half-noise sensitivity (reported only): --noise half --what regional, then use only the 64-unit (A) configs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ruamel.yaml import YAML          # NeuralHydrology's own YAML library

_yaml = YAML(typ="safe", pure=True)
_yaml.default_flow_style = False


def dump(cfg: dict, path: Path):
    with open(path, "w") as f:
        _yaml.dump(cfg, f)

STATIC = ["p_mean", "pet_mean", "aridity", "frac_snow", "high_prec_freq", "t_mean_obs", "fc", "lp", "k1", "tau_s"]
SIZES = {"A": 64, "B": 128}


def base_config(data_dir: Path, run_dir: Path) -> dict:
    return {
        "run_dir": str(run_dir),
        "train_start_date": "01/01/1983", "train_end_date": "31/12/2004",
        "validation_start_date": "01/01/2005", "validation_end_date": "31/12/2009",
        "test_start_date": "01/01/2010", "test_end_date": "31/12/2019",
        "device": "cuda:0",
        "validate_every": 1,
        "metrics": ["NSE"],
        "save_validation_results": False,
        "save_weights_every": 1,
        "early_stopping": True, "patience_early_stopping": 5, "minimum_epochs_before_early_stopping": 5,
        # NeuralHydrology 1.13.0 switches on its plateau learning-rate scheduler whenever early stopping is on
        # (Config.dynamic_learning_rate returns early_stopping) and then requires these two keys. A patience
        # equal to the epoch limit means the scheduler can never lower the rate, so training keeps the
        # registered constant learning rate of 1e-3. The factor is required but never applied.
        "patience_dynamic_learning_rate": 30, "factor_dynamic_learning_rate": 0.5,
        "model": "cudalstm", "head": "regression", "output_activation": "linear",
        "initial_forget_bias": 3, "output_dropout": 0.4,
        "optimizer": "Adam", "loss": "NSE", "learning_rate": 0.001,
        "batch_size": 256, "epochs": 30, "clip_gradient_norm": 1,
        "predict_last_n": 1, "seq_length": 730,
        "num_workers": 4, "log_interval": 5, "log_tensorboard": False, "log_n_figures": 0,
        "dataset": "generic", "data_dir": str(data_dir / "primary" / "hist"),
        "dynamic_inputs": ["prcp", "tmean", "srad"],
        "target_variables": ["qobs"],
        "clip_targets_to_zero": ["qobs"],
    }


def write_all(data_dir: Path, out: Path, n_seeds: int, start_seed: int = 1, noise: str = "primary",
              what: str = "all", local_file: str = "basins_local5.txt"):
    out.mkdir(parents=True, exist_ok=True)
    runs = out.parent / "runs"
    local = (data_dir / local_file).read_text().split()
    prefix = "gate1" if noise == "primary" else f"gate1-{noise}"     # sensitivity runs keep their own names
    paths = []
    for size, hidden in SIZES.items():
        for seed in range(start_seed, start_seed + n_seeds):
            if what in ("all", "regional"):
                cfg = base_config(data_dir, runs)
                cfg["data_dir"] = str(data_dir / noise / "hist")
                cfg.update(hidden_size=hidden, seed=seed, static_attributes=STATIC, validate_n_random_basins=100,
                           train_basin_file=str(data_dir / "basins_all.txt"),
                           validation_basin_file=str(data_dir / "basins_all.txt"),
                           test_basin_file=str(data_dir / "basins_all.txt"),
                           experiment_name=f"{prefix}_regional_{size}_seed{seed:03d}")
                p = out / f"{cfg['experiment_name']}.yml"
                dump(cfg, p); paths.append(p)
            for basin in (local if what in ("all", "local") else []):
                bfile = out / f"basin_{basin}.txt"
                bfile.write_text(basin + "\n")
                cfg = base_config(data_dir, runs)
                cfg["data_dir"] = str(data_dir / noise / "hist")
                cfg.update(hidden_size=hidden, seed=seed, validate_n_random_basins=1, train_basin_file=str(bfile),
                           validation_basin_file=str(bfile), test_basin_file=str(bfile),
                           experiment_name=f"{prefix}_local_{basin}_{size}_seed{seed:03d}")
                p = out / f"{cfg['experiment_name']}.yml"
                dump(cfg, p); paths.append(p)
    (out / "all_configs.txt").write_text("\n".join(str(p) for p in paths) + "\n")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out", default="configs", type=Path)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--start-seed", type=int, default=1)
    ap.add_argument("--noise", default="primary")
    ap.add_argument("--what", default="all", choices=["all", "regional", "local"])
    ap.add_argument("--local-file", default="basins_local5.txt", help="basin list in --data-dir for local models")
    a = ap.parse_args()
    ps = write_all(a.data_dir.resolve(), a.out.resolve(), a.seeds, a.start_seed, a.noise, a.what, a.local_file)
    print(f"wrote {len(ps)} configurations to {a.out}/ (list in all_configs.txt)")
