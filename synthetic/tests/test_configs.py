"""Checks that the generated training configurations are complete for NeuralHydrology 1.13.0.

The NeuralHydrology check is skipped where the package is not installed; on the GPU machine it runs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ruamel = pytest.importorskip("ruamel.yaml")      # NeuralHydrology's YAML library, used by make_configs
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gate1_pipeline"))
import make_configs as MC  # noqa: E402


def _load(p: Path) -> dict:
    return ruamel.YAML(typ="safe").load(p)

# Settings that BaseTrainer reads when it starts, before the first epoch
TRAINER_KEYS = ["allow_subsequent_nan_losses", "verbose", "max_updates_per_epoch", "early_stopping",
                "patience_early_stopping", "minimum_epochs_before_early_stopping", "dynamic_learning_rate",
                "patience_dynamic_learning_rate", "factor_dynamic_learning_rate", "train_basin_file",
                "learning_rate", "epochs", "seed", "hidden_size"]


def _configs(tmp_path: Path) -> list[Path]:
    data = tmp_path / "data"
    data.mkdir()
    (data / "basins_local5.txt").write_text("syn010\n")
    return MC.write_all(data, tmp_path / "configs", n_seeds=1)


def test_learning_rate_stays_constant(tmp_path):
    """The plateau scheduler's patience must reach the epoch limit, so it can never lower the rate."""
    for p in _configs(tmp_path):
        cfg = _load(p)
        assert cfg["learning_rate"] == 0.001
        assert cfg["patience_dynamic_learning_rate"] >= cfg["epochs"], p.name
        assert 0 < cfg["factor_dynamic_learning_rate"] < 1, p.name


def test_neuralhydrology_accepts_configs(tmp_path):
    config = pytest.importorskip("neuralhydrology.utils.config")
    for p in _configs(tmp_path):
        cfg = config.Config(p)
        for key in TRAINER_KEYS:
            getattr(cfg, key)          # raises ValueError if a required key is missing
        assert cfg.learning_rate == {0: 0.001}
