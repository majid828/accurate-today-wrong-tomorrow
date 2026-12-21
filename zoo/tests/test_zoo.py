"""Checks of the zoo trainer (run from the repository root: python -m pytest zoo/tests -q).

* Every family and size builds, maps (B, L, C) windows to (B,) and learns a simple lagged rule.
* The LSTM is NeuralHydrology's cudalstm: with copied weights both give identical outputs.
* Training writes weights every epoch, metrics and a DONE marker; prediction and the stress-test wrapper
  agree with each other; an ensemble is the mean of its members.
* The learning-rate rule picks the best sweep run and the zoo has 50 configurations.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))
from zoo import data as D, models as M, sweep as SW, train as TR, wrapper as W   # noqa: E402


@pytest.mark.parametrize("family", M.FAMILIES)
def test_families_build_and_learn(family):
    torch.manual_seed(0)
    for size in ("small", "large"):
        m = M.build(family, size, n_dyn=3, n_static=2)
        y = m(torch.randn(4, 730, 3), torch.randn(4, 2))
        assert y.shape == (4,)
    # learn y = mean of the last 5 steps of channel 0; judged on a fixed batch in eval mode (no dropout)
    m = M.build(family, "small", n_dyn=3, n_static=0)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    g = torch.Generator().manual_seed(1)
    L = 730 if family == "mlp" else 128          # short windows keep the CPU test quick; MLP needs 720 steps
    xv = torch.randn(64, L, 3, generator=g)
    yv = xv[:, -5:, 0].mean(1)

    def held_out():
        m.eval()
        with torch.no_grad():
            v = ((m(xv) - yv) ** 2).mean().item()
        m.train()
        return v
    before = held_out()
    for _ in range(100):
        x = torch.randn(32, L, 3, generator=g)
        loss = ((m(x) - x[:, -5:, 0].mean(1)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    assert held_out() < 0.7 * before, family


def test_lstm_matches_neuralhydrology(tmp_path):
    pytest.importorskip("neuralhydrology")
    from neuralhydrology.modelzoo.cudalstm import CudaLSTM
    from neuralhydrology.utils.config import Config
    cfg = dict(model="cudalstm", hidden_size=16, initial_forget_bias=3, output_dropout=0.4, head="regression",
               output_activation="linear", dynamic_inputs=["a", "b", "c"], static_attributes=["s1", "s2"],
               target_variables=["q"], experiment_name="x", run_dir=str(tmp_path), seq_length=50, predict_last_n=1)
    from ruamel.yaml import YAML
    with open(tmp_path / "c.yml", "w") as f:
        YAML().dump(cfg, f)
    torch.manual_seed(0)
    ref = CudaLSTM(Config(tmp_path / "c.yml")).eval()
    mine = M.LSTMModel(5, 16).eval()
    M.load_neuralhydrology_lstm(mine, ref.state_dict())
    x, a = torch.randn(7, 50, 3), torch.randn(7, 2)
    want = ref({"x_d": {k: x[..., i:i + 1] for i, k in enumerate("abc")}, "x_s": a})["y_hat"][:, -1, 0]
    assert torch.allclose(mine(x, a), want, atol=1e-6)


def _record(n_sites=3, years=7, seed=0) -> D.Record:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2000-01-01", periods=365 * years)
    T = len(dates)
    P = rng.gamma(0.5, 6, (T, n_sites)) * (rng.random((T, n_sites)) < 0.4)
    Tm = 10 + 10 * np.sin(2 * np.pi * dates.day_of_year.values / 365.25)[:, None] + rng.normal(0, 2, (T, n_sites))
    h = np.exp(-np.arange(200) / 15.0); h /= h.sum()
    Q = np.stack([0.5 * np.convolve(P[:, i], h)[:T] for i in range(n_sites)], 1)
    X = np.stack([P, Tm, np.full_like(P, 5.0)], -1).astype(np.float32)
    A = rng.normal(size=(n_sites, 2)).astype(np.float32)
    per = {"train": ("2002-01-01", "2004-12-31"), "valid": ("2005-01-01", "2005-12-31"), "test": ("2006-01-01", "2006-12-29")}
    return D.Record([f"s{i}" for i in range(n_sites)], dates, ["prcp", "tmean", "srad"], X, Q.astype(np.float32), A,
                    ["a1", "a2"], {k: D.period_index(dates, *v) for k, v in per.items()})


def test_train_predict_wrapper(tmp_path):
    import ist
    rec = _record()
    runs = []
    for seed in (1, 2):
        cfg = dict(name=f"r{seed}", run_dir=str(tmp_path), family="lstm", size="small", lr=1e-3, seed=seed,
                   epochs=2, batch=32, max_updates_per_epoch=15, data={})
        tr = TR.Trainer(cfg, rec)
        m = tr.fit()
        assert len(m) == 2 and (tmp_path / f"r{seed}" / "DONE").exists()
        assert (tmp_path / f"r{seed}" / "model_epoch002.pt").exists()
        runs.append(tmp_path / f"r{seed}")
    pred, ep = TR.predict(runs[0], rec, "test", epoch=2)
    assert pred.shape == (rec.periods["test"][1] - rec.periods["test"][0], 3) and np.isfinite(pred).all()
    # the wrapper predicts the same days the same way (before clipping)
    zm = W.ZooModel(runs[0], epoch=2, clip=True)
    inputs = {k: rec.X[:, :, i] for i, k in enumerate(rec.channels)}
    s0, e0 = rec.periods["test"]
    q = zm.simulate_period(inputs, np.arange(3), s0, e0)
    assert np.allclose(q, pred, atol=1e-4)
    # ensemble = mean of members, and the general battery runs on a zoo model
    zs = [W.ZooModel(r, epoch=2) for r in runs]
    ens = W.EnsembleModel(zs)
    X = {k: v[s0 - 729:s0 + 30] for k, v in inputs.items()}
    cat, t0 = np.arange(3), np.full(3, s0)
    Xw = {k: v[:, cat] for k, v in X.items()}
    assert np.allclose(ens.simulate(cat, t0, Xw), np.mean([z.simulate(cat, t0, Xw) for z in zs], 0), equal_nan=True)
    const = ist.site_constants(rec.X[..., 0], rec.y, rec.rows("train"))
    const["H"] = 60
    pl = {k: [np.array([s0 - 800]) for _ in range(3)] for k in ("T1", "T4", "T8", "T6", "T6_snowfree", "T7_snowfree", "T7_snowy")}
    ch = ist.Channels(rain="prcp", temp=("tmean",), names=("prcp", "tmean", "srad"))
    tab = ist.hydrology_battery(zs[0], inputs, const, pl, ch)
    assert set(tab["test"]) >= {"T1", "T4", "T8", "T3_end", "T7_snowfree"} and np.isfinite(tab["value"]).all()
    g = zs[0].input_gradient_norm(inputs, np.arange(3), np.full(3, s0))
    assert (g > 0).all()


def test_learning_rate_rule(tmp_path):
    for f in M.FAMILIES:
        for r, v in zip(SW.RATES, (0.5, 0.7, 0.7)):
            d = tmp_path / f"zoo_sweep_{f}_lr{r:g}"
            d.mkdir()
            pd.DataFrame(dict(epoch=[1, 2], valid_median_nse=[v - 0.1, v])).to_csv(d / "metrics.csv", index=False)
            (d / "DONE").write_text("")
    t = SW.choose_rates(tmp_path, "zoo")
    chosen = t[t["chosen"]]
    assert len(chosen) == 5 and (chosen["lr"] == 3e-4).all()            # tie between 3e-4 and 1e-3: smaller
    cfgs = SW.zoo_configs({"run_dir": "x"}, "zoo", dict(zip(chosen["family"], chosen["lr"])))
    assert len(cfgs) == 50 and len({c["name"] for c in cfgs}) == 50
