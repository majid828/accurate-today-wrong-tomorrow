"""A trained NeuralHydrology run as a model for the stress-test library (stress_tests.run_battery).

    from nh_wrapper import NHModel, inputs_from_dataset
    inputs = inputs_from_dataset(data_dir / "primary" / "hist")         # P, T, Re as (days, catchments)
    model = NHModel(run_dir, epoch=best_epoch)
    table = stress_tests.run_battery(model, inputs, const, placements)

Day t is predicted from the seq_length days that end on t, starting from a zero LSTM state, exactly as
NeuralHydrology's tester predicts with predict_last_n = 1. So each output day costs one full window; the
battery is meant for a GPU (device="cuda:0"). The base run of a set of placements is cached, because the
battery repeats it for every pulse size.

Also used by the secondary analyses: simulate_period (a whole period, optionally with scaled rain or
warmer temperature, for the model's elasticities), input_gradient_norm (the norm of the gradient of a
prediction with respect to its input window), and EnsembleModel (the mean of several runs, whose stress
responses give the shared part of the violations).
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

from neuralhydrology.datautils.utils import load_scaler
from neuralhydrology.modelzoo import get_model
from neuralhydrology.utils.config import Config

INPUT_NAMES = {"P": "prcp", "T": "tmean", "Re": "srad"}      # library name -> dataset variable


def inputs_from_dataset(ds_dir: Path, basins: list[str] | None = None) -> dict:
    """Read the dataset's dynamic inputs into the library's layout: arrays (days, catchments), columns in
    the order of basins (default: every file in time_series/, sorted)."""
    ds_dir = Path(ds_dir)
    files = sorted((ds_dir / "time_series").glob("*.nc"))
    if basins is not None:
        files = [ds_dir / "time_series" / f"{b}.nc" for b in basins]
    out = {k: [] for k in INPUT_NAMES}
    dates = None
    for f in files:
        with xr.open_dataset(f) as d:
            for k, v in INPUT_NAMES.items():
                out[k].append(d[v].values.astype(float))
            dates = pd.DatetimeIndex(d["date"].values) if dates is None else dates
    res = {k: np.stack(v, axis=1) for k, v in out.items()}
    res["basins"] = [f.stem for f in files]
    res["dates"] = dates
    return res


class NHModel:
    """simulate(cat, t0, P, T, Re) -> Q in mm/d, as stress_tests expects; rows before warmup are NaN."""

    def __init__(self, run_dir: Path, epoch: int | None = None, basins: list[str] | None = None,
                 device: str = "cpu", batch: int = 2048, cache_size: int = 4):
        run_dir = Path(run_dir)
        self.cfg = Config(run_dir / "config.yml")
        if epoch is None:
            epoch = max(int(p.stem.replace("model_epoch", "")) for p in run_dir.glob("model_epoch*.pt"))
        self.epoch, self.device, self.batch = epoch, torch.device(device), batch
        self.model = get_model(self.cfg).to(self.device)
        state = torch.load(run_dir / f"model_epoch{epoch:03d}.pt", map_location=self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.seq = int(self.cfg.seq_length)
        self.warmup = self.seq - 1
        sc = load_scaler(run_dir)
        cen, scl = sc["xarray_feature_center"], sc["xarray_feature_scale"]
        self.dyn = list(self.cfg.dynamic_inputs)
        self.x_cen = {v: float(cen[v].values) for v in self.dyn}
        self.x_scl = {v: float(scl[v].values) for v in self.dyn}
        tgt = self.cfg.target_variables[0]
        self.y_cen, self.y_scl = float(cen[tgt].values), float(scl[tgt].values)
        # catchment index of the library -> basin id; default: every basin of the dataset, sorted
        data_dir = Path(self.cfg.data_dir)
        self.basins = basins or sorted(p.stem for p in (data_dir / "time_series").glob("*.nc"))
        trained = Path(self.cfg.train_basin_file).read_text().split()
        self.trained = set(trained)
        self.x_s = None
        if self.cfg.static_attributes:
            names = sorted(self.cfg.static_attributes)        # NeuralHydrology feeds them alphabetically
            att = pd.read_csv(data_dir / "attributes" / "attributes.csv", dtype={"gauge_id": str}).set_index("gauge_id")
            att = att.loc[self.basins, names]
            mu = sc["attribute_means"][names]
            sd = sc["attribute_stds"][names]
            self.x_s = ((att - mu) / sd).values.astype(np.float32)
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size

    # ---------------------------------------------------------------------------------------------
    def _check(self, cat):
        out = sorted({self.basins[c] for c in np.unique(cat)} - self.trained)
        if out:
            raise ValueError(f"basins not in this run's training set: {out[:5]}")

    @torch.no_grad()
    def _last_step(self, X: np.ndarray, xs: np.ndarray | None) -> np.ndarray:
        """X (m, seq, n_dyn) normalised windows -> prediction for each window's last day (normalised)."""
        out = np.empty(len(X), dtype=np.float32)
        for s in range(0, len(X), self.batch):
            xb = torch.from_numpy(X[s:s + self.batch]).to(self.device)
            data = {"x_d": {v: xb[..., j:j + 1] for j, v in enumerate(self.dyn)}}
            if xs is not None:
                data["x_s"] = torch.from_numpy(xs[s:s + self.batch]).to(self.device)
            pred = self.model(data)["y_hat"][:, -1, 0]
            out[s:s + len(xb)] = pred.float().cpu().numpy()
        return out

    def simulate(self, cat, t0, P, T, Re):
        cat = np.asarray(cat)
        self._check(cat)
        key = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in (cat, t0, P, T, Re))).hexdigest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key].copy()
        n, B = P.shape
        L = n - self.warmup
        raw = {"P": P, "T": T, "Re": Re}
        Z = np.stack([((raw[k] - self.x_cen[INPUT_NAMES[k]]) / self.x_scl[INPUT_NAMES[k]])
                      for k in ("P", "T", "Re")], axis=-1).astype(np.float32)   # (n, B, 3) in dynamic_inputs order
        order = [list(INPUT_NAMES.values()).index(v) for v in self.dyn]
        Z = Z[..., order].transpose(1, 0, 2)                                    # (B, n, n_dyn)
        Q = np.full((n, B), np.nan)
        # windows ending on output day j = warmup + l, for l in 0..L-1, taken a block of days at a time
        days_per_block = max(1, self.batch // max(B, 1))
        for l0 in range(0, L, days_per_block):
            ls = np.arange(l0, min(L, l0 + days_per_block))
            idx = ls[:, None] + np.arange(self.seq)[None, :]                    # (nl, seq) rows of each window
            Xw = Z[:, idx, :].transpose(1, 0, 2, 3).reshape(-1, self.seq, Z.shape[-1])   # (nl*B, seq, n_dyn)
            xs = None if self.x_s is None else np.tile(self.x_s[cat], (len(ls), 1))
            y = self._last_step(np.ascontiguousarray(Xw), xs).reshape(len(ls), B)
            Q[self.warmup + ls] = y * self.y_scl + self.y_cen
        self._cache[key] = Q
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return Q.copy()

    # ---------------------------------------------------------------------------------------------
    def simulate_period(self, inputs: dict, cat, start: int, end: int, p_scale: float = 1.0,
                        t_add: float = 0.0) -> np.ndarray:
        """Daily flow on days start..end-1 (indices into inputs) for the catchments in cat, with rain
        multiplied by p_scale and temperature raised by t_add over the whole record."""
        cat = np.asarray(cat)
        idx = np.arange(start - self.warmup, end)
        P = inputs["P"][idx][:, cat].astype(float) * p_scale
        T = inputs["T"][idx][:, cat].astype(float) + t_add
        Re = inputs["Re"][idx][:, cat].astype(float)
        return self.simulate(cat, np.full(len(cat), start), P, T, Re)[self.warmup:]

    def input_gradient_norm(self, inputs: dict, cat, t_end, batch: int = 256) -> np.ndarray:
        """For each window ending on day t_end[i] in catchment cat[i]: the Frobenius norm of the gradient of
        the (normalised) prediction for that day with respect to the (normalised) input window."""
        cat, t_end = np.asarray(cat), np.asarray(t_end)
        self._check(cat)
        idx = t_end[:, None] - self.warmup + np.arange(self.seq)[None, :]          # (m, seq)
        Z = np.stack([(inputs[k][idx, cat[:, None]] - self.x_cen[INPUT_NAMES[k]]) / self.x_scl[INPUT_NAMES[k]]
                      for k in ("P", "T", "Re")], axis=-1)
        order = [list(INPUT_NAMES.values()).index(v) for v in self.dyn]
        Z = np.ascontiguousarray(Z[..., order]).astype(np.float32)
        out = np.empty(len(cat))
        # cuDNN computes LSTM gradients only in training mode; its native kernel does so in eval mode
        with torch.backends.cudnn.flags(enabled=False):
            for s in range(0, len(cat), batch):
                X = torch.from_numpy(Z[s:s + batch]).to(self.device).requires_grad_(True)
                data = {"x_d": {v: X[..., j:j + 1] for j, v in enumerate(self.dyn)}}
                if self.x_s is not None:
                    data["x_s"] = torch.from_numpy(self.x_s[cat[s:s + batch]]).to(self.device)
                y = self.model(data)["y_hat"][:, -1, 0]
                (g,) = torch.autograd.grad(y.sum(), X)
                out[s:s + len(X)] = g.flatten(1).norm(dim=1).detach().cpu().numpy()
        return out


class EnsembleModel:
    """The mean of several models' outputs, with the stress-test interface. A pulse response of the
    ensemble is the mean of its members' responses, so its violations are the shared part (DECISIONS.md)."""

    def __init__(self, members: list):
        self.members = members
        self.warmup = max(m.warmup for m in members)
        self.basins = members[0].basins
        self.trained = set.intersection(*(m.trained for m in members))
        self._cache: OrderedDict = OrderedDict()

    def simulate(self, cat, t0, P, T, Re):
        key = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in (cat, t0, P, T, Re))).hexdigest()
        if key in self._cache:
            return self._cache[key].copy()
        out = None
        for m in self.members:
            w = self.warmup - m.warmup                   # members with a shorter warm-up skip the first rows
            q = m.simulate(cat, t0, P[w:], T[w:], Re[w:])
            q = np.vstack([np.full((w, q.shape[1]), np.nan), q]) if w else q
            out = q if out is None else out + q
        out /= len(self.members)
        self._cache[key] = out
        while len(self._cache) > 2:
            self._cache.popitem(last=False)
        return out.copy()
