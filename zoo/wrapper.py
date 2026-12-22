"""A trained zoo run with the stress-test interface of synthetic/ist.py.

    model = ZooModel(run_dir, sites=battery_site_order, device="cuda:0")
    table = ist.hydrology_battery(model, inputs, const, placements, channels)

simulate(cat, t0, X) takes raw input windows {channel: (warmup + L, B)} and returns the raw prediction
(warmup + L, B), each output step predicted from the `seq` steps that end on it, as in training and in
zoo.train.predict (rows before the warm-up are NaN); for the sequence-to-sequence comparators (MC-LSTM,
hybrid) from windows every 365 steps, as in their training and zoo.train.predict_series. Static attributes come from the run's own copy. Outputs are not
clipped at zero (as NHModel in Gate 1), so that negative responses stay visible to the tests.
Also: simulate_period (a whole period with scaled or shifted channels, for elasticities),
input_gradient_norm and EnsembleModel (the mean of several runs: the shared part of the violations).
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from zoo.train import load_run, n_out_of


class ZooModel:
    def __init__(self, run_dir: Path, epoch: int | None = None, sites: list[str] | None = None, device: str = "cpu",
                 batch: int = 1024, cache_size: int = 4, clip: bool = False):
        self.model, self.cfg, self.sc, meta, self.epoch = load_run(run_dir, epoch, device)
        self.dev, self.batch = torch.device(device), batch
        self.seq = int(self.cfg["seq"])
        self.warmup = self.seq - 1
        self.n_out = n_out_of(self.cfg)
        self.channels = list(meta["channels"])
        run_sites = list(meta["sites"])
        self.trained = set(run_sites)
        self.sites = list(sites) if sites is not None else run_sites
        A = self.sc.a(meta["A"]) if meta["A"].shape[1] else None
        self.A = None
        if A is not None:
            self.A = np.zeros((len(self.sites), A.shape[1]), np.float32)
            for i, s in enumerate(self.sites):
                if s in self.trained:
                    self.A[i] = A[run_sites.index(s)]
        self.clip = clip          # the battery works on unclipped outputs, as in Gate 1
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size

    def _check(self, cat):
        out = sorted({self.sites[c] for c in np.unique(cat)} - self.trained)
        if out:
            raise ValueError(f"sites not in this run's training set: {out[:5]}")

    @torch.no_grad()
    def _last(self, Xw: np.ndarray, a: np.ndarray | None, n: int = 1) -> np.ndarray:
        out = np.empty((len(Xw),) if n == 1 else (len(Xw), n), np.float32)
        step = self.batch if n == 1 else max(1, self.batch // 8)
        for s in range(0, len(Xw), step):
            xb = torch.from_numpy(Xw[s:s + step]).to(self.dev)
            ab = None if a is None else torch.from_numpy(a[s:s + step]).to(self.dev)
            out[s:s + len(xb)] = (self.model(xb, ab) if n == 1 else self.model(xb, ab, n_out=n)).float().cpu().numpy()
        return out

    def _series(self, Z: np.ndarray, cat) -> np.ndarray:
        """Sequence-to-sequence models: outputs for steps warmup..n-1 of the windows Z (B, n, C)."""
        n_all, B = Z.shape[1], Z.shape[0]
        w, n = self.warmup, self.n_out
        Q = np.full((n_all, B), np.nan)
        if n_all <= w:
            return Q
        ends = list(range(w + n - 1, n_all, n))
        if not ends or ends[-1] != n_all - 1:
            ends.append(n_all - 1)
        a = None if self.A is None else self.A[cat]
        for e in ends:
            Xw = np.ascontiguousarray(Z[:, e - self.seq + 1:e + 1, :])
            y = self.sc.y_from(self._last(Xw, a, n))                 # (B, n): steps e-n+1 .. e
            lo = max(e - n + 1, w)
            Q[lo:e + 1] = y[:, n - (e + 1 - lo):].T
        return Q

    def simulate(self, cat, t0, X: dict) -> np.ndarray:
        cat = np.asarray(cat)
        self._check(cat)
        key = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in
                                    [cat, np.asarray(t0)] + [X[k] for k in self.channels])).hexdigest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key].copy()
        Z = self.sc.x(np.stack([X[k] for k in self.channels], -1)).transpose(1, 0, 2)       # (B, n, C)
        Z = np.nan_to_num(Z)
        n, B = Z.shape[1], Z.shape[0]
        L = n - self.warmup
        Q = np.full((n, B), np.nan)
        per = max(1, self.batch // max(B, 1))
        if self.n_out > 1:
            Q = self._series(Z, cat)
            Q = np.maximum(Q, 0.0) if self.clip else Q
            self._cache[key] = Q
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return Q.copy()
        for l0 in range(0, L, per):
            ls = np.arange(l0, min(L, l0 + per))
            idx = ls[:, None] + np.arange(self.seq)[None, :]
            Xw = Z[:, idx, :].transpose(1, 0, 2, 3).reshape(-1, self.seq, Z.shape[-1])
            a = None if self.A is None else np.tile(self.A[cat], (len(ls), 1))
            y = self.sc.y_from(self._last(np.ascontiguousarray(Xw), a)).reshape(len(ls), B)
            Q[self.warmup + ls] = np.maximum(y, 0.0) if self.clip else y
        self._cache[key] = Q
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return Q.copy()

    def simulate_period(self, inputs: dict, cat, start: int, end: int, scale: dict | None = None,
                        add: dict | None = None) -> np.ndarray:
        """Prediction on steps start..end-1 for sites cat, with channels multiplied (scale) or shifted (add)
        over the whole record."""
        cat = np.asarray(cat)
        idx = np.arange(start - self.warmup, end)
        X = {}
        for k in self.channels:
            v = inputs[k][idx][:, cat].astype(float)
            v = v * (scale or {}).get(k, 1.0) + (add or {}).get(k, 0.0)
            X[k] = v
        return self.simulate(cat, np.full(len(cat), start), X)[self.warmup:]

    def input_gradient_norm(self, inputs: dict, cat, t_end, batch: int = 256) -> np.ndarray:
        """Frobenius norm of the gradient of the normalised prediction for step t_end[i] at site cat[i] with
        respect to its normalised input window."""
        cat, t_end = np.asarray(cat), np.asarray(t_end)
        self._check(cat)
        idx = t_end[:, None] - self.warmup + np.arange(self.seq)[None, :]
        Z = np.nan_to_num(self.sc.x(np.stack([inputs[k][idx, cat[:, None]] for k in self.channels], -1)))
        out = np.empty(len(cat))
        with torch.backends.cudnn.flags(enabled=False):
            for s in range(0, len(cat), batch):
                x = torch.from_numpy(Z[s:s + batch]).to(self.dev).requires_grad_(True)
                a = None if self.A is None else torch.from_numpy(self.A[cat[s:s + batch]]).to(self.dev)
                (g,) = torch.autograd.grad(self.model(x, a).sum(), x)
                out[s:s + len(x)] = g.flatten(1).norm(dim=1).cpu().numpy()
        return out


class EnsembleModel:
    """The mean of several models' outputs (same warm-up), with the stress-test interface."""

    def __init__(self, members: list):
        self.members = members
        self.warmup = members[0].warmup
        if any(m.warmup != self.warmup for m in members):
            raise ValueError("members must share their warm-up")
        self.sites = members[0].sites
        self.trained = set.intersection(*(m.trained for m in members))
        self._cache: OrderedDict = OrderedDict()

    def simulate(self, cat, t0, X: dict) -> np.ndarray:
        key = hashlib.sha1(b"".join(np.ascontiguousarray(a).tobytes() for a in
                                    [np.asarray(cat), np.asarray(t0)] + [X[k] for k in sorted(X)])).hexdigest()
        if key in self._cache:
            return self._cache[key].copy()
        out = np.mean([m.simulate(cat, t0, X) for m in self.members], axis=0)
        self._cache[key] = out
        while len(self._cache) > 2:
            self._cache.popitem(last=False)
        return out.copy()
