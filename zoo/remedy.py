"""Phase 4: stress-consistency training and the regularised comparators.

    python -m zoo.remedy setup --exp exp.json            # training-data constraints for the penalties, once
    python -m zoo.remedy train --config run.json         # one run (a zoo config with a "remedy" block)

The "remedy" block of a run config: {"kind": ..., "mult": ..., "warmup": 2, "drop": [...]}. Kinds:
    none          plain training (every arm uses the same warm-up and first selectable epoch)
    stress        the stress tests as soft hinges (this paper's remedy)
    response      the same pulses with a plain response-size penalty, sum_t (r(t) / alpha)^2 (generic control)
    jacobian      input-gradient penalty, mean squared Frobenius norm of d prediction / d input window
                  (Hoffman et al. 2019), on 32 windows of each batch (generic control)
    elasticity    squared distance between the model's rainfall elasticity of flow and the observed one
                  (interannual regression on the training years) (domain control)
    weight_decay  decoupled weight decay (AdamW) of mult x 0.01 (generic control)
The penalty weight is lambda = mult x lambda_0, where lambda_0 = (mean data loss) / (mean raw penalty) on 20
batches at the end of epoch 1 (if the raw penalty is zero there, it is measured again after each warm-up
epoch, and set to 1 if it stays zero; the log says so). The penalty starts after `warmup` epochs (2) of
plain training, and the selected epoch is the best after the warm-up, for every arm.

Stress penalties (kind stress). All responses r are paired passes, perturbed minus unperturbed, of the same
windows (dropout off, so the pair differs only by the intervention), in raw units, at start days t0 drawn
from each site's training days (eligible as in the battery, response days inside the site's training days,
no missing input, and at least 15 days from any of the battery's evaluation start days):
  - 90% of updates, truncated horizons H' in {30, 90} days (exact partial sums):
      pulse  rain alpha and 2 alpha on t0 (alpha: the site's median wet day, 90th or 99th percentile), at
             snow-free start days (T1's rule):
             T1  max(0, sum_{t<H'} r / alpha - c_max)          for both sizes (c_max = runoff ratio (1 + m))
             T4  max(0, sum_{t<H'} max(-r, 0) / alpha - 0.01)   for both sizes
             T8  max(0, (sum r_alpha - sum r_2alpha) / alpha)
      dry    no rain for H' days from t0 (T6_snowfree's start days):
             T6  max(0, max_t (q(t) - min_{u<=t} q(u)) / mean flow - 0.01)
    A non-negative response has every partial sum below its total, so these are weaker but correct forms
    of the full-horizon constraints (plan, Phase 4).
  - 10% of updates, the full horizon (730 days), alternately
      T3  a pulse of any of the four sizes at any T4 start day (snowy ones included):
          max(0, mean_{last 30 days} |r| / max |r| - 0.05)
      T7  3 C warmer for 10 days at T7_snowfree or T7_snowy start days:
          snow-free  max(0, sum_{t<H} r / (10 x mean flow));  snowy  max(0, sum_{t<730} r / mean annual flow - 0.02)
    on a fixed grid of lags (daily up to 90 days and for the last 30, every 10th day between; daily up to
    60 days and every 5th after for T7, with the sums weighted by the days each lag stands for). These are
    approximations; the battery itself is computed exactly at evaluation.
Constraints come from the training data only: the split's validity build (camels/validity.py), or the same
build on the synthetic training record (`setup`). Pairs (site, family) that fail the split-half check get
no penalty of that family. `drop` lists families to leave out (the ablations).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "synthetic"))
import ist                                     # noqa: E402

KINDS = ("none", "stress", "response", "jacobian", "elasticity", "weight_decay")
GRID = (0.01, 0.1, 1.0, 10.0)
FAMILIES = ("T1", "T3", "T4", "T6", "T7", "T8")
SIZES = ("alpha_small", "p90", "p99", "pbig")
AVOID_DAYS = 15
T3_LAGS = np.concatenate([np.arange(90), np.arange(90, 700, 10), np.arange(700, 730)])
T3_W = np.concatenate([np.ones(90), np.full(61, 10.0), np.ones(30)])
T7_LAGS = np.concatenate([np.arange(60), np.arange(60, 730, 5)])
T7_W = np.concatenate([np.ones(60), np.full(134, 5.0)])


@contextlib.contextmanager
def no_dropout(model: nn.Module):
    """Every module but the recurrent ones in eval mode (no dropout), so that paired passes see the same
    network; cuDNN RNNs stay in training mode (their backward needs it; one-layer, so no dropout inside)."""
    states = {m: m.training for m in model.modules()}
    for m in model.modules():
        if not isinstance(m, nn.RNNBase):
            m.eval()
    try:
        yield
    finally:
        for m, st in states.items():
            m.train(st)


# --------------------------------------------------------------------------------------------------
# Constraints from the training data
# --------------------------------------------------------------------------------------------------
class Constraints:
    """Site constants, exclusions and start-day pools for the penalties, in the trainer's site order."""

    def __init__(self, rec, roles: dict, const: pd.DataFrame, exclusions: pd.DataFrame | None, avoid: dict,
                 seq: int, horizons=(30, 90), full: int = 730):
        self.sites = list(rec.sites)
        self.rain = rec.channels.index(roles["rain"])
        self.temps = [rec.channels.index(k) for k in roles["temps"]]
        self.const = const.reindex(self.sites).reset_index(drop=True)
        if self.const[["c_max", "alpha_small", "q_mean"]].isna().any().any():
            missing = [s for s, bad in zip(self.sites, self.const["c_max"].isna()) if bad]
            raise ValueError(f"no constraints for sites {missing[:5]}")
        self.excluded = set()
        if exclusions is not None and len(exclusions):
            self.excluded = {(b, f) for b, f in zip(exclusions["basin"].astype(str), exclusions["family"])}
        self.seq, self.horizons, self.full = seq, tuple(horizons), full
        P = rec.X[..., self.rain].astype(float)
        T = rec.X[..., self.temps].mean(-1).astype(float)
        Q = rec.y.astype(float)
        tr = rec.mask("train")
        bad = np.isnan(rec.X).any(-1)
        n = len(rec.dates)
        cum_tr = np.concatenate([np.zeros((1, tr.shape[1])), np.cumsum(tr, 0)])
        cum_bad = np.concatenate([np.zeros((1, bad.shape[1])), np.cumsum(bad, 0)])
        need = {"pulse": max(horizons), "dry": max(horizons), "t3": full, "warm_snowfree": full, "warm_snowy": full}
        rule = {"pulse": "T1", "dry": "T6_snowfree", "t3": "T4", "warm_snowfree": "T7_snowfree", "warm_snowy": "T7_snowy"}
        self.pools = {}
        for key, test in rule.items():
            h = need[key]
            per = []
            for i, site in enumerate(self.sites):
                if not tr[:, i].any():
                    per.append(np.array([], int)); continue
                t = ist.eligible(test, i, P, T, Q, self.const, 0, n)
                t = t[(t - seq + 1 >= 0) & (t + h <= n)]
                t = t[(cum_tr[t + h, i] - cum_tr[t, i]) == h]                     # response days are training days
                t = t[(cum_bad[t + h, i] - cum_bad[t - seq + 1, i]) == 0]         # no missing input
                d = np.asarray(sorted(avoid.get(site, ())), int)
                if len(d) and len(t):
                    near = np.abs(t[:, None] - d[None, :]).min(1) <= AVOID_DAYS
                    t = t[~near]
                per.append(t.astype(int))
            self.pools[key] = per

    def ok(self, i: int, family: str) -> bool:
        return (self.sites[i], family) not in self.excluded

    def draw(self, key: str, rng, family: str | None = None):
        """A (site, start day) from the pool, uniform over sites that have one (and no exclusion)."""
        cand = [i for i, p in enumerate(self.pools[key]) if len(p) and (family is None or self.ok(i, family))]
        if not cand:
            return None
        i = cand[rng.integers(len(cand))]
        p = self.pools[key][i]
        return i, int(p[rng.integers(len(p))])

    def summary(self) -> dict:
        return {k: dict(sites=int(sum(len(p) > 0 for p in v)), days=int(sum(len(p) for p in v))) for k, v in self.pools.items()}


def observed_elasticity(rec, roles: dict, min_days: int = 300) -> np.ndarray:
    """Rainfall elasticity of mean flow per site from interannual variability on the training days (water
    years with at least min_days training days; regression on rainfall and temperature anomalies)."""
    P = rec.X[..., rec.channels.index(roles["rain"])].astype(float)
    T = rec.X[..., [rec.channels.index(k) for k in roles["temps"]]].mean(-1).astype(float)
    Q = rec.y.astype(float)
    tr = rec.mask("train") & ~np.isnan(Q)
    wy = (rec.dates.year + (rec.dates.month >= 10)).values
    out = np.full(len(rec.sites), np.nan)
    for i in range(len(rec.sites)):
        df = pd.DataFrame({"P": P[:, i], "T": T[:, i], "Q": Q[:, i], "wy": wy})[tr[:, i]]
        g = df.groupby("wy")
        a = g.mean()[g.size() >= min_days]
        if len(a) < 6:
            continue
        x1 = (a["P"] - a["P"].mean()) / a["P"].mean()
        x2 = a["T"] - a["T"].mean()
        y = (a["Q"] - a["Q"].mean()) / a["Q"].mean()
        X = np.column_stack([np.ones(len(a)), x1, x2])
        out[i] = np.linalg.lstsq(X, y.values, rcond=None)[0][1]
    return out


# --------------------------------------------------------------------------------------------------
# Penalties
# --------------------------------------------------------------------------------------------------
class Penalty:
    def __init__(self, trainer, kind: str, mult: float, cons: Constraints | None = None, warmup: int = 2,
                 p_full: float = 0.1, drop=(), n_jac: int = 32, n_el: int = 16, seed: int = 0):
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind}")
        self.tr, self.kind, self.mult, self.cons = trainer, kind, float(mult), cons
        self.warmup, self.p_full, self.drop = int(warmup), float(p_full), set(drop)
        self.n_jac, self.n_el = n_jac, n_el
        self.rng = np.random.default_rng(seed + 7919)
        self.lam0, self.lam, self.flag = None, 0.0, None
        self.seq = int(trainer.cfg["seq"])
        sc = trainer.scaler
        self.y_mean, self.y_std = sc.y_mean, sc.y_std
        self.x_std = torch.from_numpy(sc.x_std).to(trainer.dev)
        self.x_mean = torch.from_numpy(sc.x_mean).to(trainer.dev)
        self._full_turn = 0
        self.log = []
        if kind == "elasticity":
            self.eps_obs = observed_elasticity(trainer.rec, trainer.cfg["roles"])
            s, t = trainer.tr
            self.days = {int(i): t[s == i].cpu().numpy() for i in np.unique(s.cpu().numpy())}
        if getattr(trainer, "n_out", 1) != 1 and kind not in ("none", "weight_decay"):
            raise ValueError("penalties are for sequence-to-one models")

    # ---- the hook the trainer calls
    def __call__(self, model, batch, epoch):
        if self.kind in ("none", "weight_decay") or epoch <= self.warmup or self.lam == 0.0:
            return None
        with no_dropout(model):
            raw = self.raw(model, batch)
        return self.lam * raw

    def end_epoch(self, epoch, trainer):
        if self.kind in ("none", "weight_decay") or self.lam0 is not None or epoch > self.warmup:
            return
        data, pen = self.balance(trainer)
        if pen > 0:
            self.lam0 = data / pen
        elif epoch == self.warmup:
            self.lam0, self.flag = 1.0, "raw penalty zero through the warm-up; lambda_0 set to 1"
        if self.lam0 is not None:
            self.lam = self.mult * self.lam0
        self.log.append(dict(epoch=epoch, data_loss=data, raw_penalty=pen, lambda0=self.lam0, lam=self.lam, flag=self.flag))
        (trainer.dir / "remedy_log.json").write_text(json.dumps(dict(kind=self.kind, mult=self.mult, warmup=self.warmup,
                                                                     drop=sorted(self.drop), log=self.log), indent=2))

    @torch.no_grad()
    def balance(self, trainer, k: int = 20) -> tuple[float, float]:
        model = trainer.model
        s_all, t_all = trainer.tr
        data, pen = [], []
        with no_dropout(model):
            for _ in range(k):
                idx = torch.from_numpy(self.rng.integers(len(s_all), size=trainer.cfg["batch"])).to(trainer.dev)
                loss, x = trainer.batch_loss(s_all[idx], t_all[idx])
                data.append(float(loss))
                if self.kind == "jacobian":
                    continue
                pen.append(float(self.raw(model, dict(s=s_all[idx], t=t_all[idx], x=x,
                                                      a=None if trainer.An is None else trainer.An[s_all[idx]]))))
        if self.kind == "jacobian":
            with torch.enable_grad(), no_dropout(model):
                for _ in range(k):
                    idx = torch.from_numpy(self.rng.integers(len(s_all), size=trainer.cfg["batch"])).to(trainer.dev)
                    _, x = trainer.batch_loss(s_all[idx], t_all[idx])
                    pen.append(float(self._jacobian(model, dict(s=s_all[idx], x=x.detach(),
                                                                a=None if trainer.An is None else trainer.An[s_all[idx]]))))
        return float(np.mean(data)), float(np.mean(pen))

    def raw(self, model, batch) -> torch.Tensor:
        if self.kind == "jacobian":
            return self._jacobian(model, batch)
        if self.kind == "elasticity":
            return self._elasticity(model)
        terms = []
        if self.rng.random() < self.p_full:
            self._full_turn += 1
            if self.kind == "response" or self._full_turn % 2:
                terms.append(self._t3(model))
            else:
                terms.append(self._t7(model))
        else:
            H = int(self.rng.choice(self.cons.horizons))
            terms.append(self._pulse(model, H))
            if self.kind == "stress":
                terms.append(self._dry(model, H))
        terms = [t for t in terms if t is not None]
        return torch.stack(terms).sum() if terms else torch.zeros((), device=self.tr.dev)

    # ---- windows
    def _windows(self, i: int, t0: int, lags: np.ndarray) -> torch.Tensor:
        """Normalised windows (len(lags), seq, C) of site i ending on t0 + lag."""
        tr = self.tr
        ends = torch.from_numpy(t0 + lags).to(tr.dev)
        idx = ends[:, None] - self.seq + 1 + torch.arange(self.seq, device=tr.dev)[None, :]
        return tr.Xn[idx, i]

    def _pos(self, lags: np.ndarray, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(row, position) of day t0 + j, j < k, in each window that contains it."""
        lag = torch.as_tensor(lags, device=self.tr.dev)
        j = torch.arange(k, device=self.tr.dev)
        pos = self.seq - 1 - lag[:, None] + j[None, :]
        rows = torch.arange(len(lags), device=self.tr.dev)[:, None].expand_as(pos)
        keep = (j[None, :] <= lag[:, None]) & (pos >= 0)        # windows shorter than the lag miss the day
        return rows[keep], pos[keep]

    def _run(self, model, i: int, xs: list[torch.Tensor]) -> list[torch.Tensor]:
        """Raw predictions for several stacks of windows of site i, in one forward pass."""
        x = torch.cat(xs, 0)
        a = None if self.tr.An is None else self.tr.An[i].expand(len(x), -1)
        z = model(x, a) * self.y_std + self.y_mean
        return list(torch.split(z, [len(v) for v in xs]))

    def _rain_pulse(self, x, lags, amount):
        x = x.clone()
        r, p = self._pos(lags, 1)
        x[r, p, self.cons.rain] += amount / self.x_std[self.cons.rain]
        return x

    # ---- tasks
    def _pulse(self, model, H: int):
        c = self.cons
        fam = [f for f in ("T1", "T4", "T8") if f not in self.drop]
        if self.kind == "stress" and not fam:
            return None
        d = c.draw("pulse", self.rng)
        if d is None:
            return None
        i, t0 = d
        alpha = float(c.const.loc[i, SIZES[self.rng.integers(3)]])
        lags = np.arange(H)
        x0 = self._windows(i, t0, lags)
        q0, q1, q2 = self._run(model, i, [x0, self._rain_pulse(x0, lags, alpha), self._rain_pulse(x0, lags, 2 * alpha)])
        r1, r2 = q1 - q0, q2 - q0
        if self.kind == "response":
            return ((r1 / alpha) ** 2).sum() + ((r2 / (2 * alpha)) ** 2).sum()
        relu = torch.relu
        out = []
        cmax = float(c.const.loc[i, "c_max"])
        if "T1" in fam and c.ok(i, "T1"):
            out += [relu(r1.sum() / alpha - cmax), relu(r2.sum() / (2 * alpha) - cmax)]
        if "T4" in fam and c.ok(i, "T4"):
            out += [relu(relu(-r1).sum() / alpha - ist.DEFAULT_TOL["T4"]),
                    relu(relu(-r2).sum() / (2 * alpha) - ist.DEFAULT_TOL["T4"])]
        if "T8" in fam and c.ok(i, "T8"):
            out += [relu((r1.sum() - r2.sum()) / alpha - ist.DEFAULT_TOL["T8"])]
        return torch.stack(out).sum() if out else None

    def _dry(self, model, H: int):
        c = self.cons
        if "T6" in self.drop:
            return None
        d = c.draw("dry", self.rng, "T6")
        if d is None:
            return None
        i, t0 = d
        lags = np.arange(H)
        x = self._windows(i, t0, lags).clone()
        r, p = self._pos(lags, H)
        x[r, p, c.rain] = (0.0 - self.x_mean[c.rain]) / self.x_std[c.rain]
        (q,) = self._run(model, i, [x])
        rise = (q - torch.cummin(q, 0).values).max() / float(c.const.loc[i, "q_mean"])
        return torch.relu(rise - ist.DEFAULT_TOL["T6_snowfree"])

    def _t3(self, model):
        c = self.cons
        if self.kind == "stress" and "T3" in self.drop:
            return None
        d = c.draw("t3", self.rng, "T3" if self.kind == "stress" else None)
        if d is None:
            return None
        i, t0 = d
        alpha = float(c.const.loc[i, SIZES[self.rng.integers(4)]])
        x0 = self._windows(i, t0, T3_LAGS)
        q0, q1 = self._run(model, i, [x0, self._rain_pulse(x0, T3_LAGS, alpha)])
        r = q1 - q0
        if self.kind == "response":
            w = torch.as_tensor(T3_W, device=r.device, dtype=r.dtype)
            return (w * (r / alpha) ** 2).sum()
        end = r[-30:].abs().mean() / r.abs().max().clamp(min=1e-12)
        return torch.relu(end - ist.DEFAULT_TOL["T3_end"])

    def _t7(self, model):
        c = self.cons
        if "T7" in self.drop:
            return None
        keys = ["warm_snowfree", "warm_snowy"]
        if self.rng.random() < 0.5:
            keys.reverse()
        d, key = None, None
        for key in keys:
            d = c.draw(key, self.rng, "T7")
            if d is not None:
                break
        if d is None:
            return None
        i, t0 = d
        snowy = key == "warm_snowy"
        x0 = self._windows(i, t0, T7_LAGS)
        x1 = x0.clone()
        r_, p_ = self._pos(T7_LAGS, 10)
        for k in c.temps:
            x1[r_, p_, k] += 3.0 / self.x_std[k]
        q0, q1 = self._run(model, i, [x0, x1])
        w = torch.as_tensor(T7_W, device=q0.device, dtype=q0.dtype)
        r = (q1 - q0) * w
        if snowy:
            val = r.sum() / float(c.const.loc[i, "maf"])
            return torch.relu(val - ist.DEFAULT_TOL["T7_snowy"])
        Hs = int(c.const.loc[i, "H"])
        val = r[torch.as_tensor(T7_LAGS < Hs, device=r.device)].sum() / (float(c.const.loc[i, "q_mean"]) * 10)
        return torch.relu(val - ist.DEFAULT_TOL["T7_snowfree"])

    def _jacobian(self, model, batch):
        x = batch["x"][: self.n_jac].detach().clone().requires_grad_(True)
        a = None if batch.get("a") is None else batch["a"][: self.n_jac]
        with torch.backends.cudnn.flags(enabled=False):
            pred = model(x, a)
            (g,) = torch.autograd.grad(pred.sum(), x, create_graph=True)
        return g.pow(2).sum((1, 2)).mean()

    def _elasticity(self, model):
        cand = [i for i in self.days if np.isfinite(self.eps_obs[i]) and len(self.days[i])]
        if not cand:
            return torch.zeros((), device=self.tr.dev)
        i = cand[self.rng.integers(len(cand))]
        t = self.rng.choice(self.days[i], size=self.n_el)
        tr = self.tr
        ends = torch.from_numpy(t).to(tr.dev)
        idx = ends[:, None] - self.seq + 1 + torch.arange(self.seq, device=tr.dev)[None, :]
        x0 = tr.Xn[idx, i]
        x1 = x0.clone()
        k = self.cons.rain if self.cons is not None else tr.rec.channels.index(tr.cfg["roles"]["rain"])
        raw = x0[..., k] * self.x_std[k] + self.x_mean[k]
        x1[..., k] = (raw * 1.1 - self.x_mean[k]) / self.x_std[k]
        q0, q1 = self._run(model, i, [x0, x1])
        eps = (q1.sum() - q0.sum()) / q0.sum().clamp(min=1e-6) / 0.1
        return (eps - float(self.eps_obs[i])) ** 2


# --------------------------------------------------------------------------------------------------
# Set-up and one run
# --------------------------------------------------------------------------------------------------
def constraints_dir(exp: dict) -> Path:
    return Path(exp["out"]) / "remedy_constraints"


def setup(exp: dict, workers: int = 1) -> dict:
    """Training-data constraints for the penalties: the split's own (CAMELS-US) or the same validity build
    on the synthetic training record. Writes const.csv and exclusions.csv (by site name) and avoid.json
    (the battery's evaluation start days)."""
    from zoo import adapters
    from zoo.train import load_record
    ad = adapters.load(exp)
    inputs, const, pl, ch, sites = ad.battery_setup()
    out = constraints_dir(exp)
    out.mkdir(parents=True, exist_ok=True)
    if "c_max" in const.columns and hasattr(ad, "exclusions"):
        c = const.copy()
        c.index = [sites[i] for i in c.index]
        excl = ad.exclusions()
        info = {"source": "the split's validity build"}
    else:
        from camels import validity
        rec = load_record(ad.loader_spec())
        info = validity.build(rec, out / "build", "remedy", workers=workers, rain=ch.rain, temps=ch.temp)
        c = pd.read_csv(out / "build" / "const_remedy.csv", index_col=0)
        c.index = [rec.sites[i] for i in c.index]
        excl = pd.read_csv(out / "build" / "exclusions_remedy.csv", dtype={"basin": str})
        info["source"] = "validity build on the training record"
    c.index.name = "site"
    c.to_csv(out / "const.csv")
    excl[["basin", "family"]].to_csv(out / "exclusions.csv", index=False)
    avoid = {}
    for test, per in pl.items():
        for i, days in enumerate(per):
            if len(days):
                avoid.setdefault(sites[i], set()).update(int(d) for d in days)
    (out / "avoid.json").write_text(json.dumps({k: sorted(v) for k, v in avoid.items()}))
    (out / "info.json").write_text(json.dumps(info, indent=2, default=str))
    return info


def load_constraints(exp: dict, rec, roles: dict, seq: int) -> Constraints:
    d = constraints_dir(exp)
    const = pd.read_csv(d / "const.csv", dtype={"site": str}).set_index("site")
    excl = pd.read_csv(d / "exclusions.csv", dtype={"basin": str})
    avoid = {k: set(v) for k, v in json.loads((d / "avoid.json").read_text()).items()}
    return Constraints(rec, roles, const, excl, avoid, seq)


def train(cfg: dict, rec=None) -> pd.DataFrame:
    """One Phase 4 run: a zoo config plus "remedy" {kind, mult, warmup, drop} and "exp" (the experiment
    file, for the constraints)."""
    from zoo.train import Trainer
    rem = {"kind": "none", "mult": 0.0, "warmup": 2, "drop": [], **cfg.get("remedy", {})}
    cfg = dict(cfg)
    cfg["min_select_epoch"] = int(rem["warmup"]) + 1
    if rem["kind"] == "weight_decay":
        cfg["optimizer"], cfg["weight_decay"] = "adamw", float(rem["mult"]) * 0.01
    if cfg.get("augment"):
        from zoo import augment
        rec, scaler = augment.record(cfg, rec)
        tr = Trainer(cfg, rec, scaler=scaler)
    else:
        tr = Trainer(cfg, rec)
    cons = None
    if rem["kind"] in ("stress", "response"):
        exp = json.loads(Path(cfg["exp"]).read_text())
        cons = load_constraints(exp, tr.rec, cfg["roles"], int(tr.cfg["seq"]))
        (tr.dir / "constraints_summary.json").write_text(json.dumps(cons.summary(), indent=2))
    pen = Penalty(tr, rem["kind"], rem["mult"], cons, warmup=rem["warmup"], drop=rem["drop"], seed=int(cfg["seed"]))
    return tr.fit(penalty=pen)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("setup"); a1.add_argument("--exp", required=True, type=Path); a1.add_argument("--workers", type=int, default=1)
    a2 = sub.add_parser("train"); a2.add_argument("--config", required=True, type=Path)
    a = ap.parse_args()
    if a.cmd == "setup":
        print(json.dumps(setup(json.loads(a.exp.read_text()), a.workers), indent=2, default=str))
    else:
        train(json.loads(a.config.read_text()))
