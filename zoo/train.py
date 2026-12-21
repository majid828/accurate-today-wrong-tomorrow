"""Train one zoo model, and predict with a trained one.

    python -m zoo.train --config run.json

The config (JSON) holds:
    name, run_dir           the run is written to run_dir/name/
    data                    {"loader": "zoo.data:from_generic", "args": {...}, "train_sites": [...] (optional)}
    family, size            see zoo/models.py ("small" or "large")
    lr, seed                learning rate, random seed
and optionally (defaults in DEFAULTS): seq, batch, epochs, patience, min_epochs, clip, eps, device,
eval_batch, max_updates_per_epoch, clip_zero, and for Phase 4: optimizer ("adam" or "adamw"), weight_decay
(AdamW's decoupled decay), min_select_epoch (the first epoch that may be selected), roles (the rain,
temperature and radiation channels the process-structured comparators need) and predict_last_n.

Training follows the Gate 1 NeuralHydrology set-up: windows of `seq` steps ending on every training step
with an observed target, shuffled each epoch, NSE loss (squared error of the normalised target weighted
by 1 / (site SD + 0.1)^2), Adam at a constant rate, gradient norm clipped at 1, weights saved every epoch,
validation every epoch on every site, and early stopping on validation loss (patience 5 after at least 5
epochs, minimum improvement 1e-4). The epoch used later is the one with the best median validation NSE.
`penalty(model, batch, epoch)`, if given, is added to the loss (the remedy of Phase 4 uses it); if it has
an `end_epoch(epoch, trainer)` method, that is called after each epoch.

The MC-LSTM and hybrid comparators (zoo/comparators.py) loop over time, so they are trained
sequence-to-sequence as in NeuralHydrology: each window's loss covers its last predict_last_n (365) steps
that are training steps with an observed target, and their predictions are made with windows every
predict_last_n steps (predict_series). Every other family is trained and evaluated sequence-to-one.
"""
from __future__ import annotations

import argparse
import importlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from zoo.data import Record, Scaler, valid_ends
from zoo.models import build

DEFAULTS = dict(seq=730, batch=256, epochs=30, patience=5, min_epochs=5, min_delta=1e-4, clip=1.0, eps=0.1,
                device="cpu", eval_batch=2048, max_updates_per_epoch=None, clip_zero=True, optimizer="adam",
                weight_decay=0.0, min_select_epoch=1, roles=None, predict_last_n=None)
SEQ2SEQ = ("mclstm", "hybrid")


def n_out_of(cfg: dict) -> int:
    """Steps predicted per window in training: 1, or 365 for the loop-based comparators."""
    if cfg.get("predict_last_n"):
        return int(cfg["predict_last_n"])
    if cfg["family"] in SEQ2SEQ:
        from zoo.comparators import N_OUT
        return N_OUT
    return 1


def model_meta(cfg: dict, sc: "Scaler", channels) -> dict:
    return dict(channels=list(channels), roles=cfg.get("roles"), x_mean=sc.x_mean, x_std=sc.x_std,
                y_mean=sc.y_mean, y_std=sc.y_std, seq=int(cfg.get("seq", 730)))


def load_record(spec: dict) -> Record:
    mod, fn = spec["loader"].split(":")
    rec = getattr(importlib.import_module(mod), fn)(**spec["args"])
    if spec.get("train_sites"):
        rec = rec.subset(spec["train_sites"])
    return rec


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def windows(Xn: torch.Tensor, s: torch.Tensor, t: torch.Tensor, seq: int) -> torch.Tensor:
    """Xn (T, S, C); windows of seq steps ending on t at sites s -> (B, seq, C)."""
    idx = t[:, None] - seq + 1 + torch.arange(seq, device=Xn.device)[None, :]
    return Xn[idx, s[:, None].expand(-1, seq)]


def nse(sim: np.ndarray, obs: np.ndarray) -> float:
    ok = ~(np.isnan(sim) | np.isnan(obs))
    if ok.sum() < 2:
        return np.nan
    o, s = obs[ok], sim[ok]
    den = np.sum((o - o.mean()) ** 2)
    return float(1 - np.sum((s - o) ** 2) / den) if den > 0 else np.nan


@torch.no_grad()
def predict_series(model, Xn, An, sites, start: int, end: int, seq: int, n: int, batch: int) -> np.ndarray:
    """Normalised predictions (end - start, len(sites)) from windows ending every n steps, each giving its
    last n outputs (models trained sequence-to-sequence); NaN before the first complete window."""
    model.eval()
    first = max(start, seq - 1)
    out = np.full((end - start, len(sites)), np.nan, np.float32)
    if first >= end:
        return out
    ends = list(range(first + n - 1, end, n))
    if not ends or ends[-1] != end - 1:
        ends.append(end - 1)
    S = np.repeat(np.arange(len(sites)), len(ends))
    E = np.tile(np.array(ends), len(sites))
    site_idx = np.asarray(sites)
    for i in range(0, len(S), batch):
        sb, eb = torch.from_numpy(site_idx[S[i:i + batch]]).to(Xn.device), torch.from_numpy(E[i:i + batch]).to(Xn.device)
        z = model(windows(Xn, sb, eb, seq), None if An is None else An[sb], n_out=n).float().cpu().numpy()
        for k in range(len(sb)):
            e = int(E[i + k]); lo = max(e - n + 1, first)
            out[lo - start:e + 1 - start, S[i + k]] = z[k, n - (e + 1 - lo):]
    return out


@torch.no_grad()
def predict_windows(model, Xn, An, s, t, seq, batch) -> np.ndarray:
    model.eval()
    out = np.empty(len(s), np.float32)
    for i in range(0, len(s), batch):
        sb, tb = s[i:i + batch], t[i:i + batch]
        out[i:i + len(sb)] = model(windows(Xn, sb, tb, seq), None if An is None else An[sb]).float().cpu().numpy()
    return out


class Trainer:
    def __init__(self, cfg: dict, rec: Record | None = None, scaler: Scaler | None = None):
        """scaler, if given, replaces the one fitted on rec (the augmentation keeps the original data's)."""
        self.cfg = {**DEFAULTS, **cfg}
        c = self.cfg
        self.dir = Path(c["run_dir"]) / c["name"]
        self.dir.mkdir(parents=True, exist_ok=True)
        seed_all(int(c["seed"]))
        self.rec = rec if rec is not None else load_record(c["data"])
        self.dev = torch.device(c["device"])
        self.scaler = scaler if scaler is not None else Scaler.fit(self.rec)
        self.n_out = n_out_of(c)
        self.Xn = torch.from_numpy(np.nan_to_num(self.scaler.x(self.rec.X))).to(self.dev)
        self.yn = torch.from_numpy(self.scaler.y_to(self.rec.y)).to(self.dev)
        An = self.scaler.a(self.rec.A)
        self.An = None if An is None else torch.from_numpy(An).to(self.dev)
        self.w = torch.from_numpy(1.0 / (self.scaler.site_std + c["eps"]) ** 2).to(self.dev)
        self.tr = [torch.from_numpy(a).to(self.dev) for a in valid_ends(self.rec, "train", c["seq"])]
        self.va = [torch.from_numpy(a).to(self.dev) for a in valid_ends(self.rec, "valid", c["seq"])]
        n_static = 0 if self.An is None else self.An.shape[1]
        self.model = build(c["family"], c["size"], self.rec.X.shape[-1], n_static,
                           model_meta(c, self.scaler, self.rec.channels)).to(self.dev)
        if c["optimizer"] == "adamw":
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=float(c["lr"]), weight_decay=float(c["weight_decay"]))
        else:
            self.opt = torch.optim.Adam(self.model.parameters(), lr=float(c["lr"]))
        if self.n_out > 1:
            self.mtr = torch.from_numpy(self.rec.mask("train") & ~np.isnan(self.rec.y)).to(self.dev)
        self._save_meta()

    def _save_meta(self):
        c = {k: v for k, v in self.cfg.items()}
        (self.dir / "config.json").write_text(json.dumps(c, indent=2, default=str))
        self.scaler.save(self.dir / "scaler.npz")
        np.savez(self.dir / "sites.npz", sites=np.array(self.rec.sites), channels=np.array(self.rec.channels),
                 attr_names=np.array(self.rec.attr_names),
                 A=self.rec.A if self.rec.A is not None else np.zeros((len(self.rec.sites), 0), np.float32))

    def batch_loss(self, s, t):
        c = self.cfg
        x = windows(self.Xn, s, t, c["seq"])
        a = None if self.An is None else self.An[s]
        if self.n_out == 1:
            pred = self.model(x, a)
            return torch.mean(self.w[s] * (pred - self.yn[t, s]) ** 2), x
        n = self.n_out
        tt = t[:, None] - n + 1 + torch.arange(n, device=self.dev)[None, :]
        ss = s[:, None].expand(-1, n)
        m = self.mtr[tt, ss]
        y = torch.where(m, self.yn[tt, ss], torch.zeros_like(self.yn[tt, ss]))
        pred = self.model(x, a, n_out=n)
        return torch.sum(self.w[s][:, None] * (pred - y) ** 2 * m) / m.sum().clamp(min=1), x

    def validate(self) -> tuple[float, float, dict]:
        c = self.cfg
        s, t = self.va
        if self.n_out == 1:
            z = predict_windows(self.model, self.Xn, self.An, s, t, c["seq"], c["eval_batch"])
        else:
            v0, v1 = self.rec.periods["valid"]
            sites = np.unique(s.cpu().numpy())
            Z = predict_series(self.model, self.Xn, self.An, sites, v0, v1, c["seq"], self.n_out,
                               max(1, c["eval_batch"] // 8))
            col = {int(i): k for k, i in enumerate(sites)}
            sn, tn = s.cpu().numpy(), t.cpu().numpy()
            z = Z[tn - v0, [col[int(i)] for i in sn]]
        yt = self.yn[t, s].cpu().numpy()
        w = self.w[s].cpu().numpy()
        loss = float(np.mean(w * (z - yt) ** 2))
        sim, obs = self.scaler.y_from(z), self.scaler.y_from(yt)
        if c["clip_zero"]:
            sim = np.maximum(sim, 0.0)
        sn = s.cpu().numpy()
        per_site = {self.rec.sites[i]: nse(sim[sn == i], obs[sn == i]) for i in np.unique(sn)}
        return loss, float(np.nanmedian(list(per_site.values()))), per_site

    def fit(self, penalty=None) -> pd.DataFrame:
        c = self.cfg
        rng = np.random.default_rng(int(c["seed"]))
        s_all, t_all = self.tr
        n = len(s_all)
        best, bad, rows = np.inf, 0, []
        for epoch in range(1, int(c["epochs"]) + 1):
            t0 = time.time()
            self.model.train()
            perm = torch.from_numpy(rng.permutation(n)).to(self.dev)
            n_up = n // c["batch"] if n >= c["batch"] else 1       # as NeuralHydrology, also sequence-to-sequence
            if c["max_updates_per_epoch"]:
                n_up = min(n_up, int(c["max_updates_per_epoch"]))
            losses, pens = [], []
            for u in range(n_up):
                idx = perm[u * c["batch"]:(u + 1) * c["batch"]]
                s, t = s_all[idx], t_all[idx]
                loss, x = self.batch_loss(s, t)
                total = loss
                if penalty is not None:
                    p = penalty(self.model, dict(s=s, t=t, x=x, a=None if self.An is None else self.An[s], trainer=self), epoch)
                    if p is not None:
                        total = total + p
                        pens.append(float(p.detach()))
                self.opt.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), c["clip"])
                self.opt.step()
                losses.append(float(loss.detach()))
            torch.save(self.model.state_dict(), self.dir / f"model_epoch{epoch:03d}.pt")
            if penalty is not None and hasattr(penalty, "end_epoch"):
                penalty.end_epoch(epoch, self)
            vloss, vnse, _ = self.validate()
            rows.append(dict(epoch=epoch, train_loss=np.mean(losses), penalty=np.mean(pens) if pens else 0.0,
                             valid_loss=vloss, valid_median_nse=vnse, seconds=time.time() - t0))
            pd.DataFrame(rows).to_csv(self.dir / "metrics.csv", index=False)
            print(f"{c['name']} epoch {epoch}: train {rows[-1]['train_loss']:.4f}, valid loss {vloss:.4f}, "
                  f"median NSE {vnse:.3f}, {rows[-1]['seconds']:.0f} s", flush=True)
            if vloss < best - c["min_delta"]:
                best, bad = vloss, 0
            else:
                bad += 1
            if epoch > c["min_epochs"] and bad >= c["patience"]:
                break
        (self.dir / "DONE").write_text(f"best epoch {best_epoch(self.dir)}\n")
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------
# Trained runs
# --------------------------------------------------------------------------------------------------
def best_epoch(run_dir: Path) -> int:
    """The epoch with the best median validation NSE, from min_select_epoch on (Phase 4: after the warm-up,
    for every arm alike)."""
    run_dir = Path(run_dir)
    m = pd.read_csv(run_dir / "metrics.csv")
    first = 1
    if (run_dir / "config.json").exists():
        first = int(json.loads((run_dir / "config.json").read_text()).get("min_select_epoch", 1) or 1)
    if (m["epoch"] >= first).any():
        m = m[m["epoch"] >= first]
    return int(m.loc[m["valid_median_nse"].idxmax(), "epoch"])


def load_run(run_dir: Path, epoch: int | None = None, device: str = "cpu"):
    run_dir = Path(run_dir)
    cfg = {**DEFAULTS, **json.loads((run_dir / "config.json").read_text())}
    sc = Scaler.load(run_dir / "scaler.npz")
    meta = np.load(run_dir / "sites.npz", allow_pickle=False)
    n_static = meta["A"].shape[1]
    model = build(cfg["family"], cfg["size"], len(meta["channels"]), n_static, model_meta(cfg, sc, meta["channels"]))
    epoch = best_epoch(run_dir) if epoch is None else epoch
    model.load_state_dict(torch.load(run_dir / f"model_epoch{epoch:03d}.pt", map_location=device))
    model.to(device).eval()
    return model, cfg, sc, meta, epoch


def predict(run_dir: Path, rec: Record, period: str, epoch: int | None = None, device: str = "cpu",
            batch: int = 2048) -> tuple[np.ndarray, int]:
    """Predicted target (raw units) on the period's bounding rows at every site of rec (NaN where a window
    is incomplete or the step is outside the period's per-site mask), with the run's own normalisation;
    and the epoch used."""
    model, cfg, sc, meta, epoch = load_run(run_dir, epoch, device)
    dev = torch.device(device)
    Xn = torch.from_numpy(np.nan_to_num(sc.x(rec.X))).to(dev)
    sites = list(meta["sites"])
    A = sc.a(meta["A"]) if meta["A"].shape[1] else None
    An = None if A is None else torch.from_numpy(A[[sites.index(s) for s in rec.sites]]).to(dev)
    s, t = valid_ends(rec, period, cfg["seq"], need_target=False)     # inside the period's mask only
    start, end = rec.periods[period]
    out = np.full((end - start, len(rec.sites)), np.nan)
    n = n_out_of(cfg)
    if n == 1:
        z = predict_windows(model, Xn, An, torch.from_numpy(s).to(dev), torch.from_numpy(t).to(dev), cfg["seq"], batch)
    else:
        Z = predict_series(model, Xn, An, np.arange(len(rec.sites)), start, end, cfg["seq"], n, max(1, batch // 8))
        z = Z[t - start, s]
    sim = sc.y_from(z)
    out[t - start, s] = np.maximum(sim, 0.0) if cfg["clip_zero"] else sim
    return out, epoch


def main(config: Path):
    cfg = json.loads(Path(config).read_text())
    Trainer(cfg).fit()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, type=Path)
    main(ap.parse_args().config)
