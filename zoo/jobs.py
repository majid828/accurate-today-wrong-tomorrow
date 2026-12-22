"""Per-run jobs of a zoo experiment, run by zoo/queue.py (one process per job, one GPU each).

    python -m zoo.jobs evaluate  --experiment exp.json --run <run name>
    python -m zoo.jobs battery   --experiment exp.json --run <run name>
    python -m zoo.jobs baselines --experiment exp.json --run <run name>
    python -m zoo.jobs decompose --experiment exp.json --group <family>_<size>

exp.json: {"name", "adapter", "adapter_args", "run_dir", "configs" (list.txt of run configs), "out"}.
Outputs (in out/) have the same columns as the Gate 1 pipeline's, so the Gate 1 secondary code and the
zoo analysis read them alike:
    outcomes/<run>.csv   one row per site and scenario: validation NSE, outcome-period NSE, RMSE, KGE,
                         training water-balance error, mean and 5th/95th percentiles (model, observed, truth)
    sims/<run>.npz       daily predictions on the training and validation years and every scenario's
                         outcome period
    battery/<run>.csv    ist.hydrology_battery at the run's best epoch (unclipped outputs)
    baselines/<run>.csv  input-gradient norm and the model's elasticities (as run_baselines.py)
    decomp/<group>.csv   the battery on the all-seed ensemble of one configuration, every 5th placement
    mcdropout/<run>.csv  predictive spread under dropout on the outcome period's inputs
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "synthetic"))
sys.path.insert(0, str(ROOT / "synthetic" / "gate1_pipeline"))

from zoo import adapters, train as TR             # noqa: E402

N_GRAD_DAYS, GRAD_SEED = 100, 2027
P_SCALE, T_ADD = 1.1, 1.0
EVERY = 5


def _write(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _flow_stats(x, prefix):
    from evaluate_shifts import flow_stats
    return flow_stats(np.asarray(x, float), prefix)


def evaluate(exp: dict, run: str, device: str):
    from evaluate_shifts import kge
    ad = adapters.load(exp)
    run_dir = Path(exp["run_dir"]) / run
    ep = TR.best_epoch(run_dir)
    sc = ad.scenarios()
    hist = sc["hist"]
    val, _ = TR.predict(run_dir, hist, "valid", ep, device)
    train, _ = TR.predict(run_dir, hist, "train", ep, device)
    val_obs, train_obs = hist.obs("valid"), hist.obs("train")
    s_tr, e_tr = hist.periods["train"]
    s_va, e_va = hist.periods["valid"]
    rows, saved = [], {"basins": np.array(hist.sites), "epoch": ep, "train": train.astype(np.float32),
                       "dates_train": hist.dates[s_tr:e_tr].values.astype("datetime64[D]").astype(str),
                       "valid": val.astype(np.float32),
                       "dates_valid": hist.dates[s_va:e_va].values.astype("datetime64[D]").astype(str)}
    per = ad.outcome_period
    for name, rec in sc.items():
        pred, _ = TR.predict(run_dir, rec, per, ep, device)
        s, e = rec.periods[per]
        saved[name] = pred.astype(np.float32)
        saved["dates_test"] = rec.dates[s:e].values.astype("datetime64[D]").astype(str)
        truth = rec.extra.get("truth")
        rec_obs = rec.obs(per)
        for i, site in enumerate(rec.sites):
            obs, sim = rec_obs[:, i].astype(float), pred[:, i]
            ok = ~(np.isnan(sim) | np.isnan(obs))
            otr = train_obs[:, i]
            rows.append(dict(run=run, epoch=ep, basin=site, scenario=name,
                             val_nse=TR.nse(val[:, i], val_obs[:, i]), test_nse=TR.nse(sim, obs),
                             test_rmse=float(np.sqrt(np.mean((sim[ok] - obs[ok]) ** 2))) if ok.any() else np.nan,
                             test_kge=kge(sim, obs),
                             train_wb_error=(np.nansum(train[:, i][~np.isnan(otr)]) - np.nansum(otr)) / np.nansum(otr),
                             n_test=int(ok.sum()),
                             **_flow_stats(sim, "sim"), **_flow_stats(obs, "obs"),
                             **_flow_stats(truth[s:e, i] if truth is not None else np.full(e - s, np.nan), "true")))
    out = Path(exp["out"])
    (out / "sims").mkdir(parents=True, exist_ok=True)
    tmp = out / "sims" / f"{run}.partial.npz"
    np.savez_compressed(tmp, **saved)
    tmp.replace(out / "sims" / f"{run}.npz")
    _write(pd.DataFrame(rows), out / "outcomes" / f"{run}.csv")


BATCH = 1024        # windows per forward pass; 4,096 can need 30 GB or more of GPU memory (run_queue --batch)


def _model(exp, run, device, sites, cache_size=4):
    from zoo.wrapper import ZooModel
    return ZooModel(Path(exp["run_dir"]) / run, sites=sites, device=device, cache_size=cache_size, batch=BATCH)


def _peak(device: str) -> str:
    """Peak GPU memory of this job, for choosing --per-gpu."""
    import torch
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return ""
    return f", peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GB"


def _run_battery(ad, model, inputs, const, pl, ch):
    """The adapter's own battery if it has one (electricity), else the hydrology battery."""
    import ist
    if hasattr(ad, "battery"):
        return ad.battery(model, inputs, const, pl, ch)
    return ist.hydrology_battery(model, inputs, const, pl, ch)


def battery(exp: dict, run: str, device: str, limit: int | None = None):
    ad = adapters.load(exp)
    inputs, const, pl, ch, sites = ad.battery_setup()
    m = _model(exp, run, device, sites)
    keep = {i for i, s in enumerate(sites) if s in m.trained}
    pl = {k: [(p[:limit] if limit else p) if i in keep else p[:0] for i, p in enumerate(v)] for k, v in pl.items()}
    t = time.time()
    tab = _run_battery(ad, m, inputs, const, pl, ch)
    tab.insert(0, "run", run)
    tab["basin"] = [sites[c] for c in tab["catchment"]]
    _write(tab, Path(exp["out"]) / "battery" / f"{run}.csv")
    print(f"{run}: epoch {m.epoch}, {len(tab)} rows, {time.time() - t:.0f} s{_peak(device)}")


def baselines(exp: dict, run: str, device: str):
    ad = adapters.load(exp)
    inputs, const, pl, ch, sites = ad.battery_setup()
    hist = ad.scenarios()["hist"]
    m = _model(exp, run, device, sites, cache_size=1)
    cats = [i for i, s in enumerate(sites) if s in m.trained]
    s, e = hist.periods["train"]
    tm = hist.mask("train")[s:e][:, cats]
    q = {}
    runs = [("base", {}), ("t", {"add": {k: T_ADD for k in ch.temp}})]
    if ch.rain:                                       # electricity has no rain channel
        runs.insert(1, ("p", {"scale": {ch.rain: P_SCALE}}))
    for key, kw in runs:
        sim = np.maximum(m.simulate_period(inputs, cats, s, e, **kw), 0.0)
        q[key] = np.nanmean(np.where(tm, sim, np.nan), axis=0)
    rng = np.random.default_rng(GRAD_SEED)
    pool = np.arange(max(s, m.warmup), e)
    pool = pool[hist.mask("train")[pool].any(1)]
    days = np.sort(rng.choice(pool, N_GRAD_DAYS, replace=False))
    g = m.input_gradient_norm(inputs, np.repeat(cats, len(days)), np.tile(days, len(cats)))
    with np.errstate(invalid="ignore", divide="ignore"):
        tab = pd.DataFrame(dict(run=run, basin=[sites[c] for c in cats],
                                grad_norm=g.reshape(len(cats), len(days)).mean(1), q_mean_model=q["base"],
                                eps_p_model=(q["p"] / q["base"] - 1) / (P_SCALE - 1) if "p" in q else np.nan,
                                sens_t_model=(q["t"] / q["base"] - 1) / T_ADD, epoch=m.epoch))
    _write(tab, Path(exp["out"]) / "baselines" / f"{run}.csv")


def mcdropout(exp: dict, run: str, device: str, samples: int = 20, seed: int = 2027):
    """Predictive spread under dropout (Gal and Ghahramani 2016) on the outcome period's inputs: per site,
    the mean over days of the SD across `samples` dropout passes, over the mean prediction (larger =
    more uncertain). Uses unlabelled out-of-distribution inputs."""
    import torch
    from zoo.data import valid_ends
    ad = adapters.load(exp)
    run_dir = Path(exp["run_dir"]) / run
    model, cfg, sc, meta, ep = TR.load_run(run_dir, None, device)
    torch.manual_seed(seed)
    rows = []
    for name, rec in ad.scenarios().items():
        if name == "hist" and len(ad.scenarios()) > 1:
            continue
        dev = torch.device(device)
        Xn = torch.from_numpy(np.nan_to_num(sc.x(rec.X))).to(dev)
        sites = list(meta["sites"])
        A = sc.a(meta["A"]) if meta["A"].shape[1] else None
        An = None if A is None else torch.from_numpy(A[[sites.index(x) for x in rec.sites]]).to(dev)
        si, ti = valid_ends(rec, ad.outcome_period, cfg["seq"], need_target=False)
        si_t, ti_t = torch.from_numpy(si).to(dev), torch.from_numpy(ti).to(dev)
        model.train()                         # dropout on; no parameter changes (no optimiser step)
        draws = []
        with torch.no_grad():
            for _ in range(samples):
                z = np.empty(len(si), np.float32)
                for k in range(0, len(si), 2048):
                    sb, tb = si_t[k:k + 2048], ti_t[k:k + 2048]
                    z[k:k + len(sb)] = model(TR.windows(Xn, sb, tb, cfg["seq"]), None if An is None else An[sb]).cpu().numpy()
                draws.append(sc.y_from(z))
        model.eval()
        D = np.stack(draws)
        sd, mu = D.std(0), np.maximum(D.mean(0), 0.0)
        for i, site in enumerate(rec.sites):
            k = si == i
            rows.append(dict(run=run, basin=site, scenario=name, mc_rel_sd=float(sd[k].mean() / max(mu[k].mean(), 1e-9))
                             if k.any() else np.nan))
    _write(pd.DataFrame(rows), Path(exp["out"]) / "mcdropout" / f"{run}.csv")


def runs_of(exp: dict) -> list[dict]:
    return [json.loads(Path(p).read_text()) for p in Path(exp["configs"]).read_text().split() if p.strip()]


def decompose(exp: dict, group: str, device: str, every: int = EVERY):
    from zoo.wrapper import EnsembleModel
    ad = adapters.load(exp)
    inputs, const, pl, ch, sites = ad.battery_setup()
    members = [c["name"] for c in runs_of(exp) if f"{c['family']}_{c['size']}" == group
               and (Path(exp["run_dir"]) / c["name"] / "DONE").exists()]
    if len(members) < 2:
        raise ValueError(f"{group}: {len(members)} finished runs")
    ens = EnsembleModel([_model(exp, r, device, sites, cache_size=0) for r in members])
    keep = {i for i, s in enumerate(sites) if s in ens.trained}
    pl = {k: [p[::every] if i in keep else p[:0] for i, p in enumerate(v)] for k, v in pl.items()}
    tab = _run_battery(ad, ens, inputs, const, pl, ch)
    tab.insert(0, "group", group)
    tab.insert(1, "n_members", len(members))
    tab["basin"] = [sites[c] for c in tab["catchment"]]
    _write(tab, Path(exp["out"]) / "decomp" / f"{group}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["evaluate", "battery", "baselines", "decompose", "mcdropout"])
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--run")
    ap.add_argument("--group")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=BATCH, help="windows per forward pass (GPU memory)")
    a = ap.parse_args()
    BATCH = a.batch
    exp = json.loads(a.experiment.read_text())
    if a.step == "evaluate":
        evaluate(exp, a.run, a.device)
    elif a.step == "battery":
        battery(exp, a.run, a.device, a.limit)
    elif a.step == "baselines":
        baselines(exp, a.run, a.device)
    elif a.step == "mcdropout":
        mcdropout(exp, a.run, a.device)
    else:
        decompose(exp, a.group, a.device)
