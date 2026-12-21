"""Synthetic HBV-type catchments for Gate 1 (Phase 0 of the stress-test project).

What it makes
-------------
* About 100 catchments with sampled climate (temperature, precipitation regime, latitude) and HBV
  parameters. Half use a linear slow store, half a power-law slow store; the slow-store time scale
  is log-uniform on 10-150 days.
* 40 years (1980-2019) of daily weather from a stochastic generator: AR(1) temperature anomalies on
  a seasonal cycle, a two-state Markov chain for wet days with a seasonal wet probability, and gamma
  amounts scaled to the sampled mean annual precipitation. PET is Oudin's temperature-based formula,
  so warming acts through evaporation and snow.
* The noise model that the trained models see (Appendix A of the plan): log-normal precipitation error,
  10% of wet days moved by one day, Gaussian temperature error, log-normal streamflow error, and static
  attributes with a multiplicative error and two of the six storage parameters left out.
* Future scenarios from the noise-free generator: S1 (+3 C, -15% precipitation), S2 (wet-day amounts
  above the training 90th percentile intensified by 20%) and S3 (seasonal cycles shifted by 30 days).
* A NeuralHydrology "generic" dataset for every scenario and noise level, plus the true states that the
  stress-test library needs.

Periods: 1980-1982 warm-up, 1983-2004 training, 2005-2009 validation, 2010-2019 test (historical or
future, depending on the scenario).

Usage:  python generator.py --out DIR [--n 100] [--seed 2027] [--noise primary half]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import lfilter

START, END = "1980-01-01", "2019-12-31"
TRAIN = ("1983-01-01", "2004-12-31")
VALID = ("2005-01-01", "2009-12-31")
TEST = ("2010-01-01", "2019-12-31")
S_REF = 50.0                     # mm; slow-store storage at which the time scale equals TAU_S

PRIMARY_NOISE = dict(p_logsd=0.15, p_shift_frac=0.10, t_sd=1.0, q_logsd=0.10, attr_logsd=0.20)
NOISE_LEVELS = {"primary": 1.0, "half": 0.5}
STORAGE_PARAMS = ["FC", "BETA", "LP", "K1", "PERC", "TAU_S"]
HIDDEN_PARAMS = ["BETA", "PERC"]  # left out of the static attributes the models see
HBV_PARAMS = ["TT", "DDF", "FC", "BETA", "LP", "K0", "UZL", "K1", "PERC", "TAU_S", "slow_b"]


def dates() -> pd.DatetimeIndex:
    return pd.date_range(START, END, freq="D")


def period_mask(d: pd.DatetimeIndex, period) -> np.ndarray:
    return np.asarray((d >= period[0]) & (d <= period[1]))


# --------------------------------------------------------------------------------------------------
# Catchments
# --------------------------------------------------------------------------------------------------
def sample_catchments(n: int = 100, seed: int = 2027) -> pd.DataFrame:
    """Climate and HBV parameters for n catchments (uniform ranges; TAU_S and MAP log-uniform)."""
    rng = np.random.default_rng(seed)

    def u(a, b):
        return rng.uniform(a, b, n)

    df = pd.DataFrame({
        "gauge_id": [f"syn{i:03d}" for i in range(n)],
        "lat": u(30.0, 48.0),
        "t_mean": u(-2.0, 18.0), "t_amp": u(6.0, 16.0), "t_sd": u(1.5, 3.0),
        "map": np.exp(u(np.log(400.0), np.log(2000.0))),
        "p_wet_base": u(0.20, 0.45), "p_wet_amp": u(0.0, 0.15), "p_phase": u(0.0, 365.0),
        "p_persist": u(0.50, 0.75), "p_shape": u(0.6, 1.0),
        "TT": u(-1.0, 1.0), "DDF": u(2.0, 5.0), "FC": u(100.0, 400.0), "BETA": u(1.0, 4.0),
        "LP": u(0.5, 0.9), "K0": u(0.10, 0.40), "UZL": u(10.0, 40.0), "K1": u(0.05, 0.20),
        "PERC": u(0.5, 3.0), "TAU_S": np.exp(u(np.log(10.0), np.log(150.0))),
    })
    df["slow_form"] = np.where(np.arange(n) % 2 == 0, "linear", "power")
    df["slow_b"] = np.where(df["slow_form"] == "power", rng.uniform(1.5, 2.5, n), 1.0)
    return df


# --------------------------------------------------------------------------------------------------
# Weather and PET
# --------------------------------------------------------------------------------------------------
def extraterrestrial_radiation(lat_deg: np.ndarray, doy: np.ndarray) -> np.ndarray:
    """FAO-56 extraterrestrial radiation, MJ m-2 d-1; returns (n_days, n_catchments)."""
    phi = np.deg2rad(np.asarray(lat_deg))[None, :]
    j = np.asarray(doy)[:, None]
    dr = 1.0 + 0.033 * np.cos(2 * np.pi * j / 365.0)
    delta = 0.409 * np.sin(2 * np.pi * j / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return (24 * 60 / np.pi) * 0.0820 * dr * (ws * np.sin(phi) * np.sin(delta)
                                              + np.cos(phi) * np.cos(delta) * np.sin(ws))


def oudin_pet(T: np.ndarray, Re: np.ndarray) -> np.ndarray:
    """Oudin et al. (2005) PET in mm/d from air temperature (C) and extraterrestrial radiation."""
    return np.where(T + 5.0 > 0.0, Re / 2.45 * (T + 5.0) / 100.0, 0.0)


def weather(cats: pd.DataFrame, d: pd.DatetimeIndex, seed: int, season_shift: float = 0.0):
    """True daily P (mm), T (C) and Re for all catchments; arrays of shape (n_days, n_catchments).

    The random draws depend only on (seed, catchment), so a run with season_shift=30 uses the same
    anomalies and uniforms as the historical run and differs only in the timing of the seasons."""
    n, C = len(d), len(cats)
    doy = d.day_of_year.values.astype(float)
    eps = np.empty((n, C)); uw = np.empty((n, C)); g = np.empty((n, C))
    for i in range(C):
        r = np.random.default_rng([seed, i])
        eps[:, i] = r.standard_normal(n)
        uw[:, i] = r.random(n)
        g[:, i] = r.gamma(cats["p_shape"].values[i], 1.0, n)
    phi = 0.7
    anom = lfilter([1.0], [1.0, -phi], eps * np.sqrt(1 - phi ** 2), axis=0) * cats["t_sd"].values
    T = (cats["t_mean"].values + cats["t_amp"].values
         * np.sin(2 * np.pi * (doy[:, None] - 110.0 - season_shift) / 365.0) + anom)
    p01 = np.clip(cats["p_wet_base"].values + cats["p_wet_amp"].values
                  * np.sin(2 * np.pi * (doy[:, None] - cats["p_phase"].values - season_shift) / 365.0),
                  0.02, 0.95)
    p11 = cats["p_persist"].values
    wet = np.zeros((n, C), bool)
    wet[0] = uw[0] < p01[0]
    for t in range(1, n):
        wet[t] = uw[t] < np.where(wet[t - 1], p11, p01[t])
    pi_wet = cats["p_wet_base"].values / (1.0 - p11 + cats["p_wet_base"].values)
    mean_amount = cats["map"].values / 365.25 / pi_wet
    P = np.where(wet, g * mean_amount / cats["p_shape"].values, 0.0)
    Re = extraterrestrial_radiation(cats["lat"].values, d.day_of_year.values)
    return P, T, Re


# --------------------------------------------------------------------------------------------------
# HBV (vectorised over a batch of runs)
# --------------------------------------------------------------------------------------------------
def params_of(cats: pd.DataFrame, idx=None) -> dict:
    sub = cats if idx is None else cats.iloc[np.asarray(idx)]
    return {k: sub[k].values.astype(float) for k in HBV_PARAMS}


def initial_state(par: dict) -> np.ndarray:
    B = len(par["FC"])
    return np.stack([np.zeros(B), 0.5 * par["FC"], np.zeros(B), np.full(B, S_REF)])


def hbv(par: dict, P: np.ndarray, T: np.ndarray, PET: np.ndarray, state0: np.ndarray | None = None,
        return_states: bool = False, return_fluxes: bool = False):
    """HBV-type model run for a batch of B runs (columns). Inputs have shape (n, B).

    Stores: snow pack SP, soil moisture SM, upper zone SUZ, slow store SLZ. The slow store drains as
    q2 = S_REF / TAU_S * (SLZ / S_REF) ** b, which is linear for b = 1.
    Returns Q (n, B); optionally the states before each day (n + 1, 4, B) and the ET flux (n, B)."""
    n, B = P.shape
    TT, DDF, FC, BETA, LP = par["TT"], par["DDF"], par["FC"], par["BETA"], par["LP"]
    K0, UZL, K1, PERC, TAU, b = par["K0"], par["UZL"], par["K1"], par["PERC"], par["TAU_S"], par["slow_b"]
    s = initial_state(par) if state0 is None else np.array(state0, dtype=float)
    SP, SM, SUZ, SLZ = s[0].copy(), s[1].copy(), s[2].copy(), s[3].copy()
    Q = np.empty((n, B))
    ET_all = np.empty((n, B)) if return_fluxes else None
    states = np.empty((n + 1, 4, B)) if return_states else None
    for t in range(n):
        if return_states:
            states[t] = (SP, SM, SUZ, SLZ)
        Pt, Tt = P[t], T[t]
        cold = Tt < TT
        snow = np.where(cold, Pt, 0.0)
        rain = Pt - snow
        SP = SP + snow
        melt = np.minimum(SP, DDF * np.maximum(Tt - TT, 0.0))
        SP = SP - melt
        inp = rain + melt
        rech = inp * np.minimum(SM / FC, 1.0) ** BETA
        SM = SM + inp - rech
        ET = np.minimum(SM, PET[t] * np.minimum(SM / (LP * FC), 1.0))
        SM = SM - ET
        excess = np.maximum(SM - FC, 0.0)
        SM = SM - excess
        SUZ = SUZ + rech + excess
        perc = np.minimum(SUZ, PERC)
        SUZ = SUZ - perc
        SLZ = SLZ + perc
        q0 = K0 * np.maximum(SUZ - UZL, 0.0)
        q1 = K1 * SUZ
        SUZ = SUZ - q0 - q1
        q2 = np.minimum(S_REF / TAU * (SLZ / S_REF) ** b, SLZ)
        SLZ = SLZ - q2
        Q[t] = q0 + q1 + q2
        if return_fluxes:
            ET_all[t] = ET
    out = [Q]
    if return_states:
        states[n] = (SP, SM, SUZ, SLZ)
        out.append(states)
    if return_fluxes:
        out.append(ET_all)
    return out[0] if len(out) == 1 else tuple(out)


# --------------------------------------------------------------------------------------------------
# Scenarios and noise
# --------------------------------------------------------------------------------------------------
def scenario_forcing(cats, d, seed, name, P_hist=None, T_hist=None, Re=None):
    """True forcing for 'hist', 'S1', 'S2' or 'S3' (whole record)."""
    if name == "S3":
        return weather(cats, d, seed, season_shift=30.0)
    if P_hist is None:
        P_hist, T_hist, Re = weather(cats, d, seed)
    if name == "hist":
        return P_hist, T_hist, Re
    if name == "S1":
        return P_hist * 0.85, T_hist + 3.0, Re
    if name == "S2":
        tr = period_mask(d, TRAIN)
        P = P_hist.copy()
        for i in range(P.shape[1]):
            wet = P_hist[tr, i][P_hist[tr, i] > 0]
            p90 = np.quantile(wet, 0.90)
            P[:, i] = np.where(P_hist[:, i] > p90, P_hist[:, i] * 1.2, P_hist[:, i])
        return P, T_hist, Re
    raise ValueError(name)


def observe(P, T, Q, level: float, seed: int):
    """What the models see: noisy precipitation, temperature and streamflow. level scales all errors."""
    nz = {k: v * level for k, v in PRIMARY_NOISE.items()}
    rng = np.random.default_rng(seed)
    sp = nz["p_logsd"]
    P_obs = P * rng.lognormal(-sp ** 2 / 2, sp, P.shape) if sp > 0 else P.copy()
    move = (P_obs > 0) & (rng.random(P.shape) < nz["p_shift_frac"])
    move[-1] = False
    moved = np.where(move, P_obs, 0.0)
    P_obs = P_obs - moved
    P_obs[1:] += moved[:-1]                      # the rain is reported one day late
    T_obs = T + rng.normal(0.0, nz["t_sd"], T.shape)
    sq = nz["q_logsd"]
    Q_obs = Q * rng.lognormal(-sq ** 2 / 2, sq, Q.shape) if sq > 0 else Q.copy()
    return P_obs, T_obs, Q_obs


def static_attributes(cats, d, P_obs, T_obs, Re, level: float, seed: int) -> pd.DataFrame:
    """Static attributes from the noisy training-period forcing plus noisy storage parameters."""
    tr = period_mask(d, TRAIN)
    rng = np.random.default_rng(seed)
    Pt, Tt = P_obs[tr], T_obs[tr]
    pet = oudin_pet(Tt, Re[tr])
    p_mean = Pt.mean(0)
    att = pd.DataFrame({
        "gauge_id": cats["gauge_id"].values,
        "p_mean": p_mean,
        "pet_mean": pet.mean(0),
        "aridity": pet.mean(0) / p_mean,
        "frac_snow": (Pt * (Tt < 0)).sum(0) / Pt.sum(0),
        "high_prec_freq": (Pt > 5 * p_mean).mean(0) * 365.25,
        "t_mean_obs": Tt.mean(0),
    })
    sd = PRIMARY_NOISE["attr_logsd"] * level
    for p in STORAGE_PARAMS:
        if p in HIDDEN_PARAMS:
            continue
        att[p.lower()] = cats[p].values * rng.lognormal(0.0, sd, len(cats))
    return att.set_index("gauge_id")


def write_generic_dataset(out: Path, cats, d, P_obs, T_obs, Re, Q_obs, Q_true, attrs: pd.DataFrame):
    """NeuralHydrology GenericDataset layout: time_series/<basin>.nc and attributes/attributes.csv."""
    import xarray as xr
    (out / "time_series").mkdir(parents=True, exist_ok=True)
    (out / "attributes").mkdir(parents=True, exist_ok=True)
    for i, gid in enumerate(cats["gauge_id"].values):
        ds = xr.Dataset(
            {"prcp": ("date", P_obs[:, i].astype("float32")),
             "tmean": ("date", T_obs[:, i].astype("float32")),
             "srad": ("date", Re[:, i].astype("float32")),
             "qobs": ("date", Q_obs[:, i].astype("float32")),
             "qtrue": ("date", Q_true[:, i].astype("float32"))},
            coords={"date": d.values})
        ds.to_netcdf(out / "time_series" / f"{gid}.nc")
    attrs.to_csv(out / "attributes" / "attributes.csv")


def build(out: Path | None, n: int = 100, seed: int = 2027, levels=("primary", "half"),
          scenarios=("hist", "S1", "S2", "S3")):
    """Generate everything. Returns a dict with the catchment table and, per scenario, the true
    forcing, true flow and true states (for the stress tests). Writes datasets if out is given."""
    d = dates()
    cats = sample_catchments(n, seed)
    par = params_of(cats)
    Ph, Th, Re = weather(cats, d, seed)
    result = {"cats": cats, "dates": d, "truth": {}}
    attrs_by_level = {}
    for k, sc in enumerate(scenarios):
        P, T, Re_s = scenario_forcing(cats, d, seed, sc, Ph, Th, Re)
        Q, states, ET = hbv(par, P, T, oudin_pet(T, Re_s), return_states=True, return_fluxes=True)
        result["truth"][sc] = dict(P=P, T=T, Re=Re_s, Q=Q, states=states, ET=ET)
        for lev in levels:
            P_obs, T_obs, Q_obs = observe(P, T, Q, NOISE_LEVELS[lev], seed=seed * 100 + k)
            if sc == "hist":
                attrs_by_level[lev] = static_attributes(cats, d, P_obs, T_obs, Re_s, NOISE_LEVELS[lev],
                                                        seed=seed + 7)
            result.setdefault("obs", {}).setdefault(lev, {})[sc] = dict(P=P_obs, T=T_obs, Q=Q_obs)
            if out is not None:
                write_generic_dataset(Path(out) / lev / sc, cats, d, P_obs, T_obs, Re_s, Q_obs, Q,
                                      attrs_by_level[lev])
    if out is not None:
        out = Path(out)
        cats.to_csv(out / "catchments_true_parameters.csv", index=False)
        (out / "basins_all.txt").write_text("\n".join(cats["gauge_id"]) + "\n")
        local = cats["gauge_id"].values[local_five(cats)]
        (out / "basins_local5.txt").write_text("\n".join(local) + "\n")
        (out / "generator_settings.json").write_text(json.dumps(
            {"n": n, "seed": seed, "levels": list(levels), "scenarios": list(scenarios),
             "noise_primary": PRIMARY_NOISE, "hidden_params": HIDDEN_PARAMS,
             "periods": {"train": TRAIN, "valid": VALID, "test": TEST}}, indent=2))
    return result


def local_five(cats: pd.DataFrame) -> np.ndarray:
    """Five catchments spread evenly over mean annual precipitation, for the local models."""
    order = np.argsort(cats["map"].values)
    picks = order[np.linspace(0, len(order) - 1, 5).round().astype(int)]
    return np.sort(picks)


def local_stage_b(cats: pd.DataFrame, n: int = 20) -> np.ndarray:
    """The local catchments of the Gate 1 second stage: the five of local_five plus n - 5 more, each the
    not-yet-chosen catchment nearest to an evenly spaced rank of mean annual precipitation."""
    order = np.argsort(cats["map"].values)          # order[r] = catchment at MAP rank r
    rank_of = np.empty(len(order), dtype=int); rank_of[order] = np.arange(len(order))
    chosen = list(local_five(cats))
    for target in np.linspace(0, len(order) - 1, n - 3)[1:-1]:
        free = [c for c in range(len(order)) if c not in chosen]
        chosen.append(min(free, key=lambda c: (abs(rank_of[c] - target), c)))
    return np.sort(np.array(chosen[:n]))


def water_balance_error(par, P, T, Re):
    """Largest relative water-balance error over the record (should be at round-off)."""
    Q, states, ET = hbv(par, P, T, oudin_pet(T, Re), return_states=True, return_fluxes=True)
    storage = states[:, :, :].sum(1)
    lhs = P.sum(0)
    rhs = Q.sum(0) + ET.sum(0) + storage[-1] - storage[0]
    return np.max(np.abs(lhs - rhs) / lhs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--noise", nargs="+", default=["primary", "half"])
    a = ap.parse_args()
    build(Path(a.out), a.n, a.seed, tuple(a.noise))
