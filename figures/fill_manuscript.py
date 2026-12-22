"""Fill the manuscript's result placeholders from the results tree.

    python -m figures.fill_manuscript [--results results] [--paper paper]

Writes <paper>/results.tex: one macro \\fill<key> for each placeholder that the results can fill. The
manuscript shows \\filled{<key>}{<placeholder>} as the filled text where the macro exists and as the grey
placeholder where it does not, so a missing result never leaves a gap or an old number. Placeholders that
results cannot fill (the e-mail address, Discussion, author contributions, the Zenodo DOI) are left alone.

It also writes the Extended Data rows that come from simulations: ed_table_oc.tex (Gate 1, full size, only
when results/oc/oc_full_summary.csv exists; otherwise the reduced-size rows stay) and ed_table_oc23.tex
(Gates 2 and 3). With stand-in results, results.tex sets \\standintrue and the manuscript prints a banner.

The sentences are drafts written from numbers, for the authors to rewrite; every number in them comes
from a results file, and none is rounded to a nicer value.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from figures.layout import Results

GROUP = {"gate1_regional_A": "64 units", "gate1_regional_B": "128 units", "gate1_local_A": "64 units",
         "gate1_local_B": "128 units"}
SPLIT = {"dsst": "warmer, drier years", "humid_arid": "humid to arid basins", "extremes": "years with extremes",
         "prepost": "later years"}
EXPERIMENT = {"synthetic_lstm": "the synthetic catchments (LSTM)", "camels_dsst_lstm": "CAMELS-US warmer, drier years (LSTM)",
              "camels_extremes_lstm": "CAMELS-US years with extremes (LSTM)",
              "camels_dsst_transformer": "CAMELS-US warmer, drier years (Transformer)",
              "camels_dsst_s4d": "CAMELS-US warmer, drier years (S4D)"}
BASE = {"water_balance": "water-balance error", "input_gradient": "input-gradient norm",
        "elasticity": "elasticity plausibility", "mc_dropout": "MC-dropout spread",
        "ensemble_deviation": "distance from the seed median", "aline": "ALine-D"}


# ---------------------------------------------------------------------------------------------- formatting
def n(x, d=2) -> str:
    """A number in math mode, so negative values get a true minus sign; no minus on a rounded zero."""
    t = f"{float(x):.{d}f}"
    return f"${t[1:] if t.startswith('-') and float(t) == 0 else t}$"


def pct(x, d=0) -> str:
    t = f"{100 * float(x):.{d}f}"
    return f"{t[1:] if t.startswith('-') and float(t) == 0 else t}\\%"


def spct(x, d=0) -> str:
    """A signed percentage: +12\\% or $-$12\\%."""
    t = f"{100 * float(x):+.{d}f}"
    if float(t) == 0:
        return f"{abs(float(t)):.{d}f}\\%"
    return (t if t.startswith("+") else "$-$" + t[1:]) + "\\%"


def has(r) -> bool:
    """A delta-rho result with a finite estimate and interval."""
    return isinstance(r, dict) and all(np.isfinite(float(v)) for v in [r.get("est", np.nan), *r.get("ci", [np.nan])])


def ci(v, lev) -> str:
    return f"{lev:g}\\% CI {n(v[0])} to {n(v[1])}"


def est(r: dict, lev) -> str:
    return f"{n(r['est'])} ({ci(r['ci'], lev)})"


def cite_fig(text: str, ref: str) -> str:
    """End a paragraph with its figure reference: '... text (Fig. 2).'"""
    return text.strip().rstrip(".") + f" (Fig.~\\ref{{{ref}}})."


def joined(items: list[str]) -> str:
    items = [i for i in items if i]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1] if items else ""


# ---------------------------------------------------------------------------------------------- sections
def gate1(R: Results) -> dict:
    out = {}
    if not R.has("gate1_decision"):
        return out
    d = R.json("gate1_decision")
    lev = 100 * d.get("level", 0.95)
    g = d["groups"]
    reg = [k for k in ("gate1_regional_A", "gate1_regional_B") if k in g]
    loc = [k for k in ("gate1_local_A", "gate1_local_B") if k in g]
    dec = d.get("decisions", {}).get("gate1_regional", {})
    # H1
    h1 = [f"{n(g[k]['median_sd_future_nse'])} with {GROUP[k]}" for k in reg]
    cv = [f"{n(g[k]['median_cv_returned_water'])}" for k in reg]
    s = (f"Across the {g[reg[0]]['seeds']} seeds of each regional configuration, the median across-seed SD of future "
         f"NSE was {joined(h1)}, and the median coefficient of variation of the water returned by a small pulse was "
         f"{joined(cv)}") if reg else ""
    if loc:
        s += (f"; for local models the median SD was {joined([n(g[k]['median_sd_future_nse']) for k in loc])} and the "
              f"coefficient of variation {joined([n(g[k]['median_cv_returned_water']) for k in loc])}")
    out["hone"] = s.strip().rstrip(".") + " (Fig.~\\ref{fig:concept}b--e)."
    # primary result
    parts = [f"{n(g[k]['delta_rho'])} ({ci(g[k]['ci'], lev)}) with {GROUP[k]}" for k in reg]
    share = [f"{pct(g[k]['share_pairs_S_better'])}" for k in reg]
    verdict = dec.get("verdict")
    s = (f"For the regional configurations, $\\Delta\\rho$ was {joined(parts)}, and the stress score ranked the seeds "
         f"better than validation NSE in {joined(share)} of catchment--shift pairs.")
    if verdict:
        s += f" The registered rule gave \\emph{{{verdict}}} at stage {dec.get('stage')}."
    sp = [n(g[k]["delta_rho_SP"]) + " (" + ci(g[k]["ci_SP"], lev) + ")" for k in reg]
    s += " The precipitation-only score $\\SP$ gave " + joined(sp) + "."
    if loc:
        lp = [n(g[k]["delta_rho"]) + " (" + ci(g[k]["ci"], lev) + ") with " + GROUP[k] for k in loc]
        s += " For local models, $\\Delta\\rho$ was " + joined(lp) + "."
    if R.has("gate1_comparisons"):
        c = R.csv("gate1_comparisons")
        c = c[c["group"] == reg[0]] if reg else c
        base = c[c["comparison"].str.startswith("S vs ")]
        if len(base):
            won = base[(base["est"] > 0) & (base["p_holm"] < 0.05)]
            s += (f" Against the other label-free scores, the stress score was ahead with a Holm-adjusted $p < 0.05$ for "
                  f"{len(won)} of {len(base)}"
                  + (f" ({joined([b.replace('S vs ', '').replace('_', ' ') for b in won['comparison']])})" if len(won) else "")
                  + f" ({GROUP.get(reg[0], '')}).")
        sel = c[c["comparison"] == "selection: stress5 - accuracy5"]
        if len(sel):
            r = sel.iloc[0]
            lo, hi = [float(v) for v in r["ci"].strip("[]").split(",")]
            s += (f" The mean of five seeds chosen by stress had a future NSE {n(r['est'])} "
                  f"(95\\% CI {n(lo)} to {n(hi)}) above that of five chosen by accuracy.")
    out["gateone"] = cite_fig(s, "fig:gate1")
    # claim
    claim = dec.get("claim")
    if reg:
        k = reg[0]
        s = (f"With the tests paired with S1 and S2 removed, $\\Snm$ against validation NSE, pooled over those shifts, gave "
             f"$\\Delta\\rho$ = {est(dict(est=g[k]['claimA_delta_rho_Snm_S1S2'], ci=g[k]['claimA_ci']), lev)} with "
             f"{GROUP[k]}")
        if len(reg) > 1:
            k2 = reg[1]
            s += (f" and {est(dict(est=g[k2]['claimA_delta_rho_Snm_S1S2'], ci=g[k2]['claimA_ci']), lev)} with "
                  f"{GROUP[k2]}")
        s += "."
        if claim in ("A", "B"):
            s += (" By the registered rule this supports claim A: the score predicts failure even without tests that "
                  "resemble the shift." if claim == "A" else
                  " By the registered rule this is claim B: the prediction may rest on tests that resemble the shift.")
        out["claim"] = s
        if claim == "A":
            out["abstractclaim"] = ", even when tests resembling the shift are removed"
        elif claim == "B":
            out["abstractclaim"] = ""
    # abstract rho
    if R.has("gate1_pairs"):
        p = R.csv("gate1_pairs")
        p = p[p["group"].isin(reg)]
        if len(p):
            out["abstractrho"] = f"mean within-catchment $\\rho$ {n(p['rho_S'].mean())} against {n(p['rho_val'].mean())}"
    # Fig. 1 caption specifics
    if R.has("exemplar"):
        z = np.load(R.path("exemplar"))
        seeds = [str(r).split("_seed")[1][:3].lstrip("0") if "_seed" in str(r) else str(r) for r in z["runs"]]
        out["figonebd"] = (f"In \\textbf{{b}}--\\textbf{{d}}, catchment {z['basin']} and seeds {seeds[0]} and {seeds[1]}: "
                           f"validation NSE {n(z['val_nse'][0], 3)} and {n(z['val_nse'][1], 3)}, NSE under S1 "
                           f"{n(z['nse_S1'][0])} and {n(z['nse_S1'][1])}.")
    # level
    lc = d.get("level_choice", {})
    if lc.get("min_coverage"):
        cov = lc["min_coverage"]
        out["ocfull"] = (f"In the simulation that set the level ({lc.get('replicates_per_setting', '')} replicates per setting), "
                         f"the 95\\% interval covered the truth in at least {n(cov.get('0.95', np.nan), 3)} of replicates in "
                         f"every setting, the 97.5\\% interval in at least {n(cov.get('0.975', np.nan), 3)} and the 99\\% "
                         f"interval in at least {n(cov.get('0.99', np.nan), 3)}; the rule therefore sets the level at "
                         f"{lev:g}\\%.")
    return out


def real(R: Results) -> dict:
    out, s = {}, ""
    if R.has("gate2"):
        d = R.json("gate2")
        lev = 100 * d.get("level", 0.95)
        sp = d["splits"]
        parts = [f"{n(sp[k]['S_vs_val']['est'])} for {SPLIT.get(k, k)} ({ci(sp[k]['S_vs_val']['ci'], lev)})"
                 for k in SPLIT if k in sp and has(sp[k].get("S_vs_val"))]
        nb = max(v.get("basins", 0) for v in sp.values())
        s += (f"In CAMELS-US ({nb} basins), $\\Delta\\rho$ of the stress score against validation NSE at seed level was "
              f"{joined(parts)}. H2 held in {len(d.get('H2_splits', []))} of {len(sp)} splits, so Gate~2 "
              f"{'passed' if d.get('gate2_pass') else 'did not pass'}.")
        el = [sp[k]["S_vs_elasticity"]["est"] for k in sp if has(sp[k].get("S_vs_elasticity"))]
        if el:
            s += f" Against the elasticity baseline, $\\Delta\\rho$ ranged from {n(min(el))} to {n(max(el))}."
        zoo = R.jsons("zoo_camels") if R.has("zoo_camels") else {}
        zp = [f"{n(v['zoo']['S_vs_val']['est'])} for {SPLIT.get(k.replace('zoo_', ''), k)}" for k, v in zoo.items()
              if has(v.get("zoo", {}).get("S_vs_val"))]
        if zp:
            s += f" Across the 50-model zoo it was {joined(zp)}."
        out["nbasins"] = f"100 synthetic and {nb} real"
    if R.has("gate3"):
        g = R.json("gate3")
        lev = 100 * g.get("level", 0.95)
        es = g.get("extreme_seasons", {})
        parts = [f"{n(es[k]['S_vs_val']['est'])} at {k} level ({ci(es[k]['S_vs_val']['ci'], lev)})"
                 for k in ("seed", "zoo", "architecture") if has(es.get(k, {}).get("S_vs_val"))]
        kept = g.get("informativeness", {}).get("kept", [])
        claim = g.get("claim")
        ctext = ("the heat-only claim could not be tested" if claim == "not testable" else
                 f"the heat-only score supports claim {claim}" if claim else "")
        s += (f" For hourly electricity demand, {len(kept)} test families were informative ({joined(kept)}); in the extreme "
              f"seasons $\\Delta\\rho$ was {joined(parts)}. Gate~3 {'passed' if g.get('gate3_pass') else 'did not pass'}"
              + (f", and {ctext}." if ctext else "."))
        ho = g.get("held_out_regions", {})
        hp = [f"{n(ho[k]['S_vs_val']['est'])} at {k} level" for k in ("seed", "zoo", "architecture")
              if has(ho.get(k, {}).get("S_vs_val"))]
        if hp:
            s += f" In held-out regions it was {joined(hp)}."
    if s:
        out["gatestwothree"] = cite_fig(s, "fig:real")
    if R.has("zoo_synthetic"):
        z = R.json("zoo_synthetic")
        if isinstance(z.get("zoo", {}).get("S_vs_val"), dict):
            lev = 100 * z.get("level", 0.95)
            out["zoo"] = (f"Across the synthetic zoo of {z.get('models')} models, $\\Delta\\rho$ was "
                          f"{est(z['zoo']['S_vs_val'], lev)} at zoo level"
                          + (f" and {est(z['architecture']['S_vs_val'], lev)} across architectures"
                             if isinstance(z.get("architecture", {}).get("S_vs_val"), dict) else "") + ".")
    return out


def theory(R: Results) -> dict:
    out = {}
    s = ""
    if R.has("linear_suite_json"):
        j = R.json("linear_suite_json")
        v = j["variance_share"]
        s += (f"Among {j['equally_accurate']} equally accurate linear models of {j['models']}, the frequencies the training "
              f"input barely excited carried {pct(v['off_support'])} of the variance of error under the shifted input, the "
              f"well-excited frequencies {pct(v['in_support'])} and the gain {pct(v['gain'], 1)} (the split matches a long "
              f"simulation to within {pct(j['decomposition_max_relative_error'], 1)}).")
    fams = {}
    for f in R.glob("certificates"):
        d = pd.read_csv(f)
        q = d[d["qualifies"].astype(bool)]
        fams[f.stem.replace("certificates_", "")] = (d["qualifies"].mean(), q["confirmed"].astype(bool).mean() if len(q) else np.nan,
                                                     len(q))
    if fams:
        name = {"lstm": "LSTMs", "transformer": "Transformers", "s4d": "S4D models", "tcn": "TCNs", "mlp": "lagged MLPs"}
        out["linshare"] = ("The linearity check passed at "
                           + joined([f"{pct(a)} of placements for {name.get(k, k)}" for k, (a, _, _) in fams.items()])
                           + "; at "
                           + joined([f"{pct(b)} of the {m} qualifying placements for {name.get(k, k)}"
                                     for k, (_, b, m) in fams.items() if st_finite(b)])
                           + " the certificate did not exceed the worst error found by the search.")
        s += " " + out["linshare"]
    if s:
        out["theory"] = cite_fig(s, "fig:theory")
    return out


def st_finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def remedy(R: Results) -> dict:
    out = {}
    res = R.jsons("remedy") if R.has("remedy") else {}
    parts, abstract = [], []
    for exp, r in res.items():
        for fam, f in r.get("families", {}).items():
            red = [p["reduction"] for p in f.get("per_scenario", {}).values()]
            if not red:
                continue
            # reduction = 1 - stress / none, so the change in error is its negative
            rs = [f"{spct(-x['est'])} (95\\% CI {spct(-x['ci'][1])} to {spct(-x['ci'][0])})" for x in red]
            h5 = f.get("H5", {})
            parts.append(f"in {EXPERIMENT.get(exp, exp.replace('_', ' '))}, the stress penalty changed the median "
                         f"out-of-distribution error by {joined(rs)} against no penalty, at a validation NSE "
                         f"{'within' if f['validation']['within'] else 'outside'} the tolerance, with H5 "
                         f"{'met' if h5 and all(v for v in h5.values() if v is not None) else 'not met'}")
            if fam == "lstm":
                abstract.append(np.mean([x["est"] for x in red]))
    if parts:
        out["remedy"] = cite_fig("Across arms trained to the same validation NSE, " + "; ".join(parts), "fig:remedy")
    if abstract and float(np.mean(abstract)) > 0:           # the abstract's sentence assumes a reduction
        out["abstractremedy"] = f"{100 * float(np.mean(abstract)):.0f}"
    return out


def consequence(R: Results) -> dict:
    out, s = {}, ""
    if R.has("consequence_synthetic"):
        c = R.json("consequence_synthetic")["stats"].get("Q5", {})
        if isinstance(c.get("stress_top5"), dict):
            s += (f"In the synthetic catchments, five seeds chosen by stress gave the true sign of low-flow change in "
                  f"{pct(c['stress_top5']['sign_accuracy'])} of {c['pairs']} catchment--shift pairs, five chosen by accuracy in "
                  f"{pct(c['accuracy_top5']['sign_accuracy'])}, and random fives in {pct(c['random5']['p05'])} to "
                  f"{pct(c['random5']['p95'])} (5th to 95th percentile).")
    for k, v in (R.jsons("consequence_camels") if R.has("consequence_camels") else {}).items():
        q = v["stats"].get("Q5", {})
        sv = q.get("stress_vs_accuracy", {})
        split = SPLIT.get(k.replace("consequence_", ""), k)
        if sv:
            s += (f" In CAMELS-US hindcasts ({split}, {q.get('significant_basins', 0)} basins with a significant observed "
                  f"change), stress-top-5 minus accuracy-top-5 sign accuracy was {n(sv['est'])} "
                  f"(95\\% CI {n(sv['ci'][0])} to {n(sv['ci'][1])}).")
        else:
            s += f" In CAMELS-US hindcasts ({split}), {q.get('significant_basins', 0)} basins had a significant observed change."
    if s:
        out["consequence"] = cite_fig(s, "fig:consequence")
    return out


FAMS = ("T1", "T3", "T4", "T6", "T7", "T8")


def real_validity(R: Results) -> tuple[dict, str | None]:
    """The split-half check of the data-derived constraints: per CAMELS-US split and electricity shift, the
    sites with training data, the conservation margin, and the site-family pairs it excluded (electricity:
    among authorities with training data only; held-out authorities have none and are not scored)."""
    rows, cam = [], []
    for p in R.glob("camels_margins"):
        j = json.loads(p.read_text())
        n, ex = int(j.get("basins_with_training", 0)), j.get("exclusions_by_family", {})
        rows.append(f"CAMELS-US, {SPLIT.get(j['split'], j['split'])} & {n} & {j['margin']:g} & "
                    + " & ".join(str(int(ex.get(f, 0))) for f in FAMS) + "\\\\")
        cam.append((j["split"], n, j["margin"], sum(int(v) for v in ex.values())))
    for p in R.glob("power_constraints"):
        split = json.loads(p.read_text())["split"]
        const = pd.read_csv(p.parent / f"const_{split}.csv", index_col=0)
        ex = pd.read_csv(p.parent / f"exclusions_{split}.csv", dtype={"basin": str})
        trained = set(const.index[const["T_h"].notna()])
        cnt = ex[ex["catchment"].isin(trained)].groupby("family").size().to_dict()
        name = {"extreme_seasons": "extreme seasons", "held_out_regions": "held-out regions"}.get(split, split)
        rows.append(f"Electricity, {name} & {len(trained)} & -- & "
                    + " & ".join("--" if f in ("T1", "T4") else str(int(cnt.get(f, 0))) for f in FAMS) + "\\\\")
    out = {}
    if cam:
        margins = {m for _, _, m, _ in cam}
        mtext = (f"{margins.pop():g} for {'both splits' if len(cam) == 2 else 'every split'}" if len(margins) == 1
                 else joined([f"{m:g} for {SPLIT.get(s, s)}" for s, _, m, _ in cam]))
        removed = [f"{e} of {len(FAMS) * n} basin--test pairs for {SPLIT.get(s, s)}" if i == 0
                   else f"{e} of {len(FAMS) * n} for {SPLIT.get(s, s)}" for i, (s, n, _, e) in enumerate(cam)]
        out["realvalidity"] = ("On CAMELS-US the conservation margin was " + mtext
                               + ", and the split-half check removed " + joined(removed)
                               + " (Extended Data Table~\\ref{tab:realvalidity}).")
    return out, ("\n".join(rows) + "\n") if rows else None


def counts(R: Results) -> dict:
    total = 0
    if R.has("gate1_decision"):
        for k, g in R.json("gate1_decision")["groups"].items():
            total += g["seeds"] * (g["catchments"] if "local" in k else 1)
    if R.has("zoo_synthetic"):
        total += int(R.json("zoo_synthetic").get("models", 0))
    if R.has("gate2"):
        total += sum(int(v.get("seeds", 0)) for v in R.json("gate2")["splits"].values())
    for v in (R.jsons("zoo_camels") if R.has("zoo_camels") else {}).values():
        total += int(v.get("models", 0))
    if R.has("gate3"):
        g = R.json("gate3")
        for sh in ("extreme_seasons", "held_out_regions"):
            for lev in ("seed", "zoo"):
                total += int(g.get(sh, {}).get(lev, {}).get("units", 0))
    return {"nmodels": f"{total:,}".replace(",", "{,}")} if total else {}


def intro(F: dict) -> dict:
    keys = [k for k in ("gateone", "gatestwothree", "remedy") if k in F]
    return {} if not keys else {"introfindings": " ".join(F[k].split(". ")[0].rstrip(".") + "." for k in keys)}


# ---------------------------------------------------------------------------------------------- tables
def ed_oc(R: Results) -> str | None:
    if not R.has("oc_gate1"):
        return None
    s = R.csv("oc_gate1")
    cols = [(20, 0.95), (40, 0.95), (40, 0.975)]
    rng = lambda v: f"{v.min():.2f}" if np.isclose(v.min(), v.max()) else f"{v.min():.2f}--{v.max():.2f}"   # noqa: E731
    lines = []
    for d in sorted(s["delta"].unique()):
        cells = []
        for N, lev in cols:
            q = s[(s["delta"] == d) & (s["N"] == N) & np.isclose(s["level"], lev)]
            cells += [rng(q["A_pass"]) if len(q) else "--", rng(q["final_pass"]) if len(q) else "--"]
        lines.append(f"{d:.1f} & " + " & ".join(cells) + "\\\\")
    lines.append("\\midrule")
    cov = [s[(s["N"] == N) & np.isclose(s["level"], lev)]["coverage"].min() for N, lev in cols]
    fp = [s[(s["N"] == N) & np.isclose(s["level"], lev)]["claimA_null_reject"].max() for N, lev in cols]
    lines.append("Minimum coverage & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{c:.3f}}}" for c in cov) + "\\\\")
    lines.append("Claim A false positive, maximum & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{f:.3f}}}" for f in fp) + "\\\\")
    return "\n".join(lines) + "\n"


def ed_oc23(R: Results) -> str | None:
    rows = []
    for key, name in (("oc_gate2", "Gate 2"), ("oc_gate3", "Gate 3")):
        if not R.has(key):
            continue
        s = R.csv(key)
        for d in sorted(s["delta"].unique()):
            q = s[s["delta"] == d]
            cells = []
            for lev in ("0.95", "0.975", "0.99"):
                c = f"pass_{lev}"
                v = q[c] if c in q else pd.Series(dtype=float)
                cells.append("--" if v.empty else (f"{v.min():.2f}" if np.isclose(v.min(), v.max())
                                                   else f"{v.min():.2f}--{v.max():.2f}"))
            rows.append(f"{name} & {d:.1f} & " + " & ".join(cells) + "\\\\")
    return "\n".join(rows) + "\n" if rows else None


# ---------------------------------------------------------------------------------------------- main
def fills(R: Results) -> dict:
    F = {}
    for f in (gate1, real, theory, remedy, consequence, counts):
        F.update(f(R))
    F.update(real_validity(R)[0])
    F.update(intro(F))
    if R.has("oc_gate1"):
        s = R.csv("oc_gate1")
        F["edtableocsize"] = f"{int(s['reps'].max())} replicates per setting (full size)"
    return F


def write(R: Results, paper: Path) -> dict:
    F = fills(R)
    lines = ["% Written by figures/fill_manuscript.py from the results tree; do not edit by hand.",
             "\\standintrue" if R.standin else "\\standinfalse"]
    for k, v in sorted(F.items()):
        lines.append(f"\\expandafter\\def\\csname fill{k}\\endcsname{{{v}}}")
    (paper / "results.tex").write_text("\n".join(lines) + "\n")
    t = ed_oc(R)
    if t:
        (paper / "ed_table_oc.tex").write_text(t)
    t = ed_oc23(R)
    if t:
        (paper / "ed_table_oc23.tex").write_text(t)
    t = real_validity(R)[1]
    if t:
        (paper / "ed_table_realvalidity.tex").write_text(t)
    return F


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=None)
    ap.add_argument("--paper", default=str(Path(__file__).resolve().parents[1] / "paper"))
    a = ap.parse_args()
    F = write(Results(a.results), Path(a.paper))
    print(f"filled {len(F)} placeholders: {', '.join(sorted(F))}")


if __name__ == "__main__":
    main()
