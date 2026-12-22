"""Run a zoo experiment's jobs on one machine with several GPUs (the Gate 1 scheduler, run_queue.py).

    python -m zoo.queue train     --experiment exp.json --gpus 0 1 --per-gpu 4
    python -m zoo.queue evaluate  --experiment exp.json --gpus 0 1 --per-gpu 4
    python -m zoo.queue battery   --experiment exp.json --gpus 0 1 --per-gpu 2
    python -m zoo.queue baselines --experiment exp.json --gpus 0 1 --per-gpu 4
    python -m zoo.queue decompose --experiment exp.json --gpus 0 1 --per-gpu 1

A job is done when its output exists (training: run_dir/<run>/DONE), so the queue can be stopped and
started again. The training configs come from exp.json's "configs" list (zoo.sweep writes it).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "synthetic" / "gate1_pipeline"))
from run_queue import run_queue          # noqa: E402


def jobs_for(step: str, exp_path: Path, device: str, limit: int | None = None, batch: int | None = None) -> list[dict]:
    exp = json.loads(exp_path.read_text())
    cfg_paths = [Path(p) for p in Path(exp["configs"]).read_text().split() if p.strip()]
    cfgs = [json.loads(p.read_text()) for p in cfg_paths]
    run_dir, out = Path(exp["run_dir"]), Path(exp["out"])
    py = [sys.executable, "-m"]
    if step == "train":                  # Phase 4 configs (a "remedy" block) train through zoo.remedy
        return [dict(name=c["name"], done=run_dir / c["name"] / "DONE", on_success=None,
                     cmd=py + (["zoo.remedy", "train"] if "remedy" in c else ["zoo.train"]) + ["--config", str(p)])
                for c, p in zip(cfgs, cfg_paths)]
    finished = [c for c in cfgs if (run_dir / c["name"] / "DONE").exists()]
    if step == "decompose":
        groups = sorted({f"{c['family']}_{c['size']}" for c in finished})
        return [dict(name=g, done=out / "decomp" / f"{g}.csv", on_success=None,
                     cmd=py + ["zoo.jobs", "decompose", "--experiment", str(exp_path), "--group", g, "--device", device]
                     + (["--batch", str(batch)] if batch else []))
                for g in groups]
    extra = (["--limit", str(limit)] if (limit and step == "battery") else []) + (["--batch", str(batch)] if batch else [])
    return [dict(name=c["name"], done=out / step.replace("evaluate", "outcomes") / f"{c['name']}.csv", on_success=None,
                 cmd=py + ["zoo.jobs", step, "--experiment", str(exp_path), "--run", c["name"], "--device", device] + extra)
            for c in finished]


def merge_outcomes(exp_path: Path) -> Path:
    import pandas as pd
    exp = json.loads(exp_path.read_text())
    out = Path(exp["out"])
    files = sorted((out / "outcomes").glob("*.csv"))
    pd.concat([pd.read_csv(f, dtype={"basin": str}) for f in files], ignore_index=True).to_csv(out / "outcomes.csv", index=False)
    print(f"merged {len(files)} runs into {out / 'outcomes.csv'}")
    return out / "outcomes.csv"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["train", "evaluate", "battery", "baselines", "decompose", "mcdropout"])
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--gpus", nargs="+", default=["0", "1"])
    ap.add_argument("--per-gpu", type=int, default=4)
    ap.add_argument("--device", default="cuda:0", help="cuda:0 is each job's own GPU")
    ap.add_argument("--first", type=int)
    ap.add_argument("--limit", type=int, help="battery: placements per site and test (timing only)")
    ap.add_argument("--batch", type=int, help="windows per forward pass for the model-based steps (default 1,024)")
    a = ap.parse_args()
    exp_path = a.experiment.resolve()
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    jobs = jobs_for(a.step, exp_path, a.device, a.limit, a.batch if a.step != "train" else None)
    if a.first:
        jobs = jobs[:a.first]
    logs = Path(json.loads(exp_path.read_text())["out"]) / "logs" / a.step
    res = run_queue(jobs, a.gpus, a.per_gpu, logs)
    if a.step == "evaluate" and res["failed"] == 0 and not a.first:
        merge_outcomes(exp_path)
