"""Run the Gate 1 jobs on one machine with several GPUs and no Slurm (for example dualearth1).

    python run_queue.py train    --configs configs/all_configs.txt --gpus 0 1 --per-gpu 4
    python run_queue.py evaluate --phase0 ~/phase0_data --gpus 0 1 --per-gpu 4
    python run_queue.py battery  --phase0 ~/phase0_data --gpus 0 1 --per-gpu 2
    python run_queue.py baselines --phase0 ~/phase0_data --gpus 0 1 --per-gpu 4
    python run_queue.py decompose --phase0 ~/phase0_data --gpus 0 1 --per-gpu 1

Each job runs in its own process with CUDA_VISIBLE_DEVICES set to one GPU, so the configs' "cuda:0" is
that GPU; --per-gpu jobs share a GPU. A job that finishes leaves a marker (training) or its output table
(evaluation, battery), and a job that already has one is skipped, so the queue can be stopped with Ctrl+C
and started again. A failed job is logged in logs/<step>/failed.txt and the queue goes on.

train     one NeuralHydrology training per config; on success logs/train/<name>.done holds its run folder.
evaluate  one evaluate_shifts.py --run per trained run, into outcomes/<run>.csv (and its daily
          simulations into sims/<run>.npz), then all are joined into gate1_outcomes.csv.
battery   one run_battery.py per trained run, into battery/<run>.csv (needs gate1_outcomes.csv for the
          epoch of each run).
baselines one run_baselines.py per trained run, into baselines/<run>.csv (input-gradient norm and the
          model's elasticities; needs gate1_outcomes.csv).
decompose one decompose.py per configuration (regional A and B, each local catchment, each noise level),
          into decomp/<group>.csv: the battery on the ensemble of all its seeds (needs gate1_outcomes.csv).

--first N runs only the first N jobs, for timing. Paths default to this folder's layout.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


# --------------------------------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------------------------------
def experiment_name(config: Path) -> str:
    for line in Path(config).read_text().splitlines():
        if line.startswith("experiment_name:"):
            return line.split(":", 1)[1].strip()
    return Path(config).stem


def finished_runs(logs: Path) -> list[Path]:
    """Run folders of trainings that finished (from the training markers)."""
    out = []
    for m in sorted((logs / "train").glob("*.done")):
        p = Path(m.read_text().strip())
        if p.is_dir():
            out.append(p)
    return out


def train_jobs(configs: Path, logs: Path, runs: Path):
    jobs = []
    for cfg in [Path(l) for l in Path(configs).read_text().split() if l.strip()]:
        name = experiment_name(cfg)
        marker = logs / "train" / f"{name}.done"

        def on_success(name=name, marker=marker):
            cands = sorted(runs.glob(f"{name}_*"), key=lambda p: p.stat().st_mtime)
            marker.write_text(str(cands[-1].resolve()) if cands else "")
        jobs.append(dict(name=name, done=marker,
                         cmd=[sys.executable, "-m", "neuralhydrology.nh_run", "train", "--config-file", str(cfg)],
                         on_success=on_success))
    return jobs


def evaluate_jobs(phase0: Path, logs: Path, outcomes_dir: Path, sims_dir: Path):
    return [dict(name=r.name, done=outcomes_dir / f"{r.name}.csv", on_success=None,
                 cmd=[sys.executable, str(HERE / "evaluate_shifts.py"), "--run", str(r), "--data-dir", str(phase0),
                      "--out", str(outcomes_dir / f"{r.name}.csv"), "--sims", str(sims_dir)])
            for r in finished_runs(logs)]


def battery_jobs(phase0: Path, logs: Path, outcomes: Path, battery_dir: Path, device: str, batch: int,
                 limit: int | None = None):
    extra = ["--limit", str(limit)] if limit else []
    return [dict(name=r.name, done=battery_dir / f"{r.name}.csv", on_success=None,
                 cmd=[sys.executable, str(HERE / "run_battery.py"), "--run", str(r), "--phase0", str(phase0),
                      "--outcomes", str(outcomes), "--device", device, "--batch", str(batch),
                      "--out", str(battery_dir / f"{r.name}.csv")] + extra)
            for r in finished_runs(logs)]


def baseline_jobs(phase0: Path, logs: Path, outcomes: Path, out_dir: Path, device: str, batch: int):
    return [dict(name=r.name, done=out_dir / f"{r.name}.csv", on_success=None,
                 cmd=[sys.executable, str(HERE / "run_baselines.py"), "--run", str(r), "--phase0", str(phase0),
                      "--outcomes", str(outcomes), "--device", device, "--batch", str(batch),
                      "--out", str(out_dir / f"{r.name}.csv")])
            for r in finished_runs(logs)]


def decompose_jobs(phase0: Path, runs: Path, outcomes: Path, out_dir: Path, device: str, batch: int):
    from decompose import groups_of
    return [dict(name=g, done=out_dir / f"{g}.csv", on_success=None,
                 cmd=[sys.executable, str(HERE / "decompose.py"), "--group", g, "--runs", str(runs),
                      "--phase0", str(phase0), "--outcomes", str(outcomes), "--device", device,
                      "--batch", str(batch), "--out", str(out_dir / f"{g}.csv")])
            for g in sorted(groups_of(outcomes))]


# --------------------------------------------------------------------------------------------------
# Scheduler
# --------------------------------------------------------------------------------------------------
def run_queue(jobs: list[dict], gpus: list[str], per_gpu: int, log_dir: Path, poll: float = 5.0) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs if not Path(j["done"]).exists()]
    skipped = len(jobs) - len(todo)
    slots = [g for g in gpus for _ in range(per_gpu)]
    free = list(range(len(slots)))
    running = {}            # slot -> (job, process, start time, log file)
    n_ok = n_fail = 0
    t0 = time.time()
    print(f"{len(jobs)} jobs: {skipped} already done, {len(todo)} to run on GPUs {gpus}, {per_gpu} per GPU", flush=True)
    try:
        while todo or running:
            while todo and free:
                job, slot = todo.pop(0), free.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(slots[slot]))
                env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation
                logf = open(log_dir / f"{job['name']}.log", "w")
                proc = subprocess.Popen(job["cmd"], stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=HERE)
                running[slot] = (job, proc, time.time(), logf)
            time.sleep(poll)
            for slot, (job, proc, start, logf) in list(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                logf.close()
                del running[slot]
                free.append(slot)
                if rc == 0:
                    if job["on_success"]:
                        job["on_success"]()
                    n_ok += 1
                else:
                    n_fail += 1
                    with open(log_dir / "failed.txt", "a") as f:
                        f.write(f"{time.strftime('%Y-%m-%d %H:%M')} {job['name']} exit {rc}\n")
                    if n_fail <= 2:     # show why, for the first failures
                        tail = (log_dir / f"{job['name']}.log").read_text(errors="replace").strip().splitlines()[-6:]
                        print("    " + "\n    ".join(tail), flush=True)
                done = n_ok + n_fail
                el = time.time() - t0
                eta = el / done * (len(todo) + len(running)) if done else float("nan")
                print(f"[{time.strftime('%H:%M')}] {job['name']}: {'ok' if rc == 0 else f'FAILED ({rc})'} "
                      f"in {(time.time() - start) / 60:.1f} min | {done} done, {len(running)} running, "
                      f"{len(todo)} waiting | about {eta / 3600:.1f} h left", flush=True)
    except KeyboardInterrupt:
        print("stopping: ending the running jobs (finished ones are kept; start again to resume)", flush=True)
        for job, proc, start, logf in running.values():
            proc.terminate()
        for job, proc, start, logf in running.values():
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
            logf.close()
        raise
    print(f"finished: {n_ok} ok, {n_fail} failed, {skipped} skipped, {(time.time() - t0) / 3600:.2f} h", flush=True)
    return dict(ok=n_ok, failed=n_fail, skipped=skipped)


# --------------------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["train", "evaluate", "battery", "baselines", "decompose"])
    ap.add_argument("--gpus", nargs="+", default=["0", "1"])
    ap.add_argument("--per-gpu", type=int, default=4)
    ap.add_argument("--first", type=int, help="run only the first N jobs (timing)")
    ap.add_argument("--configs", type=Path, default=HERE / "configs" / "all_configs.txt")
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--logs", type=Path, default=HERE / "logs")
    ap.add_argument("--phase0", type=Path)
    ap.add_argument("--outcomes", type=Path, default=HERE / "gate1_outcomes.csv")
    ap.add_argument("--outcomes-dir", type=Path, default=HERE / "outcomes", help="per-run outcome tables")
    ap.add_argument("--battery-dir", type=Path, default=HERE / "battery")
    ap.add_argument("--sims-dir", type=Path, default=HERE / "sims", help="daily simulations of each run")
    ap.add_argument("--baselines-dir", type=Path, default=HERE / "baselines")
    ap.add_argument("--decomp-dir", type=Path, default=HERE / "decomp")
    ap.add_argument("--device", default="cuda:0", help="for the battery; cuda:0 is the job's own GPU")
    ap.add_argument("--batch", type=int, default=2048,
                    help="LSTM windows per forward pass in the battery (8192 needs about 30 GB of GPU memory)")
    ap.add_argument("--limit", type=int, help="battery: placements per catchment and test (timing only; "
                    "use a separate --battery-dir so the timing tables are not taken as finished)")
    a = ap.parse_args()
    if a.step != "train" and a.phase0 is None:
        ap.error("--phase0 is needed for every step but train")
    if a.step in ("battery", "baselines", "decompose") and not a.outcomes.exists():
        ap.error(f"{a.outcomes} not found: run the evaluate step first")
    if a.step == "train":
        jobs = train_jobs(a.configs, a.logs, a.runs)
    elif a.step == "evaluate":
        jobs = evaluate_jobs(a.phase0, a.logs, a.outcomes_dir, a.sims_dir)
    elif a.step == "battery":
        jobs = battery_jobs(a.phase0, a.logs, a.outcomes, a.battery_dir, a.device, a.batch, a.limit)
    elif a.step == "baselines":
        jobs = baseline_jobs(a.phase0, a.logs, a.outcomes, a.baselines_dir, a.device, a.batch)
    else:
        jobs = decompose_jobs(a.phase0, a.runs, a.outcomes, a.decomp_dir, a.device, a.batch)
    if a.first:
        jobs = jobs[:a.first]
    (a.logs / a.step).mkdir(parents=True, exist_ok=True)
    res = run_queue(jobs, a.gpus, a.per_gpu, a.logs / a.step)
    if a.step == "evaluate" and res["failed"] == 0 and not a.first:
        subprocess.run([sys.executable, str(HERE / "evaluate_shifts.py"), "--merge", str(a.outcomes_dir),
                        "--out", str(a.outcomes)], check=True)
