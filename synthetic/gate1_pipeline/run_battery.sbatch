#!/bin/bash
# Stress battery, one array task per trained run listed in runs.txt (ls -d runs/*/ > runs.txt).
# Time it first on one regional run:  python run_battery.py ... --limit 2  and scale --time from that.
#   sbatch --array=1-$(wc -l < runs.txt)%20 run_battery.sbatch
#SBATCH --job-name=battery
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
mkdir -p logs battery
PHASE0=${PHASE0:?set PHASE0 to the folder written by prepare_phase0.py}
RUN=$(sed -n "${SLURM_ARRAY_TASK_ID}p" runs.txt)
RUN=${RUN%/}
# activate the environment that has neuralhydrology, for example:
# source ~/miniconda3/bin/activate nh
python run_battery.py --run "${RUN}" --phase0 "${PHASE0}" --outcomes gate1_outcomes.csv \
    --device cuda:0 --batch 2048 --out "battery/$(basename "${RUN}").csv"
