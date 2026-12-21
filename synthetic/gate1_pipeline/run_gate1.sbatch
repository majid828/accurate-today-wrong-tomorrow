#!/bin/bash
# Gate 1, stage A: one array task per configuration file listed in configs/all_configs.txt.
# Adjust the partition, account and time to your cluster; the Phase 0 timing sets --time.
#   sbatch --array=1-$(wc -l < configs/all_configs.txt)%20 run_gate1.sbatch
#SBATCH --job-name=gate1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
mkdir -p logs
CONFIG=$(sed -n "${SLURM_ARRAY_TASK_ID}p" configs/all_configs.txt)
echo "config: ${CONFIG}"
# activate the environment that has neuralhydrology (conda, venv or module), for example:
# source ~/miniconda3/bin/activate nh
nh-run train --config-file "${CONFIG}"
