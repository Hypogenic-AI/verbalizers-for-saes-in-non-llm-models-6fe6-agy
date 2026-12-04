#!/usr/bin/env bash
#SBATCH --job-name=stage_d_plot
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
echo "Node: $(hostname)"
.venv/bin/python -u src/stage_d_analyze_and_plot.py
