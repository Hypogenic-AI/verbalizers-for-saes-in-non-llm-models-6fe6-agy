#!/usr/bin/env bash
#SBATCH --job-name=rw_ablat
#SBATCH --account=general_group
#SBATCH --partition=general
#SBATCH --qos=general
#SBATCH --exclude=j001-ds,j005-ds
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=dsi-slurm-artifacts/%j/slurm_%j.out
#SBATCH --error=dsi-slurm-artifacts/%j/slurm_%j.err

set -euo pipefail
export HF_HOME=/net/spaces/scratch/chenhao/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv
.venv/bin/python -u src/exp_readwrite_ablation.py
