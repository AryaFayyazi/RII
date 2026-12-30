#!/bin/bash
#SBATCH --job-name=rii_newP
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=0-00:30:00
#SBATCH --output=/path/to/logs/rii_newP_%j.out
# Full-length attention parity of gpt-oss-20b on one GPU (docs/rii.md, PREREG S, gate criterion 2). DEV data only.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_new || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
python -u scripts/newfam_parity.py --model /models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee --out /path/to/results/rii/smoke_oss20.json
