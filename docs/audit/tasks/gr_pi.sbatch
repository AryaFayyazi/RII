#!/bin/bash
#SBATCH --job-name=rii_grpi
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-02:00:00
#SBATCH --output=/path/to/logs/grpi_%j.out
# PLAN GR-PI (docs/rii.md). Do not re-run or modify after unblinding.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
$P -u scripts/pi_run.py --model $M --heads $O/q7_heads.pt --updates 24 --seeds 900 901 902 903 904 905 906 907 908 909 --arms gr:ci30d4+frz+csk4:80:src:q --out $O/GR_pi_q7.json && echo GRPI_DONE
