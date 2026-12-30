#!/bin/bash
#SBATCH --job-name=rii_para
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-04:00:00
#SBATCH --output=/path/to/logs/rii_para_%j.out
# PREREGISTRATION X2, addition (docs/rii.md): Gemma-3-12B on FC-Para test3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_newest || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
O=/path/to/results/rii
python -u scripts/fcfresh_run.py --model /models/models--google--gemma-3-12b-it/snapshots/96b6f1eccf38110c56df3a15bffe176da04bfd80 --heads $O/gm12_heads.pt --data /path/to/data/upd/fcfresh/fcpara.json --split test3 --arms base,g:ci30d4+frz+csk4:80:src:q --out $O/FP_gm12.json && echo PARA_DONE gm12
