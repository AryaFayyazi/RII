#!/bin/bash
#SBATCH --job-name=rii_t1b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-04:00:00
#SBATCH --output=/path/to/logs/rii_t1b_%j.out
# PREREGISTRATION T1 (docs/rii.md). Do not re-run or modify after unblinding.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
U=g:ci30d4+frz+csk4:80:src:q; UP=g:ci30d4+frz:80:src:q
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
HOT="scripts/rii_harm.py --split test --seed 5 --n 1000 --exclude-ids $EX --task hotpot"
QM=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8
$P -u $HOT --model $QM --heads $O/q14_heads.pt --arms base,$U --out $O/T1_hot_q14.json && echo Q14_DONE
