#!/bin/bash
#SBATCH --job-name=rii_X2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=0-06:00:00
#SBATCH --output=/path/to/logs/%x_%j.out
# PREREGISTRATION X (docs/rii.md, commit 4985a31). Do not re-run or modify after unblinding.
source /path/to/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RIF_AWQ=1
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--casperhansen--llama-3.3-70b-instruct-awq/snapshots/64d255621f40b42adaf6d1f32a47e1d4534c0f14; H=$O/l70_heads.pt
UL=g:ci30d4+frz:80:src:q; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
for k in 0 1 2 3; do [ -f $O/X_hot_l70_$k.json ] || $P -u scripts/rii_harm.py --model $M --heads $H --split test --seed 5 --n 1000 --exclude-ids $EX --part $k/4 --task hotpot --arms base,$UL --out $O/X_hot_l70_$k.json; done
echo X2_DONE
