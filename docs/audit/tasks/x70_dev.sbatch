#!/bin/bash
#SBATCH --job-name=rii_x70dev
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=0-06:00:00
#SBATCH --output=/path/to/logs/x70dev_%j.out
# 70B AWQ engineering + DEVELOPMENT run (no test data): awq_check, induction heads, dev timing on FC v1 dev ctx 0-1 and PI dev seeds 0-1.
# PREREG X is written only after this job, before any 70B test data. Started only after the 1-GPU workers end (max 2 GPUs).
source /path/to/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RIF_AWQ=1
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--casperhansen--llama-3.3-70b-instruct-awq/snapshots/64d255621f40b42adaf6d1f32a47e1d4534c0f14
UL=g:ci30d4+frz:80:src:q; V1=/path/to/data/upd/fcfresh/fcfresh_v1.json
nvidia-smi --query-gpu=name,memory.total --format=csv
$P -u scripts/awq_check.py $M || { echo X70_CHECK_FAILED; exit 1; }
[ -f $O/l70_heads.pt ] || $P -u scripts/pi_heads.py --model $M --out $O/l70_heads.pt || { echo X70_HEADS_FAILED; exit 1; }
$P -u scripts/pi_run.py --model $M --heads $O/l70_heads.pt --updates 24 --seeds 0 1 --arms base,$UL --out $O/x70dev_pi.json
$P -u scripts/fcfresh_run.py --model $M --heads $O/l70_heads.pt --data $V1 --split dev --ctx 0 1 --arms base,$UL --out $O/x70dev_ff.json
echo X70_DEV_DONE
