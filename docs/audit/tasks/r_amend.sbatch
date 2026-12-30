#!/bin/bash
#SBATCH --job-name=rii_ramend
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-08:00:00
#SBATCH --output=/path/to/logs/rii_ramend_%j.out
# PREREGISTRATION R, amendment R-A2 (docs/rii.md): recency in the 16 retrieval heads with the first 4 positions exempt. Do not modify after unblinding.
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_ramend || exit 1
git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; X=/path/to/data/upd/fcfresh
GRID=rechs:0.25,rechs:1,rechs:4,rechs:16,rechs:64,rechs:256
for spec in "l8 /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659" "q7 /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28"; do
  set -- $spec; H=$O/$1_heads.pt
  $P -u scripts/pi_run.py --model $2 --heads $H --updates 24 --seeds 0 1 2 3 4 --arms "$GRID" --out $O/R_dev_pi_$1_s.json || exit 1
  $P -u scripts/fcfresh_run.py --model $2 --heads $H --data $X/fcfresh_v1.json --split dev --arms "$GRID" --out $O/R_dev_ff_$1_s.json || exit 1
  $P -u scripts/r_select.py $O/R_dev_pi_$1_s.json $O/R_dev_ff_$1_s.json $O/R_pick_$1_s.json || exit 1
  A=$($P -c "import json; print(json.load(open('$O/R_pick_$1_s.json'))['selected']['rechs'])"); echo "TEST ARM $1 $A"
  $P -u scripts/pi_run.py --model $2 --heads $H --updates 24 --seeds 400 401 402 403 404 405 406 407 408 409 --arms "$A" --out $O/R_pi_$1_s.json || exit 1
  $P -u scripts/fcfresh_run.py --model $2 --heads $H --data $X/fcfresh_v3.json --split test3 --arms "$A" --out $O/R_ff_$1_s.json || exit 1
done
echo RAMEND_DONE
