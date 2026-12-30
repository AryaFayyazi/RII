#!/bin/bash
#SBATCH --job-name=rii_kl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=0-12:00:00
#SBATCH --output=/path/to/logs/rii_kl_%j.out
# PREREGISTRATION KL (docs/rii.md): K-Cal of Llama-3.1-8B with a started reply
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_rt || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii; CAL=/path/to/data/upd/kcal/kcal_v1.json
M=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; H=$O/l8_heads.pt; run() { $P -u scripts/fcfresh_run.py --model $M --heads $H --data $CAL --split cal --rm 0 --prefill "Answer:" "$@" || { echo FAILED; exit 1; }; }
run --arms base --out $O/KL_cal_l8_base.json
for k in 1 4 8 16 32 64 128; do run --k $k --arms g:ci30d4+frz:80:src:q --out $O/KL_cal_l8_$k.json; done
$P scripts/k_select.py $O/KL_cal_l8_base.json $O/KL_pick_l8.json $(for k in 1 4 8 16 32 64 128; do echo $k=$O/KL_cal_l8_$k.json; done) && echo KL_DONE || echo FAILED
