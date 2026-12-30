#!/bin/bash
#SBATCH --job-name=rii_kd
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=0-08:00:00
#SBATCH --output=/path/to/logs/rii_kd_%j.out
# KD (docs/rii.md): number of INHIBITED heads by conformal risk control on K-Cal, text check in every arm, trace always from the 16 heads. Usage: sbatch [--gres=gpu:1] kd.sbatch TAG TOTAL_HEADS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_dv || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii; CAL=/path/to/data/upd/kcal/kcal_v1.json; t=$1; N=$2; G=ci30d4+nm+frz+csk4
case $t in
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68; export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1;;
  oss20) M=/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee;;
  *) exit 1;; esac
run() { $P -u scripts/fcfresh_run.py --model $M --heads $O/${t}_heads.pt --chunk 256 --data $CAL --split cal --rm 0 --arms "$1" --out $O/KD_cal_${t}_$2.json || { echo "FAILED $t $2"; exit 1; }; }
run base base; run "g:$G:80:src:q" 16; run "g:$G:80:top64:q" 64; run "g:$G:80:all:q" $N
$P scripts/k_select.py $O/KD_cal_${t}_base.json $O/KD_pick_$t.json 16=$O/KD_cal_${t}_16.json 64=$O/KD_cal_${t}_64.json $N=$O/KD_cal_${t}_$N.json && echo "KD_DONE $t"
