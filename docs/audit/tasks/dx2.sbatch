#!/bin/bash
#SBATCH --job-name=rii_dx2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=0-06:00:00
#SBATCH --output=/path/to/logs/rii_dx2_%j.out
# DX2 (docs/rii.md), DEV streams only. Usage: sbatch dx2.sbatch q38 muse30 gm4 oss20 q3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_dx2 || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii
X=ci30d4+nm+frz+csk4; N=ci30d4+cn+frz+csk4
for t in "$@"; do unset RIF_DEVMAP PYTHONPATH; case $t in
  q38) M=/models/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0;;
  gm4) M=/models/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475;;
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68;;
  oss20) M=/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee;;
  q3) M=/models/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218;;
  *) exit 1;; esac
case $t in q38|gm4|muse30) export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1;; esac
$P -u scripts/mark_stats.py --model $M --heads $O/${t}_heads.pt --fc 0 --pi 3 --hot 20 --out $O/MS_$t.json || echo "FAILED marks $t"
$P -u scripts/dev_profile.py --model $M --heads $O/${t}_heads.pt --seeds 3 4 5 --nkeys 8 --arms base,U:80:src,U:80:top64,U:80:all,U:80:top64:$X,U:80:all:$X,U:80:top64:$N,U:80:all:$N,OT:all --out $O/DX2_$t.json && echo "PART_DONE $t" || echo "FAILED $t"; done; echo DX2_DONE
