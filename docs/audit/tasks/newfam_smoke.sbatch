#!/bin/bash
#SBATCH --job-name=rii_new
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=0-02:30:00
#SBATCH --output=/path/to/logs/rii_new_%j.out
# Engineering check of a new model family, DEV data only (docs/rii.md, "New model families"). Usage: sbatch [--gres=gpu:2] newfam_smoke.sbatch oss20|muse30
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_new || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; U=g:ci30d4+frz+csk4:80:src:q
case $1 in
  oss20)  M=/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee;;
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68; export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1;;
  *) exit 1;;
esac
H=$O/$1_heads.pt
$P -u scripts/newfam_smoke.py --model $M --heads $H --out $O/smoke_$1.json || exit 1
$P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --split dev --ctx 0 1 --arms base,$U --out $O/smoke_ff_$1.json || exit 1
$P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds 0 1 --arms base,$U --out $O/smoke_pi_$1.json || exit 1
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 20 --arms base,$U --out $O/smoke_hot_$1.json || exit 1
echo NEWFAM_SMOKE_DONE $1
