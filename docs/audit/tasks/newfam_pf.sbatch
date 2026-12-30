#!/bin/bash
#SBATCH --job-name=rii_pf
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=0-08:00:00
#SBATCH --output=/path/to/logs/rii_pf_%j.out
# PREREGISTRATION PF (docs/rii.md): PI-LLM with the reply started for every arm. Usage: sbatch [--gres=gpu:2] newfam_pf.sbatch oss20|muse30
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_newest || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; U=g:ci30d4+frz+csk4:80:src:q; t=$1
case $t in
  oss20)  M=/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee; SEEDS="510 511 512 513 514 515 516 517 518 519";;
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68; export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1; SEEDS="500 501 502 503 504 505 506 507 508 509"
          $P scripts/newfam_gate.py $O $t || { echo "GATE_FAILED $t"; exit 1; };;
  *) exit 1;;
esac
[ -f $O/alloc_$t ] && unset PYTORCH_CUDA_ALLOC_CONF
R="$P -u scripts/pi_run.py --model $M --heads $O/${t}_heads.pt --chunk 256 --updates 24 --arms base,$U"
$R --prefill "The current value of {key} is" --seeds 0 1 --out $O/smoke_pf_$t.json || exit 1
$R --prefill "The current value of {key} is" --seeds $SEEDS --out $O/PF_pi_$t.json || exit 1
echo "PF_DONE $t"
