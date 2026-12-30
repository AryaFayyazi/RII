#!/bin/bash
#SBATCH --job-name=rii_newR
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=0-10:00:00
#SBATCH --output=/path/to/logs/rii_newR_%j.out
# PREREGISTRATION T (docs/rii.md): gpt-oss-20b with its own low reasoning, base and U, FC-Fresh v3 test3. Do not modify after unblinding.
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_new || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; t=oss20
$P scripts/newfam_gate.py $O $t || { echo "GATE_FAILED $t"; exit 1; }
$P -u scripts/fcfresh_run.py --model /models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee --heads $O/${t}_heads.pt --chunk 256 --reason 1 --max-new 512 \
  --data /path/to/data/upd/fcfresh/fcfresh_v3.json --split test3 --arms base,g:ci30d4+frz+csk4:80:src:q --out $O/T_ff_$t.json || exit 1
echo NEWFAM_REASON_DONE
