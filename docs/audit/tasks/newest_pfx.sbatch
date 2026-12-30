#!/bin/bash
#SBATCH --job-name=rii_ffpfx
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=0-12:00:00
#SBATCH --output=/path/to/logs/rii_ffpfx_%j.out
# Amendment NW-A2 (docs/rii.md): FC-Fresh v3 test3, every reply started by "Answer:". Usage: sbatch newest_pfx.sbatch q38 [gm4]
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1
cd /path/to/worktrees/wt_pfx || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; U=g:ci30d4+frz+csk4:80:src:q
V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
for t in "$@"; do
case $t in
  q38) M=/models/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0;;
  gm4) M=/models/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475;;
  *) exit 1;;
esac
[ -f $O/alloc_$t ] && unset PYTORCH_CUDA_ALLOC_CONF
$P scripts/newfam_gate.py $O $t || { echo "GATE_FAILED $t"; exit 1; }
$P -u scripts/fcfresh_run.py --model $M --heads $O/${t}_heads.pt --chunk 256 --data $V3 --split test3 --prefill "Answer:" --arms base,$U --out $O/NWA2_ff_$t.json || { echo "FAILED $t"; exit 1; }
echo "PART_DONE $t"; done; echo PFX_DONE
