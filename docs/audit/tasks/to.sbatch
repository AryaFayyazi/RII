#!/bin/bash
#SBATCH --job-name=rii_to
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=0-01:30:00
#SBATCH --output=/path/to/logs/rii_to_%j.out
# Origin of the trace on the latest value (docs/rii.md, DX), DEV streams only. Usage: sbatch to.sbatch q38 muse30 gm4 oss20 q3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_to || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii
for t in "$@"; do unset RIF_DEVMAP PYTHONPATH; case $t in
  q38) M=/models/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0;;
  gm4) M=/models/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475;;
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68;;
  oss20) M=/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee;;
  q3) M=$(ls -d /models/models--Qwen--Qwen3-8B/snapshots/* | head -1);;
  *) exit 1;; esac
case $t in q38|gm4|muse30) export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1;; esac
$P -u scripts/trace_origin.py --model $M --heads $O/${t}_heads.pt --seeds 0 1 2 --out $O/TO_$t.json && echo "PART_DONE $t" || echo "FAILED $t"; done; echo TO_DONE
