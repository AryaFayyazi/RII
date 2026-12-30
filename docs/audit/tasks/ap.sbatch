#!/bin/bash
#SBATCH --job-name=rii_ap
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=0-04:00:00
#SBATCH --output=/path/to/logs/rii_ap_%j.out
# AP (docs/rii.md): is the surprisal of a model calibrated on user text, and is its trace selective? DEV texts only, no answers. All nine models of the paper not yet measured.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_ap || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii
for t in "$@"; do unset RIF_AWQ RIF_DEVMAP; case $t in
  q7) M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28;;
  q14) M=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8;;
  l8) M=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659;;
  m7) M=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71;;
  gm12) M=/models/models--google--gemma-3-12b-it/snapshots/96b6f1eccf38110c56df3a15bffe176da04bfd80;;
  gm27) M=/models/models--google--gemma-3-27b-it/snapshots/005ad3404e59d6023443cb575daa05336842228a; export RIF_DEVMAP=1;;
  q30) M=/models/models--Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe; export RIF_DEVMAP=1;;
  l70) M=/models/models--casperhansen--llama-3.3-70b-instruct-awq/snapshots/64d255621f40b42adaf6d1f32a47e1d4534c0f14; export RIF_AWQ=1;;
  q72) M=/path/to/models/q72awq; export RIF_AWQ=1;;
  *) exit 1;; esac
$P -u scripts/mark_stats.py --model $M --heads $O/${t}_heads.pt --fc 0 --pi 3 --hot 20 --out $O/CS1_$t.json && echo "PART_DONE $t" || echo "FAILED $t"; done; echo AP_DONE
