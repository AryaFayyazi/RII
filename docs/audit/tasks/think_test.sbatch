#!/bin/bash
#SBATCH --job-name=rii_thinkT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=0-18:00:00
#SBATCH --output=/path/to/logs/rii_thinkT_%j.out
# PREREGISTRATION W (docs/rii.md): RII for the answer of a reasoning model, FC-Fresh v3 test3.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_newest || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; D="--data /path/to/data/upd/fcfresh/fcfresh_v3.json --split test3 --per 20"
$P -u scripts/think_run.py --model /models/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218 --heads $O/q3_heads.pt $D --max-think 2048 --out $O/W_q3.json && echo PART_DONE q3
$P -u scripts/think_run.py --model /models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee --heads $O/oss20_heads.pt $D --chunk 256 --max-think 512 --out $O/W_oss20.json && echo PART_DONE oss20
echo THINKTEST_END
