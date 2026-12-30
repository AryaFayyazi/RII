#!/bin/bash
#SBATCH --job-name=rii_dv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=0-08:00:00
#SBATCH --output=/path/to/logs/rii_dv_%j.out
# Stage DV (docs/rii.md): whole answers on DEV data for the one candidate of rule DX2. Usage: sbatch dv.sbatch "g:GATE:80:DST:q" q38 muse30 gm4   |   sbatch --gres=gpu:1 dv.sbatch "..." oss20 q3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_dv || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii; FC=/path/to/data/upd/fcfresh
C=$1; shift; U="g:ci30d4+frz+csk4:80:src:q"; [[ $C == g:*:80:*:q ]] || exit 1
for t in "$@"; do unset RIF_DEVMAP PYTHONPATH; PF=(); A="base,$U,$C"; case $t in
  q38) M=/models/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0;;
  gm4) M=/models/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475;;
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68;;
  oss20) M=/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee; PF=(--prefill "The current value of {key} is");;
  q3) M=/models/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218;;
  *) exit 1;; esac
case $t in q38|gm4|muse30) export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1; A="base,$C";; esac
H=$O/${t}_heads.pt
$P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds 60 61 62 63 64 "${PF[@]}" --arms "$A" --out $O/DV_pi_$t.json \
 && $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --split dev --ctx 0 1 --arms "$A" --out $O/DV_ff_$t.json \
 && $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $FC/fcsynth.json --split sdev --ctx 0 1 --arms "$A" --out $O/DV_sy_$t.json \
 && $P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 120 --seed 3 --arms "$A" --out $O/DV_hot_$t.json && echo "PART_DONE $t" || echo "FAILED $t"; done; echo DV_DONE
