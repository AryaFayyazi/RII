#!/bin/bash
#SBATCH --job-name=rii_t1g
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=0-16:00:00
#SBATCH --output=/path/to/logs/rii_t1g_%j.out
# PREREGISTRATION T1 (docs/rii.md). Do not re-run or modify after unblinding.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
U=g:ci30d4+frz+csk4:80:src:q; UP=g:ci30d4+frz:80:src:q
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
HOT="scripts/rii_harm.py --split test --seed 5 --n 1000 --exclude-ids $EX --task hotpot"
export RIF_DEVMAP=1
G27=/models/models--google--gemma-3-27b-it/snapshots/005ad3404e59d6023443cb575daa05336842228a
$P -u -c "import sys; sys.path.insert(0,'tests'); sys.path.insert(0,'.'); import test_rif as T; T.test_multi_device(); print('MULTI_DEVICE_OK')" || exit 1
$P -u scripts/pi_run.py --model $G27 --heads $O/gm27_heads.pt --updates 24 --seeds 500 501 502 503 504 505 506 507 508 509 --arms base,$U --out $O/T1_pi_gm27.json && echo PI_DONE
for k in 0 1; do $P -u $HOT --model $G27 --heads $O/gm27_heads.pt --part $k/2 --arms base,$U --out $O/T1_hot_gm27_$k.json && echo HOT_DONE_$k; done
