#!/bin/bash
#SBATCH --job-name=rii_t1a
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-05:00:00
#SBATCH --output=/path/to/logs/rii_t1a_%j.out
# PREREGISTRATION T1 (docs/rii.md). Do not re-run or modify after unblinding.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
U=g:ci30d4+frz+csk4:80:src:q; UP=g:ci30d4+frz:80:src:q
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
HOT="scripts/rii_harm.py --split test --seed 5 --n 1000 --exclude-ids $EX --task hotpot"
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659
MM=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71
$P -u $HOT --model $LM --heads $O/l8_heads.pt --arms base,$UP --out $O/T1_hot_l8.json && echo L8_DONE
$P -u $HOT --model $MM --heads $O/m7_heads.pt --arms base,$U --out $O/T1_hot_m7.json && echo M7_DONE
