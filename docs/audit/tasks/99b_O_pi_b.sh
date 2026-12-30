export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION O (docs/rii.md). Do not re-run or modify after unblinding.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=g:ci30d4+frz+csk4:80:src:q
SEEDS="700 701 702 703 704 705 706 707 708 709"
$P -u scripts/pi_run.py --model $M --heads $H --updates 32 16 8 --seeds $SEEDS --arms base,$U --out $O/O_pi_q7_b.json
