export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# Selection rule S step 3: GSM8K-dev check (n=60) of the rule-S winner g:cw3d4:40:src (dev samples only).
cd /path/to/repo
P=python; M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=/path/to/results/rii/q7_heads.pt; O=/path/to/results/rii
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --task gsm8k --n 60 --arms g:cw3d4:40:src --out $O/s_gsm_dev.json
