export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/rii_harm.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --task hotpot --n 200 --arms base,rii:20:src --out /path/to/results/rii/c4_hotpot_q7.json
# CONFIRMATION C4 harm (preregistered cf641f1)
