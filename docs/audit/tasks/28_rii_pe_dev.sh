export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --updates 24 --seeds 0 1 2 3 4 --arms pe:20:src,pe:30:src,pe:50:src,pe:10:src --out /path/to/results/rii/p3_pe_q7.json
# EXPLORATORY dev: prediction-error-gated RII
