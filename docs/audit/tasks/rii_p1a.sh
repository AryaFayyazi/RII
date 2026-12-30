export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --updates 24 --seeds 0 1 2 3 4 --arms base,rii:10:src,rii:30:src,rii:100:src,rec:0.1,rec:0.25 --out /path/to/results/rii/p1_k16_q7.json
# EXPLORATORY dev P1a: extend beta grid (src only), finer recency, seeds 0-4
