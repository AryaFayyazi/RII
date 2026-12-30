export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --updates 24 --seeds 0 1 2 3 4 --arms rand:10:src,rand:30:src,rand:100:src --out /path/to/results/rii/p1_rand_q7.json
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --k 32 --updates 24 --seeds 0 1 2 3 4 --arms rii:10:src,rii:30:src,rii:100:src --out /path/to/results/rii/p1_k32_q7.json
# EXPLORATORY dev P1b: matched random-head control (dst=src) and k=32
