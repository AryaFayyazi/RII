export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --updates 24 --seeds 0 1 2 3 4 --arms rand:10:src,rand:30:src,rand:100:src,allh:1,allh:3 --out /path/to/results/rii/p2_ctrl_q7.json
# EXPLORATORY dev P2b: online matched controls (random heads dst=src; all-heads trace)
