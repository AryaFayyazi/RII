# REQUIRES: rii_p0a_heads
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --updates 24 --seeds 0 1 2 --arms base,rii:1,rii:3,rii:10,rii:1:src,rii:3:src,rii:10:src,rec:0.5,rec:2,rec:8 --out /path/to/results/rii/p0_grid_q7.json
# EXPLORATORY pilot P0b: dev grid at U=24 (mechanism + recency)
