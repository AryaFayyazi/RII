export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --updates 8 16 1 2 --seeds 100 101 102 103 104 105 106 107 108 109 --arms base,rii:20:src,rii:10:src --out /path/to/results/rii/c2b_q7.json
# CONFIRMATION C2 U=8,16 and C3 U=1,2 (preregistered cf641f1)
