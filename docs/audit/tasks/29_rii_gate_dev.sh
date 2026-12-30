export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --updates 24 --seeds 0 1 2 3 4 --arms gpred:50:src,gpred:100:src,gpred:200:src,gpe:20:src,gpred:400:src --out /path/to/results/rii/p5_gate_q7.json
# EXPLORATORY dev (seeds 0-4): prediction-gated RII (reconsolidation gate); gpe:20 = consistency check vs P3 pe:20
