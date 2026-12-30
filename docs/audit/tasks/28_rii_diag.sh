export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/rii_diag.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --res /path/to/results/rii/p2_online_q7.json --arm rii:20:src --out /path/to/results/rii/diag_rii20_dev.json
python -u scripts/rii_diag.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --res /path/to/results/rii/p1_k16_q7.json --arm base --out /path/to/results/rii/diag_base_dev.json
# EXPLORATORY dev diagnostic: sources of inhibition on latest vs previous values
