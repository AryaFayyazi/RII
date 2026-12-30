# REQUIRES: rii_p0a_heads
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --updates 4 8 16 32 64 --seeds 0 1 2 --arms base --out /path/to/results/rii/p0_base_q7.json
# EXPLORATORY pilot P0a: induction heads + base PI curve (dev seeds)
