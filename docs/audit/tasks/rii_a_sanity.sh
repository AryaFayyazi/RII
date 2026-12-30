export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --attn sdpa --updates 4 8 --seeds 0 1 2 --arms base --out /path/to/results/rii/p0_sanity_sdpa_q7.json
# sanity: HF sdpa attention, base only (is the custom attention faithful?)
