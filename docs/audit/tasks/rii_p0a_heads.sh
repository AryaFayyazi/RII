export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/pi_heads.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --out /path/to/results/rii/q7_heads.pt
# induction heads only (prerequisite for p0b/p0c)
