export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
P=python
$P -u scripts/rii_sinkdiag.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt
$P -u scripts/rii_sinkdiag.py --model $(ls -d /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/*/ | head -1) --heads /path/to/results/rii/l8_heads.pt
# EXPLORATORY diagnostic (dev seed 0): trace mass on attention sinks, Qwen vs Llama
