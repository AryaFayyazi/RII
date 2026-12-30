export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY diagnostic (PI dev seeds 0-2): which query regions / cue levels carry the stale-vs-latest trace difference?
cd /path/to/repo
P=python; O=/path/to/results/rii
$P -u scripts/rii_tracediag.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads $O/q7_heads.pt --seeds 0 1 2
$P -u scripts/rii_tracediag.py --model /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 --heads $O/l8_heads.pt --seeds 0 1 2
