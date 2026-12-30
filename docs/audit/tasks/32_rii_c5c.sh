export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
# REQUIRES: 31_rii_lheads
python -u scripts/pi_run.py --model /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 --heads /path/to/results/rii/l8_heads.pt --updates 24 --seeds 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 --arms abl --out /path/to/results/rii/c5c_l8.json
# CONFIRMATION C5 amendment A1: abl
