export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
# REQUIRES: 31_rii_lheads
python -u scripts/pi_run.py --model /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 --heads /path/to/results/rii/l8_heads.pt --updates 24 --seeds 100 101 102 103 104 105 106 107 108 109 --arms base,rii:20:src,rii:10:src,rand:20:src,rec:0.5 --out /path/to/results/rii/c5a_l8.json
# CONFIRMATION C5 Llama transfer (preregistered cf641f1)
