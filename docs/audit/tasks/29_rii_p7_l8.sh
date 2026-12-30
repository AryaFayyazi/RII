export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
P=python
$P -u scripts/pi_run.py --model /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 --heads /path/to/results/rii/l8_heads.pt --updates 24 --seeds 0 1 2 3 4 --arms base,rii:20:src,abl --out /path/to/results/rii/p7_l8_ns0.json
$P -u scripts/pi_run.py --model /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 --heads /path/to/results/rii/l8_heads.pt --updates 24 --seeds 0 1 2 3 4 --nosink 4 --arms rii:20:src,rii:10:src,g:cue3:20:src --out /path/to/results/rii/p7_l8_ns4.json
# EXPLORATORY Llama dev (seeds 0-4): does excluding attention sinks from the trace fix RII on Llama?
