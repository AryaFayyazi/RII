export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# ENGINEERING (cost of fast vs reference RII at the longest stream (U capped at 400, ~107k tokens); PI-format DEV seed 0 streams; Llama U')
$P -u scripts/fast_bench.py --model /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 --heads $O/l8_heads.pt --gate ci30d4+frz --lengths 131072 --ref-max 32768 --out $O/FB_l8_long.json
