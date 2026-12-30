export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# ENGINEERING (cost of fast vs reference RII; PI-format DEV seed 0 streams)
$P -u scripts/fast_bench.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads $O/q7_heads.pt --gate ci30d4+frz+csk4 --lengths 4096 8192 16384 32768 --ref-max 32768 --out $O/FB_q7.json
