export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# Mechanism illustration (PI dev seeds 0-4 only; not a confirmation).
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$P -u scripts/attn_probe.py --model $M --heads $H --U 24 --seeds 0 1 2 3 4 --out $O/probe_q7_dev.json
