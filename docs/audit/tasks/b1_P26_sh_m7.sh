export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# P26 dev: stale-load head scoring (seeds 20-24)
$P -u scripts/stale_heads.py --model /models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71 --U 24 --seeds 20 21 22 23 24 --nkeys 8 --out $O/m7_heads_stale.pt
