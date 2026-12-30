export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
Q3=/models/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
# P27 dev: mechanism-off control, base|think under SDPA
timeout 14400 $P -u scripts/pi_run.py --model $Q3 --heads $O/q3_heads.pt --updates 24 --seeds 0 1 2 3 4 --think 1 --max-new 10240 --attn sdpa --arms base --out $O/p27_pi_q3_think_sdpa.json
