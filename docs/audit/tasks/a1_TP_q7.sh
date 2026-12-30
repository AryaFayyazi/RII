export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# Teaser figure: descriptive re-measurement on the PREREG Q test streams (seeds 800-807, 16 keys), arms base and U; per-update
# attention and top-1 update index; asserts agreement with the logged Q_q7.json totals. Not a test.
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$P -u scripts/teaser_probe.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads $O/q7_heads.pt --gate ci30d4+frz+csk4 --U 24 --seeds 800 801 802 803 804 805 806 807 --nkeys 16 --out $O/TP_q7.json --check $O/Q_q7.json
