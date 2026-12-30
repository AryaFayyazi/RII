export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys.
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$P -u scripts/mech_probe.py --model /models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8 --heads $O/q14_heads.pt --gate ci30d4+frz+csk4 --U 24 --seeds 800 801 802 803 804 805 806 807 --nkeys 16 --out $O/Q_q14.json
