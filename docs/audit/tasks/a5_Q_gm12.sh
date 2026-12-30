export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys.
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$P -u scripts/mech_probe.py --model /models/models--google--gemma-3-12b-it/snapshots/96b6f1eccf38110c56df3a15bffe176da04bfd80 --heads $O/gm12_heads.pt --gate ci30d4+frz+csk4 --U 24 --seeds 800 801 802 803 804 805 806 807 --nkeys 16 --out $O/Q_gm12.json
