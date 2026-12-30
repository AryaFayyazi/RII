export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys.
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$P -u scripts/mech_probe.py --model /models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71 --heads $O/m7_heads.pt --gate ci30d4+frz+csk4 --U 24 --seeds 800 801 802 803 804 805 806 807 --nkeys 16 --out $O/Q_m7.json
