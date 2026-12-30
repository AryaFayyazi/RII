export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys.
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$P -u scripts/mech_probe.py --model /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 --heads $O/l8_heads.pt --gate ci30d4+frz --U 24 --seeds 800 801 802 803 804 805 806 807 --nkeys 16 --out $O/Q_l8.json
