# REQUIRES: b1_P26_sh_l8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# P26 dev: PI dev seeds 0-4, stale-load heads
$P -u scripts/pi_run.py --model /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 --heads $O/l8_heads_stale.pt --updates 24 --seeds 0 1 2 3 4 --arms g:ci30d4+frz:80:src:q --out $O/p26_pi_l8_st.json
