# REQUIRES: b1_P26_sh_m7
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# P26 dev: PI dev seeds 0-4, stale-load heads
$P -u scripts/pi_run.py --model /models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71 --heads $O/m7_heads_stale.pt --updates 24 --seeds 0 1 2 3 4 --arms g:ci30d4+frz+csk4:80:src:q --out $O/p26_pi_m7_st.json
