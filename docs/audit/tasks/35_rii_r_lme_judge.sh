export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
# REQUIRES: 30_rii_r_lme_a 30_rii_r_lme_b
python -u scripts/lme_judge.py --judge /models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8/ /path/to/results/rii/r_lme_a_q7.json /path/to/results/rii/r_lme_b_q7.json
# PREREG R4 judge
