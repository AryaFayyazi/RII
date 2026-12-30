export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# Rule S step 3 for the updated pick g:cw3d4+frz+csk4:80:src (frz/csk added post hoc): GSM8K-dev (n=60).
cd /path/to/repo
P=python; M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; O=/path/to/results/rii; H=$O/q7_heads.pt
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --task gsm8k --n 60 --arms g:cw3d4+frz+csk4:80:src,g:cw3d4+frz+csk4:40:src --out $O/s_gsm_dev_csk.json
