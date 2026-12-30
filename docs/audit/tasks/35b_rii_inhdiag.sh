export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY diagnostic (PI dev seeds): where does the final inhibition land (key / colon / value / separator, latest vs stale)?
cd /path/to/repo
P=python; M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; O=/path/to/results/rii; H=$O/q7_heads.pt
$P -u scripts/rii_inhdiag.py --model $M --heads $H --arms rii:20,g:cw3d4+frz:80,g:cw3d8+frz:160,g:cue3:80
