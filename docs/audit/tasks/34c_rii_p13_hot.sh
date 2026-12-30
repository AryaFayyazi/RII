export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY dev P13 (2026-12-06): frozen-trace cue-window RII (gate part frz: generated tokens add no trace). Dev data only.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 100 --arms g:cw3d4+frz:40:src,g:cw3d4+frz:80:src,g:cw3d8+frz:80:src,g:cw3d8+frz:160:src,g:cw3d8+frz:320:src --out $O/p13_hot_dev.json
