export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY dev P14 (2026-12-06): cue-window RII + sink co-inhibition (gate parts sk4 / csk4). Dev data only.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 100 --arms g:cw3d4+frz+sk4:40:src,g:cw3d4+frz+csk4:40:src,g:cw3d4+frz+csk4:80:src,g:cw3d8+frz+csk4:160:src --out $O/p14_hot_dev.json
