export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# P17 dev (docs/rii.md, selection rule S2 fixed before results). Dev data only.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --seed 3 --task hotpot --n 300 --arms base,g:cw3d4+frz+csk4:80:src,g:ac3d4+pe+frz+csk4:80:src,g:ac3d4+pe+frz+csk4:160:src,g:ac3d4+pe+frz+csk4:320:src,g:ac3d8+pe+frz+csk4:160:src,g:ac3d4+pe+frz:160:src --out $O/p17_hot_dev.json
