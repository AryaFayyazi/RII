export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# P23 (dev only; docs/rii.md, commit 7dd5336, rule S5).
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
A=g:ci30d4+frz+csk4:80:src:q,g:ci45d4+frz+csk4:80:src:q,g:ci60d4+frz+csk4:80:src:q,g:ci80d4+frz+csk4:80:src:q
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --seed 3 --task hotpot --n 300 --arms base,$A --out $O/p23_hot_dev.json
