export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY dev P11 (Qwen): cue-window gate cwMdD (j within D tokens after an earlier occurrence of the M-gram ending at s).
# Motivated by the trace decomposition (same-cue retrieval carries the stale-vs-latest signal). Dev data only.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
$P -u scripts/fcfresh_run.py --model $M --heads $H --split dev --arms g:cw3d4:40:src,g:cw2d4:40:src,g:cw3d4:80:src --out $O/ffdev_q7.json
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 100 --arms g:cw3d4:40:src,g:cw2d4:40:src,g:cw3d4:80:src --out $O/p11_hot_dev.json
