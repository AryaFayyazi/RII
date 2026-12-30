export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY dev P9 (Qwen): which RII variant avoids the C4 harm on ordinary tasks? DEV samples only (GSM8K train, HotpotQA train).
cd /path/to/repo
P=python; M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=/path/to/results/rii/q7_heads.pt; O=/path/to/results/rii
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 100 --arms base,rii:20:src,rii:10:src,g:pe:20:src,g:cue3:20:src --out $O/p9_hot_dev.json
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 100 --nosink 4 --arms rii:20:src,rii:10:src --out $O/p9_hot_dev_ns4.json
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --task gsm8k --n 60 --arms base,rii:20:src,g:pe:20:src --out $O/p9_gsm_dev_a.json
