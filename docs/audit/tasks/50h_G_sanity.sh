export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify after unblinding.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/rii_harm.py --model $M --heads $H --split test --seed 2 --exclude 1:200 --n 100 --task gsm8k --arms base,g:cw5d4+frz+csk4:80:src:q --out $O/G_sanity_gsm.json
$P -u scripts/rii_harm.py --model $M --heads $H --split test --seed 2 --exclude 1:500 --n 100 --task mmlu --mmlu-mode gen --arms base,g:cw5d4+frz+csk4:80:src:q --out $O/G_sanity_mmlu.json
