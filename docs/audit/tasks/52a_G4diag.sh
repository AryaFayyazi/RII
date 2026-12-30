export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# G4 DIAGNOSTIC (post-unblinding, logged deviation in docs/rii.md): beta=0 GPrefix = mechanism-off control on the same code path.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
$P -u scripts/rii_harm.py --model $M --heads $H --split test --seed 2 --exclude 1:200 --n 100 --task gsm8k --arms g:cw5d4+frz+csk4:0:src:q --out $O/G4diag_gsm.json
$P -u scripts/rii_harm.py --model $M --heads $H --split test --seed 2 --exclude 1:500 --n 100 --task mmlu --mmlu-mode gen --arms g:cw5d4+frz+csk4:0:src:q --out $O/G4diag_mmlu.json
