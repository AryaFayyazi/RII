export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY dev P8 (Qwen, PI seeds 0-4 and FC-fresh dev ctx 0-7): is the RII gain old-value inhibition or sink removal?
# nosink4: sinks excluded from the trace; onlysink4: ONLY sinks inhibited (control).
cd /path/to/repo
P=python; M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=/path/to/results/rii/q7_heads.pt; O=/path/to/results/rii
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 0 1 2 3 4 --onlysink 4 --arms rii:20:src --out $O/p8_q7_only4.json
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 0 1 2 3 4 --nosink 4 --arms rii:20:src,rii:10:src,rii:40:src --out $O/p8_q7_ns4.json
$P -u scripts/fcfresh_run.py --model $M --heads $H --split dev --onlysink 4 --arms rii:10:src --out $O/p8_ff_only4.json
$P -u scripts/fcfresh_run.py --model $M --heads $H --split dev --nosink 4 --arms rii:10:src,rii:20:src --out $O/p8_ff_ns4.json
