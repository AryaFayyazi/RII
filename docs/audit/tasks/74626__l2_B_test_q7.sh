# REQUIRES: l1_B_dev_q7
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION B (docs/rii.md, commit c21d4bc). Do not re-run or modify after unblinding.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt; U=g:ci30d4+frz+csk4:80:src:q
V1=/path/to/data/upd/fcfresh/fcfresh_v1.json; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
read -r HA DA < $O/B_sel_q7.txt; echo "B q7 chosen: $HA $DA"; ARMS=base,$U,$HA,$DA
$P -u scripts/fcfresh_run.py --model $M --heads $H --data $V3 --split test3 --arms $ARMS --out $O/B_ff_q7.json
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds $(seq 1200 1219) --arms $ARMS --out $O/B_pi_q7.json
