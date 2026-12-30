# REQUIRES: l1_B_dev_m7
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION B (docs/rii.md, commit c21d4bc). Do not re-run or modify after unblinding.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; H=$O/m7_heads.pt; U=g:ci30d4+frz+csk4:80:src:q
V1=/path/to/data/upd/fcfresh/fcfresh_v1.json; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
read -r HA DA < $O/B_sel_m7.txt; echo "B m7 chosen: $HA $DA"; ARMS=base,$U,$HA,$DA
$P -u scripts/fcfresh_run.py --model $M --heads $H --data $V3 --split test3 --arms $ARMS --out $O/B_ff_m7.json
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds $(seq 1200 1219) --arms $ARMS --out $O/B_pi_m7.json
