# REQUIRES: l1_B_dev_l8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION B (docs/rii.md, commit c21d4bc). Do not re-run or modify after unblinding.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; H=$O/l8_heads.pt; U=g:ci30d4+frz:80:src:q
V1=/path/to/data/upd/fcfresh/fcfresh_v1.json; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
read -r HA DA < $O/B_sel_l8.txt; echo "B l8 chosen: $HA $DA"; ARMS=base,$U,$HA,$DA
$P -u scripts/fcfresh_run.py --model $M --heads $H --data $V3 --split test3 --arms $ARMS --out $O/B_ff_l8.json
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds $(seq 1200 1219) --arms $ARMS --out $O/B_pi_l8.json
