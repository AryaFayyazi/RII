export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION B (docs/rii.md, commit c21d4bc). Do not re-run or modify after unblinding.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; H=$O/m7_heads.pt; U=g:ci30d4+frz+csk4:80:src:q
V1=/path/to/data/upd/fcfresh/fcfresh_v1.json; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
ARMS=base,$U,h2o:0.1:0.1,h2o:0.25:0.25,h2o:0.4:0.4,dola:high,dola:low
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 70 71 72 73 74 --arms $ARMS --out $O/B_dev_pi_m7.json
$P -u scripts/fcfresh_run.py --model $M --heads $H --data $V1 --split dev --ctx 0 1 2 3 --arms $ARMS --out $O/B_dev_ff_m7.json
$P -I scripts/b_select.py $O/B_dev_pi_m7.json $O/B_dev_ff_m7.json > $O/B_sel_m7.txt; cat $O/B_sel_m7.txt
