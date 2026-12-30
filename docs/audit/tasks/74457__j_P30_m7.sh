export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# P30 (dev; docs/rii.md rule S12, commit 08feb5c).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; H=$O/m7_heads.pt; G=ci30d4+frz+csk4; V1=/path/to/data/upd/fcfresh/fcfresh_v1.json
ARMS=base,g:$G:80:src:q,g:$G:10:all:q,g:$G:20:all:q,g:$G:40:all:q
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 50 51 52 53 54 55 56 57 58 59 --arms $ARMS --out $O/p30_pi_m7.json
$P -u scripts/fcfresh_run.py --model $M --heads $H --data $V1 --split dev --ctx 0 1 2 3 4 5 6 7 --arms $ARMS --out $O/p30_ff_m7.json
