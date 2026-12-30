export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# P29 (dev; docs/rii.md rule S11, commit 57ae97d). Step A localisation on dev seeds 30-34; step B evaluation on dev PI seeds 40-49 and FC v1 dev.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; H=$O/m7_heads.pt; G=ci30d4+frz+csk4; V1=/path/to/data/upd/fcfresh/fcfresh_v1.json
$P -u scripts/mech_probe.py --model $M --heads $H --gate $G --U 24 --seeds 30 31 32 33 34 --nkeys 8 --arms base,U,U:all,OT,OT:all,OT:L0,OT:L1,OT:L2,OT:L3,OT:L4,OT:L5,OT:L6,OT:L7,OT:L8,OT:L9,OT:L10,OT:L11,OT:L12,OT:L13,OT:L14,OT:L15,OT:L16,OT:L17,OT:L18,OT:L19,OT:L20,OT:L21,OT:L22,OT:L23,OT:L24,OT:L25,OT:L26,OT:L27,OT:L28,OT:L29,OT:L30,OT:L31 --out $O/p29A_m7.json
L2=$($P -I scripts/p29_layers.py $O/p29A_m7.json --n 2 --report); L4=$($P -I scripts/p29_layers.py $O/p29A_m7.json --n 4)
echo "P29 m7: Ltop2=$L2 Ltop4=$L4"
ARMS=base,g:$G:80:src:q,g:$G:80:all:q,g:$G:80:$L2:q,g:$G:80:$L4:q
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 40 41 42 43 44 45 46 47 48 49 --arms $ARMS --out $O/p29B_pi_m7.json
$P -u scripts/fcfresh_run.py --model $M --heads $H --data $V1 --split dev --ctx 0 1 2 3 4 5 6 7 --arms $ARMS --out $O/p29B_ff_m7.json
