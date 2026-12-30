export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# P31 (dev; docs/rii.md rule S13, commit f447a2b).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; H=$O/l8_heads.pt; G=ci30d4+frz; V1=/path/to/data/upd/fcfresh/fcfresh_v1.json
ARMS=base,g:$G:80:src:q,g:$G:20:all:q,g:$G:40:all:q
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 60 61 62 63 64 65 66 67 68 69 --arms $ARMS --out $O/p31_pi_l8.json
$P -u scripts/fcfresh_run.py --model $M --heads $H --data $V1 --split dev --ctx 0 1 2 3 4 5 6 7 --arms $ARMS --out $O/p31_ff_l8.json
