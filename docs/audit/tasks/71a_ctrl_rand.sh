export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY mechanism control (dev only): gated arm P driven by k=16 matched random low-induction heads.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
MM=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; MH=$O/m7_heads.pt
QM=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; QH=$O/q14_heads.pt
PA=g:cw5d4+frz+csk4:80:src:q; LA=g:cw5d4+frz:80:src:q
$P -u scripts/fcfresh_run.py --model $M --heads $H --split dev --ctx 0 1 2 3 4 5 6 7 --arms gr:cw5d4+frz+csk4:80:src:q --out $O/ctrl_rand_ff_q7.json
$P -u scripts/fcfresh_run.py --model $MM --heads $MH --split dev --ctx 0 1 2 3 4 5 6 7 --arms gr:cw5d4+frz+csk4:80:src:q --out $O/ctrl_rand_ff_m7.json
