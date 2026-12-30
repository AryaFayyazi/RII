export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
MM=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; MH=$O/m7_heads.pt
QM=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; QH=$O/q14_heads.pt
PA=g:cw5d4+frz+csk4:80:src:q; LA=g:cw5d4+frz:80:src:q
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
UA=g:ci30d4+frz+csk4:80:src:q; UL=g:ci30d4+frz:80:src:q; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
$P -u scripts/pi_run.py --model $QM --heads $QH --updates 24 --seeds 400 401 402 403 404 405 406 407 408 409 410 411 412 413 414 415 416 417 418 419 --arms base,$UA --out $O/I_pi_q14.json
$P -u scripts/fcfresh_run.py --model $QM --heads $QH --data $V3 --split test3 --arms base,$UA --out $O/I_ff_q14.json
