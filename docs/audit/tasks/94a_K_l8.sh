export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
MM=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; MH=$O/m7_heads.pt
QM=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; QH=$O/q14_heads.pt
PA=g:cw5d4+frz+csk4:80:src:q; LA=g:cw5d4+frz:80:src:q
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=g:ci30d4+frz+csk4:80:src:q; UL=g:ci30d4+frz:80:src:q; W=g:ci30d4+cp10+frz+csk4:80:src:q; WL=g:ci30d4+cp10+frz:80:src:q; SY=/path/to/data/upd/fcfresh/fcsynth.json
$P -u scripts/fcfresh_run.py --model $LM --heads $LH --data $SY --split stest --arms base,$UL,$WL --out $O/K_syn_l8.json
$P -u scripts/pi_run.py --model $LM --heads $LH --updates 24 --seeds 500 501 502 503 504 505 506 507 508 509 510 511 512 513 514 515 516 517 518 519 --arms base,$UL,$WL --out $O/K_pi_l8.json
