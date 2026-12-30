export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
MM=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; MH=$O/m7_heads.pt
QM=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; QH=$O/q14_heads.pt
PA=g:cw5d4+frz+csk4:80:src:q; LA=g:cw5d4+frz:80:src:q
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=g:ci30d4+frz+csk4:80:src:q; UR=gr:ci30d4+frz+csk4:80:src:q; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
Q3=/models/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218; Q3H=$O/q3_heads.pt
# DEVIATION L-1 re-run (docs/rii.md)
$P -u scripts/rii_harm.py --model $Q3 --heads $Q3H --split test --seed 5 --n 1000 --exclude-ids $O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json --part 1/2 --task hotpot --arms base,$U --out $O/L_hot_q3fix_1.json
