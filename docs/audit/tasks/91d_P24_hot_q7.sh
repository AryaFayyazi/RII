export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# P24 dev (docs/rii.md, commit 46a28e8), selection rule S6.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
MM=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; MH=$O/m7_heads.pt
QM=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; QH=$O/q14_heads.pt
PA=g:cw5d4+frz+csk4:80:src:q; LA=g:cw5d4+frz:80:src:q
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=g:ci30d4+frz+csk4:80:src:q; SY=/path/to/data/upd/fcfresh/fcsynth.json
A=$U,g:ci30d4+ne+frz+csk4:80:src:q,g:ci30d4+cp10+frz+csk4:80:src:q,g:ci30d4+cp1+frz+csk4:80:src:q,g:ci30d4+ne+cp1+frz+csk4:80:src:q,g:ci30d4+ne+cp10+frz+csk4:80:src:q
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --seed 3 --task hotpot --n 300 --arms base,$A --out $O/p24_hot_dev.json
