export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# P24 / S6 step 2 (dev)
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
MM=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; MH=$O/m7_heads.pt
QM=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; QH=$O/q14_heads.pt
PA=g:cw5d4+frz+csk4:80:src:q; LA=g:cw5d4+frz:80:src:q
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --seed 7 --n 1000 --exclude-ids $O/p9_hot_dev.json $O/p11_hot_dev.json $O/p17_hot_dev.json $O/s3_hot_dev_0.json $O/s3_hot_dev_1.json $O/s4_hot_dev_0.json $O/s4_hot_dev_1.json $O/f2_hot_dev_0.json $O/f2_hot_dev_1.json $O/s5_hot_dev_0.json $O/s5_hot_dev_1.json --part 0/2 --task hotpot --arms base,g:ci30d4+cp10+frz+csk4:80:src:q --out $O/s6_hot_dev_0.json
