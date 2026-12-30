export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# S3 step 2 (docs/rii.md, rule fixed before this sample is run). New dev sample: HotpotQA train, seed 4, n=1000, excluding seed 3:300.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/rii_harm.py --model $M --heads $H --split dev --seed 4 --exclude 3:300 --n 1000 --part 1/2 --task hotpot --arms base,g:cw3d4+frz+csk4:80:src:q,g:aw3d4+frz+csk4:160:src:q --out $O/s3_hot_dev_1.json
