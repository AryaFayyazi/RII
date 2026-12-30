export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify after unblinding.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 205 206 207 208 209 --arms base,g:cw3d4+frz+csk4:80:src,rii:20:src,abl,rec:0.5,win:4096,g:cw3d4+frz+csk4+cap5:80:src --out $O/F_pi_q7_b.json
