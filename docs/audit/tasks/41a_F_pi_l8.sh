export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify after unblinding.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/pi_run.py --model $LM --heads $LH --updates 24 --seeds 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 --arms base,g:cw3d4+frz+csk4:80:src --out $O/F_pi_l8.json
