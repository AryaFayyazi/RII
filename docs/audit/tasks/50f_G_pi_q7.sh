export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify after unblinding.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 300 301 302 303 304 305 306 307 308 309 310 311 312 313 314 315 316 317 318 319 --arms base,g:cw5d4+frz+csk4:80:src:q,g:cw3d4+frz+csk4:80:src --out $O/G_pi_q7.json
