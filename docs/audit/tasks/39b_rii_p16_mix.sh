export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY dev P16 (2026-12-06, post hoc): top-16 induction heads restricted to layers >= L//3 (*_heads_deep.pt). Dev data only.
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads_deep.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads_deep.pt
$P -u scripts/pi_run.py --model $LM --heads $LH --updates 24 --seeds 0 1 2 3 4 --nosink 4 --arms rii:20:src --out $O/p16_pi_l8_ns4.json
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 0 1 2 3 4 --arms g:cw3d4+frz+csk4:80:src,g:cw3d4+frz+csk4+cap5:80:src --out $O/p16_pi_q7.json
