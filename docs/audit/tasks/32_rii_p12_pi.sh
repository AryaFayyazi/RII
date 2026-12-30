export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY dev P12: cue-window gate, larger beta / window (dev data only; selection rule S applies)
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; H=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 0 1 2 3 4 --arms g:cw3d4:160:src,g:cw3d8:160:src,g:cw3d8:40:src,g:cw3d8:320:src --out $O/p12_cw_q7.json
$P -u scripts/pi_run.py --model $LM --heads $LH --updates 24 --seeds 0 1 2 3 4 --arms g:cw3d4:80:src,g:cw3d8:80:src,g:cw3d8:160:src --out $O/p12_cw_l8.json
