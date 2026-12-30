export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY dev P10: pe-gated RII with/without sink exclusion (Qwen PI dev, FC-fresh dev; Llama PI dev). Candidate final variant.
cd /path/to/repo
P=python; O=/path/to/results/rii
QM=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; QH=$O/q7_heads.pt
LM=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; LH=$O/l8_heads.pt
$P -u scripts/pi_run.py --model $QM --heads $QH --updates 24 --seeds 0 1 2 3 4 --nosink 4 --arms g:pe:20:src,g:pe:40:src --out $O/p10_q7_pe_ns4.json
$P -u scripts/pi_run.py --model $LM --heads $LH --updates 24 --seeds 0 1 2 3 4 --nosink 4 --arms g:pe:20:src,g:pe:40:src,rii:40:src --out $O/p10_l8_pe_ns4.json
$P -u scripts/fcfresh_run.py --model $QM --heads $QH --split dev --nosink 4 --arms g:pe:20:src,g:pe:40:src --out $O/p10_ff_pe_ns4.json
$P -u scripts/fcfresh_run.py --model $QM --heads $QH --split dev --arms g:pe:10:src --out $O/ffdev_q7.json
