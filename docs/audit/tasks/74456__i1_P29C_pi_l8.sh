export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION P29-C (docs/rii.md, commit 2ea53f8). Do not re-run or modify after unblinding.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii
M=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; H=$O/l8_heads.pt
UL=g:ci30d4+frz:80:src:q; X=g:ci30d4+frz:80:all:q; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds $(seq 1000 1019) --arms base,$UL,$X --out $O/P29C_pi_l8.json
