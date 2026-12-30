export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# PREREGISTRATION M (docs/rii.md). Do not re-run or modify after unblinding.
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=g:ci30d4+frz+csk4:80:src:q; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
G=/models/models--google--gemma-3-12b-it/snapshots/96b6f1eccf38110c56df3a15bffe176da04bfd80; GH=$O/gm12_heads.pt
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
$P -u scripts/rii_harm.py --model $G --heads $GH --split test --seed 5 --n 1000 --exclude-ids $EX --part 1/2 --task hotpot --arms base,$U --out $O/M_hot_gm12_1.json
