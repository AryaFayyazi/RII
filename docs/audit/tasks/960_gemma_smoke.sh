export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# Engineering smoke test (dev data only; not part of any preregistration): Gemma-3-12B-it end-to-end through the run scripts.
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=g:ci30d4+frz+csk4:80:src:q
G=/models/models--google--gemma-3-12b-it/snapshots/96b6f1eccf38110c56df3a15bffe176da04bfd80; GH=$O/gm12_heads.pt
set -e
[ -f $GH ] || $P -u scripts/pi_heads.py --model $G --out $GH
$P -u scripts/fcfresh_run.py --model $G --heads $GH --split dev --ctx 0 --limit 20 --arms base,$U --out $O/smoke_gm12_ff.json
$P -u scripts/rii_harm.py --model $G --heads $GH --split dev --seed 3 --n 8 --task hotpot --arms base,$U --out $O/smoke_gm12_hot.json
$P -u scripts/pi_run.py --model $G --heads $GH --updates 24 --seeds 0 --arms base,$U --out $O/smoke_gm12_pi.json
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
echo SMOKE_OK
