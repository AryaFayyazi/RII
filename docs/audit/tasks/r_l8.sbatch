#!/bin/bash
#SBATCH --job-name=rii_rl8
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-16:00:00
#SBATCH --output=/path/to/logs/rii_rl8_%j.out
# PREREGISTRATION R (docs/rii.md), Llama-3.1-8B controls, then FC-Sel on four models. Do not modify after unblinding.
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
P=python; O=/path/to/results/rii; X=/path/to/data/upd/fcfresh
SEL=/path/to/data/upd/fcsel/fcsel_v1.json
echo "fba72f48e9751c513076da23e5e00238a5f9b9269c45fa52a1dfab38a9183972  $SEL" | sha256sum -c || exit 1
M=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; H=$O/l8_heads.pt
U=g:ci30d4+frz:80:src:q; G=ci30d4+frz
GRID=$(for b in 0.25 0.5 1 2 4 8 16; do printf "g:$G+cnt:$b:src:q,"; done; for s in 1 4 16 64 256 1024; do printf "rech:$s,"; done); GRID=${GRID%,}
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 0 1 2 3 4 --arms "$GRID" --out $O/R_dev_pi_l8.json || exit 1
$P -u scripts/fcfresh_run.py --model $M --heads $H --data $X/fcfresh_v1.json --split dev --arms "$GRID" --out $O/R_dev_ff_l8.json || exit 1
$P -u scripts/r_select.py $O/R_dev_pi_l8.json $O/R_dev_ff_l8.json $O/R_pick_l8.json || exit 1
CNT=$($P -c "import json; print(json.load(open('$O/R_pick_l8.json'))['selected']['cnt'])"); RECH=$($P -c "import json; print(json.load(open('$O/R_pick_l8.json'))['selected']['rech'])")
ARMS="base,$U,$CNT,$RECH,g:$G+ao:80:src:q,g:$G+co:80:src:q"
echo "TEST ARMS $ARMS"
$P -u scripts/pi_run.py --model $M --heads $H --updates 24 --seeds 400 401 402 403 404 405 406 407 408 409 --arms "$ARMS" --out $O/R_pi_l8.json || exit 1
$P -u scripts/fcfresh_run.py --model $M --heads $H --data $X/fcfresh_v3.json --split test3 --arms "$ARMS" --out $O/R_ff_l8.json || exit 1
# FC-Sel: base and the method of record; dev contexts first (floor rule for the history questions), then test
Q7=/models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28
MM=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71
Q14=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8
for spec in "q7 $Q7 g:ci30d4+frz+csk4:80:src:q" "m7 $MM g:ci30d4+frz+csk4:80:src:q" "l8 $M g:ci30d4+frz:80:src:q" "q14 $Q14 g:ci30d4+frz+csk4:80:src:q"; do
  set -- $spec
  for sp in dev test; do
    $P -u scripts/fcfresh_run.py --model $2 --heads $O/$1_heads.pt --data $SEL --split $sp --rm 0 --arms "base,$3" --out $O/R_sel${sp/test/}_$1.json || exit 1
  done
done
echo RL8_DONE
