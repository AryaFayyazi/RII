#!/bin/bash
#SBATCH --job-name=rii_rm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=1-00:00:00
#SBATCH --output=/path/to/logs/rii_rm_%j.out
# PREREGISTRATION RM (docs/rii.md), dev: the frozen gate at+nm on finished answers. Usage: sbatch [--gres=gpu:1] rm.sbatch TAG TOTAL_HEADS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_rm || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii; X=/path/to/data/upd; t=$1; N=$2; G=ci30d4+at+nm+frz+csk4; Q=/models/models--; CAL=$X/kcal/kcal_v1.json; FP=()
case $t in
  q38) M=${Q}Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0; FP=(--prefill "Answer:");;
  gm4) M=${Q}google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475;;
  oss20) M=${Q}openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee;;
  *) exit 1;; esac
case $t in q38|gm4) export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1;; esac; H=$O/${t}_heads.pt
fail() { echo "FAILED $t $1"; exit 1; }
KF=$O/CS2_pick_$t.json
if [ ! -f $KF ]; then
  KF=$O/RM_pick_$t.json; CB=$O/KS_cal_${t}_base.json; [ -f $CB ] || { CB=$O/RM_cal_${t}_base.json; $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $CAL --split cal --rm 0 --arms base --out $CB || fail calbase; }
  FS=(); PREV=()
  for k in 16 64 $N; do d=top$k; [ $k = 16 ] && d=src; [ $k = $N ] && d=all; f=$O/RM_cal_${t}_$k.json
    $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $CAL --split cal --rm 0 --arms "g:$G:80:$d:q" --stop-base $CB --stop-prev "${PREV[@]}" --out $f || fail cal$k
    FS+=("$k=$f"); PREV+=("$f"); grep -q '"stopped": true' $f && break; done
  $P scripts/k_select.py $CB $KF "${FS[@]}" --widest || fail pick
fi
K=$($P -c "import json; print(json.load(open('$KF'))['result']['0.05']['K'])"); echo "CHOSEN $t $K"
case $K in 0) echo "RM_DONE $t (RII off)"; exit 0;; 16) D=src;; 64) D=top64;; $N) D=all;; *) fail size;; esac; A="base,g:$G:80:$D:q"
$P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --split dev --ctx 2 3 4 5 "${FP[@]}" --arms "$A" --out $O/RM_ff_$t.json || fail ff
$P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $X/fcfresh/fcsynth.json --split sdev --ctx 2 3 "${FP[@]}" --arms "$A" --out $O/RM_sy_$t.json || fail sy
$P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds 65 66 67 68 69 70 71 72 73 74 --prefill "The current value of {key} is" --arms "$A" --out $O/RM_pi_$t.json || fail pi
[ -f $O/CS2_hot_$t.json ] || $P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 120 --seed 3 --arms "$A" --out $O/RM_hot_$t.json || fail hot
$P scripts/rm_analyze.py $O $t; echo "RM_DONE $t"
