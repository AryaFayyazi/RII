#!/bin/bash
#SBATCH --job-name=rii_rt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=2-00:00:00
#SBATCH --output=/path/to/logs/rii_rt_%j.out
# PREREGISTRATION RT (docs/rii.md): fresh test, only for a model that passed RM. Usage: sbatch [--gres=gpu:1] rt.sbatch TAG TOTAL_HEADS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_rt || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii; X=/path/to/data/upd; t=$1; N=$2; G=ci30d4+at+nm+frz+csk4; Q=/models/models--; FP=()
V=$($P scripts/rm_analyze.py $O $t 2>&1); echo "$V"; [[ $V == *"RM PASSED"* ]] || { echo "RT_STOP: $t did not pass RM, nothing is run"; exit 0; }
case $t in
  q38) M=${Q}Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0; FP=(--prefill "Answer:");;
  gm4) M=${Q}google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475;;
  oss20) M=${Q}openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee;;
  *) exit 1;; esac
case $t in q38|gm4) export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1;; esac; H=$O/${t}_heads.pt; fail() { echo "FAILED $t $1"; exit 1; }
KF=$O/RM_pick_$t.json; [ -f $KF ] || KF=$O/CS2_pick_$t.json; K=$($P -c "import json; print(json.load(open('$KF'))['result']['0.05']['K'])")
case $K in 16) D=src;; 64) D=top64;; $N) D=all;; *) fail size;; esac; A="base,g:$G:80:$D:q"
EX=(); for f in F_harm_hot G_hot_0 G_hot_1 H_hot_q14_0 H_hot_q14_1 I_hot_q7_0 I_hot_q7_1 S_hot_oss20 NW_hot_q38 NW_hot_gm4; do [ -f $O/$f.json ] || fail "missing $f"; EX+=($O/$f.json); done
pi() { $P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --arms "$A" "$@"; }
pi --seeds {600..619} --prefill "The current value of {key} is" --out $O/RT_pi_$t.json || fail pi
$P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $X/fcfresh/fcfresh_v2.json --split test2 "${FP[@]}" --arms "$A" --out $O/RT_ff_$t.json || fail ff
$P -u scripts/rii_harm.py --model $M --heads $H --split test --task hotpot --n 1000 --seed 9 --exclude-ids "${EX[@]}" --arms "$A" --out $O/RT_hot_$t.json || fail hot
[ $t = oss20 ] || pi --seeds {600..609} --out $O/RT_pistd_$t.json || fail pistd
$P scripts/rt_analyze.py $O $t; echo "RT_DONE $t"
