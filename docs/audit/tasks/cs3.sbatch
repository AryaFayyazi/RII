#!/bin/bash
#SBATCH --job-name=rii_cs3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=0-08:00:00
#SBATCH --output=/path/to/logs/rii_cs3_%j.out
# As cs2.sbatch, but starts only while no model has failed, and stops a size as soon as its harm bound is exceeded (same decisions). CS2 (docs/rii.md): gate at+nm. Stage cal: number of inhibited heads on K-Cal (widest set within the harm bound); stage dev: whole answers on the dev data of DV with that number. Usage: sbatch [--gres=gpu:1] cs2.sbatch TAG TOTAL_HEADS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_cs3 || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii; X=/path/to/data/upd; t=$1; N=$2; G=ci30d4+at+nm+frz+csk4; PF=()
case $t in
  q38) M=/models/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0;;
  gm4) M=/models/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475;;
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68;;
  oss20) M=/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee; PF=(--prefill "The current value of {key} is");;
  q3) M=/models/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218;;
  *) exit 1;; esac
case $t in q38|gm4|muse30) export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1;; esac; H=$O/${t}_heads.pt
$P scripts/cs2_analyze.py $O --guard || { echo "GUARD_STOP $t: an earlier model already fails, nothing is run"; exit 0; }
PREV=(); FS=(); HALT=; run() { local S=(); [ "$2" != base ] && S=(--stop-base $O/CS2_cal_${t}_base.json --stop-prev "${PREV[@]}"); [ -n "$HALT" ] && { echo "skip $2"; return; }; $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $X/kcal/kcal_v1.json --split cal --rm 0 --arms "$1" "${S[@]}" --out $O/CS2_cal_${t}_$2.json || { echo "FAILED $t $2"; exit 1; }; [ "$2" = base ] || { FS+=("$2=$O/CS2_cal_${t}_$2.json"); PREV+=("$O/CS2_cal_${t}_$2.json"); grep -q "\"stopped\": true" $O/CS2_cal_${t}_$2.json && HALT=1; }; return 0; }
run base base; run "g:$G:80:src:q" 16; run "g:$G:80:top64:q" 64; run "g:$G:80:all:q" $N
$P scripts/k_select.py $O/CS2_cal_${t}_base.json $O/CS2_pick_$t.json "${FS[@]}" --widest || { echo "FAILED pick"; exit 1; }
K=$($P -c "import json; print(json.load(open('$O/CS2_pick_$t.json'))['result']['0.05']['K'])"); echo "CHOSEN $t $K"
case $K in 0) echo "CS2_DONE $t (RII off)"; exit 0;; 16) D=src;; 64) D=top64;; $N) D=all;; *) exit 1;; esac; A="base,g:$G:80:$D:q"; [ $t = q3 ] && A="base,g:ci30d4+frz+csk4:80:src:q,g:$G:80:$D:q"
$P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds 60 61 62 63 64 "${PF[@]}" --arms "$A" --out $O/CS2_pi_$t.json \
 && $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --split dev --ctx 0 1 --arms "$A" --out $O/CS2_ff_$t.json \
 && $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $X/fcfresh/fcsynth.json --split sdev --ctx 0 1 --arms "$A" --out $O/CS2_sy_$t.json \
 && $P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 120 --seed 3 --arms "$A" --out $O/CS2_hot_$t.json && echo "CS2_DONE $t" || echo "FAILED $t"
