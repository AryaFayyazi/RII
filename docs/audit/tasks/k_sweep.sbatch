#!/bin/bash
#SBATCH --job-name=rii_k
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=0-12:00:00
#SBATCH --output=/path/to/logs/rii_k_%j.out
# PREREGISTRATION K (docs/rii.md): head-count sweep and conformal calibration. Usage: sbatch k_sweep.sbatch TAG [TAG ...]  (q7 l8 m7 q3 q14)
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_k || exit 1
git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; V3=/path/to/data/upd/fcfresh/fcfresh_v3.json
CAL=/path/to/data/upd/kcal/kcal_v1.json
echo "501ecd618ece6bae031e4d1b5e857198c03dd64a2deca392f0b144065a3931ed  $CAL" | sha256sum -c || exit 1
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
for t in "$@"; do
  G=ci30d4+frz+csk4; HOT="--seed 5 --exclude-ids $EX"
  case $t in
    q7)  M=$(ls -d /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28)
         HOT="--seed 4 --exclude 1:200 --exclude-ids $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json";;
    l8)  M=/models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; G=ci30d4+frz;;
    m7)  M=/models/models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71;;
    q14) M=/models/models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8;;
    q3)  M=/models/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218;;
    *) echo "unknown tag $t"; exit 1;;
  esac
  [ -f "$M/config.json" ] || { echo "missing model $M"; exit 1; }
  H=$O/${t}_heads.pt; U=g:$G:80:src:q
  $P -u scripts/fcfresh_run.py --model $M --heads $H --data $CAL --split cal --rm 0 --arms base --out $O/KS_cal_${t}_base.json || exit 1
  for k in 1 4 8 16 32 64 128; do
    $P -u scripts/fcfresh_run.py --model $M --heads $H --k $k --data $CAL --split cal --rm 0 --arms $U --out $O/KS_cal_${t}_$k.json || exit 1
  done
  $P scripts/k_select.py $O/KS_cal_${t}_base.json $O/KS_pick_$t.json $(for k in 1 4 8 16 32 64 128; do echo $k=$O/KS_cal_${t}_$k.json; done) || exit 1
  for k in 1 4 8 32 64 128; do
    $P -u scripts/fcfresh_run.py --model $M --heads $H --k $k --data $V3 --split test3 --arms $U --out $O/KS_ff_${t}_$k.json || exit 1
    $P -u scripts/rii_harm.py --model $M --heads $H --k $k --split test --task hotpot --n 1000 $HOT --part 0/4 --arms $U --out $O/KS_hot_${t}_$k.json || exit 1
  done
  if [ $t = q7 ]; then
    for k in 1 4 8 16 32 64 128; do
      $P -u scripts/fast_bench.py --model $M --heads $H --gate $G --k $k --lengths 8192 32768 --arms fbase,fg --out $O/KS_cost_${t}_$k.json || exit 1
    done
  fi
  echo "KSWEEP_DONE $t"
done
