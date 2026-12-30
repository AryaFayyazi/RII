#!/bin/bash
#SBATCH --job-name=rii_extra
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=2-00:00:00
#SBATCH --output=/path/to/logs/rii_extra_%j.out
# PREREGISTRATION X2 (docs/rii.md): experiments still missing for the newest models. Usage: sbatch [--gres=gpu:1] newfam_extra.sbatch oss20|muse30|q38|gm4 PART...   PART: para sb sweep
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_newest || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; U=g:ci30d4+frz+csk4:80:src:q
F=/path/to/data/upd/fcfresh; CAL=/path/to/data/upd/kcal/kcal_v1.json; t=$1; shift
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
[ $t != oss20 ] && export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1
case $t in
  oss20)  M=/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee;;
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68;;
  q38) M=/models/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0;;
  gm4) M=/models/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475;;
  *) exit 1;;
esac
[ -f $O/alloc_$t ] && unset PYTORCH_CUDA_ALLOC_CONF
H=$O/${t}_heads.pt; [ -f $H ] || exit 1
$P scripts/newfam_gate.py $O $t || { echo "GATE_FAILED $t: test runs not started"; exit 1; }
for part in "$@"; do case $part in
  para)
    $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $F/fcpara.json --split test3 --arms base,$U --out $O/FP_$t.json || exit 1;;
  sb)
    $P -u scripts/statebench_run.py --model $M --heads $H --chunk 256 --configs cube-painting--aperiodic integer-code-modular--aperiodic people-in-rooms--aperiodic spreadsheet-cells-modular--aperiodic status-lights--aperiodic cube-painting--r-trivial integer-code-modular--r-trivial people-in-rooms--r-trivial spreadsheet-cells-modular--r-trivial status-lights--r-trivial integer-code-modular--solvable spreadsheet-cells-modular--solvable --strata tokens_under_2k tokens_4k tokens_8k --split test --per 24 --max-tokens 24000 --arms base,$U --out $O/SB_$t.json || exit 1;;
  sweep)
    $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $CAL --split cal --rm 0 --arms base --out $O/KS_cal_${t}_base.json || exit 1
    for k in 1 4 8 16 32 64 128; do
      $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --k $k --data $CAL --split cal --rm 0 --arms $U --out $O/KS_cal_${t}_$k.json || exit 1; done
    $P scripts/k_select.py $O/KS_cal_${t}_base.json $O/KS_pick_$t.json $(for k in 1 4 8 16 32 64 128; do echo $k=$O/KS_cal_${t}_$k.json; done) || exit 1
    for k in 1 4 8 32 64 128; do
      $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --k $k --data $F/fcfresh_v3.json --split test3 --arms $U --out $O/KS_ff_${t}_$k.json || exit 1
      $P -u scripts/rii_harm.py --model $M --heads $H --k $k --split test --task hotpot --n 1000 --seed 5 --exclude-ids $EX --part 0/4 --arms $U --out $O/KS_hot_${t}_$k.json || exit 1; done;;
  *) exit 1;;
esac; echo "PART_DONE $t $part"; done
echo "EXTRA_DONE $t"
