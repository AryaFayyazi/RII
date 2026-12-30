#!/bin/bash
#SBATCH --job-name=rii_newT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=1-00:00:00
#SBATCH --output=/path/to/logs/rii_newT_%j.out
# PREREGISTRATION S (docs/rii.md). Usage: sbatch [--gres=gpu:2] newfam_test.sbatch oss20|muse30 PART...   PART: main mech sb sweep
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_newest || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; G=ci30d4+frz+csk4; U=g:$G:80:src:q
V3=/path/to/data/upd/fcfresh/fcfresh_v3.json; CAL=/path/to/data/upd/kcal/kcal_v1.json; t=$1; shift
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
case $t in
  oss20)  M=/models/models--openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee;;
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68; export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1;;
  *) exit 1;;
esac
[ -f $O/alloc_$t ] && unset PYTORCH_CUDA_ALLOC_CONF
H=$O/${t}_heads.pt; [ -f $H ] || exit 1
$P scripts/newfam_gate.py $O $t || { echo "GATE_FAILED $t: test runs not started"; exit 1; }
for part in "$@"; do case $part in
  main)
    $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $V3 --split test3 --arms base,$U --out $O/S_ff_$t.json || exit 1
    $P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds 500 501 502 503 504 505 506 507 508 509 --arms base,$U --out $O/S_pi_$t.json || exit 1
    $P -u scripts/rii_harm.py --model $M --heads $H --split test --task hotpot --n 1000 --seed 5 --exclude-ids $EX --arms base,$U --out $O/S_hot_$t.json || exit 1;;
  mech)
    $P -u scripts/mech_probe.py --model $M --heads $H --gate $G --U 24 --seeds 800 801 802 803 804 805 806 807 --nkeys 16 --out $O/Q_$t.json || exit 1;;
  sb)
    $P -u scripts/statebench_run.py --model $M --heads $H --configs cube-painting--aperiodic integer-code-modular--aperiodic people-in-rooms--aperiodic spreadsheet-cells-modular--aperiodic status-lights--aperiodic cube-painting--r-trivial integer-code-modular--r-trivial people-in-rooms--r-trivial spreadsheet-cells-modular--r-trivial status-lights--r-trivial integer-code-modular--solvable spreadsheet-cells-modular--solvable --strata tokens_under_2k tokens_4k tokens_8k --split test --per 24 --max-tokens 24000 --arms base,$U --out $O/SB_$t.json || exit 1;;
  sweep)
    $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $CAL --split cal --rm 0 --arms base --out $O/KS_cal_${t}_base.json || exit 1
    for k in 1 4 8 16 32 64 128; do
      $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --k $k --data $CAL --split cal --rm 0 --arms $U --out $O/KS_cal_${t}_$k.json || exit 1; done
    $P scripts/k_select.py $O/KS_cal_${t}_base.json $O/KS_pick_$t.json $(for k in 1 4 8 16 32 64 128; do echo $k=$O/KS_cal_${t}_$k.json; done) || exit 1
    for k in 1 4 8 32 64 128; do
      $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --k $k --data $V3 --split test3 --arms $U --out $O/KS_ff_${t}_$k.json || exit 1
      $P -u scripts/rii_harm.py --model $M --heads $H --k $k --split test --task hotpot --n 1000 --seed 5 --exclude-ids $EX --part 0/4 --arms $U --out $O/KS_hot_${t}_$k.json || exit 1; done;;
  *) exit 1;;
esac; echo "PART_DONE $t $part"; done
echo "NEWFAM_TEST_DONE $t"
