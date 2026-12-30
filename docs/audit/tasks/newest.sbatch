#!/bin/bash
#SBATCH --job-name=rii_newest
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=0-02:55:00
#SBATCH --output=/path/to/logs/rii_newest_%j.out
# PREREGISTRATION NW (docs/rii.md). Usage: sbatch [--time=...] newest.sbatch q38|gm4|muse30 check|main|mech ...    check: DEV data only; main, mech: only after the gate
# muse30: check only (its tests: newfam_test.sbatch, PREREGISTRATION S)
set -o pipefail
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1
cd /path/to/worktrees/wt_newest || exit 1; git rev-parse HEAD; git status --short --untracked-files=no
P=python; O=/path/to/results/rii; G=ci30d4+frz+csk4; U=g:$G:80:src:q
V3=/path/to/data/upd/fcfresh/fcfresh_v3.json; t=$1; shift
EX="$O/F_harm_hot.json $O/G_hot_0.json $O/G_hot_1.json $O/H_hot_q14_0.json $O/H_hot_q14_1.json $O/I_hot_q7_0.json $O/I_hot_q7_1.json"
case $t in
  q38) M=/models/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0;;
  gm4) M=/models/models--google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475;;
  muse30) M=/models/models--meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68;;
  *) exit 1;;
esac
H=$O/${t}_heads.pt
[ -f $O/alloc_$t ] && { unset PYTORCH_CUDA_ALLOC_CONF; echo "standard allocator (the check needed it)"; }   # memory handling only, same arithmetic
for part in "$@"; do
if [ $part != check ]; then $P scripts/newfam_gate.py $O $t || { echo "GATE_FAILED $t: test runs not started"; exit 1; }; fi
case $part in
  check)
    rm -f $O/alloc_$t
    $P -u scripts/newfam_smoke.py --model $M --heads $H --nq 6 --out $O/smoke_$t.json \
      || { echo "SMOKE_RETRY without expandable segments"; unset PYTORCH_CUDA_ALLOC_CONF; touch $O/alloc_$t; $P -u scripts/newfam_smoke.py --model $M --heads $H --nq 6 --out $O/smoke_$t.json; } \
      || { echo "SMOKE_LOCATE"; CUDA_LAUNCH_BLOCKING=1 $P -u scripts/newfam_smoke.py --model $M --heads $H --nq 1 --out $O/smoke_locate_$t.json; exit 1; }
    # bf16 rounding alone can lower the agreement (amendment S-A1): then also compare in float32
    $P -c "import json,sys; s=json.load(open('$O/smoke_$t.json')); sys.exit(0 if max([v['agree'] for k,v in s.items() if k in ('vs_eager','vs_sdpa')] or [0]) >= .95 else 1)" \
      || $P -u scripts/newfam_parity.py --model $M --out $O/smoke_$t.json || echo PARITY_FAILED
    $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --split dev --ctx 0 1 --arms base,$U --out $O/smoke_ff_$t.json || exit 1
    $P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds 0 1 --arms base,$U --out $O/smoke_pi_$t.json || exit 1
    $P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --prefill "The current value of {key} is" --seeds 0 1 --arms base,$U --out $O/smoke_pf_$t.json || exit 1
    $P -u scripts/rii_harm.py --model $M --heads $H --split dev --task hotpot --n 20 --arms base,$U --out $O/smoke_hot_$t.json || exit 1
    $P scripts/newfam_gate.py $O $t; echo "gate exit $?";;
  main)
    $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $V3 --split test3 --arms base,$U --out $O/NW_ff_$t.json || exit 1
    $P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds 500 501 502 503 504 505 506 507 508 509 --arms base,$U --out $O/NW_pi_$t.json || exit 1
    $P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --prefill "The current value of {key} is" --seeds 500 501 502 503 504 505 506 507 508 509 --arms base,$U --out $O/NW_pf_$t.json || exit 1
    $P -u scripts/rii_harm.py --model $M --heads $H --split test --task hotpot --n 1000 --seed 5 --exclude-ids $EX --arms base,$U --out $O/NW_hot_$t.json || exit 1;;
  mech)
    $P -u scripts/mech_probe.py --model $M --heads $H --gate $G --U 24 --seeds 800 801 802 803 804 805 806 807 --nkeys 16 --out $O/Q_$t.json || exit 1;;
  *) exit 1;;
esac; echo "PART_DONE $t $part"; done
echo "NEWEST_DONE $t"
