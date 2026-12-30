#!/bin/bash
#SBATCH --job-name=rii_fr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=110G
#SBATCH --time=3-00:00:00
#SBATCH --output=/path/to/logs/rii_fr_%j.out
# PREREGISTRATION FR (docs/rii.md): the single final run of the frozen method, main table only. Starts only if every bar of CS2 holds. Usage: sbatch [--gres=gpu:1] fr.sbatch TAG [TAG ...]
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/worktrees/wt_fr || exit 1; git rev-parse HEAD; P=python; O=/path/to/results/rii; X=/path/to/data/upd; G=ci30d4+at+nm+frz+csk4; Q=/models/models--; CAL=$X/kcal/kcal_v1.json
V=$($P scripts/cs2_analyze.py $O 2>&1); echo "$V"; [[ $V == *"VERDICT: all bars hold"* ]] || { echo "FR_STOP: CS2 did not pass, nothing is run"; exit 0; }
s4="400 401 402 403 404 405 406 407 408 409 410 411 412 413 414 415 416 417 418 419"; s5="500 501 502 503 504 505 506 507 508 509"; EXF="F_harm_hot G_hot_0 G_hot_1 H_hot_q14_0 H_hot_q14_1 I_hot_q7_0 I_hot_q7_1 S_hot_oss20 NW_hot_q38"; EX=(); for f in $EXF; do EX+=($O/$f.json); done
one() { local t=$1 M N NEW= PF=() PRE= SEEDS HB CB KF D K; unset RIF_AWQ RIF_DEVMAP PYTHONPATH; HB=$O/T1_hot_$t.json
case $t in
  q7) M=${Q}Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28; N=784; SEEDS=$s4; HB="$O/I_hot_q7_0.json $O/I_hot_q7_1.json";;
  q14) M=${Q}Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8; N=1920; SEEDS=$s4;;
  l8) M=${Q}meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659; N=1024; SEEDS=$s4;;
  m7) M=${Q}mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71; N=1024; SEEDS=$s4;;
  q3) M=${Q}Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218; N=1152; SEEDS="$s5 510 511 512 513 514 515 516 517 518 519"; HB=$O/L_hot_q3fix.json;;
  gm12) M=${Q}google--gemma-3-12b-it/snapshots/96b6f1eccf38110c56df3a15bffe176da04bfd80; N=768; SEEDS=$s5; HB="$O/M_hot_gm12_0.json $O/M_hot_gm12_1.json";;
  gm27) M=${Q}google--gemma-3-27b-it/snapshots/005ad3404e59d6023443cb575daa05336842228a; N=1984; SEEDS=$s5; export RIF_DEVMAP=1;;
  q30) M=${Q}Qwen--Qwen3-30B-A3B-Instruct-2507/snapshots/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe; N=1536; SEEDS=$s5; HB=$O/N_hot_q30.json; export RIF_DEVMAP=1;;
  l70) M=${Q}casperhansen--llama-3.3-70b-instruct-awq/snapshots/64d255621f40b42adaf6d1f32a47e1d4534c0f14; N=5120; SEEDS="1100 1101 1102 1103 1104 1105 1106 1107 1108 1109"; HB=$O/X_hot_l70.json; export RIF_AWQ=1;;
  q72) M=/path/to/models/q72awq; N=5120; SEEDS="1300 1301 1302 1303 1304 1305 1306 1307 1308 1309 1310 1311 1312 1313 1314 1315 1316 1317 1318 1319"; HB=$O/Y_hot_q72.json; export RIF_AWQ=1;;
  q38) M=${Q}Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0; N=384; NEW=1;;
  gm4) M=${Q}google--gemma-4-31B-it/snapshots/842da3794eaa0b77d5f08bae87a17459d91ff475; N=1920; NEW=1;;
  muse30) M=${Q}meta-models--Muse-Glimmer-30B/snapshots/a4e59da52a7bc87ae7251dd5545c0dd437c44b68; N=1664; NEW=1;;
  oss20) M=${Q}openai--gpt-oss-20b/snapshots/6cee5e81ee83917806bbde320786a8fb61efebee; N=1536; NEW=1; PF=(--prefill "The current value of {key} is");;
  *) echo "unknown $t"; return 1;; esac
case $t in q38|gm4|muse30) export PYTHONPATH=/path/to/libs_tf520 RIF_DEVMAP=1;; esac
local H=$O/${t}_heads.pt; [ -f $M/config.json ] && [ -f $H ] || { echo "missing files $t"; return 1; }
$P - $M $N <<'PY' || return 1
import json,sys; c=json.load(open(sys.argv[1]+"/config.json")); c=c.get("text_config",c); n=c["num_hidden_layers"]*c["num_attention_heads"]; N=int(sys.argv[2]); print("heads",n); assert n==N or "qwen3_8" in str(c.get("model_type","")).lower() or N==384, (n,N)
PY
# 1. number of inhibited heads: K-Cal, the widest of 16 / 64 / all within the harm bound (CS2 has it for the new four and Qwen3-8B)
KF=$O/CS2_pick_$t.json
if [ ! -f $KF ]; then
  KF=$O/FR_pick_$t.json; CB=$O/KS_cal_${t}_base.json; [ -f $CB ] || { CB=$O/FR_cal_${t}_base.json; $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $CAL --split cal --rm 0 --arms base --out $CB || return 1; }
  local FS=() PREV=() f k d
  for k in 16 64 $N; do d=top$k; [ $k = 16 ] && d=src; [ $k = $N ] && d=all; f=$O/FR_cal_${t}_$k.json
    $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $CAL --split cal --rm 0 --arms "g:$G:80:$d:q" --stop-base $CB --stop-prev "${PREV[@]}" --out $f || return 1
    FS+=("$k=$f"); PREV+=("$f"); grep -q '"stopped": true' $f && break; done
  $P scripts/k_select.py $CB $KF "${FS[@]}" --widest || return 1
fi
K=$($P -c "import json; print(json.load(open('$KF'))['result']['0.05']['K'])"); echo "CHOSEN $t $K"
case $K in 0) echo "FR_DONE $t (RII off)"; return 0;; 16) D=src;; 64) D=top64;; $N) D=all;; *) return 1;; esac; local A="g:$G:80:$D:q"
# 2. the main table
if [ -n "$NEW" ]; then
  $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $X/fcfresh/fcfresh_v2.json --split test2 --arms "base,$A" --out $O/FR_ff_$t.json || return 1
  $P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds 600 601 602 603 604 605 606 607 608 609 "${PF[@]}" --arms "base,$A" --out $O/FR_pi_$t.json || return 1
  $P -u scripts/rii_harm.py --model $M --heads $H --split test --task hotpot --n 1000 --seed 9 --exclude-ids "${EX[@]}" --arms "base,$A" --out $O/FR_hot_$t.json || return 1
else
  # base answers of the paper are reused; a small repeat shows that today's code gives the same ones
  $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $X/fcfresh/fcfresh_v3.json --split test3 --ctx 0 --arms base --out $O/FR_par_ff_$t.json || return 1
  $P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds ${SEEDS%% *} --arms base --out $O/FR_par_pi_$t.json || return 1
  $P -u scripts/fcfresh_run.py --model $M --heads $H --chunk 256 --data $X/fcfresh/fcfresh_v3.json --split test3 --arms "$A" --out $O/FR_ff_$t.json || return 1
  $P -u scripts/pi_run.py --model $M --heads $H --chunk 256 --updates 24 --seeds $SEEDS --arms "$A" --out $O/FR_pi_$t.json || return 1
  $P -u scripts/rii_harm.py --model $M --heads $H --split test --task hotpot --ids-from $HB --arms "$A" --out $O/FR_hot_$t.json || return 1
fi; echo "FR_DONE $t"; }
for t in "$@"; do date; one $t || echo "FAILED $t"; done; echo FR_ALL_DONE
