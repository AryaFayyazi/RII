#!/bin/bash
# PREREGISTRATION Y analysis (Qwen2.5-72B AWQ) (docs/rii.md), written before any 72B test data. Run on complete files only.
set -e; cd /path/to/repo; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
P=python; O=/path/to/results/rii; UL=g:ci30d4+frz+csk4:80:src:q
echo "== Y1 FC v3 conflict U - base"; $P scripts/k_analyze.py --pair $O/Y_ff_q72.json::base::$UL --cats conflict
echo "== (sec) static";               $P scripts/k_analyze.py --pair $O/Y_ff_q72.json::base::$UL --cats static
echo "== (sec) rm";                   $P scripts/k_analyze.py --pair $O/Y_ff_q72.json::base::$UL --cats rm
echo "== Y2 PI 1300-1319 U - base";         $P scripts/v_pi_analyze.py --pair $O/Y_pi_q72.json::base::$O/Y_pi_q72.json::$UL
$P - <<PY
import json
fs=[json.load(open(f"$O/Y_hot_q72_{k}.json")) for k in range(4)]; rows=[r for f in fs for r in f["rows"]]
ids=[r["id"] for r in rows]; assert len(ids)==len(set(ids))==1000, (len(ids), len(set(ids)))
fs[0]["rows"]=rows; json.dump(fs[0], open("$O/Y_hot_q72.json","w")); print("merged HotpotQA rows:", len(rows))
PY
echo "== Y3 HotpotQA U - base (margin 0.05)"; $P scripts/harm_analyze.py $O/Y_hot_q72.json --ref base --vs $UL --margin 0.05
