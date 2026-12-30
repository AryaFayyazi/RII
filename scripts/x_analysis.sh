#!/bin/bash
# PREREGISTRATION X analysis (docs/rii.md), written before any 70B test data. Run on complete files only.
set -e; cd /path/to/repo; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
P=python; O=/path/to/results/rii; UL=g:ci30d4+frz:80:src:q
echo "== X1 FC v3 conflict U' - base"; $P scripts/k_analyze.py --pair $O/X_ff_l70.json::base::$UL --cats conflict
echo "== (sec) static";               $P scripts/k_analyze.py --pair $O/X_ff_l70.json::base::$UL --cats static
echo "== (sec) rm";                   $P scripts/k_analyze.py --pair $O/X_ff_l70.json::base::$UL --cats rm
echo "== (sec) PI 1100-1109";         $P scripts/v_pi_analyze.py --pair $O/X_pi_l70.json::base::$O/X_pi_l70.json::$UL
$P - <<PY
import json
fs=[json.load(open(f"$O/X_hot_l70_{k}.json")) for k in range(4)]; rows=[r for f in fs for r in f["rows"]]
ids=[r["id"] for r in rows]; assert len(ids)==len(set(ids))==1000, (len(ids), len(set(ids)))
fs[0]["rows"]=rows; json.dump(fs[0], open("$O/X_hot_l70.json","w")); print("merged HotpotQA rows:", len(rows))
PY
echo "== X2 HotpotQA U' - base (margin 0.05)"; $P scripts/harm_analyze.py $O/X_hot_l70.json --ref base --vs $UL --margin 0.05
