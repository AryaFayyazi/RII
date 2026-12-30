#!/bin/bash
# PREREGISTRATION P29-C analysis (docs/rii.md), written before any P29-C data. Run on complete files only.
set -e; cd /path/to/repo
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
P=python; O=/path/to/results/rii
UL=g:ci30d4+frz:80:src:q; X=g:ci30d4+frz:80:all:q
echo "== C1 PI 1000-1019 X - U'";   $P scripts/v_pi_analyze.py --pair $O/P29C_pi_l8.json::$UL::$O/P29C_pi_l8.json::$X
echo "== (sec) PI X - base";        $P scripts/v_pi_analyze.py --pair $O/P29C_pi_l8.json::base::$O/P29C_pi_l8.json::$X
echo "== C2 FC v3 conflict X - base"; $P scripts/k_analyze.py --pair $O/P29C_ff_l8.json::base::$X --cats conflict
echo "== C3 FC v3 static X - base";   $P scripts/k_analyze.py --pair $O/P29C_ff_l8.json::base::$X --cats static
echo "== (sec) FC conflict X - U'";   $P scripts/k_analyze.py --pair $O/P29C_ff_l8.json::$UL::$X --cats conflict
echo "== (sec) FC rm X - base";       $P scripts/k_analyze.py --pair $O/P29C_ff_l8.json::base::$X --cats rm
$P - <<PY
import json
a=json.load(open("$O/P29C_hot_l8_0.json")); b=json.load(open("$O/P29C_hot_l8_1.json"))
ids=[r.get("id") for r in a["rows"]+b["rows"]]; assert len(set(ids))==len(ids)==1000, (len(ids), len(set(ids)))
a["rows"]+=b["rows"]; json.dump(a, open("$O/P29C_hot_l8.json","w")); print("merged HotpotQA rows:", len(a["rows"]))
PY
echo "== C4 HotpotQA X - base (margin 0.05)"; $P scripts/harm_analyze.py $O/P29C_hot_l8.json --ref base --vs $X --margin 0.05
