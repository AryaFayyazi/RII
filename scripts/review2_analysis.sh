#!/bin/bash
# Analyses of the second review (PREREGISTRATIONS RW, NS and MC in docs/rii.md): fixed file lists, one command per result.
# Usage: scripts/review2_analysis.sh RESULTS_DIR FCFRESH_V3_JSON rw|ns|mc|tables     (PY: python to use)
set -euo pipefail
R=$1; FC=$2; PY=${PY:-python}; D=$(cd "$(dirname "$0")" && pwd)
case $3 in
rw) A=(); for t in q7 q14 q3 m7 l8; do A+=("$t=$R/RW_$t.json"); done
    $PY "$D/mem_analyze.py" "$R/RW_analysis.json" "${A[@]}"; $PY "$D/rw_check.py" "$FC" "${A[@]}" ;;
ns) A=()      # tag, PI-LLM rows of record, FC-Fresh rows of record
    while read -r t p f; do A+=("$t:$R/$p.json:$R/NS_pi_$t.json:$R/$f.json:$R/NS_ff_$t.json"); done <<'L'
q14 I_pi_q14 I_ff_q14
q72 Y_pi_q72 Y_ff_q72
q3 L_pi_q3fix L_ff_q3
q30 N_pi_q30 N_ff_q30
m7 I_pi_m7 I_ff_m7
gm12 M_pi_gm12 M_ff_gm12
gm27 T1_pi_gm27 N_ff_gm27
muse30 S_pi_muse30 S_ff_muse30
oss20 PF_pi_oss20 S_ff_oss20
q38 NW_pi_q38 NW_ff_q38
gm4 NW_pi_gm4 NW_ff_gm4
L
    $PY "$D/ns_analyze.py" "$R/NS_analysis.json" "${A[@]}" ;;
mc) A=(); for t in q7 q14 q3 m7 l8 gm12; do A+=("$t=$R/MC_$t.json"); done
    $PY "$D/mem_analyze.py" "$R/MC_analysis.json" "${A[@]}" ;;
tables) $PY "$D/make_review_tables.py" "$R/NS_analysis.json" "$R/MC_analysis.json" "$D/../paper" ;;
esac
