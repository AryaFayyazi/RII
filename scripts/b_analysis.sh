#!/bin/bash
# PREREGISTRATION B analysis (docs/rii.md), written before any B data. Run on complete files only.
set -e; cd /path/to/repo; export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
P=python; O=/path/to/results/rii
declare -A U=([q7]=g:ci30d4+frz+csk4:80:src:q [m7]=g:ci30d4+frz+csk4:80:src:q [l8]=g:ci30d4+frz:80:src:q)
for fam in 0 1; do
  FF=(); PP=(); FB=(); PB=()
  for m in q7 m7 l8; do
    read -r H D < $O/B_sel_$m.txt; B=$([ $fam = 0 ] && echo $H || echo $D); echo "model $m chosen ${B}" >&2
    FF+=("$O/B_ff_$m.json::$B::${U[$m]}"); PP+=("$O/B_pi_$m.json::$B::$O/B_pi_$m.json::${U[$m]}")
    FB+=("$O/B_ff_$m.json::base::$B"); PB+=("$O/B_pi_$m.json::base::$O/B_pi_$m.json::$B")
  done
  N=$([ $fam = 0 ] && echo H2O || echo DoLa); C=$([ $fam = 0 ] && echo "B1/B3" || echo "B2/B4")
  echo "== $C FC v3 conflict U - $N*"; $P scripts/k_analyze.py --pair "${FF[@]}" --cats conflict
  echo "== (sec) FC v3 static U - $N*"; $P scripts/k_analyze.py --pair "${FF[@]}" --cats static
  echo "== $C PI 1200-1219 U - $N*"; $P scripts/v_pi_analyze.py --pair "${PP[@]}"
  echo "== (sec) $N* - base: conflict / static / PI"; $P scripts/k_analyze.py --pair "${FB[@]}" --cats conflict
  $P scripts/k_analyze.py --pair "${FB[@]}" --cats static; $P scripts/v_pi_analyze.py --pair "${PB[@]}"
done
