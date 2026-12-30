#!/bin/bash
# PREREGISTRATION V / V-A analyses, exactly as fixed in docs/rii.md (0873df4, aa23324). CPU only.
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8
cd "$(dirname "$0")/.."
P=python; O=/path/to/results/rii
U=g:ci30d4+frz+csk4:80:src:q; RT=g:ci30d4+frz+csk4+rt0:80:src:q
GRID="g:ci20d4+frz+csk4:40:src:q g:ci20d4+frz+csk4:80:src:q g:ci20d4+frz+csk4:160:src:q g:ci30d4+frz+csk4:40:src:q g:ci30d4+frz+csk4:160:src:q g:ci40d4+frz+csk4:40:src:q g:ci40d4+frz+csk4:80:src:q g:ci40d4+frz+csk4:160:src:q"
ex(){ for f in "$@"; do [ -f "$f" ] || { echo "  (missing $f: skipped)"; return 1; }; done; }
echo "== V-B1 FC v3 test3 conflict, U - RT (Q7+M7), bar lo > 0"
ex $O/V_ff_q7.json $O/V_ff_m7.json && $P scripts/k_analyze.py --pair "$O/V_ff_q7.json::$RT::$U" "$O/V_ff_m7.json::$RT::$U" --cats conflict | tail -n 3
echo "   secondary: RT - base conflict; U - RT static"
ex $O/V_ff_q7.json $O/V_ff_m7.json && { $P scripts/k_analyze.py --pair "$O/V_ff_q7.json::base::$RT" "$O/V_ff_m7.json::base::$RT" --cats conflict | tail -n 1
  $P scripts/k_analyze.py --pair "$O/V_ff_q7.json::$RT::$U" "$O/V_ff_m7.json::$RT::$U" --cats static | tail -n 1; }
echo "== V-B2 PI 900-909, U - RT (Q7+Q14), bar lo > 0"
ex $O/V_pi_q7.json $O/V_pi_q14.json && $P scripts/v_pi_analyze.py --pair "$O/V_pi_q7.json::$RT::$O/V_pi_q7.json::$U" "$O/V_pi_q14.json::$RT::$O/V_pi_q14.json::$U" | tail -n 3
echo "   secondary: RT - base"
ex $O/V_pi_q7.json $O/V_pi_q14.json && $P scripts/v_pi_analyze.py --pair "$O/V_pi_q7.json::base::$O/V_pi_q7.json::$RT" "$O/V_pi_q14.json::base::$O/V_pi_q14.json::$RT" | tail -n 1
C1=(); C2=(); S=()
for m in q7 q14 q3 gm12; do ex $O/V_pi_${m}.json $O/V_pi_${m}_instr.json || continue
  C1+=("$O/V_pi_${m}_instr.json::base::$O/V_pi_${m}.json::$U"); C2+=("$O/V_pi_${m}_instr.json::base::$O/V_pi_${m}_instr.json::$U"); S+=("$O/V_pi_${m}.json::base::$O/V_pi_${m}_instr.json::base"); done
echo "== V-C1 PI U - base|instr (${#C1[@]} of 4 models), bar lo > 0"; [ ${#C1[@]} -gt 0 ] && $P scripts/v_pi_analyze.py --pair "${C1[@]}" | tail -n 5
echo "== V-C2 PI U|instr - base|instr, bar lo > 0"; [ ${#C2[@]} -gt 0 ] && $P scripts/v_pi_analyze.py --pair "${C2[@]}" | tail -n 5
echo "   secondary: base|instr - base"; [ ${#S[@]} -gt 0 ] && $P scripts/v_pi_analyze.py --pair "${S[@]}" | tail -n 5
echo "== V-D grid (Q7): each neighbour - base; bar: >= 6/8 with lo > 0 in EACH task"
if ex $O/V_pi_q7.json $O/V_grid_pi_q7.json $O/V_grid_ff_q7.json; then
  for g in $GRID; do
    a=$($P scripts/v_pi_analyze.py --pair "$O/V_pi_q7.json::base::$O/V_grid_pi_q7.json::$g" | tail -n 1)
    b=$($P scripts/k_analyze.py --pair "$O/V_grid_ff_q7.json::base::$g" --cats conflict | tail -n 1)
    echo "  $g | PI: ${a#*: } | FC: ${b#*= }"; done; fi
echo "== V-A1 BABILong qa1 conflict (strata model x length), bar lo > 0"
A=(); for m in q7 q14 q3 gm12; do [ -f $O/V_bab_${m}_qa1.json ] && A+=("$O/V_bab_${m}_qa1.json::base::$U"); done
[ -f $O/V_bab_q7_qa1_16k.json ] && A+=("$O/V_bab_q7_qa1_16k.json::base::$U")
echo "  (${#A[@]} of 5 strata files present)"
[ ${#A[@]} -gt 0 ] && $P -I scripts/bab_analyze.py --pair "${A[@]}" --subset conflict | tail -n 7
echo "== V-A2 qa1 static, bar lo > -0.05"; [ ${#A[@]} -gt 0 ] && $P -I scripts/bab_analyze.py --pair "${A[@]}" --subset static --bar -0.05 | tail -n 1
echo "== V-A3 qa3 4k, bar lo > -0.05"
B=(); for m in q7 q14 q3 gm12; do [ -f $O/V_bab_${m}_qa3.json ] && B+=("$O/V_bab_${m}_qa3.json::base::$U"); done
[ ${#B[@]} -gt 0 ] && $P -I scripts/bab_analyze.py --pair "${B[@]}" --subset all --bar -0.05 | tail -n 5
