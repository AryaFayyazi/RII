#!/bin/bash
# PREREG SB analysis (fixed before any StateBench TEST data). Usage: bash scripts/sb_analysis.sh
cd "$(dirname "$0")/.."; P=${P:-python}; O=${O:-/path/to/results/rii}
U="g:ci30d4+frz+csk4:80:src:q"; UP="g:ci30d4+frz:80:src:q"
PAIRS="$O/SB_q7.json::fbase::f$U $O/SB_q14.json::fbase::f$U $O/SB_q3.json::fbase::f$U $O/SB_m7.json::fbase::f$U $O/SB_l8.json::fbase::f$UP $O/SB_gm12.json::base::$U"
echo "### SB1 aperiodic (primary)"; $P scripts/sb_analyze.py --pair $PAIRS --family aperiodic --bar 0
echo "### SB2 r-trivial (primary, non-inferiority)"; $P scripts/sb_analyze.py --pair $PAIRS --family r-trivial --bar -0.05
echo "### secondary: solvable"; $P scripts/sb_analyze.py --pair $PAIRS --family solvable
echo "### secondary: fidelity on TEST (Qwen2.5-7B aperiodic <=4k), reference implementation U - base"
$P scripts/sb_analyze.py --pair "$O/SB_q7ref.json::base::$U" --family aperiodic
$P - "$O/SB_q7.json" "$O/SB_q7ref.json" "$U" <<'PY'
import json, sys
f = {(r["cfg"], r["example_id"]): r for r in json.load(open(sys.argv[1]))["rows"]}; g = json.load(open(sys.argv[2]))["rows"]; U = sys.argv[3]
both = [(f[(r["cfg"], r["example_id"])], r) for r in g if (r["cfg"], r["example_id"]) in f]
print(f"fidelity n={len(both)}: fbase=base {sum(a['fbase']['pred'] == b['base']['pred'] for a, b in both)}, "
      f"fg=g {sum(a['f' + U]['pred'] == b[U]['pred'] for a, b in both)}")
PY
echo "### secondary: long context (Llama-3.1-8B, cube-painting, tokens_32k)"
for fam in aperiodic r-trivial; do $P scripts/sb_analyze.py --pair "$O/SB_l8_32k.json::fbase::f$UP" --family $fam; done
echo "### secondary: cost fg/fbase per row"
$P - $O <<'PY'
import json, sys
for m in ["q7", "q14", "q3", "m7", "l8", "l8_32k"]:
    rows = json.load(open(f"{sys.argv[1]}/SB_{m}.json"))["rows"]; a = [k for k in rows[0] if k.startswith("fg")][0]
    print(m, f"fg/fbase = {sum(r[a]['sec'] for r in rows) / sum(r['fbase']['sec'] for r in rows):.2f}x  n={len(rows)}")
PY
