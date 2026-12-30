"""Why does rewriting fail? (post hoc, after PREREG RW.) For every rewrite of an FC-Fresh context: does it keep the latest / an earlier value of the changed facts asked about,
and does the result hold without the rewrites that hit the token limit? Usage: rw_check.py fcfresh_v3.json TAG=FILE ..."""
import ast, json, os, re, string, sys
import numpy as np
mean = lambda x: x.mean() if len(x) else float('nan')
_t = ast.parse(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fcfresh_run.py")).read()); g = dict(re=re, string=string)
for n in _t.body:
    if isinstance(n, ast.FunctionDef) and n.name == "norm": exec(compile(ast.Module([n], []), "x", "exec"), g)
norm = g["norm"]; C = {c["id"]: c for c in json.load(open(sys.argv[1]))["contexts"]}
for s in sys.argv[2:]:
    t, f = s.split("=", 1); d = json.load(open(f)); W = {c["ctx"]: c for c in d["ctx"] if c["arm"] == "rw"}
    ok = {(r["arm"][:2], r["ctx"], r["i"]): r["ok"] for r in d["rows"]}; st = []; un = {True: [], False: []}; lines = []; dup = []
    for i, c in W.items():
        N = len(C[i]["facts"]); src = {norm(x) for x in C[i]["facts"]}; L = [norm(re.sub(r"^\s*\d+[.:)]?\s*", "", l)) for l in c["rewrite"].splitlines() if l.strip()]
        lines.append((len(L) / N, np.mean([l in src for l in L]), len(set(L)) / max(1, len(L)))); T = {l for l in L}
        for q, x in enumerate(C[i]["qs"]):
            if not x["conflict"]: continue
            full = "\n".join(T)
            a, b = norm(x["gold"]) in full, any(norm(o) in full for o in x["olds"])
            st.append((a, b, ok[("rw", i, q)], bool(c["rw_cut"]), ok[("fb", i, q)], ok[("fg", i, q)]))
    st = np.array(st, bool); a, b, k, cut, fb, fg = st.T
    print(f"{t:4s} lines kept/input {np.mean([x[0] for x in lines]):.2f}, copied unchanged {np.mean([x[1] for x in lines]):.2f}, distinct {np.mean([x[2] for x in lines]):.2f} | rewrite has: latest only {np.mean(a & ~b):.2f} both {np.mean(a & b):.2f}"
          f" old only {np.mean(~a & b):.2f} neither {np.mean(~a & ~b):.2f} | rw ok if latest only {mean(k[a & ~b]):.2f}, both {mean(k[a & b]):.2f} | finished rewrites only: base {fb[~cut].mean():.3f} rii {fg[~cut].mean():.3f} rw {k[~cut].mean():.3f} (n={(~cut).sum()})")
