"""Post hoc, after PREREG MC: a word-order-free score applied to every arm. An answer (first line) also counts if its words are a subset of the words of the
correct value, or contain them all ("cold brew" for "Cold Brew Coffee"). Writes files in the format of mem_run.py for scripts/mem_analyze.py.
Usage: mc_lenient.py OUT_DIR FILE ..."""
import json, os, re, sys
W = lambda s: {w for w in re.sub(r"[^\w ]+", " ", str(s).lower()).split() if w not in {"a", "an", "the", "and", "or", "of", "user", "is"}}
for f in sys.argv[2:]:
    d = json.load(open(f)); n = 0
    for r in d["rows"]:
        p, g = W(r["pred"].split("\n")[0]), W(r["gold"]); ok = bool(r["ok"] or (p and (p <= g or g <= p))); n += ok != bool(r["ok"]); r["ok"] = ok
    json.dump(d, open(os.path.join(sys.argv[1], os.path.basename(f)), "w")); print(os.path.basename(f), "answers added", n, "of", len(d["rows"]))
