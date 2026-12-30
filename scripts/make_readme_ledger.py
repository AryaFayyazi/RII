"""Writes the table of all planned tests (docs/audit/primary_tests_holm.csv) into README.md, between the LEDGER markers.
p: one-sided against the criterion, normal approximation to the bootstrap interval (scripts/holm_audit.py). Holm: whether a passing test
survives Holm's step-down over all tests at familywise error 0.05."""
import csv
rows = list(csv.DictReader(open("docs/audit/primary_tests_holm.csv")))
WHAT = {"C": "First version of RII (no gate), Qwen2.5-7B", "R": "First version on official FactConsolidation", "F": "First gated version",
        "G": "Second gated version", "H": "Second gated version on more models", "I": "**RII as in the paper**, Qwen2.5-7B",
        "J": "RII on official MemoryAgentBench", "K": "Variant with a lower cost (W, not adopted)", "L": "Prompting and random-head controls, Qwen3-8B",
        "M": "Gemma-3-12B", "N": "Qwen3-30B-A3B", "O": "Number of updates per key", "Q": "Mechanism, six models",
        "V": "Random positions, instructions, BABILong", "P29C": "Trace applied in all heads, Llama-3.1-8B (not adopted)", "X": "Llama-3.3-70B",
        "B": "Published baselines H2O and DoLa", "Y": "Qwen2.5-72B", "SB": "StateBench", "FP": "Paraphrased updates (FC-Para)", "OK": "OAKS-Novel",
        "T1": "Gemma-3-27B on PI-LLM; HotpotQA with the final method",
        "RV": "Simple rules in the same heads (counting, recency); kinds of updates (FC-Sel)", "S": "gpt-oss-20b and Muse-Glimmer-30B, direct answers",
        "PF": "gpt-oss-20b and Muse-Glimmer-30B on PI-LLM with the first words of the reply given",
        "W": "RII only for the answer, after thinking", "X2": "Paraphrased updates, models added later", "NW": "Newer models with RII unchanged: Qwen3.8-27B, Gemma-4-31B"}
assert {r["prereg"] for r in rows} == set(WHAT), {r["prereg"] for r in rows} ^ set(WHAT)
num = lambda v: "" if v == "" else f"{float(v):+.3f}".replace("-", "−")
def p_(p):
    if p == "": return ""
    p = float(p); return "<0.0001" if p < 1e-4 else f"{p:.4f}" if p < 0.01 else f"{p:.3f}"
passed = [r for r in rows if r["verdict_as_registered"] == "PASS"]; surv = [r for r in passed if r["holm_all"] == "yes"]
assert (len(rows), len(passed), len(surv)) == (126, 101, 94), (len(rows), len(passed), len(surv))
o = [f"{len(rows)} tests in {len(WHAT)} blocks. {len(passed)} passed and {len(rows) - len(passed)} failed. After Holm's correction over all {len(rows)}, "
     f"{len(surv)} of the {len(passed)} passes remain. The seven that do not are "
     "RII against chain-of-thought, the HotpotQA check for Qwen3-8B, the BABILong check on people who did not move, one test of a variant we did not adopt, "
     "the comparison with a broken recency rule on Llama-3.1-8B, the predicted loss on questions about the past, and the check of gpt-oss-20b after full thinking.",
     "", "U is RII as in the paper. P, V and F2 name earlier gated versions, `rii:20` the first version, RT the random-position control.", "",
     "| Block | Test | Estimate | 95% interval | Criterion | Result | p | Holm |", "|---|---|---|---|---|---|---|---|"]
prev = None
for r in rows:
    if r["prereg"] != prev: prev = r["prereg"]; o.append(f"| **{prev}** | *{WHAT[prev]}* | | | | | | |")
    ci = "" if r["lo"] == "" else f"[{num(r['lo'])}, {num(r['hi'])}]"; ok = r["verdict_as_registered"] == "PASS"
    o.append(f"| | {r['test'].replace('|', ' with ')} | {num(r['est'])} | {ci} | > {num(r['bar']).replace('+0.000', '0')} | {'pass' if ok else '**fail**'} | {p_(r['p'])} | "
             f"{('yes' if r['holm_all'] == 'yes' else '**no**') if ok else '–'} |")
t = open("README.md").read(); a, b = "<!-- LEDGER:BEGIN -->", "<!-- LEDGER:END -->"
open("README.md", "w").write(t[:t.index(a) + len(a)] + "\n" + "\n".join(o) + "\n" + t[t.index(b):]); print(len(rows), "tests written to README.md")
