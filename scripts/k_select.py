"""Choose the number of retrieval heads K for a model by conformal risk control (Angelopoulos et al., ICLR 2024).

Data: n exchangeable calibration contexts (scripts/kcal_build.py). For context i and size K,
  harm   L_i(K) = share of its questions about never-updated facts that the base model answers correctly and RII with K heads does not
  gain   G(K)   = accuracy on the updated facts
Harm need not grow with K, so it is replaced by its running maximum Lt_i(K) = max over K' <= K of L_i(K'), with L_i(0) = 0 (RII off).
  Khat = largest K with ( sum_i Lt_i(K) + 1 ) / (n + 1) <= alpha                    (0 if none)
  K*   = the size in {0} and {K <= Khat} with the highest G; ties go to the smaller size
Guarantee: for a new context exchangeable with the calibration contexts, E[ L(K*) ] <= alpha. Reason: Lt is in [0,1] and nondecreasing,
so conformal risk control gives E[ Lt(Khat) ] <= alpha, and L(K*) <= Lt(K*) <= Lt(Khat) holds for every context because K* <= Khat,
however K* was picked. The bound concerns the calibration distribution; on other data harm is measured, not guaranteed.
--widest (round CS): the sizes are numbers of INHIBITED heads; harm counts every calibration question that base answers correctly and RII does not, and the chosen
size is Khat itself, the widest inhibition the bound allows (conformal risk control gives E[ L(Khat) ] <= alpha directly).
Usage: python scripts/k_select.py BASE.json OUT.json K=FILE.json ... [--alpha 0.05] [--widest]"""
import json, sys


def crc(L, alpha):
    """L: {K: [loss of each context]} for K > 0. Returns Khat and the bound (sum Lt + 1)/(n + 1) per K."""
    ks = sorted(L); n = len(L[ks[0]]); run = [0.0] * n; bound = {}; khat = 0
    assert all(len(L[k]) == n for k in ks) and all(0 <= x <= 1 for k in ks for x in L[k])
    for k in ks:
        run = [max(a, b) for a, b in zip(run, L[k])]; bound[k] = (sum(run) + 1) / (n + 1)
        if bound[k] <= alpha: khat = k                      # bounds are nondecreasing in K
    return khat, bound


def choose(L, G, alpha):
    khat, bound = crc(L, alpha); return max([k for k in G if k <= khat], key=lambda k: (round(G[k], 12), -k)), khat, bound


def table(base, files, every=False):
    """Per-context harm and pooled gain from the result files of scripts/fcfresh_run.py (one non-base arm per file). every: harm counts all questions
    (updated ones too) that base answers correctly and the arm does not."""
    rd = lambda f, b: {(r["ctx"], r["i"]): r for r in json.load(open(f))["rows"] if (r["arm"] == "base") == b}
    B = rd(base, True); ctx = sorted({c for c, _ in B}); up = [q for q in B if B[q]["conflict"]]
    L, G = {}, {0: sum(B[q]["ok"] for q in up) / len(up)}
    for k, f in files.items():
        R = rd(f, False); assert set(R) == set(B), (k, len(R), len(B))
        st = {c: [q for q in B if q[0] == c and (every or not B[q]["conflict"])] for c in ctx}
        L[k] = [sum(B[q]["ok"] and not R[q]["ok"] for q in st[c]) / len(st[c]) for c in ctx]; G[k] = sum(R[q]["ok"] for q in up) / len(up)
    return L, G


if __name__ == "__main__":
    av = sys.argv[1:]; base, out = av[0], av[1]; files = {int(x.split("=")[0]): x.split("=", 1)[1] for x in av[2:] if "=" in x}
    bad = [k for k, f in files.items() if json.load(open(f)).get("stopped")]                    # stopped early: the bound is exceeded for this and every larger size
    if bad: print("stopped early:", sorted(bad)); files = {k: f for k, f in files.items() if k < min(bad)}
    if not files:
        print("CHOSEN 0 (every size exceeds the bound)"); json.dump(dict(result={"0.05": dict(K=0, Khat=0)}, stopped=bad), open(out, "w")); raise SystemExit(0)
    L, G = table(base, files, "--widest" in av); res = {}
    assert len(next(iter(L.values()))) == 60 or "--partial" in av, "incomplete calibration set"
    for al in (0.05, 0.10):
        ks, kh, bd = choose(L, G, al); ks = kh if "--widest" in av else ks; res[str(al)] = dict(K=ks, Khat=kh)
        print(f"alpha {al:.2f}: Khat {kh}, chosen K {ks}")
    for k in sorted(G): print(f"K {k:4d}  gain accuracy {G[k]:.3f}" + (f"  harm {sum(L[k]) / len(L[k]):.4f}  bound {bd[k]:.4f}" if k else "  (base)"))
    json.dump(dict(n=len(next(iter(L.values()))), primary_alpha=0.05, result=res, gain=G, harm={k: sum(v) / len(v) for k, v in L.items()}, bound=bd, losses=L), open(out, "w"), indent=1)
