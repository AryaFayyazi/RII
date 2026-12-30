> Project log in chronological order. For this public version, notes on job scheduling and other projects and quotes from internal messages were removed. No result, plan or deviation was changed.

# Retrieval-induced inhibition (RII): a training-free fix for proactive interference in LLMs

## Problem
PI-LLM (Wang & Sun 2025, arXiv 2506.08184): stream randomly interleaved `key: value;` updates for 46 keys, then ask
for each key's current value. Accuracy falls log-linearly toward 0 as the number of updates per key grows. The errors are
mostly *old* values. Prompting ("forget previous updates", soft resets, CoT) gives < 10 points. The authors call for
"anti-interference mechanisms or executive control within model architectures". A 2026 study (arXiv 2603.12271) finds
that attention / hidden-state / logit signals do not reliably pick out the newest update, and that a dedicated
update-tracking mechanism is needed. Another (arXiv 2603.00270) lists "recency-aware attention re-weighting" as untested
future work. Prior fixes (found 2026-12-04 ~13:14; corrects an earlier "none tested" note): SleepGate (Xie 2026, arXiv 2603.14517,
sleep-inspired) *trains* a forgetting gate plus a conflict-aware temporal tagger that evicts or compresses stale KV entries.
Guo et al. 2026 (arXiv 2609.38866, CICM benchmark, "stale binding") find QK drift toward old values and redirect
attention toward the current value at inference, adjusted per input. Removing heads that favour old values fixes 38% of
old-value errors (vs 9% for random heads). Snippets only; full texts not read. RII's distinct claim is narrower: no
training, no labels, and no knowledge of where keys or values sit. A single β inhibits whatever the model's own retrieval
heads have already retrieved. The head-ablation control below tests whether that is more than removing those heads.

## Neuroscience
Retrieval-induced forgetting (Anderson, Bjork & Bjork 1994). Reactivating an association suppresses the reactivated
competitor, which is measurable as cortical pattern suppression (Wimber et al. 2015, Nat Neurosci). Updating also works
through "study-phase retrieval": when A–C is learned, A–B is retrieved (Wahlheim & Jacoby 2013). Humans unbind outdated
associations, and LLMs appear not to (PI-LLM).

## Mechanism (std/rif.py), training-free
Induction ("retrieval") heads reactivate the old association. When key X reappears, they attend to what followed X last
time, which is the old value. RII suppresses what the retrieval heads have retrieved:
pass 1 records abar[s, j] = mean attention of the top-k induction heads; I[t, j] = Σ_{s<t} abar[s, j]; pass 2
subtracts β·I[t, j] from attention scores (all heads, or only the retrieval heads). This is causal: query t only uses
retrievals made before t, generated tokens included (online decoding, from P2 on). Induction heads are chosen on repeated
random tokens (scripts/pi_heads.py), never on PI data.

## Controls
* base (the same fp32 attention code with no bias);
* rec: recency bias in every head, scores −= s·(t−j)/1000 (the obvious generic alternative);
* rand: the same trace driven by k random low-induction heads (is the retrieval signal specific?);
* allh: the trace driven by all heads (global coverage / STD-like; is head selectivity needed?).

## Protocol
* Pilot P0 (exploratory; dev streams with seeds 0–4 only): Qwen2.5-7B-Instruct.
  (a) induction heads; (b) base curve over U ∈ {4, 8, 16, 32, 64} with 46 keys; (c) dev grid at U = 24:
  rii β ∈ {1, 3, 10} × dst ∈ {all, src}; rand and allh at the same β grid; rec s ∈ {0.5, 2, 8}.
* Test streams use seeds ≥ 100 and are not generated until a confirmation is preregistered here. Every hyperparameter
  (k, β, dst, recency slope) is chosen on dev only, separately for each arm (each control gets its own best setting).
* A confirmation is preregistered only if dev shows rii(best) − base ≥ 0.15 and rii(best) − max(rec, rand, allh best)
  ≥ 0.10 at U = 24.

## P0 outcome (11:17, dev seeds 0–2)
* Sanity: base with HF sdpa attention ≈ base with our fp32 attention at U=4 and 8 (0.41/0.30/0.02 vs 0.39/0.52/0.00;
  greedy divergence only). The failure belongs to the model. Qwen2.5-7B-Instruct mostly reports each key's FIRST value
  (primacy), as in "LLMs remember first, forget last" (2603.00270).
* Base curve (46 keys): U=4 0.30 (mean of 3), U=8 0.18, U=16 0.01, U=32 0.00, U=64 0.00. Errors are almost all old values.
* U=24 grid, mean of 3 seeds: base 0.007; rii:10:src 0.29 (0.39/0.30/0.17); rii:3 (all heads) 0.24; rii:1 0.13;
  rii:10 (all heads) breaks output (2 of 3 unparseable); rii:1:src 0.00; rii:3:src 0.08; rec best 0.09 (rec:0.5; 0.5/2/8);
  rand (dst=all) 0 at every β; allh 0 at every β tried.
* The gate passes on dev (+0.28 vs base, +0.20 vs the best control). The best β is at the grid edge, and the matched
  random control (dst=src) was missing, so P1 extends the dev grid before any confirmation is fixed.

## P1 outcome (dev seeds 0–4, U=24; frozen trace during decoding)
k=16, dst=src: β=10 0.40 (.39 .30 .17 .52 .59); **β=30 0.57 (.65 .74 .70 .61 .13)**; β=100 breaks output (0.03).
Matched random-head control (dst=src), β 10/30/100: 0.000/0.000/0.004. Recency s=0.1: 0.004; s=0.25: 0.03.
k=32 is unstable (β=10: .63, broken, .35, .54; β≥30 broken). k stays 16.
Error analysis: RII removes primacy errors (first-value reports 88 → 5 across 138 keys at β=10). The remaining errors are
recent-but-not-latest values. Output breakdowns ("trill trill trill", "fruit fruit …") come from a pilot shortcut:
the trace was frozen at the end of the prompt, so the model's own generated answer lines were never inhibited, and the
retrieval heads copied the previous answer line. Fix (11:5x): **online decoding**, i.e. the mechanism exactly as
defined (query t inhibited by Σ_{s<t} abar[s] for every t, generated tokens included). A second unmodified KV cache
supplies abar. It is tested to equal full recomputation. The arm suffix ":frz" reproduces the pilot behaviour.
P2 (dev, online): β ∈ {10, 20, 30, 50} vs matched controls, before the confirmation is fixed.

## P2 outcome (13:11, dev seeds 0–4, U=24, online decoding, k=16)
rii:β:src for β = 10/20/30/50: **0.452 / 0.478 / 0.417 / 0.113** (β=20 per seed .39 .61 .43 .48 .48; β≥30 breaks some
streams). Matched random-head control rand:β:src for β = 10/30/100: 0.009 / 0.009 / 0.000. allh:1 0.122, allh:3 0.000.
rec:0.5 0.165 (5 seeds; rec 0.1/0.25/2/8 lower on dev). Base 0.004.
Answer positions (share of the 46 keys): base first 0.59, old 0.33, latest 0.00. rii:20:src first 0.01, latest 0.48,
recent-but-not-latest (−5..−2) 0.27, miss 0.11, other 0.09.
Dev paired bootstrap (n=5 streams; descriptive only, dev was used to pick β): rii:20:src − base +0.474 [+0.43, +0.54];
− rec:0.5 +0.31 [+0.21, +0.40]; − allh:1 +0.36 [+0.20, +0.50]; − rand:30:src +0.47 [+0.41, +0.54]; − rii:10:src +0.03
[−0.12, +0.18]. Dev gate passes (≥ 0.15 vs base, ≥ 0.10 vs the best control).

## Confirmation preregistration (written 2026-12-04 ~13:15, before any test stream has been run through a model)
Fixed from dev only: k = 16 top induction heads (repeated random tokens, scripts/pi_heads.py); dst = src; online
decoding; **β\* = 20** (argmax of the dev mean, also the best worst seed). β = 10 is carried as a prespecified
secondary arm (tied on dev, fewer breakdowns). Controls at their best dev setting: rec:0.5, allh:1, and the matched
random-head control rand:20:src (same k, β, dst as the mechanism). Greedy decoding, max_new = 24·46+128, bf16 weights,
fp32 attention for every arm (base = the same code with no bias). Scoring is std/pidata.score, unchanged.

**C1 (primary): Qwen2.5-7B-Instruct, 46 keys, U = 24, test seeds 100–119 (n = 20 streams).**
Arms: base, rii:20:src, rii:10:src, rand:20:src, rec:0.5, allh:1. Paired bootstrap over streams (10,000 resamples,
95% percentile CI; scripts/rii_analyze.py).
* H1: rii:20:src − base ≥ +0.15 with the CI lower bound > 0.
* H2: rii:20:src − c has CI lower bound > 0 for every control c ∈ {rand:20:src, rec:0.5, allh:1}.
The claim "RII fixes proactive interference better than generic alternatives" is confirmed only if H1 and H2 both hold.
**C2 (secondary): U-curve.** U ∈ {8, 16, 48}, seeds 100–109; arms base, rii:20:src, rii:10:src. Reported as is; the
expectation is that the gain grows with U.
**C3 (secondary, no-interference harm).** U ∈ {1, 2}, seeds 100–109, same arms. With U = 1 there are no competing
values. Harm if rii:20:src − base has CI upper bound < −0.05.
**C4 (harm on ordinary tasks; the mechanism is active on every prompt).** rii:20:src vs base, scripts/rii_harm.py:
GSM8K 200 (seed-0 sample of test), MMLU 500 (0-shot letter logits), HotpotQA distractor 200 (EM, F1). Non-inferior if
the paired CI lower bound of (rii − base) > −0.03. Every result is reported either way.
**C5 (generalization): Llama-3.1-8B-Instruct.** Its own top-16 induction heads (repeated random tokens). β = 20 and
β = 10 transferred **without any tuning on Llama**. U = 24, seeds 100–119; arms base, rii:20:src, rii:10:src,
rand:20:src, rec:0.5. The same H1/H2 tests are reported as a secondary result.
No arm, β or metric is added or dropped after test outputs are seen. Any later exploration is labelled exploratory.

### Amendment A1 (2026-12-04 13:16 PST, before any C1 test output was viewed; C1 tasks were running)
Added control **abl**: zero the output of the same top-16 induction heads (no inhibition, no hyperparameter). Motivation:
Guo et al. 2026 report that head removal fixes some old-value errors. If abl ≈ rii, the retrieval-induced-inhibition
account is not needed. Runs: dev seeds 0–4 (descriptive), C1 seeds 100–119 (out file c1c_q7.json), and C5 Llama.
**H2b**: rii:20:src − abl has CI lower bound > 0. H1 and H2 are reported exactly as preregistered above, with H2b next
to them. Code: REG["abl"] in std/rif.py, tested to equal zeroing that head's o_proj input slice (tests/test_rif.py).

## Realistic update benchmarks: preregistration R (2026-12-04 13:37 PST, before any GPU run on these data)
Data: MemoryAgentBench Conflict_Resolution (FactConsolidation; Hu et al. 2025, arXiv 2507.05257; HF ai-hyz/MemoryAgentBench)
and LongMemEval knowledge-update (Wu et al. 2025; HF xiaowu0162/longmemeval-cleaned, oracle split, 78 questions).
FactConsolidation: a numbered fact list (MQuAKE-style) in which later counterfactual facts override earlier ones, with
100 questions per context. In single-hop (sh), 79/100 questions concern an updated fact ("conflict") and 21 a static one.
Prompts and scoring follow the official code (scripts/upd_run.py; scripts/lme_run.py; lme_judge.py). Deviations:
* chunking uses the model tokenizer, not tiktoken;
* fixed timestamp;
* FC max_new 16 (official 10);
* LongMemEval judge is local Qwen2.5-14B-Instruct with the official KU template (official judge: GPT-4o).
Nothing is tuned on these data. RII settings come from PI-LLM dev unchanged: k=16, dst=src, online, β=20 primary and
β=10 secondary. Shared-prefix decoding (std/rif.py Prefix) is tested equal to full decoding.
Arms: base, rii:20:src, rii:10:src, abl, rand:20:src, rec:0.5, allh:1, and SleepGate's training-free baselines as
sliding window with 4 sink tokens (StreamingLLM-style masking, original positions), win:1024 and win:4096. Every W is
reported, and the comparison uses the best W picked on these test data (favours the baseline).
LongMemEval runs base, rii:20:src, rii:10:src, abl, rec:0.5, win:2048 (cost).
* **R1 (primary): FC sh_6k + sh_32k, Qwen2.5-7B-Instruct, conflict questions (n = 158).** rii:20:src − base has paired
  bootstrap CI lower bound > 0. Static questions (n = 42): reported, harm if the CI upper bound < −0.05.
* R2: the same contrast against each control (abl, rand, rec, allh, best win). Reported as is.
* R3: FC mh_6k + mh_32k (multi-hop), all 200 questions: rii:20:src − base. Secondary.
* R4: LongMemEval KU (n = 78): rii:20:src − base, judged. Secondary.
* R5: Llama-3.1-8B-Instruct on FC sh_6k + sh_32k, base vs rii:20:src vs rii:10:src. Secondary.
64k/262k are out of scope: the T×T trace does not fit a 48 GB A6000.

## Exploratory (dev seeds 0–4 only): where the remaining errors come from (14:58)
scripts/rii_diag.py teacher-forces the rii:20:src dev answers. It measures the inhibition on each value's first token at
the point where the model writes that key's value, split by where the retrieval happened:

| value | updates | question | own answer | total |
|---|---|---|---|---|
| latest | 0.025 | 0.003 | 0.137 | 0.165 |
| previous | 0.062 | 0.003 | 0.110 | 0.176 |
| first | 2.38 | 0.025 | 0.057 | 2.46 |

Wrong keys: I(latest) 0.244, of which 0.219 is from the answer. Correct keys: 0.097 (0.067). The update stream works as
intended (the first value is inhibited about 100× more than the latest), and the question is not the cause. In the
answer, however, the retrieval heads fetch the latest value and RII then suppresses that very target.
Retrieval-induced forgetting suppresses competitors, not the retrieved item. Reconsolidation work shows a reactivated
memory is destabilised only by a prediction error. Candidate fix: **prediction-error gating**, where the retrieval of
token j at s inhibits j only if x_{s+1} ≠ x_j (std/rif.py generate_pe; exact vs recomputation). Dev grid P3:
pe:{10,20,30,50}:src. If it helps on dev, it gets its own preregistered confirmation on fresh streams (seeds 200–219).

## C1 RESULT (confirmation, preregistered cf641f1; test seeds 100–119; analysed 15:14)
Mean acc: base 0.011, **rii:20:src 0.314**, rii:10:src 0.312, rand:20:src 0.024, rec:0.5 0.084, allh:1 0.068.
* H1: rii:20:src − base = **+0.303 [+0.212, +0.395]** (16 wins, 4 ties, 0 losses). ≥ 0.15 and CI > 0: **PASS**.
* H2: − rand:20:src +0.290 [+0.198, +0.383]; − rec:0.5 +0.230 [+0.133, +0.323]; − allh:1 +0.246 [+0.126, +0.351].
  All CI > 0: **PASS**.
* H2b (abl) is pending (c1c).
Shrinkage from dev (0.478 → 0.314). Four of 20 streams break down under rii:20 (miss ≈ 1.0, e.g. one compact answer
sentence or repetition), against 3 under rii:10. Answer positions: base first 0.42, old 0.51; rii first 0.02, latest
0.31, recent(−5..−2) 0.22.
Post hoc, not preregistered (scripts/pi_rescore.py, lenient "key is value" parser for all arms): rii:20 0.339 vs base
0.010, +0.329 [+0.242, +0.414]. Conclusions unchanged.
**P3 result (dev, 15:54): prediction-error gating does not help.** pe:β:src for β = 10/20/30/50: 0.391 / 0.370 / 0.309 /
0.113, against rii:20:src 0.478 (pe:20 − rii:20 = −0.11 [−0.19, −0.03]). Recent-value errors are unchanged (0.30), so the
PE-gated variant is dropped. Next is a direct causal test of the diagnostic, online="split": answer-time retrievals
inhibit only generated text, and prompt positions keep the prompt-time trace. Dev grid P4: rii:{10,20,30}:src:split.

## H2b result (amendment A1; test seeds 100–119)
abl, zeroing the top-16 induction heads, gives 0.000 with miss 1.00 on every stream (dev too). The model stops
producing the answer format at all. rii:20:src − abl = +0.314 [+0.223, +0.403]: **PASS formally, but the control is
degenerate.** These heads are essential, and RII redirects rather than removes them. The comparison does not rule out
that a gentler head intervention (e.g. Guo et al.'s calibrated routing) could match RII.

## R1 partial: FactConsolidation sh_6k (Qwen2.5-7B; 79 conflict / 21 static questions)
base 0.418 / 1.000; rii:20:src 0.519 / 0.667; rii:10:src 0.557 / 0.810; abl 0.354 / 0.667; rand:20:src 0.253 / 0.905;
rec:0.5 0.443 / 0.714; allh:1 0.367 / 0.905; win:1024 0.241 / 0.333; win:4096 **0.671** / 0.429.
RII helps on updated facts but harms static facts: induction heads also "retrieve" legitimately repeated entities, and
RII inhibits them. The sliding window is the strongest arm on conflict questions at 6k but collapses on static ones.
The preregistered R1 test pools sh_6k and sh_32k, so the verdict waits for sh_32k.

## P4 result (dev seeds 0–4, 16:58): split-online does not change accuracy
rii:20:src:split 0.487, rii:20:src 0.478 (+0.009 [−0.26, +0.21]); rii:10:src:split 0.396; rii:30:src:split 0.504.
Recent-value errors are unchanged (0.23 vs 0.27). Stopping answer-time retrievals from inhibiting the prompt has no
effect, so the diagnostic's correlation (wrong keys carry more answer-time inhibition on the latest value) is **not
causal**. The remaining recent-value errors come from elsewhere. The diagnostic also shows the trace separates the first
value strongly (I ≈ 2.4) but the last few values only weakly (latest 0.165 vs previous 0.176). RII mainly removes
primacy, and the recency neighbourhood stays unresolved.

## R1 RESULT (preregistration R; FC sh_6k + sh_32k, Qwen2.5-7B-Instruct; analysed 17:05) — **FAIL**
sh_32k: base 0.354 / 0.810 (conflict / static); rii:20:src 0.354 / 0.429; rii:10:src 0.329 / 0.524; abl 0.215 / 0.333;
rand:20:src 0.291 / 0.714; rec:0.5 0.152 / 0.286; allh:1 0.177 / 0.476; win:1024 0.051 / 0.143; win:4096 in log.
Pooled conflict (n = 158), arm − base: **rii:20:src +0.051 [−0.025, +0.127]**; rii:10:src +0.057 [−0.013, +0.127];
win:4096 +0.089 [+0.000, +0.177]; abl −0.101; rand −0.114; rec −0.089; allh −0.114; win:1024 −0.241.
Static (n = 42): **rii:20:src −0.357 [−0.524, −0.190] = harm** (prereg: CI upper < −0.05); rii:10:src −0.238.
R2 (conflict, rii:20:src − control): abl +0.152, allh +0.165, rand +0.165, rec +0.139 (all CI > 0); win:4096 −0.038
[−0.120, +0.044]. RII beats the head and trace controls but not the sliding window, and does not beat base.
**Plain RII does not transfer to FactConsolidation.** It fails on two counts:
1. **No significant gain on updated facts.** It helps at 6k (+0.10) and does nothing at 32k (0.00).
2. **Large harm on static facts.**
Failure pattern: base-correct static items that RII gets wrong are answered with an entity from a *later fact that
mentions the same subject in a different relation*. For example, "96. Meredith Grey was performed by Ellen Pompeo." is
followed by "414. Derek Shepherd is married to Meredith Grey.", and "Who performed Meredith Grey?" becomes
"Derek Shepherd". The same happens for Joan Didion, Church of Scotland and Japan. The later mention re-retrieves the
old fact, and RII inhibits it although nothing replaced it. Human retrieval-induced forgetting is cue-specific
(Anderson & Spellman 1995): only competitors for the same cue are suppressed. Reconsolidation additionally requires a
prediction error (Sevenster et al. 2013). Plain RII has neither property.

## Exploratory, dev only (18:00–21:30): prediction gating, FC-fresh, cue gating
**FC-fresh** (std/fcfresh.py, scripts/fcfresh_build.py): 28 new FactConsolidation-style contexts built from MAB's own
sh_262k fact pool (the pool contains every fact of the smaller contexts).
* Facts and questions use MQuAKE templates. The generator reproduces 392/400 official sh questions with their gold.
* Each context matches sh_6k: 161 two-fact conflict slots plus 133 statics (455 facts), random order with old → new
  kept, and 79 conflict / 21 static questions. Conflict slots are disjoint across contexts.
* No slot asked in any official FC question is used.
* Split fixed before any model run: contexts 0–7 dev, 8–27 test.
* Later addition (21:20, contexts and questions unchanged): `qs_rm` holds every static slot whose subject reappears
  in a later fact, the case that broke on official FC.

**P5 prediction-gated RII (std/rif.py GPrefix, exact test).** gpred:β = p_model(x_j | s) · 1[x_{s+1} ≠ x_j] · abar.
* PI dev (seeds 0–4): ≈ 0 at every β (0.004 / 0.000 / 0.009 / 0.000 for β = 50 / 100 / 200 / 400). In random
  key-value streams the model never predicts the old value, so the gate removes all inhibition.
* Consistency check: gpe:20 = 0.378, against 0.370 for the P3 pe:20 run (a different code path).
* FC-fresh dev (632 conflict / 168 static questions):

  | arm | conflict | static |
  |---|---|---|
  | base | 0.313 | 1.000 |
  | rii:20 | 0.502 | 0.970 |
  | rii:10 | 0.554 | 1.000 |
  | gpe:20 | 0.491 | 0.976 |
  | gpred:50–400 | 0.39–0.43 | ≥ 0.988 |
  | win:4096 | 0.581 | 0.714 |

**Prediction gating is dropped.** On FC-fresh dev, plain RII helps on updated facts (+0.24 for rii:10) without static
harm, because FC-fresh rarely re-mentions a static subject. Stratified: re-mentioned statics drop to 0.82 (n = 11),
others stay at 0.98 (n = 156). On official sh_6k, 6/9 re-mentioned statics break vs 1/17 others.
**Cue gate (cueM).** A retrieval of j at s counts only if x_{s−k} = x_{j−1−k} for k < M, i.e. the retrieved item
followed the same cue. Token statistics on dev (tokenizer only, no model):

| retrieval | cue-match length |
|---|---|
| PI, same key | ≥ 3 (730×3, 298×4) |
| PI, other keys | ≤ 2 (99.3% = 1) |
| FC, same slot | ≥ 5 |
| FC, same subject, different relation | 1 |

M = 3 therefore isolates same-cue competition in both. This is cue-specific retrieval-induced forgetting (Anderson &
Spellman 1995): only items that compete for the same cue are suppressed. Dev grid P6 follows.

## C5 RESULT (Llama-3.1-8B-Instruct, preregistered secondary; test seeds 100–119; analysed 21:50) — **FAIL**
Strict scorer: base 0.007, rii:20:src 0.000, rii:10:src 0.000, rand 0.000, rec 0.000, abl (A1) **0.108**.
rii:20 − base −0.007 [−0.017, 0.000]; rii:20 − abl −0.108 [−0.162, −0.055]. Under RII, Llama does not use the requested
"The current value of X is V." sentence but writes "* key: value" lists (miss = 1.00).
Post hoc (lenient parser, scripts/pi_rescore.py): base 0.007, rii:20 0.036, rii:10 0.035, rand 0.000, rec 0.024,
**abl 0.179**. rii:20 − base +0.029 [+0.005, +0.055]; rii:20 − abl −0.143 [−0.199, −0.088].
With heads and β transferred from Qwen untuned, **RII does not generalise to Llama**. Zeroing Llama's top-16 induction
heads, the Guo et al.-style removal, works better than inhibiting through them. Llama's top heads include four
layer-2 heads (2,20–23), probably previous-token or duplicate heads rather than retrieval heads, and the head score may
not transfer. Any Llama-specific head selection or β would be new exploration on Llama dev seeds 0–4, followed by a new
confirmation.

### Exploratory dev P6 (cue-gated RII) and sink diagnostic — 2026-12-04 (dev only; no test data)
P6 PI dev (Qwen, seeds 0-4, acc on the latest value): rii:20:src 0.478 | g:cue3:20 0.070 | g:cue3:40 0.083 | g:cue3:80 0.161 |
g:cue2:20 0.057 | g:cue4:20 0.000. The cue gate wipes out the PI effect (rii:20 − every cue arm: 5/5 seed wins, CI excludes 0).
P6 FC-fresh dev (Qwen, ctx 0-7; conflict / static / re-mentioned static, n=632/168/30):
base 0.313/1.000/0.967 | rii:10 0.554/1.000/0.800 | rii:20 0.502/0.970/0.667 | win:4096 0.581/0.714/0.433 |
g:cue3:20 0.570/1.000/0.933 | g:cue3:40 0.555/0.994/0.900 | g:cue2:20 0.581/1.000/0.900 | g:cue4:20 0.546/1.000/0.933 | g:cue3:80 0.530/0.982/0.900.
So the cue gate protects re-mentioned statics on FC-fresh but removes the gain on PI.

Sink diagnostic (scripts/rii_sinkdiag.py, PI dev seed 0): the RII trace mass of the top-16 induction heads sits mostly on the
attention sink. Qwen: 46% on position 2 ('\n', Ifin = 2901 of 6312); β·I at the sink = 58,025 at β=20 (median non-sink I = 0.32).
Llama: 64% on BOS (Ifin = 4017); β·I = 80,343. So plain RII fully masks the sink in the 16 dst heads on both models.
This is a confound for every RII result so far: part (or all) of the effect could be "remove the attention sink from the
induction heads" rather than inhibition of previously retrieved values. Consistent with this, gates that zero the sink's trace
(cue: the sink never cue-matches; pred: p(sink token) ≈ 0) lose the PI effect, while gpe (keeps the sink) does not.
On Llama, masking the sink in those heads destroys generation (R5: regurgitated prompt text).
Tests queued (P8, Qwen dev): onlysink4 (only positions 0-3 inhibited) and nosink4 (positions 0-3 excluded); P7 Llama nosink4.

## C4 RESULT (preregistered harm on ordinary tasks; Qwen; test samples) — **FAIL**
rii:20:src vs base: GSM8K-200 0.810 vs 0.915 (−0.105); HotpotQA-200 EM 0.410 vs 0.470 (−0.060; F1 0.559 vs 0.642);
MMLU-500 0.666 vs 0.702 (−0.036). Non-inferiority margin −0.03: fails on all three (point estimates already below the margin).
Always-on plain RII harms ordinary tasks. These C4 samples are now spent; harm fixes are explored on dev samples only
(GSM8K train, HotpotQA train, MMLU validation; scripts/rii_harm.py --split dev).

### Exploratory dev P8 (Qwen): sink control — the gain is NOT a sink artifact
PI dev seeds 0-4 (strict scorer): onlysink4 rii:20 (only positions 0-3 inhibited) = 0.000 on every seed (old 0.91).
nosink4 (positions 0-3 never inhibited): rii:20 0.252 (seeds 0.217/0.196/0.217/0.109/0.522), rii:40 0.248, rii:10 0.130.
With the sink inhibited: rii:20 0.478. So sink masking alone does nothing, value inhibition alone gives about half the gain,
and the two together act super-additively on PI (one reading: once old values are inhibited, the head falls back to the sink, a null
retrieval; when the sink is also gone, mass goes to the uninhibited latest value).
FC-fresh dev (conflict/static/re-mention, n=632/168/30): onlysink4 rii:10 0.296/1.000/0.933 (= base 0.313/1.000/0.967);
nosink4 rii:10 0.562/0.982/0.867; nosink4 rii:20 0.492/0.940/0.800 (vs rii:10 with sink 0.554/1.000/0.800).
The sink plays no role on FC-fresh.

### Exploratory dev P7 (Llama-3.1-8B): excluding sinks rescues RII
Strict scorer (dev seeds 0-4): base 0.026, abl 0.026, rii:20 0.000 (collapse: "the keys of the keys of ..."), nosink4 rii:20 0.104,
nosink4 rii:10 0.091, nosink4 g:cue3:20 0.091. Llama often answers "key: value", which the strict scorer counts as missing, so the
POST-HOC lenient scorer (scripts/pi_rescore.py) is also reported: base 0.026, abl 0.026, rii:20 0.013, **nosink4 rii:20 0.200**
(− base +0.174 [+0.070, +0.265]; − rii:20 +0.187 [+0.122, +0.243]), nosink4 rii:10 0.091, nosink4 g:cue3:20 0.091.
The C5 failure on Llama was caused by RII masking the BOS sink in the induction heads.

## C2 / C3 RESULTS (preregistered secondary; Qwen; test seeds 100–109; reported as is)
Accuracy (latest value), base / rii:20:src / rii:10:src, paired bootstrap over 10 streams:
| U | base | rii:20 | rii:10 | rii:20 − base | rii:10 − base |
|---|---|---|---|---|---|
| 1 | 0.996 | 0.848 | 0.957 | −0.148 [−0.187, −0.113] | −0.039 [−0.059, −0.024] |
| 2 | 0.750 | 0.733 | 0.909 | −0.017 [−0.172, +0.148] | +0.159 [−0.017, +0.350] |
| 8 | 0.207 | 0.507 | 0.517 | +0.300 [+0.143, +0.450] | +0.311 [+0.150, +0.476] |
| 16 | 0.041 | 0.483 | 0.374 | +0.441 [+0.278, +0.563] | +0.333 [+0.211, +0.450] |
| 24 (C1, seeds 100–119) | 0.011 | 0.314 | 0.312 | +0.303 [+0.212, +0.395] | |
| 48 | 0.002 | 0.387 | 0.335 | +0.385 [+0.302, +0.454] | +0.333 [+0.217, +0.443] |
C2: the gain is positive with CI > 0 at every U ≥ 8 for both β. In absolute terms it grows from U=8 to U=16 and then stays flat, while base
falls to 0. C3 (harm when there is no interference; harm = CI upper bound < −0.05): **rii:20 harms at U=1** (−0.148);
rii:10 does not meet the harm criterion at U=1 (−0.039, upper bound −0.024: a small but significant loss); there is no harm at U=2.

### Exploratory dev P9 (Qwen): harm on ordinary tasks, DEV samples (HotpotQA distractor train n=100, GSM8K train n=60)
| arm | HotpotQA EM (F1) | GSM8K |
|---|---|---|
| base | 0.61 (0.736) | 0.900 |
| rii:20:src | 0.47 (0.590) | 0.783 |
| rii:10:src | 0.52 (0.645) | 0.867 |
| g:pe:20:src | 0.48 (0.598) | 0.817 |
| g:cue3:20:src | **0.61 (0.717)** | **0.900** |
| nosink4 rii:20:src | 0.55 (0.661) | 0.867 |
| nosink4 rii:10:src | 0.57 (0.674) | 0.917 |
Only the cue gate shows no harm. Excluding sinks reduces harm without removing it. The pe gate does not reduce harm.

### Exploratory dev P10: pe gate + nosink4
Qwen PI dev: nosink4 g:pe:20 0.230, g:pe:40 0.235 (nosink4 rii:20 0.252). Llama PI dev (lenient, post-hoc): base 0.026,
nosink4 rii:20 0.200, rii:40 0.200, g:pe:20 0.143, g:pe:40 0.226, g:cue3:20 0.091.
FC-fresh dev (conflict/static/re-mention): nosink4 g:pe:20 0.475/0.935/0.833, nosink4 g:pe:40 0.437/0.935/0.833, g:pe:10 (sink kept) 0.529/1.000/0.833.
The pe gate is dominated: it is no better on PI and worse on FC-fresh and on harm. Dropped.

**Dev summary of candidates (Qwen unless noted):**
| variant | PI dev | Llama PI dev (lenient) | FC-fresh conflict/static/rm | Hotpot | GSM8K |
|---|---|---|---|---|---|
| base | 0.004 | 0.026 | 0.313/1.000/0.967 | 0.61 | 0.900 |
| rii:20 | 0.478 | 0.013 (collapse) | 0.502/0.970/0.667 | 0.47 | 0.783 |
| rii:10 | ≈0.31 (test) | – | 0.554/1.000/0.800 | 0.52 | 0.867 |
| nosink4 rii:20 | 0.252 | 0.200 | 0.492/0.940/0.800 | 0.55 | 0.867 |
| nosink4 rii:10 | 0.130 | 0.091 | 0.562/0.982/0.867 | 0.57 | 0.917 |
| g:cue3:20 | 0.070 | 0.091 | 0.570/1.000/0.933 | 0.61 | 0.900 |
No single variant is good on all columns. The cue gate wins on the realistic tasks and on harm; plain RII wins on synthetic PI.
Open question (trace diagnostic queued): which part of the trace does the PI gain depend on that the cue gate removes?

### Exploratory: trace decomposition (scripts/rii_tracediag.py) — CPU PREVIEW on Qwen2.5-1.5B (own top-16 induction heads), PI dev seed 0, nosink4
Mean trace per target token (':' + value tokens of each update; stale = not the key's latest update): stale 0.545, latest 0.052.
By query region: almost all of it comes from stream rows (question rows ≈ 0.003 for both). Stream rows by cue level (stale − latest):
cue0 +0.267, cue1 +0.038, cue2 +0.069, cue3+ +0.120, so the cue3 gate keeps only about 25% of the discriminative trace. By role of the query s and
whether s belongs to an update of the same key as j: most of the difference is same-key retrieval (s = key +0.118, s = colon +0.127,
s = value +0.078+0.012), i.e. when a key is presented again, its tokens retrieve the key's earlier updates (the RIF event: the cue
re-presented retrieves the old target). Cue-window gates cwMdD (j within D tokens after an earlier occurrence of the M-gram ending at
s) keep: cw2d1 +0.189, cw2d2 +0.235, cw2d4 +0.253, cw2d8 +0.256, cw3d1 +0.120, cw3d2 +0.153, cw3d4 +0.164, cw3d8 +0.166, with
latest-value trace ≤ 0.003 (selectivity ≈ 180:1 vs ≈ 10:1 for the ungated trace). Same diagnostic on the 7B models queued.
Implemented as gate part cwMdD in std/rif.py (tests: brute-force definition, cwMd1 == cueM, exact GPrefix decoding).
P11 dev grid (PI, FC-fresh, HotpotQA dev) queued.

## R3 / R4 RESULTS (preregistration R, secondary; Qwen; reported as is)
**R3, FC multi-hop mh_6k + mh_32k (n = 200), floor effect:** base 0.050, rii:20 0.065, rii:10 0.065, abl 0.030, rand 0.035,
rec 0.060, allh 0.030, win:1024 0.040, win:4096 0.095. rii:20 − base +0.015 [−0.015, +0.050] (null). win:4096 − base
+0.045 [+0.010, +0.085]. The 7B model barely solves multi-hop at all, so this test has little power.
**R4, LongMemEval KU (oracle, n = 78, local Qwen2.5-14B judge):** base 0.718, rii:20 0.756, rii:10 0.744, abl 0.603,
rec:0.5 0.744, win:2048 0.423. rii:20 − base +0.038 [−0.051, +0.128] (9 wins / 6 losses): **null**.
rii:20 − abl +0.154 [+0.051, +0.256]; rii:20 − win:2048 +0.333 [+0.205, +0.462]; rii:20 − rec:0.5 +0.013 [−0.103, +0.115].
RII does no harm on LME and beats head removal and the sliding window by a wide margin, but its gain over base is not significant.

### Novelty re-check (2026-12-05)
I searched for prior work on RIF-style cue-dependent attention inhibition and found none. Related work to cite and compare against:
* "Mitigating Proactive and Retroactive Interference in LLMs: A Training-Free Framework…" (Springer, doi 10.1007/978-981-95-9507-5_12):
  chunking with timestamps, query-aware temporal-semantic weighting and meta-semantic labels (prompt/pipeline level, not attention
  inhibition); introduces IRBench, a possible extra benchmark.
* "LLMs Remember First, Forget Last" (arXiv 2603.00270): PI dominates across 39 models; proposes recency-aware attention re-weighting as
  untested future work. This corresponds to our rec:0.5 control, which RII beats on PI (C1 H2).
* 2506.08184 (PI-LLM) reports that prompt-based forgetting fails and states that the field lacks an automatic interference-gating mechanism.

### Selection rule S (fixed 2026-12-05, BEFORE any P11 output exists; dev data only)
The final variant for the next confirmation is chosen among every dev-tested variant (plain/nosink RII, cue gates, cue-window gates)
by this rule:
1. Harm constraints (Qwen dev): HotpotQA-dev EM drop vs base ≤ 0.03; FC-fresh-dev static drop ≤ 0.03 (n=168);
   FC-fresh-dev re-mentioned-static drop ≤ 0.10 (n=30).
2. Among the variants that satisfy all constraints, maximise score = (PI-dev acc − base) + (FC-fresh-dev conflict acc − base), both Qwen.
   Ties (|Δscore| < 0.02): prefer the smaller β, then the simpler gate.
3. The chosen variant is then checked once on GSM8K-dev (n=60): if it drops > 0.05 vs base 0.900, take the next variant in the ranking.
4. Llama is not used for selection (it is the generalization test).
Under the dev data so far, only g:cue3:20 meets constraint 1 (nosink4 rii:10 Hotpot −0.04; nosink4 rii:20 −0.06; plain rii −0.09/−0.14).

### Trace decomposition on the 7B models (PI dev seeds 0-2, nosink4; scripts/rii_tracediag.py)
Confirms the 1.5B preview. Mean trace per target token, stale − latest:
| | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| total (stale / latest) | 0.505 / 0.032 (+0.473) | 0.377 / 0.041 (+0.336) |
| question rows | ≈ +0.001 | ≈ −0.001 |
| stream cue0 / cue1 / cue2 / cue3+ | +0.245 / +0.025 / +0.071 / +0.131 | +0.144 / +0.022 / +0.051 / +0.121 |
| same-key s = key / colon / value | +0.134 / +0.120 / +0.079 | +0.091 / +0.104 / +0.042 |
| cw2d1 / cw2d4 / cw2d8 | +0.202 / +0.260 / +0.262 | +0.171 / +0.203 / +0.204 |
| cw3d1 (=cue3) / cw3d4 / cw3d8 | +0.131 / +0.160 / +0.161 | +0.121 / +0.138 / +0.139 |
Latest-value trace kept by any cw gate ≤ 0.004. About 70% of the discriminative trace is same-key retrieval during the stream (the key's
re-presentation retrieves its earlier updates); essentially none comes from the question. Old cue3 keeps 28% (Qwen) / 36% (Llama) of it;
cw2d4 keeps 55% / 60%.

### Exploratory dev P11 / P12 (2026-12-06): cue-window gates cwMdD (Qwen dev; Llama dev = generalization only)
PI dev (Qwen, U=24, seeds 0-4, strict scorer; base 0.004; plain rii:20 0.478):
| arm | seeds 0..4 | mean |
|---|---|---|
| g:cw2d4:20 | 0.04 0.11 0.02 0.00 0.52 | 0.139 |
| g:cw2d4:40 | 0.41 0.26 0.04 0.00 0.63 | 0.270 |
| g:cw3d4:40 | 0.43 0.02 0.00 0.00 0.54 | 0.200 |
| g:cw3d4:80 | 0.70 0.48 0.00 0.00 0.70 | 0.374 |
| g:cw3d4:160 | 0.80 0.61 0.00 0.00 0.76 | 0.435 |
| g:cw3d8:40 | 0.41 0.04 0.00 0.00 0.54 | 0.200 |
| g:cw3d8:80 | 0.72 0.54 0.00 0.00 0.78 | 0.409 |
| g:cw3d8:160 | 0.65 0.61 0.54 0.00 0.80 | 0.522 |
| g:cw3d8:320 | 0.83 0.65 0.57 0.00 0.78 | 0.565 |
Seeds 2 and 3 collapse: the answers degenerate (seed 2: wrong keys, then values running through the alphabet "l, r, s, t, u, …";
seed 3: "not specified" repeated). Hypothesis: the gate also accumulates trace from the model's own answer lines (the repeated
template "The current value of …" re-presents cues), so the answer inhibits itself. Fix tested in P13 (gate part frz).
FC-fresh dev (conflict / static / re-mention, n=632/168/30; base 0.313/1.000/0.967):
cw3d4:40 0.552/0.970/0.900 | cw2d4:40 0.557/0.964/0.900 | cw3d4:80 0.541/0.958/0.900 | cw3d8:80 0.544/0.964/0.900 |
cw3d4:160 0.497/0.929/0.900 | cw3d8:160 0.519/0.929/0.900.
HotpotQA dev EM (base 0.61): cw3d4:40 0.61, cw2d4:40 0.60, cw3d4:80 0.61, cw3d8:80 0.59, cw3d4:160 0.60, cw3d8:160 0.58.
Llama PI dev (lenient, post-hoc scorer; base 0.026): cw3d4:80 0.135, cw3d8:80 0.122, cw3d8:160 0.165 (nosink4 rii:20 0.200).
Rule S applied to everything dev-tested so far: passing the harm constraints = cw3d4:40 (static −0.030, on the limit) and
g:cue3:20. Scores: cw3d4:40 0.196 + 0.239 = 0.435; cue3:20 0.066 + 0.257 = 0.323, so cw3d4:40 is selected; GSM8K-dev check queued.
Larger β buys PI at the cost of static facts; no variant tested so far is strong on PI and harm-free.

### Exploratory dev P13 (2026-12-06, added AFTER seeing P11/P12): frozen trace (gate part frz)
frz: only input rows (prompt, and the question in FC-fresh) add trace; generated tokens add none. Motivation: the 7B trace
decomposition shows question/answer rows carry ≈ 0 of the stale-vs-latest signal, and the P11 collapses look like self-inhibition
of the answer. Exact against full recomputation (tests/test_rif.py::test_gprefix_matches_recompute). Grid: Qwen PI, FC-fresh,
HotpotQA dev for cw3d4+frz:{40,80}, cw3d8+frz:{80,160,320}; Llama PI dev for cw3d8+frz:{80,160,320}. Rule S is applied unchanged,
with the frz variants added to the candidate set (this addition is post hoc and is reported as such).
P13 results (dev). Qwen PI (seeds 0..4): cw3d4+frz:40 0.43 0.37 0.00 0.00 0.54 (0.270) | cw3d4+frz:80 0.65 0.54 0.00 0.00 0.70 (0.378) |
cw3d8+frz:80 0.54 0.54 0.00 0.00 0.78 (0.374) | cw3d8+frz:160 0.61 0.61 0.00 0.00 0.76 (0.396) | cw3d8+frz:320 0.80 0.63 0.00 0.00 0.83 (0.452).
FC-fresh dev (conflict/static/rm): cw3d4+frz:40 0.557/0.970/0.900 | cw3d4+frz:80 0.549/0.958/0.900 | cw3d8+frz:80 0.549/0.964/0.900 |
cw3d8+frz:160 0.525/0.929/0.900 | cw3d8+frz:320 0.509/0.905/0.867. HotpotQA dev EM: 0.61 / 0.61 / 0.59 / 0.58 / 0.58.
Llama PI dev (lenient, post hoc): cw3d8+frz:80 0.096, :160 0.152, :320 0.170 (base 0.026).
GSM8K dev (rule S step 3): cw3d4:40 0.883 (base 0.900, −0.017: passes).
**frz does not fix the seed 2/3 collapse** (the self-inhibition hypothesis is rejected). Rule S with frz added: cw3d4+frz:40 passes
the harm constraints (static −0.030) and scores 0.266 + 0.244 = 0.510 > cw3d4:40 0.435, so it becomes the pick (GSM8K-dev check queued).

### Diagnostic: where does the final inhibition land? (scripts/rii_inhdiag.py, PI dev seeds 0-4, β·Ifin at the end of the prompt)
Mean β·I per token, L = the key's latest update, S = stale updates:
| arm | key L / S | ':' L / S | value L / S | sink |
|---|---|---|---|---|
| rii:20 | 2.4 / 12.8 | 0.7 / 9.5 | 0.6 / 10.4 | ≈ 58,500 |
| cw3d4+frz:80 | 0.02 / 1.05 | 0.01 / 6.9 | 0.00 / 15.6 | 0 |
| cw3d8+frz:160 | 0.1 / 2.3 | 0.1 / 14.0 | 0.02 / 31.4 | 0 |
| cue3:80 | 0.00 / 0.9 | 0.00 / 6.8 | 0.00 / 12.2 | 0 |
The pattern is the same on every seed (failing seeds 2-3 look like working seeds 0-1), and the gated trace is highly selective (latest
values ≈ 0). So the hypothesis that the window inhibits latest key names is rejected. The remaining difference from plain RII,
which works on every seed, is the sink: plain RII masks it (β·I ≈ 58,500) and the gates never touch it. P8 already showed that sink and
value inhibition are super-additive. Next (P14): the gated trace plus sink co-inhibition: sk4 (full sink trace, as in plain RII) and csk4
(a row adds sink trace only if its gate fired on a non-sink position j ≤ s, so sink inhibition scales with the amount of
interference-like re-retrieval and should stay small on ordinary text).

### Exploratory dev P14 (2026-12-06): cue-window RII + sink co-inhibition (added post hoc)
Qwen PI dev (seeds 0..4; base 0.004; rii:20 0.478):
| arm | seeds 0..4 | mean |
|---|---|---|
| cw3d4+frz+sk4:40 | 0.65 0.41 0.15 0.65 0.76 | 0.526 |
| cw3d4+frz+csk4:40 | 0.72 0.43 0.00 0.70 0.78 | 0.526 |
| cw3d4+frz+csk4:80 | 0.80 0.57 0.00 0.80 0.87 | 0.609 |
| cw3d8+frz+csk4:160 | 0.85 0.80 0.00 0.80 0.91 | 0.674 |
Sink co-inhibition fixes seed 3 (0.00 → 0.65-0.80) and lifts every seed; seed 2 still fails (the model lists the keys in the wrong
order and answers with key names, i.e. value retrieval lands on the key list).
FC-fresh dev (conflict/static/rm; base 0.313/1.000/0.967): sk4:40 0.524/1.000/0.833 | csk4:40 0.532/1.000/0.833 |
csk4:80 0.514/0.982/0.867 | cw3d8 csk4:160 0.487/0.970/0.733.
HotpotQA dev EM (base 0.61): sk4:40 0.61 | csk4:40 0.60 | csk4:80 0.59 | cw3d8 csk4:160 0.57.
GSM8K dev: cw3d4+frz:40 0.883 (base 0.900).
Llama PI dev: every csk4 arm fails (lenient 0.057 / 0.000). Llama does not stop after the 46 keys and goes on listing old stream
values for 120+ lines (as plain RII with the BOS sink masked did in R5/P7). Diagnostic (post hoc, NOT a scorer change): first-mention
accuracy is also ≈ 0 for most Llama arms and seeds; the best Llama variant so far stays nosink4 rii:20 (lenient 0.200).
Rule S (frz, sk, csk variants added post hoc): passing all harm constraints: cw3d4+frz+csk4:80 (Hotpot −0.02, static −0.018,
rm −3/30 = −0.100, on the limit), cw3d4+frz:40, cw3d4:40, cue3:20. sk4:40 and csk4:40 fail rm (−0.133); cw3d8 csk4:160 fails Hotpot.
Scores: cw3d4+frz+csk4:80 0.605 + 0.201 = 0.806 (pick, GSM8K-dev check queued) > cw3d4+frz:40 0.510 > cw3d4:40 0.435 > cue3:20 0.323.
Caveat: the rm constraint (n=30) is noisy (csk4:40 fails it and csk4:80 passes it), and the sink part does not transfer to Llama.
GSM8K dev (rule S step 3): cw3d4+frz+csk4:80 0.900, cw3d4+frz+csk4:40 0.900 (base 0.900). **The rule S pick cw3d4+frz+csk4:80 passes all steps.**

### Exploratory dev P15 (2026-12-06, post hoc): capped sink co-inhibition (capX: sink bias ≤ X logits)
Qwen PI dev (seeds 0..4): csk4+cap2:80 0.76 0.48 0.00 0.00 0.87 (0.422) | csk4+cap5:80 0.83 0.52 0.28 0.78 0.91 (**0.665**, the first
gated variant with no collapsed seed) | csk4+cap10:80 0.80 0.52 0.00 0.78 0.87 (0.595).
FC-fresh dev (conflict/static/rm): cap2 0.559/0.970/0.867 | cap5 0.543/0.976/0.833. HotpotQA dev: cap2 0.59, cap5 0.59, cap10 0.58.
Llama PI dev (lenient): cap2:80 0.013, cap5:80 0.000, cap5:160 0.000 (the answers move to the FIRST values: first 0.43-0.51).
Rule S, unchanged: cap5 fails the re-mention constraint by one item (25/30 vs 29/30 base; limit 26/30); cap2 passes with score
0.418 + 0.246 = 0.664 < 0.806. **The pick stays cw3d4+frz+csk4:80.** cap5 is reported as the most seed-robust variant on PI.

### Exploratory dev P16 (post hoc): deep induction heads only
Llama's top-16 heads include four layer-2 and two layer-5 heads (Qwen: one layer-5 head). An induction head needs an earlier previous-
token head, so very early high scorers are probably duplicate-token heads, not retrieval heads. P16 restricts the top-16 to layers
≥ L//3 (q7_heads_deep.pt: swaps (5,19) for (19,15); l8_heads_deep.pt: replaces 7 of 16), on Llama and Qwen PI dev.
P16 results (dev): deep heads do not help. Llama PI (lenient): cw3d4+frz:80 0.052, cw3d4+frz+csk4:80 0.026, cw3d4+frz:160 0.139,
nosink4 rii:20 0.143 (original heads: 0.200). Qwen PI with deep heads: csk4:80 0.76 0.57 0.00 0.00 0.74 (0.413, vs 0.609 with the
original heads); cap5:80 0.83 0.52 0.13 0.00 0.74 (0.443). The original head sets are kept for both models.

## PREREGISTRATION F (final confirmation) — fixed 2026-12-06, BEFORE any of the data below is touched
Variant **V = g:cw3d4+frz+csk4:80:src**, chosen on dev only by selection rule S (fixed before P11). Definition (std/rif.py GPrefix):
the top-16 induction heads (q7_heads.pt / l8_heads.pt, unchanged) drive the trace and receive the inhibition (−β·I, β=80). Query row s
adds its mean attention to token j to the trace of j only if j lies within 4 tokens after an earlier occurrence of the 3-gram ending at s
(cue window cw3d4). A row whose gate fired on a non-sink position j ≤ s also adds its attention to positions 0-3 (csk4). Only input
tokens add trace (frz). Online, training-free, label-free.
Data never used before (checked: no result file contains PI seeds ≥ 200 or FC-fresh contexts ≥ 8):
* FC-fresh test: contexts 8–27 of fcfresh_v1.json (20 contexts; 1580 conflict, 420 static questions; plus qs_rm re-mentioned statics).
* PI-LLM: fresh streams seeds 200–219, 46 keys, U=24.
* Harm: fresh test samples (rii_harm.py --split test --seed 1, every C4 item excluded): GSM8K 200, HotpotQA distractor 200 (EM),
  MMLU 500 (--mmlu-mode gen: greedy, first A–D letter; same mode for both arms).
Arms: base; V; plain rii:20:src (the published-so-far mechanism); abl (Guo-style head removal); rec:0.5 (recency, the 2603.00270
proposal); win:4096 (sliding window with 4 sinks, training-free stand-in for SleepGate-style forgetting of old context);
V2 = g:cw3d4+frz+csk4+cap5:80:src (secondary, exploratory: the most seed-robust dev variant, excluded by rule S).
**Primary hypotheses (Qwen2.5-7B-Instruct; all three must hold for the claim):**
* F1 (realistic updates): FC-fresh test conflict accuracy, V − base > 0 with the 95% cluster-bootstrap CI over the 20 contexts above 0
  (scripts/ff_analyze.py).
* F2 (interference): PI accuracy (strict scorer), V − base > 0 with the 95% paired bootstrap CI over the 20 streams above 0
  (scripts/rii_analyze.py).
* F3 (no harm): non-inferiority with margin 0.05 (lower 95% CI bound of V − base > −0.05) on each of GSM8K, HotpotQA EM, MMLU
  (scripts/harm_analyze.py, paired bootstrap over items) and FC-fresh static accuracy (cluster bootstrap).
**Secondary (reported as is, no claim unless the CI excludes 0):**
* S1 against baselines: V − {rii:20, abl, rec:0.5, win:4096} on FC-fresh conflict, static and overall, and on PI.
  "V beats X" is claimed only where the CI lower bound > 0.
* S2 generalization to Llama-3.1-8B-Instruct: V − base on PI seeds 200–219 (lenient scorer, scripts/rii_analyze.py --lenient 1, as the
  Llama primary because Llama answers "key: value"; strict also reported) and on FC-fresh test conflict / static.
  Llama nosink4 rii:20:src is also run on PI (best Llama dev variant). Dev predicts that V does NOT transfer to Llama (P14–P16).
* S3 V2 on Qwen PI and FC-fresh (exploratory).
* Re-mentioned statics (qs_rm) are reported descriptively.
Every arm is reported, whatever the outcome. No re-run, re-seed or scorer change after unblinding; any deviation is logged as such.
Estimated cost ≈ 10 GPU-hours (≈ 5 h wall-clock on 2 GPUs); the authors asked on 2026-12-06 to queue everything needed.

## RESULTS F (confirmation, unblinded 2026-12-06; analyses exactly as preregistered, no re-runs, no deviations)
Qwen2.5-7B-Instruct. Differences are arm − base unless noted (95% bootstrap CI; FC-fresh = cluster bootstrap over 20 contexts,
PI = over 20 streams, harm = over items).

| hypothesis | measure | base | V | V − base [95% CI] | verdict |
|---|---|---|---|---|---|
| F1 | FC-fresh test conflict acc | 0.327 | 0.494 | +0.167 [+0.147, +0.185], 20/20 ctx | **PASS** |
| F2 | PI U=24 strict acc | 0.003 | 0.516 | +0.513 [+0.370, +0.648], 16 W / 4 T / 0 L | **PASS** |
| F3 | GSM8K (n=200) | 0.900 | 0.900 | +0.000 [−0.040, +0.040] | non-inferior |
| F3 | HotpotQA EM (n=200) | 0.510 | 0.460 | −0.050 [−0.090, −0.010] | **NOT non-inferior** |
| F3 | MMLU gen (n=500) | 0.716 | 0.716 | +0.000 [−0.016, +0.016] | non-inferior |
| F3 | FC-fresh static acc | 0.998 | 0.983 | −0.014 [−0.024, −0.005] | non-inferior |

**Preregistered verdict: F1 and F2 hold, F3 fails on HotpotQA (lower bound −0.090 < −0.05). The full claim is NOT confirmed.**
Post-hoc (exploratory, not part of the verdict): HotpotQA token-F1 0.658 → 0.619, −0.039 [−0.073, −0.005], so the harm is real, not an
EM artefact. Of 18 discordant items (14 base-only, 4 V-only), about 6 base-only items are verbosity ("Seattle, Washington", "Republic of
Rhodesia", "(WEC)"), the rest are wrong entities/dates (e.g. "1947" → "1946") and one repetition loop ("SquarePants SquarePants …").
Dev had predicted −0.02 (0.61 → 0.59, n=100); the confirmation harm is larger.

**S1 / S3 — all arms, FC-fresh test (Qwen)**

| arm | conflict | static | re-mention (n=156) | overall | PI acc |
|---|---|---|---|---|---|
| base | 0.327 | 0.998 | 0.981 | 0.468 | 0.003 |
| V | 0.494 | 0.983 | 0.936 | 0.597 | 0.516 |
| rii:20:src (plain RII) | 0.498 | 0.917 | 0.712 | 0.586 | 0.390 |
| abl (Guo-style head removal) | 0.278 | 0.764 | 0.679 | 0.381 | 0.000 |
| rec:0.5 (recency) | 0.336 | 0.750 | 0.686 | 0.423 | 0.138 |
| win:4096 (sliding window + 4 sinks) | 0.607 | 0.652 | 0.526 | 0.617 | 0.090 |
| V2 (+cap5, exploratory) | 0.527 | 0.981 | 0.917 | 0.623 | 0.499 |

V − X (CI excludes 0 marked *):
* vs rii:20 — conflict −0.004 [−0.027, +0.020]; static +0.067* [+0.043, +0.095]; re-mention +0.224*; overall +0.011 [−0.007, +0.029];
  PI +0.126 [−0.022, +0.274]. The gates keep plain RII's conflict gain while removing most of its static/re-mention harm.
* vs abl — conflict +0.216*, static +0.219*, overall +0.216*, PI +0.516*. V beats Guo-style head removal everywhere.
* vs rec:0.5 — conflict +0.158*, static +0.233*, overall +0.174*, PI +0.378*.
* vs win:4096 — conflict −0.113* [−0.146, −0.084] (the window is better on updates), static +0.331*, re-mention +0.410*,
  overall −0.020 [−0.047, +0.005]; PI +0.426*. The window buys update accuracy by deleting old context (static 0.652).
* V2 vs V — conflict +0.033*, overall +0.026*, static −0.002, PI −0.017 [−0.096, +0.034]. Exploratory only.

## P17 (dev): aligned conflict gate — design and selection rule S2, fixed BEFORE any P17 result
Motivation (from F, which is now closed): V's harm on HotpotQA comes from inhibiting the continuations of *consistently* repeated
cues (entity names re-mentioned across paragraphs). Retrieval-induced forgetting suppresses *competitors* of the retrieved item, not the
item itself. New gate part **acMdD** (aligned cue): row s may inhibit j only if, for some d < D, the M-gram ending at s−d equals the
M-gram ending at j−1−d (s and j sit at the same offset d inside the continuations of two occurrences of one cue); combined with
**pe** (x_{s+1} ≠ x_j) the old continuation is inhibited only where the current text contradicts it (an update), never where it repeats
it (a consistent re-mention). Causal (row s waits one token, as pe always did). Online decoding is exact (tests/test_rif.py:
test_aligned_cue_gate_definition, test_gprefix_matches_recompute incl. ac+pe+csk; pending rows are now gated with the full gate once
their next token is known, which also makes pe+cskN exact — gates without pe are unchanged, so V's numbers are unaffected).
Test-runner fix: tests/test_rif.py's `__main__` block sat in the middle of the file and skipped the 13 tests defined after it when the
file was run as a script (they had been run by importing); moved to the end.
Dev data only: PI seeds 0–4, FC-fresh ctx 0–7, HotpotQA dev split (train) **new sample seed 3, n=300** (F showed n=100 dev
underestimated harm), GSM8K dev.
Qwen arms: base; V; A1 g:ac3d4+pe+frz+csk4:80; A2 :160; A3 :320; A4 g:ac3d8+pe+frz+csk4:160; A5 g:ac3d4+pe+frz:160 (no sink).
Llama arms (PI dev, lenient): base; g:ac3d4+pe+frz:{160,320}; g:ac3d4+pe+frz+csk1:160; g:ac3d4+pe+frz+csk4:160.
**Selection rule S2 (Qwen dev):** (1) harm limits vs base: HotpotQA-dev EM lower 95% bootstrap bound of arm − base > −0.03;
FC-fresh-dev static drop ≤ 0.02 and re-mention drop ≤ 0.05; (2) among arms passing, maximise (PI − base) + (FC conflict − base);
(3) GSM8K dev (n=100) drop ≤ 0.03 on the pick, else next. If no ac arm passes (1), no new confirmation is run.
Fresh data for a possible confirmation G (built 2026-12-06 before any model run on it): scripts/fcfresh_build_v2.py →
fcfresh_v2.json, 14 contexts (split "test2"): 1106 conflict questions, all on conflict slots never used in v1; 294 static questions
(statics drawn from v1 test contexts or unused slots, never v1 dev; 40 static questions were also asked in F); 103 re-mentioned statics;
0 facts shared with v1 dev contexts. rii_harm.py --exclude SEED:N (e.g. --seed 2 --exclude 1:200) draws samples disjoint from F
(checked: seed 1 still reproduces F's items exactly; seed 2 is disjoint from F and C4 on GSM8K, HotpotQA, MMLU). PI fresh seeds: 300–319.

**RESULTS F — S2 Llama-3.1-8B-Instruct (secondary; completed 2026-12-06 23:04)**
* PI (lenient, seeds 200–219): base 0.025; V 0.020, V − base −0.005 [−0.042, +0.042] (96% of V's answers missing: V breaks generation);
  nosink4 rii:20:src 0.246, − base **+0.221 [+0.151, +0.292]** (16 W / 3 T / 1 L). Strict: base 0.024, V 0.000.
* FC-fresh test: base conflict 0.474 / static 0.988 / rm 0.942; V 0.001 / 0.000 / 0.000 (total collapse; −0.473, −0.988).
As predicted on dev, V does not transfer: cue-conditioned sink co-inhibition (csk4) destroys Llama, whose sink is BOS. The best Llama dev
variant (plain RII with the first 4 positions excluded from the trace) does transfer on PI (FC-fresh not run for it in F).

## P18 (dev): aligned-window conflict gate awMdD — added 2026-12-06 before any P18 result; S2 now selects over P17 ∪ P18 arms
Observation from P17 PI dev seed 0 (exploratory): every ac arm scores 0.000 strictly, answering a *fragment of the first value*
("Asian place: Wood" for first value "Woodlands", gold "Blitar"; "furnishing: medicine" for "medicine cabinet"). In ac the tail tokens of
an old value are inhibited only through the attention of the new value's rows, which induction heads do not direct at the old value, so
tails survive and a truncated old value comes back. awMdD keeps V's weighting (the cue-end row's attention to the whole window of the
earlier occurrence) and adds the conflict check at the aligned offset: abar[s, j], j at the smallest offset d after an earlier
occurrence of the M-gram ending at s, is kept only if x_{s+1+d} != x_j, and is placed at row s+d (placed row r depends on x_{r+1} only:
causal, same pending machinery as pe). cskN: raw row s adds its sink attention once, at the first d where it fired. Requires frz.
Tests: test_aligned_window_gate_definition (brute force), test_gprefix_matches_recompute (aw2d3+frz, aw2d3+csk2+frz, aw1d4+csk2+frz).
Qwen arms: B1 g:aw3d4+frz+csk4:80; B2 :160; B3 g:aw3d8+frz+csk4:160; B4 g:aw3d4+frz:80 (no sink). Same dev data as P17 (base and V
are taken from the P17 files; greedy decoding is deterministic and items/seeds/contexts are identical).
Llama arms (PI dev, lenient): g:aw3d4+frz:{80,160}; g:aw3d4+frz+csk1:80.

## P19 (dev): prediction-weighted aligned-window gate (aw + pw) — added 2026-12-07 before any P19 result; S2 selects over P17–P19
Exploratory reading of P17/P18 so far (dev): HotpotQA-dev EM (n=300) base 0.597, V 0.557 (−0.040 [−0.077, −0.007]), ac arms −0.010 to
−0.023; partial P18 (first 140 items) suggests aw+csk4 still harms about as much as V. Hypothesis: natural prose is full of repeated
generic n-grams ("of the", entity names) followed by different words, which aw counts as conflicts. Reconsolidation is triggered by a
*prediction error*: a memory is destabilised when it was expected and then contradicted (Sevenster et al. 2013). Part **pw** scales each
aw contribution (raw row s → j at offset d) by p_model(x_{j-d} | x_<=s), the unmodified model's probability, at the cue end, of the
first token of that old continuation; the sink part of row s is scaled by the largest such weight among the positions it fired on.
After a key ("Asian place:") the model expects the previous value strongly (large weight); after "of the" it expects no particular old
continuation (small weight). Tests: test_aligned_window_pw_definition (brute force), GPrefix exactness for aw2d3+pw(+csk2)+frz.
Qwen arms: C1 g:aw3d4+pw+frz+csk4:160; C2 :320; C3 g:aw3d4+pw+frz:320 (no sink). Llama arms (PI dev): g:aw3d4+pw+frz:{160,320}.
Note on S2 (logged before any P19 result): at n=300 the HotpotQA 95% CI half-width is ≈ 0.033, so criterion (1) (lower bound > −0.03)
fails even for an arm with zero difference; S2 as written is infeasible. S2 is kept unchanged for the record (no arm passes it so far).
A feasible replacement S3 will be fixed in writing before any new data it uses is run (larger HotpotQA dev sample).

**P17 + P18 dev results (Qwen; HotpotQA dev seed 3 n=300, base 0.597; PI seeds 0–4, base 0.004; FC-fresh dev, base 0.313/1.000/0.967)**

| arm | PI | FC conflict | FC static | FC rm | HotpotQA Δ [95% CI] |
|---|---|---|---|---|---|
| V g:cw3d4+frz+csk4:80 | 0.609 | 0.514 | 0.982 | 0.867 | −0.040 [−0.077, −0.007] |
| ac3d4+pe+frz+csk4:80 | 0.261 | 0.429 | 0.994 | 0.833 | −0.010 [−0.043, +0.023] |
| ac3d4+pe+frz+csk4:160 | 0.439 | 0.403 | 0.982 | 0.800 | −0.010 [−0.043, +0.023] |
| ac3d4+pe+frz+csk4:320 | 0.483 | 0.396 | 0.976 | 0.800 | −0.023 [−0.060, +0.010] |
| ac3d8+pe+frz+csk4:160 | 0.461 | 0.411 | 0.982 | 0.800 | −0.013 [−0.050, +0.023] |
| ac3d4+pe+frz:160 | 0.191 | 0.424 | 0.988 | 0.933 | −0.017 [−0.047, +0.013] |
| aw3d4+frz+csk4:80 | 0.417 | 0.432 | 0.994 | 0.867 | −0.020 [−0.057, +0.017] |
| aw3d4+frz+csk4:160 | 0.557 | 0.419 | 0.982 | 0.867 | −0.023 [−0.060, +0.013] |
| aw3d8+frz+csk4:160 | 0.304 | 0.427 | 0.988 | 0.833 | −0.023 [−0.060, +0.013] |
| aw3d4+frz:80 | 0.304 | 0.446 | 0.976 | 0.933 | −0.013 [−0.040, +0.013] |

S2 criterion (1) is met by no arm (as noted, infeasible at n=300). Reading: the conflict check roughly halves the HotpotQA harm but also
cuts the FC conflict gain from +0.20 to ≈ +0.12. Llama PI dev (lenient, base 0.026): every arm with any sink co-inhibition collapses
(csk1/csk4: 96–100% missing); without it ac3d4+pe+frz:{160,320} 0.130/0.161, aw3d4+frz:{80,160} 0.143/0.161.

**P19 dev results (aw + pw).** HotpotQA Δ vs base (n=300): C1 +0.007 [−0.027, +0.040], C2 +0.007 [−0.023, +0.040], C3 +0.000
[−0.023, +0.023] — the harm is gone. But PI collapses: C1 0.061, C2 0.039, C3 0.022 (base 0.004, V 0.609), answers revert to the FIRST
value (first = 0.46–0.53). During the stream the model expects the *most recent* value at a key, so each old value is weighted heavily
only once (at the next update) and the first value escapes the repeated inhibition V applies at every later cue.

## P20 (dev): cue-level prediction gate pc — added 2026-12-07 before any P20 result; S2/S3 select over P17–P20
Part **pc** weights a whole trace row s (sinks included) by w_s = max over earlier occurrences e < s of the M-gram ending at s of
p_model(x_{e+1} | x_<=s): "is s a retrieval cue?" — the unmodified model expects *some* earlier continuation of this cue. After a key the
model confidently predicts an old value (w ≈ 1) and every (conflicting) earlier continuation is inhibited, the first value included;
after a generic n-gram ("of the") it predicts none of them (w ≈ 0). pc composes with V's gate (cw) and with aw. Causal (row s only).
Tests: test_cue_prediction_gate_definition (brute force, cw and aw), GPrefix exactness for cw2d3+pc(+csk2)(+frz), aw2d3+pc+csk2+frz.
Qwen arms: D1 g:cw3d4+frz+csk4+pc:80 (= V × pc); D2 :160; D3 g:aw3d4+frz+csk4+pc:160; D4 g:cw3d4+frz+pc:80 (no sink).
Llama arms (PI dev): g:cw3d4+frz+pc:{80,160}; g:aw3d4+frz+pc:160.
Log: P19 FC-fresh dev (44c) was stopped by hand after contexts 0–1 (P19 abandoned on its PI dev result, to free the GPU for P20);
partial rows are kept in p19_ff_q7.json. P19 Llama PI dev (44d) runs to completion.

**P20 dev results (pc).** HotpotQA Δ (n=300): D1 −0.020 [−0.053, +0.013], D2 −0.027 [−0.060, +0.007], D3 −0.007 [−0.040, +0.027],
D4 −0.017 [−0.040, +0.003]. PI: D1 0.009, D2 0.030, D3 0.052, D4 0.004 — pc removes the PI gain. The cue-level prediction signal is
inverted relative to the hypothesis: in PI the model spreads its expectation over ≈ 24 old values (small max), while in prose it confidently
copies repeated entity continuations (large max). pc abandoned; its FC dev tasks (45c, 45d) were stopped by hand shortly after starting (partial rows kept) and its Llama task (45e) was removed unrun.

## P21 (dev): study-phase-only inhibition (:q) — added 2026-12-07 before any P21 result; selection over P17–P21
Hypothesis for the residual HotpotQA harm: with frz every *input* row adds trace, including the question. A HotpotQA question quotes
multi-token entity spans from the documents and continues differently, so it inhibits exactly the answer-bearing continuation in the
documents. PI and FC questions rarely reproduce the 3-gram cues of the stream. Arm suffix **:q** (GPrefix arm nin): raw trace rows at
positions ≥ nin (the query and everything generated) add nothing — the trace is built while reading the context (study phase) only.
nin = first token of the query: PI "What are the current value of each key (", HotpotQA "\n\nQuestion:", FC-fresh the question suffix
(= prefix length), GSM8K / MMLU the whole prompt (no context: the arm equals base there, reported as such, not as evidence of no harm).
std/rif.py query_start (asserts re-tokenisation reproduces the ids). Test: test_study_phase_nin (online == recompute, nin in prefix and
suffix, cw / aw / pe gates).
Qwen arms: E1 g:cw3d4+frz+csk4:80:src:q (= V, study phase only); E2 g:cw3d4+frz+csk4:160:src:q; E3 g:aw3d4+frz+csk4:160:src:q.
Llama arms (PI dev): g:cw3d4+frz:80:src:q; g:aw3d4+frz:160:src:q.

**P21 dev results (HotpotQA, PI; FC pending).** HotpotQA Δ vs base (n=300): E1 (V:q) −0.013 [−0.043, +0.017]; E2 −0.023 [−0.057,
+0.010]; E3 (aw:q) −0.007 [−0.040, +0.027]. E1 vs V on the same items: +0.027 [+0.010, +0.047] (8 items only V:q right, 0 only V right):
query rows caused about two thirds of V's HotpotQA harm. PI: E1 0.570, E2 0.457, E3 0.561 (V 0.609, base 0.004).

## SELECTION RULE S3 — fixed 2026-12-07 02:05, before the P21 FC-fresh results and before the new HotpotQA dev sample is run
Replaces the infeasible S2 (kept on record; no arm passed it). Candidates: every Qwen arm of P17–P21 with complete PI, FC-fresh and
HotpotQA dev results.
1. Screen on existing dev data: FC-fresh static drop ≤ 0.02, re-mention drop ≤ 0.10 (n=30), HotpotQA (seed 3, n=300) point Δ ≥ −0.02.
2. Rank screened arms by (PI − base) + (FC conflict − base). The top 2 run, with base, on a NEW HotpotQA dev sample: dev split, seed 4,
   n=1000, --exclude 3:300 (disjoint from every dev item seen so far).
3. Pick the higher-ranked of the two whose HotpotQA Δ lower 95% bound on that sample is > −0.03; if neither, no confirmation is run.
4. GSM8K / MMLU: :q arms equal base there by construction (no context); a non-:q pick must also pass GSM8K dev (n=100) drop ≤ 0.03.
The pick, and only the pick, goes to preregistration G (fresh data: FC-fresh v2, PI seeds 300–319, fresh harm samples with
--exclude 1:200 and larger HotpotQA n so a ≈ 0.01 harm can be distinguished from the 0.05 margin).

**P21 FC-fresh dev:** E1 (V:q) conflict 0.530 / static 0.982 / rm 0.867; E2 0.522 / 0.982 / 0.800; E3 (aw:q) 0.430 / 0.988 / 0.867
(base 0.313 / 1.000 / 0.967; V 0.514 / 0.982 / 0.867).

**S3 step 1 (screen + rank, 2026-12-07 02:15).** Complete candidates: P17 (6 arms), P18 (4), P21 (3); P19/P20 lack complete FC.
Passing the screen: E1 g:cw3d4+frz+csk4:80:src:q (score 0.566 + 0.217 = 0.783); E3 g:aw3d4+frz+csk4:160:src:q (0.557 + 0.117 =
0.674); B1 g:aw3d4+frz+csk4:80 (0.413 + 0.119 = 0.532); A5 g:ac3d4+pe+frz:160 (0.187 + 0.111 = 0.298). Failing: V and E2, ac 160/320,
aw 160 and aw3d8 (HotpotQA Δ < −0.02); ac 80/160/320 and ac3d8 (re-mention drop > 0.10); aw3d4+frz:80 (static drop 0.024).
**Top 2 → step 2: E1 and E3** on HotpotQA dev seed 4, n=1000, --exclude 3:300 (with base), run in two halves (--part 0/2, 1/2).

**S3 step 2–3 (HotpotQA dev seed 4, n=1000, disjoint from seed 3; base 0.633).** E1 (V:q) −0.017 [−0.035, +0.000] (32 arm-only,
49 base-only); E3 (aw:q) −0.021 [−0.039, −0.003]. Neither lower bound exceeds −0.03 → **by S3, no confirmation is run.** (Under F's
0.05 margin E1 would pass; the stricter dev bar was fixed in advance because dev had underestimated harm, and it is not relaxed.)
Exploratory: E1 token-F1 −0.018 [−0.032, −0.003]; of the 49 items lost, 16 are verbose supersets, 3 subsets, 30 wrong entities/dates
("1997" → "1999", "Lance Hoyt" → "Lance Rock"): documents that state several different facts after the same entity cue, where the
latest-wins prior picks the wrong one. Llama P21 (PI dev, lenient, base 0.026): cw3d4+frz:80:q 0.148; aw3d4+frz:160:q 0.157.

## P22 (dev): cue specificity — added 2026-12-07 02:45 before any P22 result; selection rule S4
Update cues are long and exact (PI "; Asian place:" ≥ 4 tokens, FC "X is married to" ≥ 5 tokens); the residual prose collisions are
mostly short entity-name overlaps. Arms (Qwen, study phase only): F1 g:cw4d4+frz+csk4:80:src:q; F2 g:cw5d4+frz+csk4:80:src:q;
F3 g:cw4d4+frz+csk4:160:src:q. Same dev data as P17–P21 (PI seeds 0–4, FC-fresh ctx 0–7, HotpotQA seed 3 n=300).
**S4** = S3 applied to P17–P22 candidates, except step 2 uses a NEW HotpotQA dev sample (seed 5, n=1000, --exclude 3:300 4:1000) and
excludes E1/E3 (already failed step 3 on seed 4; they are not re-tried on a new sample).

**P22 dev results.** HotpotQA Δ (seed 3, n=300): F1 cw4:80:q −0.003 [−0.037, +0.030]; F2 cw5:80:q −0.003 [−0.033, +0.027]; F3 cw4:160:q
+0.007 [−0.027, +0.040]. FC-fresh: F1 0.538 / 0.994 / 0.900; F2 **0.554 / 1.000 / 0.900**; F3 0.536 / 0.994 / 0.900. PI: F1 0.039,
F2 0.004, F3 0.009 (answers revert to the first value). Long cues remove the prose harm and beat V on realistic updates, but PI's
single-token keys give a 3-token cue ("; fruit:"), so a 4-gram always reaches into the (changing) previous value and never matches.
**S4 step 1:** screened P17–P22 candidates (E1/E3 excluded): B1 aw3d4+frz+csk4:80 0.532; A5 ac3d4+pe+frz:160 0.298; F1 0.260;
F2 0.241; F3 0.228. **Top 2 → step 2: B1 and A5** on HotpotQA dev seed 5, n=1000, --exclude 3:300 4:1000 (with base).

## Post-hoc candidate F2 (declared 2026-12-07 03:20, before any seed-5 result) — outside the S rules, labeled post hoc
S4 ranks by PI + FC gain; P22's long-cue arms lose PI only because PI's single-token keys cannot form a ≥ 4-token cue, while on the
realistic task they are the best arms seen (F2 g:cw5d4+frz+csk4:80:src:q: FC conflict 0.554, static 1.000, HotpotQA −0.003). F2 is
declared a post-hoc candidate for a narrower claim — realistic updates (FC-fresh) with no harm; PI reported as a secondary — and gets the
same dev bar as S3/S4: HotpotQA dev seed 5 (n=1000, the S4 step-2 sample) lower 95% bound of Δ > −0.03, else it is dropped. Its selection
was post hoc (after seeing P22), so a confirmation of F2 must be reported as a confirmation of a post-hoc-selected arm.
Llama FC-fresh dev (ctx 0–7): base, g:cw5d4+frz:80:src:q, g:cw5d4+frz+csk4:80:src:q (secondary, to decide the Llama arm of a later prereg).

**S4 step 2–3 (HotpotQA dev seed 5, n=1000, disjoint from seeds 3/4; base 0.625).** B1 −0.022 [−0.040, −0.005]; A5 −0.017 [−0.031,
−0.004] → **by S4, no confirmation.** Post-hoc candidate F2 (same sample, declared before it was run): −0.011 [−0.026, +0.004] (24
arm-only, 35 base-only) → passes its dev bar (lower bound > −0.03) → goes to preregistration G as a POST-HOC-SELECTED arm.

## PREREGISTRATION G (confirmation of the post-hoc-selected arm F2) — fixed 2026-12-07 04:00, BEFORE any of the data below is run
Arm **P = g:cw5d4+frz+csk4:80:src:q** (Qwen2.5-7B-Instruct): top-16 induction heads (q7_heads.pt) drive and receive the inhibition
(−β·I, β=80); query row s adds its attention to j only if j lies within 4 tokens after an earlier occurrence of the 5-gram ending at s;
a row whose gate fired also adds its attention to positions 0–3 (csk4); only rows of the context (before the query; :q / GPrefix nin)
add trace — the query and generated tokens add none. Training-free, label-free, online. Selected post hoc after P22 (see above), so
this is a confirmation of a post-hoc-selected arm; the S-rule selections (S2, S3, S4) all ended without a confirmation.
Fresh data (checked: no result file contains PI seeds ≥ 300, FC-fresh v2, or HotpotQA test samples other than seeds 0/1):
* FC-fresh v2 (fcfresh_v2.json, split test2): 14 contexts, 1106 conflict / 294 static / 103 re-mention questions.
* HotpotQA distractor validation: rii_harm.py --split test --seed 2 --exclude 1:200, n=1000 (disjoint from C4 and F), EM.
* PI-LLM seeds 300–319 (46 keys, U=24). MemoryAgentBench FactConsolidation sh_6k official test questions (index % 3 ≠ 0).
* GSM8K / MMLU test, --seed 2 --exclude 1:200 / 1:500, n=100 each (sanity only, see G4).
**Primary hypotheses (all three must hold for the claim "training-free inhibition improves realistic knowledge updates without harm"):**
* G1: FC-fresh v2 conflict accuracy, P − base > 0, 95% cluster-bootstrap CI over the 14 contexts above 0 (ff_analyze.py).
* G2: HotpotQA EM, non-inferiority: lower 95% paired-bootstrap bound of P − base > −0.05 (harm_analyze.py, n=1000).
* G3: FC-fresh v2 static accuracy, non-inferiority: lower 95% cluster bound of P − base > −0.05.
* G4 (sanity, not a hypothesis): P has no context rows on GSM8K / MMLU prompts, so its outputs must equal base exactly; any difference
  is reported as a bug.
**Secondary (reported whatever the outcome; "P beats X" only where the CI excludes 0):**
* S1 baselines on FC-fresh v2 (conflict / static / re-mention / overall): V (F's arm), plain rii:20:src, abl (Guo-style head
  removal), rec:0.5 (recency), win:4096 (sliding window, SleepGate-style forgetting stand-in).
* S2 PI seeds 300–319: base, P, V. Dev predicts P ≈ base on PI (single-token keys cannot form a 5-token cue).
* S3 official MAB FC sh_6k test questions: base, P.
* S4 Llama-3.1-8B-Instruct on FC-fresh v2: base and Llama arm L, fixed now by rule: of {g:cw5d4+frz:80:src:q,
  g:cw5d4+frz+csk4:80:src:q}, the one with the higher Llama FC-fresh dev (f2_ff_l8.json) conflict accuracy among those whose static drop
  ≤ 0.05; if neither qualifies, L = g:cw5d4+frz:80:src:q.
No re-run, re-seed, scorer or rule change after unblinding; deviations are logged. Estimated cost ≈ 5 GPU-hours.
**G Llama arm (rule above, applied 2026-12-07 04:22):** Llama FC-fresh dev (base 0.517 / 0.970): g:cw5d4+frz:80:src:q 0.608 / 0.952
(static drop 0.018 ≤ 0.05); g:cw5d4+frz+csk4:80:src:q 0.000 / 0.000 (collapse) → **L = g:cw5d4+frz:80:src:q**; task 51a_G_ff_l8.

## RESULTS G (unblinded 2026-12-07 06:15; all 9 tasks finished, none failed; analyses exactly as preregistered)
Qwen2.5-7B-Instruct, arm P = g:cw5d4+frz+csk4:80:src:q. Differences are P − base (ff_analyze prints base − arm; signs flipped here).
**Primary — all three hold:**
| hypothesis | base | P | P − base [95% CI] | bar | outcome |
|---|---|---|---|---|---|
| G1 FC-fresh v2 conflict (1106 q, 14 ctx, cluster bootstrap) | 0.306 | 0.549 | **+0.243 [+0.206, +0.275]**, P better in 14/14 ctx | CI > 0 | **PASS** |
| G2 HotpotQA test EM (n=1000, 1000 distinct ids, paired bootstrap) | 0.484 | 0.480 | −0.004 [−0.020, +0.012] (32 P-only / 36 base-only correct) | lower > −0.05 | **PASS** |
| G3 FC-fresh v2 static (294 q, cluster) | 0.990 | 0.983 | −0.007 [−0.031, +0.014] | lower > −0.05 | **PASS** |
**G4 sanity — FAILED as worded; reported as a bug in the preregistration's premise, not hidden.** P differs from base on 1/100 GSM8K
items (acc 0.90 → 0.89; item T=82: "189" vs "47.25") and 1/100 MMLU items (0.71 → 0.72). The premise "P has no context rows on
GSM8K/MMLU" was false: query_start puts nin at the start of the user prompt, so the 24-token chat-template system prefix counts as
context (nin=24). The gate cannot fire there (those 24 tokens contain 20 distinct 5-grams, no repeat ⇒ trace ≡ 0), so the likely
cause is the code path: GPrefix prefills T−1 tokens and then feeds the last one, while base prefills all T at once; in bf16 the two
can flip a greedy argmax. Logged deviation: diagnostic task 52a_G4diag (β=0 GPrefix, same arm, same items) queued after unblinding
to test this; its result is appended below. It does not change G1–G3.
**Secondary S1 — baselines on FC-fresh v2 (Qwen):**
| arm | conflict | static | re-mention | overall |
|---|---|---|---|---|
| base | 0.306 | 0.990 | 0.951 | 0.449 |
| **P (cw5:q)** | **0.549** | 0.983 | 0.932 | **0.640** |
| V (F's arm, cw3) | 0.491 | 0.963 | 0.883 | 0.590 |
| rii:20:src (ungated) | 0.495 | 0.925 | 0.709 | 0.585 |
| abl (Guo-style head removal) | 0.244 | 0.779 | 0.709 | 0.356 |
| rec:0.5 (recency) | 0.331 | 0.816 | 0.689 | 0.433 |
| win:4096 (sliding window, SleepGate stand-in) | 0.586 | 0.694 | 0.553 | 0.609 |
P − X, cluster CIs: vs V conflict +0.058 [+0.034, +0.079], static +0.020 [+0.003, +0.041], overall +0.050 [+0.033, +0.064]; vs rii:20
conflict +0.054 [+0.023, +0.084], static +0.058 [+0.031, +0.085], rm +0.223 [+0.110, +0.326]; vs abl conflict +0.305 [+0.273, +0.336],
overall +0.284; vs rec:0.5 conflict +0.218 [+0.171, +0.262], overall +0.207; vs win:4096 conflict **−0.037 [−0.071, −0.005]** (window
is better on conflict), static +0.289 [+0.231, +0.350], rm +0.379, overall +0.031 [−0.003, +0.066] (not significant).
**S2 PI seeds 300–319:** base 0.050, P 0.076 (P − base +0.026 [−0.020, +0.074], seed bootstrap), V 0.609 (+0.559 [+0.414, +0.697]).
As predicted from dev, P does nothing on single-token-key PI; V (short cue) does.
**S3 MAB FC sh_6k official test (66 q, 53 conflict):** base 0.515, P 0.606, +0.091 [−0.015, +0.197] (paired bootstrap; not significant at n=66).
**S4 Llama-3.1-8B-Instruct FC-fresh v2, arm L = g:cw5d4+frz:80:src:q:** conflict 0.518 → 0.627, **+0.109 [+0.068, +0.146]** (12/14 ctx);
static 0.956 → 0.969 (+0.014 [−0.007, +0.034]); rm 0.951 → 0.951; overall +0.089 [+0.056, +0.118].
**Caveats:** P was selected post hoc (after the S2/S3/S4 rules all ended without a confirmation); G is its first fresh test. P fails on
synthetic PI (S2). The Llama arm differs from P (no sink), chosen by the preregistered rule on dev. Static questions in FC v2 reuse fact
sentences seen in F (never used for tuning). win:4096 beats P on conflict accuracy but destroys static/re-mention memory.
**G4 diagnostic (52a_G4diag, logged deviation, run after unblinding):** β=0 GPrefix (same arm, mechanism off) gives outputs identical
to P on all 100 GSM8K and all 100 MMLU items (0 differences each), and differs from base on exactly the same item per task. So the
GSM8K/MMLU differences come from the GPrefix prefill split (T−1 + 1) in bf16, not from inhibition: on these prompts P ≡ mechanism-off.
The G4 premise should have read "P's outputs equal its β=0 control"; that holds.

## PREREGISTRATION H (generalisation of the frozen G arms; fixed 2026-12-07 ~07:30, BEFORE any H data is run)
Purpose: test the shortcomings of G that more data can settle — G's arm was selected post hoc on Qwen2.5-7B; only two model families;
the official MemoryAgentBench gain was not significant (n=66); Llama's arm was never harm-tested. No arm, β, cue length, head count or
scorer is changed: P = g:cw5d4+frz+csk4:80:src:q and L = g:cw5d4+frz:80:src:q exactly as in G (k=16 top induction heads, label-free).
**Models.** Qwen2.5-7B-Instruct (Q7, arm P, from G), Llama-3.1-8B-Instruct (L8, arm L, from G), and two families never used in this
project: Mistral-7B-Instruct-v0.3 (M7) and Qwen2.5-14B-Instruct (Q14). (OLMo-3 and Gemma use sliding-window layers, which the rif
attention does not implement, so they are excluded in advance.)
**Arm choice for M7 and Q14 (dev only, the G-S4 rule unchanged):** heads from repeated random tokens (scripts/pi_heads.py); on FC-fresh
v1 DEV contexts 0–7 run base, P, L; the arm is the one with the higher dev conflict accuracy among those whose static drop vs base is
≤ 0.05; if neither qualifies, L. Applied and logged before the test tasks for that model are queued.
**Test data** (fresh for every model/arm pair below; checked: no result file contains them for these arms):
* FC-fresh v2 (14 contexts, split test2) — used in G for Q7/L8 only; for M7 and Q14 it has never been run.
* HotpotQA distractor validation, rii_harm.py --split test --seed 3 --n 1000 --exclude 1:200 2:1000/1:200 (disjoint from C4, F and G;
  verified: 0 overlap with each), EM.
* MemoryAgentBench FactConsolidation official test questions (upd_run --qs test, index % 3 ≠ 0) at sh_6k and sh_32k. sh_32k test
  questions were run in R for base/rii/abl/rec/win only (never for P or L); the (Q7, sh_6k, P) cell was unblinded in G and is excluded.
* LongMemEval knowledge-update (oracle, 78 q), judged by local Qwen2.5-14B-Instruct with the official KU template (as in R).
**Primary hypotheses:**
* H1 (M7 and Q14, each): FC-fresh v2 conflict accuracy, arm − base, 95% cluster CI over 14 contexts > 0 (ff_analyze.py).
* H2 (M7, Q14 and L8, each): HotpotQA EM non-inferiority, lower 95% paired bound of arm − base > −0.05 (harm_analyze.py, n=1000).
* H3 (M7 and Q14, each): FC-fresh v2 static accuracy non-inferiority, lower 95% cluster bound > −0.05.
* H4 (pooled external benchmark): MAB FC conflict questions, strata = {Q7 sh_32k, L8 sh_6k, L8 sh_32k, M7 sh_6k, M7 sh_32k, Q14 sh_6k,
  Q14 sh_32k}, arm − base pooled over questions, 95% stratified paired bootstrap CI > 0 (scripts/pool_analyze.py --subset conflict,
  written and committed before the data).
"Generalises to new model families" is claimed only if H1–H3 hold for both M7 and Q14; per-model outcomes are reported regardless.
**Secondary (reported whatever the outcome):** MAB static questions pooled (same strata, --subset static); per-stratum MAB numbers;
LongMemEval KU for all four models, pooled (pool_analyze over judged files) and per model; FC-fresh v2 re-mention questions.
**Fixed in advance:** only the attention chunk size may change, and only on out-of-memory (same arithmetic); anything else is a logged
deviation. No re-run, re-seed, scorer or rule change after unblinding. Estimated cost ≈ 16 GPU-hours on ≤ 2 GPUs (the authors asked on
2026-12-07 to keep working and fix all shortcomings rigorously).

**Correction (found 2026-12-07 ~08:00, dev data only):** --exclude used to redraw each excluded sample without that sample's own
excludes. The seed-5 HotpotQA dev sample (S4 step 2, F2's dev check; drawn with --exclude 3:300 4:1000) therefore excluded the wrong
seed-4 set and shares 20/1000 items with the actual seed-4 dev sample (S3 step 2). No test sample is affected: F, G and H test samples
were checked against the result files (0 overlap). rii_harm.py now takes nested excludes (S:N/S2:N2/…), verified to reproduce the
seed-3/4/5 dev and the G test samples exactly.

## P23 (dev): cue length measured in information, not tokens — added 2026-12-07 ~08:10 before any P23 result; selection rule S5
Diagnostic (tokenizer only, no model): on 30 HotpotQA dev contexts, the cue rows that a 3-token cue adds over a 5-token cue are
dominated by digit cues inside years and dates (" 19" ×248, " 20" ×126, " in 1" ×75, "201", "199", …: Qwen splits numbers into single
digits) and phrases (" is a ", ". The film"), which matches the residual harm (wrong dates and entities). On PI the added rows are the
update cues "; bug:", "; landform:" — short in tokens but carrying a content word. A fixed token count is the wrong unit (and is
tokenizer-dependent). New gate **ciXdD** (std/rif.py; tests/test_rif.py::test_cue_information_gate_definition and the GPrefix exactness
test, 23/23 pass): row s adds its attention to j only if j lies within D tokens after an earlier occurrence e of the context ending at s
and the matched suffix (≤ 8 tokens) carries ≥ X/10 nats, Σ_k −log p_model(x_{s−k} | x_<s−k) under the unmodified model. Study phase
only (requires :q).
Arms (Qwen2.5-7B, β=80, D=4, frz+csk4, :q; nothing else changed from P): C30 g:ci30d4+frz+csk4:80:src:q, C45 ci45, C60 ci60, C80 ci80.
Same dev data as P17–P22 (PI seeds 0–4, FC-fresh v1 dev ctx 0–7, HotpotQA dev seed 3 n=300), with base re-run in each task.
**S5 (fixed now):** step 1 eligibility: FC static drop ≤ 0.02, re-mention drop ≤ 0.10, HotpotQA seed-3 Δ ≥ −0.02 (S3/S4 bars), and
PI ≥ 0.30 (the purpose of P23). Rank eligible arms by (PI − base) + (FC conflict − base); top 1 → step 2: HotpotQA dev seed 6, n=1000,
--exclude 3:300 4:1000/3:300 5:1000/3:300/4:1000 (verified 0 overlap with seeds 3/4/5), lower 95% bound of Δ > −0.03. Pass → candidate
U for a later preregistered confirmation on fresh data; no eligible arm or a step-2 failure ends P23 (reported either way).

**H deviations (logged as they happened):**
1. (09:4x) sh_32k tasks 60b (Q7) and 60e's sh_32k part (L8) ran out of GPU memory at chunk 1024 (the base arm's prefill, 40k tokens)
   → requeued as 61a/61b with --chunk 256 and PYTORCH_CUDA_ALLOC_CONF=expandable_segments (allowed by H; same arithmetic). 60e's sh_6k
   part had finished and is kept (L8 sh_6k: base conflict 0.585, L 0.547 — unblinded at this point, recorded, unchanged).
2. (before any M7/Q14 MAB task was queued or run) rif_attention now converts the attention mask to float per chunk instead of all at
   once (identical values; 23/23 tests pass) to fit 32k contexts. Memory estimate for Q14 at sh_32k (≈40k tokens): 29.5 GB weights +
   2 × 7.9 GB KV caches + 6.4 GB trace + mask/scores > 48 GB on one A6000 under any chunk size, so **the (Q14, sh_32k) stratum is dropped
   from H4** (infeasible on the hardware); H4 keeps the other six strata. Decided before any Q14 MAB data exist.
**H arm choice M7 (rule applied 2026-12-07, before any M7 test task):** FC-fresh v1 dev ctx 0–7: base 0.163 / 0.994 (conflict / static);
P 0.500 / 0.964 (drop 0.030 ≤ 0.05); L 0.364 / 0.976 (drop 0.018) → **M7 arm = P** (higher conflict).
**H arm choice Q14 (rule applied 2026-12-07, before any Q14 test task):** FC-fresh v1 dev ctx 0–7: base 0.612 / 0.994; P 0.780 / 0.982
(drop 0.012); L 0.714 / 0.994 (drop 0.000) → **Q14 arm = P**.

## RESULTS H (primary analyses run 2026-12-07 ~13:30, exactly as preregistered; LongMemEval secondary appended when judged)
Arms: Q7 P, L8 L, M7 P, Q14 P (P = g:cw5d4+frz+csk4:80:src:q, L = g:cw5d4+frz:80:src:q), frozen from G; M7/Q14 arm by the dev rule.
**All four primary hypotheses hold.** Differences are arm − base.
| hypothesis | model | base | arm | arm − base [95% CI] | bar | outcome |
|---|---|---|---|---|---|---|
| H1 FC-fresh v2 conflict (1106 q, 14 ctx) | Mistral-7B-v0.3 | 0.225 | 0.557 | **+0.332 [+0.308, +0.356]**, 14/14 ctx | CI > 0 | PASS |
| H1 | Qwen2.5-14B | 0.598 | 0.765 | **+0.167 [+0.141, +0.196]**, 14/14 ctx | CI > 0 | PASS |
| H2 HotpotQA test EM (n=1000, seed 3, disjoint from C4/F/G) | Llama-3.1-8B (L) | 0.384 | 0.393 | +0.009 [+0.001, +0.017] | lower > −0.05 | PASS |
| H2 | Mistral-7B | 0.111 | 0.106 | −0.005 [−0.016, +0.006] | lower > −0.05 | PASS |
| H2 | Qwen2.5-14B | 0.482 | 0.496 | +0.014 [+0.002, +0.027] | lower > −0.05 | PASS |
| H3 FC-fresh v2 static (294 q) | Mistral-7B | 0.993 | 0.980 | −0.014 [−0.031, +0.000] | lower > −0.05 | PASS |
| H3 | Qwen2.5-14B | 1.000 | 0.993 | −0.007 [−0.017, +0.000] | lower > −0.05 | PASS |
| H4 official MAB FC conflict, pooled (6 strata, 327 q) | all | | | **+0.110 [+0.064, +0.156]** | CI > 0 | PASS |
→ By the preregistered criterion, **the arm generalises to two new model families (Mistral, larger Qwen)**: H1–H3 hold for both.
H4 strata (conflict, base → arm): Q7 sh_32k 0.357 → 0.411; L8 sh_6k 0.585 → 0.547 (the one negative stratum); L8 sh_32k 0.429 → 0.589;
M7 sh_6k 0.302 → 0.547; M7 sh_32k 0.357 → 0.393; Q14 sh_6k 0.585 → 0.792. Secondary: MAB static pooled +0.000 [−0.043, +0.043] (69 q);
all MAB questions pooled +0.091 [+0.051, +0.131]. FC-fresh v2 re-mention: M7 0.942 → 0.932, Q14 0.981 → 0.961.
Descriptive (not preregistered): HotpotQA F1 base → arm: L8 0.601 → 0.609, M7 0.413 → 0.405, Q14 0.670 → 0.680. Mistral's EM is low
(0.111) because it answers in full sentences; F1 shows the same no-harm picture.

**Novelty re-check (2026-12-07, after H).** Searched for training-free attention-level interventions against proactive interference /
outdated in-context facts. (a) Li & Wang, ICML 2026 workshop, "Retrieval-Induced Forgetting in LLMs: A Reproducible Failure Mode and a
Verified Fix" (openreview qLUkcq5Dyn): RIF among co-present items treated as a failure; the fix is a post-hoc "list every item" prompt,
attention analysis is diagnostic only; no updates/PI — not overlapping, but the name collides: our mechanism uses retrieval-induced
inhibition as the *remedy*. (b) "Mitigating Proactive and Retroactive Interference in LLMs: A Training-Free Framework…" (Springer,
978-981-95-9507-5_12, IRBench): from the search summary, input-level (chunking with timestamps and structural cues); full text NOT read
(fetch blocked) — must be checked before any submission. (c) Known: SleepGate 2603.14517 (trained), Guo et al. 2609.38866 (head-level
redirection), Dual-Process Interference 2603.00270 (analysis). No found work inhibits attention to previously retrieved in-context
tokens via a cue-gated induction-head trace.

**P23 results (dev, Qwen2.5-7B) and S5 step 1.** PI (seeds 0–4) / FC-fresh v1 dev conflict / static / re-mention / HotpotQA seed-3 Δ:
base 0.004 / 0.313 / 1.000 / 0.967 / —; C30 **0.483** / **0.549** / 1.000 / 0.933 / −0.007 [−0.037, +0.023]; C45 0.304 / 0.543 / 0.994 /
0.933 / −0.003; C60 0.174 / 0.513 / 1.000 / 0.967 / +0.010; C80 0.052 / 0.416 / 1.000 / 0.933 / +0.007. Eligible: C30 (score 0.715),
C45 (0.530); C60/C80 fail PI ≥ 0.30. PI falls monotonically with the information threshold (the PI cue "; key:" carries ≈ 3–4 nats).
C30 PI misses 0.196 (format), old 0.226. **Top 1 → step 2: C30 = g:ci30d4+frz+csk4:80:src:q** on HotpotQA dev seed 6, n=1000.
**H secondary — LongMemEval knowledge-update (78 q, local Qwen2.5-14B judge, official KU template):** base → arm: Q7 0.718 → 0.731,
L8 0.782 → 0.769, M7 0.667 → 0.654, Q14 0.795 → 0.769; pooled −0.010 [−0.048, +0.029] (312 q). **Null.** Interpretation (post hoc,
untested): LongMemEval updates are conversational paraphrases ("I just moved to …"), so the earlier and later statements rarely share
an exact multi-token cue and the gate seldom fires. The method needs a lexically repeated cue; it does not handle paraphrased updates.
Diagnostic (tokenizer only, post hoc): on 30 LongMemEval KU histories the 5-token cue fires on 16% of rows, almost all JSON/markdown
boilerplate (`", "content": "` ×670, `"has_answer": false` ×627, `\n2. **` ×438); on FC-fresh it fires on 34% of rows, on relational
cues ("is a citizen of United", "associated with the sport of"). So on LongMemEval P inhibits formatting continuations, not stale
facts — consistent with the null. Low-information boilerplate is exactly what the P23 information gate is built to ignore.
**FC-fresh v3 built (2026-12-07 ~15:10, CPU, no model; scripts/fcfresh_build_v3.py, seed 20261208):** v1/v2 used up the pool's natural
two-version slots, so v3 makes new conflicts as MAB/MQuAKE do — an original single-version fact followed later by a counterfactual
with the same template and another object of that relation (re-parsed to check). Sources exclude official-MAB-asked slots and v1 dev
statics; 9 contexts (split test3) × 455 facts; 711 conflict / 189 static / 47 re-mention questions; no conflict question was ever asked
in v1/v2 (asserted). Built for the next confirmation; no model has seen it.
**S5 step 2 (HotpotQA dev seed 6, n=1000, disjoint from seeds 3/4/5):** base 0.599, C30 0.595, Δ −0.004 [−0.021, +0.013] (37 arm-only,
41 base-only) → lower bound > −0.03 → **C30 passes; U = g:ci30d4+frz+csk4:80:src:q is the candidate for confirmation I.** Unlike F2/P,
U was selected by a rule written before its data (S5), not post hoc.
**Exploratory mechanism control (dev, FC-fresh v1 ctx 0–7):** the same gated arm P driven by k=16 matched random low-induction heads
(gr:): Qwen7B conflict 0.318 (base 0.313, P 0.554); Mistral 0.136 (base 0.163, P 0.500). The gain needs the induction heads.

## PREREGISTRATION I (confirmation of U, selected by rule S5) — fixed 2026-12-07 ~16:00, BEFORE any I data is run
**Arm U = g:ci30d4+frz+csk4:80:src:q** (Qwen2.5-7B-Instruct, k=16 top induction heads, β=80): context row s adds its attention to j only
if j lies within 4 tokens after an earlier occurrence e of the context ending at s and the matched suffix (≤ 8 tokens) carries ≥ 3.0
nats of surprisal under the unmodified model; a firing row also adds its sink attention (csk4); query and generated rows add nothing.
Claim under test: **one training-free arm both removes proactive interference in key-value streams and improves realistic knowledge
updates, without harm** — the shortcoming of G/H's P (PI +0.026).
**Fresh data** (checked: in no result file): PI-LLM seeds 400–419 (46 keys, U=24); FC-fresh v3 (9 contexts, split test3, counterfactual
updates, 711 conflict / 189 static / 47 re-mention q); HotpotQA validation, rii_harm.py --split test --seed 4 --n 1000 --exclude 1:200
--exclude-ids G_hot_0/1, H_hot_q14_0/1 (verified disjoint from C4, F, G and H samples).
**Primary (Qwen2.5-7B; all four must hold for the claim):**
* I1 PI seeds 400–419: U − base > 0, 95% stream-bootstrap CI (rii_analyze.py, strict scorer).
* I2 FC-fresh v3 conflict: U − base, 95% cluster CI over 9 contexts > 0 (ff_analyze.py).
* I3 HotpotQA test EM: lower 95% paired bound of U − base > −0.05 (harm_analyze.py, n=1000).
* I4 FC-fresh v3 static: lower 95% cluster bound of U − base > −0.05.
**Secondary (reported whatever the outcome; "beats" only where a CI excludes 0):**
* S1 Qwen7B, same data: P (U vs P on PI and FC v3 conflict); baselines on FC v3: win:4096, rec:0.5, abl, rii:20:src.
* S2 other models, PI 400–419 and FC-fresh v3, base vs the U variant fixed now by analogy with H's dev outcome (csk helps M7/Q14 and
  collapses Llama): M7 and Q14 U; L8 U' = g:ci30d4+frz:80:src:q. Report per model; no dev tuning of θ per model.
* S3 Qwen7B U on official MAB FC sh_6k/sh_32k test and LongMemEval KU (data seen with other arms; U compared with the base rows of
  G/H on identical prompts — greedy base is deterministic — and judged as in H). Hypothesis from the H diagnostic: U ignores JSON
  boilerplate, so LongMemEval may move; this is exploratory.
No re-run, re-seed, scorer or rule change after unblinding; deviations logged. Estimated ≈ 11 GPU-hours on ≤ 2 GPUs.

## PREREGISTRATION J (U on the official MemoryAgentBench FactConsolidation, across models) — fixed 2026-12-07 ~17:40, BEFORE any J data
Motivation: in I (S3, exploratory) U improved Qwen7B MAB sh_6k conflict +0.226 [+0.075, +0.377] where P was n.s.; that stratum is
now seen and is **excluded** from J. Arms fixed as in I/S2, no re-tuning: U = g:ci30d4+frz+csk4:80:src:q (Qwen7B, M7, Q14),
U' = g:ci30d4+frz:80:src:q (L8). Scoring and prompts unchanged (scripts/upd_run.py; substring match, max_new 16).
* **J1 (primary)** — official FC single-hop, test questions (idx % 3 ≠ 0), conflict subset, 5 strata on which U has never run:
  M7 sh_6k, M7 sh_32k, Q14 sh_6k, L8 sh_6k, L8 sh_32k. U (U' for L8) vs the base rows of H's files for the same model/stratum
  (greedy base on identical prompts; prompt identity checked by question text before analysis). Pooled stratified paired bootstrap
  (scripts/pool_analyze.py --subset conflict, B=10000, seed 0): **pass if the 95% CI lower bound > 0**. Note: P's results on these
  strata are known (H4); U was fixed before J.
* **J2 (primary, fully fresh data)** — official FC multi-hop factconsolidation_mh_6k (all 100 questions; no arm has ever run on mh),
  base vs U/U' for Qwen7B, M7, Q14, L8, run fresh in J. Pooled over the 4 models: **pass if the 95% CI lower bound > 0**.
* Secondary (reported whatever the outcome): per-stratum differences; J1 static subset pooled (harm check, lower bound reported);
  mh_32k for Qwen7B, M7, L8 (Q14 32k infeasible, as in H), base vs U, pooled and per model; all 4 models' mh_6k per model.
No re-run, re-seed, scorer or rule change after unblinding; deviations logged. Estimated ≈ 4 GPU-hours on ≤ 2 GPUs.

## RESULTS I (unblinded 2026-12-07 ~17:30; analyses exactly as preregistered) — **all four primaries PASS**
Arm U = g:ci30d4+frz+csk4:80:src:q, Qwen2.5-7B-Instruct. Arm labels in files are full arm strings (UA/PA were shell variables).
| test | base | U | U − base, 95% CI | bar | verdict |
|---|---|---|---|---|---|
| I1 PI seeds 400–419 (strict, n=20 streams) | 0.017 | 0.733 | **+0.715 [+0.655, +0.771]** (20/20 streams better) | CI > 0 | PASS |
| I2 FC-fresh v3 conflict (711 q, 9 ctx) | 0.350 | 0.588 | **+0.238 [+0.195, +0.277]** (9/9 ctx) | CI > 0 | PASS |
| I3 HotpotQA test EM (n=1000, 1000 distinct ids, 0 overlap with G/H) | 0.489 | 0.473 | −0.016 [−0.034, +0.002] | lo > −0.05 | PASS |
| I4 FC-fresh v3 static (189 q) | 1.000 | 0.989 | −0.011 [−0.032, 0.000] | lo > −0.05 | PASS |
S1 (Qwen7B, same data):
* P on PI: 0.037 (+0.020 [−0.005, +0.058], n.s., replicating G's PI failure of P); **U − P on PI +0.696 [+0.636, +0.755]**.
* FC v3 conflict: P 0.579, U − P +0.008 [−0.014, +0.038] (tie); static tie.
* Re-mentioned statics (rm, 47 q): base 0.979, U 0.830 (−0.149 [−0.200, −0.077]), P 0.894 (−0.085). **A real cost of U.** Post-hoc
  look at the 7 U-only losses: mostly answers taken from another subject's fact of the same relation (e.g. NBC → "American
  Broadcasting Company", Briley → Cameron) — not tuned on.
* Baselines, FC v3 conflict / static: win:4096 0.577 / 0.661 (U − win conflict +0.011 [−0.023, +0.042], static +0.328 [+0.265, +0.402]);
  rec:0.5 0.312 / 0.751; abl 0.259 / 0.794; rii:20:src (ungated) 0.487 / 0.942 (U − rii conflict +0.101 [+0.063, +0.132]).
  Only U (and P) improve conflict while keeping statics; the sliding window matches U on conflict by forgetting statics.
S2 other models, base → U (U' for Llama), FC v3 conflict / static / PI:
* Mistral-7B (U): conflict 0.208 → 0.692 (+0.484 [+0.435, +0.526]); static 0.989 → 0.974 (−0.016 [−0.032, 0]); PI 0.012 → 0.085
  (+0.073 [+0.003, +0.161]; miss rate rises to 0.37 — format failures).
* Llama-3.1-8B (U'): conflict 0.481 → 0.792 (+0.311 [+0.266, +0.359]); static 0.968 → 0.974; rm unchanged; PI 0.018 → 0.110
  (+0.091 [+0.039, +0.145]).
* Qwen2.5-14B (U): conflict 0.644 → 0.783 (+0.139 [+0.115, +0.173]); static 1.000 → 0.979 (−0.021 [−0.037, −0.005]); rm 1.000 → 0.936
  (−0.064); **PI 0.097 → 0.763 (+0.666 [+0.618, +0.713], 20/20 streams)** (filled in after the task finished, 18:01).
So the large PI rescue holds on both Qwen models (7B, 14B); on the other families U gives significant but small PI gains, and large FC gains.
S3 (exploratory; base rows from G/H files, question text verified identical for all 66/66/78 items):
* MAB sh_6k conflict: 0.396 → 0.623, **+0.226 [+0.075, +0.377]** (n=53); U − P +0.113 [+0.038, +0.208]. Static 1.000 → 0.923 (n=13).
* MAB sh_32k conflict: 0.357 → 0.339, −0.018 [−0.107, +0.071] (n.s.). Pooled 6k+32k conflict +0.101 [+0.018, +0.183].
* LongMemEval KU (judged): 0.718 → 0.756, +0.038 [−0.051, +0.115] (n.s.; P was null too).
Caveats: GPU use ≈ 11 h (> 6 h ask-first line; approved by the authors); rm cost;
HotpotQA point estimate −1.6 pt; LME and 32k null; the IRBench Springer chapter is still unread (fetch blocked).

## RESULTS J (unblinded 2026-12-07 ~18:20; analyses as preregistered) — **J1 PASS, J2 FAIL**
Prompt/gold identity of U rows vs H base rows verified for all 5×66 items.
* **J1 official MAB FC single-hop conflict, 5 strata U never ran on: pooled +0.181 [+0.125, +0.236], n=271 → PASS.**
  Per stratum base → U: M7 6k 0.302 → 0.660; M7 32k 0.357 → 0.482; Q14 6k 0.585 → 0.774; L8 6k 0.585 → 0.604; L8 32k 0.429 → 0.643.
* **J2 official MAB FC multi-hop mh_6k (fresh, 4 models): pooled +0.003 [−0.018, +0.025], n=400 → FAIL.** Base is at the floor
  (Q7 0.08, M7 0.02, Q14 0.08, L8 0.07): with 16 answer tokens and no reasoning the models cannot do two hops, so latest-fact
  selection does not show up. U neither helps nor hurts.
* Secondary: mh_32k (Q7, M7, L8) pooled −0.003 [−0.020, +0.013] (bases 0.02–0.05, floor).
* **Secondary harm finding: J1 static subset pooled −0.119 [−0.203, −0.034], n=59** (M7 6k 1.000 → 0.692, L8 6k 0.923 → 0.769; Q14 and
  L8 32k unchanged). On the same strata P's static change is −0.017 [−0.051, 0.000].
* Exploratory (not preregistered), U vs P on the J1 strata: conflict +0.059 [+0.018, +0.100], static −0.102 [−0.203, 0.000]; P vs base
  conflict +0.122 [+0.074, +0.173].
Overall picture after I + J: U > P on interference (PI, official MAB conflict) but U pays more on static/re-mentioned facts
(FC v3 rm −0.149 Q7, MAB static −0.119 pooled). The static cost is now the main open shortcoming.

## P24 (dev): competition-dependent inhibition — new episode (ne) and active competitor (cpN) — added 2026-12-07 ~19:45, BEFORE any P24 data
Motivation (post-hoc diagnostic of J's 7 MAB static losses, test data, labelled): U inhibits (i) the continuation of an earlier copy
of a *re-mentioned value* ("University of California[, Berkeley]", "rugby[ union]" → truncated answers) and (ii) the value of
*another subject's* fact sharing a relation phrase ("Hermione Granger was performed by" → inhibits "Ellen Pompeo" of "Meredith Grey
was performed by Ellen Pompeo"; "…was born in the city of" → Beirut lost). A relation choice (~30 options, ≈3.4 nats) and a PI key
(46 options, ≈3.8 nats) carry the same cue information, so no ci threshold can separate them (P23's θ sweep traded PI away).
Retrieval-induced forgetting is **competition-dependent** (Anderson, Bjork & Bjork 1994; Anderson 2003): only items that compete
during retrieval are suppressed; consistent re-exposure is not suppression. Two new parts of the ci gate (std/rif.py), both applied per
earlier occurrence e (j = e+1+d) that the ci condition matched:
* **ne** (new episode): x_{s+1} ≠ x_{e+1} — the current episode continues differently from the earlier one (an update, not a
  re-mention). Uses x_{s+1}, so row s is resolved one token later (existing pending-row machinery; the trace is exclusive, so row s only
  affects rows > s, which already see x_{s+1}: causal).
* **cpN** (competitor active): p_model(x_{e+1} | x_≤s) ≥ N/1000 under the unmodified model — the old continuation is actually
  activated by the current cue. A *threshold*, unlike P20's pc (a multiplicative weight, which shrank PI rows where the model spreads
  ≈1/24 over old values): after a PI key each old value keeps p ≈ 0.01–0.1; after "Hermione Granger was performed by" the other
  subject's value should be far below 0.001.
Tests (24/24 pass): test_cue_information_ne_cp_definition (brute force incl. csk), GPrefix exactness for ci20d3+ne+csk2+frz,
ci20d3+cp17+csk2+frz, ci20d3+ne+cp16+frz (tiny-model thresholds).
**New data (scripts/fcsynth_build.py → ext/upd/fcfresh/fcsynth.json, built before any model saw it):** FC-synth, MAB format with
fictional subjects, MAB's relation/question templates and real objects; per context 120 conflict + 140 static + 40 re-mentioned slots
(460 facts), 60 conflict / 40 static / 40 rm questions. Contexts 0–3 "sdev" (P24 selection), 4–13 "stest" (reserved for confirmation K).
**Arms** (all = U plus parts; β 80, D 4, frz, csk4, :q): U; A1 ci30d4+ne; A2 ci30d4+cp10; A3 ci30d4+cp1; A4 ci30d4+ne+cp1;
A5 ci30d4+ne+cp10. **Dev data:** Qwen7B: PI seeds 0–4; FC-fresh v1 dev ctx 0–7; FC-synth sdev; HotpotQA dev seed 3 n=300.
Mistral-7B: FC-synth sdev and PI seeds 0–4 (M7 showed the largest MAB static loss). base and U re-run in every task.
**Selection rule S6 (fixed now):**
1. Eligible (Qwen7B, vs base): PI ≥ 0.36 (¾ of U's P23 dev 0.483); FC v1 dev conflict gain ≥ ¾ of U's gain in this run;
   FC v1 static drop ≤ 0.02; HotpotQA seed-3 Δ ≥ −0.02.
2. Objective: static cost C = Σ over {Q7, M7} of (static drop + rm drop) on FC-synth sdev. Eligible arms with C ≤ C(U) − 0.03 are
   ranked by C (ties within 0.01 → larger Q7 PI + FC v1 conflict gain). If none qualifies, P24 ends and U stays the method.
3. Step 2: top arm on HotpotQA dev seed 7, n=1000, --exclude-ids of every earlier dev HotpotQA file (p9, p11, p17, s3, s4/f2, s5);
   lower 95% bound of Δ > −0.03. Failure → the next ranked arm once; then stop.
Passing arm → PREREGISTRATION K on fresh data (FC-synth stest, PI seeds 500–519, HotpotQA test seed 5, 4 models).
Estimated ≈ 4 GPU-hours.

**P24 dev results (unblinded 2026-12-07 ~22:00; S6 applied as written).** Qwen7B (PI strict seeds 0–4; FC v1 dev ctx 0–7 conflict /
static / rm; HotpotQA dev seed 3 n=300 Δ) and FC-synth sdev static / rm for Q7 and M7 (base Q7 0.912 / 0.956, M7 0.856 / 0.963):
| arm | PI | FC v1 conf / stat / rm | Hot Δ | synth Q7 stat / rm | synth M7 stat / rm | eligible | C |
|---|---|---|---|---|---|---|---|
| base | 0.004 | 0.313 / 1.000 / 0.967 | — | 0.912 / 0.956 | 0.856 / 0.963 | | |
| U | 0.483 | 0.549 / 1.000 / 0.933 | −0.007 | 0.794 / 0.906 | 0.637 / 0.831 | ref | 0.519 |
| A1 +ne | 0.517 | 0.472 / 1.000 / 0.867 | −0.007 | 0.838 / 0.925 | 0.706 / 0.906 | no (conflict gain 0.159 < 0.177) | 0.344 |
| A2 +cp10 | 0.387 | 0.559 / 1.000 / 0.967 | +0.000 | 0.819 / 0.894 | 0.688 / 0.900 | yes | **0.386** |
| A3 +cp1 | 0.509 | 0.551 / 1.000 / 0.967 | +0.003 | 0.794 / 0.906 | 0.669 / 0.881 | yes | 0.437 |
| A4 +ne+cp1 | 0.004 | 0.457 / 1.000 / 0.900 | +0.003 | 0.844 / 0.925 | 0.719 / 0.925 | no (PI) | 0.287 |
| A5 +ne+cp10 | 0.004 | 0.446 / 1.000 / 0.900 | +0.007 | 0.869 / 0.938 | 0.756 / 0.925 | no (PI) | 0.205 |
FC-synth conflict (Q7 / M7): base 0.721 / 0.758; U 0.858 / 0.779; A2 0.842 / 0.800; A3 0.867 / 0.792. M7 PI (strict) is 0.000 for
every arm on dev seeds 0–4 (no information there). Reading: cp10 cuts U's static cost by 26% (0.519 → 0.386) at the price of some PI
(0.483 → 0.387); it does not remove it (M7 synth static still −0.17). ne alone removes more static cost but loses FC conflict; ne+cp
together kill PI (unexplained; recorded). **S6 step 1 → A2 = g:ci30d4+cp10+frz+csk4:80:src:q** (next: A3). Step 2 queued: HotpotQA dev
seed 7, n=1000, --exclude-ids p9/p11/p17/s3/s4/f2/s5 dev files.

## PREREGISTRATION K (fix of U's static cost) — fixed 2026-12-07 ~22:15, BEFORE any K data and BEFORE the S6 step-2 result
**Arm W** = the S6 winner: A2 g:ci30d4+cp10+frz+csk4:80:src:q if it passes step 2, else A3 g:ci30d4+cp1+frz+csk4:80:src:q if it
does; if neither passes, K is not run. Llama: W' = W without csk4 (as U'/L). U and U' as in I/J.
Claim under test: **competition-dependent gating (cp) reduces RII's cost on unchanged facts while keeping its interference benefits.**
**Fresh data:** FC-synth stest (contexts 4–13; 400 conflict / 400 static / 400 rm questions per model; no model has seen them);
PI seeds 500–519 (unused, checked); HotpotQA test seed 5, n=1000, --exclude-ids F_harm_hot, G_hot_0/1, H_hot_q14_0/1, I_hot_q7_0/1
(C4 excluded automatically).
**Primary (all must hold):**
* K1 FC-synth stest, static ∪ rm questions, **W − U** pooled over Qwen7B and Mistral-7B (scripts/k_analyze.py, context-cluster
  bootstrap stratified by model, B=10000, seed 0): 95% CI lower bound > 0.
* K2 PI seeds 500–519, Qwen7B, W − base (rii_analyze.py strict): CI > 0.
* K3 FC-synth stest conflict, W − base pooled over Q7 and M7 (k_analyze.py): CI > 0.
* K4 HotpotQA test seed 5 (Qwen7B) W − base: lower 95% bound > −0.05 (harm_analyze.py, margin 0.05).
**Secondary (reported whatever the outcome):** W − base on static ∪ rm pooled (the remaining cost; no bar); W − U on PI and on
FC-synth conflict; per-model numbers; Llama-3.1-8B base / U' / W' on FC-synth stest and PI 500–519; exploratory: W on official MAB
sh_6k (Q7, M7) vs the base/U rows of earlier files (seen data).
No re-run, re-seed, scorer or rule change after unblinding; deviations logged. Estimated ≈ 6–7 GPU-hours on ≤ 2 GPUs (run under the
approved by the authors; noted as over the 6 h ask-first line).
**S6 step 2 (2026-12-07 ~22:50):** A2 on HotpotQA dev seed 7, n=1000 (1000 distinct ids, 0 overlap with every earlier dev file):
base 0.611, A2 0.610, Δ −0.001 [−0.015, +0.014] > −0.03 → **PASS. W = g:ci30d4+cp10+frz+csk4:80:src:q** (Llama W' = ci30d4+cp10+frz).
K tasks 93a–94b queued.

## RESULTS K (unblinded 2026-12-08 ~00:15; as preregistered) — **K1–K4 PASS, but the fix is small**
Fresh data checks: FC-synth stest 10 contexts × (600 conflict, 400 static, 400 rm) per model; HotpotQA test seed 5: 1000 distinct ids,
0 overlap with F/G/H/I samples.
| test | result | bar | verdict |
|---|---|---|---|
| K1 static ∪ rm, W − U (Q7 + M7 pooled) | +0.019 [+0.005, +0.033] (Q7 +0.019, M7 +0.019), n=1600 | lo > 0 | PASS |
| K2 PI seeds 500–519, W − base (Q7) | 0.026 → 0.420, +0.393 [+0.299, +0.488] | CI > 0 | PASS |
| K3 FC-synth conflict, W − base (pooled) | +0.073 [+0.048, +0.098] (Q7 0.647 → 0.780, M7 0.757 → 0.770) | CI > 0 | PASS |
| K4 HotpotQA test seed 5, W − base | 0.466 → 0.463, −0.003 [−0.020, +0.014] | lo > −0.05 | PASS |
Secondary (no bars): W − base on static ∪ rm −0.108 [−0.122, −0.094] (U −0.127 [−0.142, −0.110]); W − U conflict +0.003
[−0.014, +0.021]; **W − U on PI −0.312 [−0.387, −0.239]** (U 0.732, replicating I). Per model base / U / W: Q7 conflict 0.647 /
0.772 / 0.780, static 0.905 / 0.782 / 0.805, rm 0.988 / 0.938 / 0.953 (overall 0.750 / 0.776 / 0.790); M7 conflict 0.757 / 0.772 /
0.770, static 0.892 / 0.657 / 0.688, rm 0.945 / 0.845 / 0.853 (**overall 0.811 / 0.726 / 0.737: net harm for Mistral**).
**Reading (honest):** cp is a statistically real but small fix (+0.019) bought with a large PI loss; the static cost is not solved.
With fictional subjects the base model already resolves most updates (no parametric prior to fight), so the static cost dominates for
Mistral. Post-hoc mechanism hypothesis (to be tested on dev only): a repeated high-information *subject name* alone passes the ci
threshold, and the inhibited window after its earlier occurrence holds that fact's predictable *relation template* ("was born in the"),
so a different fact about the same subject loses its key. U keeps being the method of record for interference; W is not adopted.

## P25 (dev): inhibit episodic content, spare the schema — part svN — added 2026-12-08 ~00:35, BEFORE any P25 data
Hypothesis (from RESULTS K, post hoc): the static cost comes from inhibiting *predictable template tokens* (a relation phrase after a
repeated subject name), which other facts about the same subject need as their retrieval key. In retrieval-induced forgetting the
suppressed unit is the retrieved *item*, not the shared category/schema. Part **svN** of the ci gate: the window token j is inhibited
only if its own surprisal under the unmodified model, −log p(x_j | x_<j), is ≥ N/10 nats (episodic content: values, names; templates
are predictable after their first few occurrences). Tested (25/25): test_cue_information_sv_definition (brute force incl. csk), GPrefix
exactness for ci20d3+sv30+csk2+frz. Risk recorded in advance: multi-token old values have predictable tails, which P17 showed can
bring a truncated old value back (PI).
**Arms** (U plus parts; Qwen7B and M7): B1 ci30d4+sv20, B2 ci30d4+sv40, B3 ci30d4+sv60, B4 ci30d4+sv40+cp10 (all +frz+csk4, β 80, :q).
**Dev data** as P24 (PI seeds 0–4 Q7; FC v1 dev ctx 0–7 Q7; FC-synth sdev Q7, M7; HotpotQA dev seed 3 n=300 Q7). base and U rows
are taken from the P24 files (identical prompts/items; greedy; U's code path is unchanged by the sv addition) — question/item identity
checked before analysis. **Fresh confirmation data built now (before any P25 result):** FC-synth-2 (scripts/fcsynth2_build.py,
ext/upd/fcfresh/fcsynth2.json; 10 contexts "stest2", seed 20261212, 2004 subjects, 0 overlap with FC-synth).
**Selection rule S7 (fixed now):** eligibility exactly as S6 step 1 (PI ≥ 0.36; FC v1 conflict gain ≥ ¾ of U's 0.236; FC v1 static
drop ≤ 0.02; HotpotQA seed-3 Δ ≥ −0.02) **and** a meaningful fix: C ≤ C(U) − 0.10 = 0.419 (C as in S6, FC-synth sdev, Q7 + M7;
C(U) = 0.519 from P24). Rank by C (ties within 0.01 → larger PI + conflict gain). Step 2: HotpotQA dev seed 8, n=1000, --exclude-ids
of every earlier dev file incl. s6; lower bound > −0.03; failure → next arm once. No eligible arm → P25 ends; the static cost is
reported as the method's main limitation.

**P25 dev results (unblinded 2026-12-08 ~02:47; S7 applied as written).** Item identity checked (FC-synth sdev 240/160/160 per
model, FC v1 dev 632/168/30, PI seeds 0–4 same (U, T), HotpotQA 300 ids) — base/U rows from P24 reproduce the P24 table.
| arm | PI | FC v1 conf / stat / rm | Hot Δ | synth Q7 stat / rm | synth M7 stat / rm | C | synth conflict Q7 / M7 | eligible |
|---|---|---|---|---|---|---|---|---|
| U | 0.483 | 0.549 / 1.000 / 0.933 | −0.007 | 0.794 / 0.906 | 0.637 / 0.831 | 0.519 | 0.858 / 0.779 | ref |
| B1 +sv20 | 0.326 | 0.302 / 1.000 / 0.867 | +0.007 | 0.825 / 0.944 | 0.675 / 0.931 | 0.312 | 0.854 / 0.804 | no (PI; gain −0.011) |
| B2 +sv40 | 0.139 | 0.267 / 1.000 / 0.867 | +0.017 | 0.838 / 0.944 | 0.806 / 0.938 | 0.162 | 0.821 / 0.838 | no (PI; gain −0.046) |
| B3 +sv60 | 0.117 | 0.277 / 1.000 / 0.867 | +0.017 | 0.881 / 0.950 | 0.831 / 0.950 | 0.075 | 0.796 / 0.808 | no (PI; gain −0.036) |
| B4 +sv40+cp10 | 0.091 | 0.282 / 1.000 / 0.867 | +0.013 | 0.844 / 0.938 | 0.831 / 0.950 | 0.125 | 0.842 / 0.829 | no (PI; gain −0.032) |
**S7 → no eligible arm; P25 ends. The static cost stays the method's main reported limitation.** Reading: restricting inhibition to
high-surprisal window tokens removes most of the static cost (C 0.519 → 0.075) but also removes *all* of the FC v1 (real-entity)
conflict benefit and most of PI. The tokens whose inhibition helps are themselves predictable — on real entities the stale value is
the model's parametric/primed continuation, and in PI the old value is predictable after its earlier occurrences — so benefit and
cost are carried by the same low-surprisal tokens and a surprisal split cannot separate them. (On fictional FC-synth subjects the sv
arms keep conflict accuracy, consistent with "no prior to fight there".) The K hypothesis "cost = template tokens" is therefore not
supported as a separable cause. **Correction (arithmetic, P24 table):** C for A1 is 0.312 (logged 0.344) and for A4 0.275 (logged
0.287), A3 0.438, A5 0.200, A1 gain 0.158; both arms were ineligible, so S6/K are unaffected. No further static-cost dev round is
planned (P9–P25 = 17 dev rounds; see the variant count in the summary).

## PREREGISTRATION L (baselines, new model family, mechanism control, natural boundary) — fixed 2026-12-08 ~01:20, BEFORE any L data
Method of record: **U = g:ci30d4+frz+csk4:80:src:q** (W was not adopted after K). New code (before data): std/variants.py
(--order rev: facts newest first, serial numbers kept — "structured context ordering", suggested but untested in arXiv 2603.00270;
--cot: list the subject's facts with serial numbers, pick the newest, "Final answer:" line, max_new 384; --think: Qwen3 thinking
mode), base prompts byte-identical (checked); tests 26/26 incl. test_qwen3_architecture. STALE-12k paired (scripts/stale_build.py):
400 STALE scenarios (CC BY 4.0), old + update sessions + same-haystack distractors ≤ 12k tokens, dimension-1 yes/no probe; each
paired with a control without the update (gold yes); a yes/no-biased reader scores 0.5.
**Primary (each a separate claim, reported pass/fail):**
* L1 U vs newest-first ordering — official MAB FC sh_6k + sh_32k test, conflict, Qwen7B: U (rows of I) − base|rev, pooled
  (pool_analyze, 2 strata): CI lower bound > 0 → "U beats context reordering".
* L2 U vs chain-of-thought — same data: U − base|cot pooled: CI lower bound > 0 → "U beats CoT prompting".
* L3 complementarity — same data: U|cot − base|cot pooled: CI lower bound > 0 → "U adds to CoT".
* L4 mechanism specificity on test data — FC-fresh v3 conflict, Qwen7B and M7: U − gr (the same gated arm driven by the k matched
  random low-induction heads), k_analyze.py pooled over the two models (contexts as clusters): CI lower bound > 0.
* L5 new model family, fresh for that model — Qwen3-8B (non-thinking; heads from pi_heads.py; U unchanged, csk4 as for Qwen):
  FC-fresh v3 conflict U − base cluster CI > 0 (ff_analyze); and HotpotQA test seed 5 U − base lower bound > −0.05.
**Secondary (reported whatever the outcome):** Qwen3-8B PI 500–519 U − base; Qwen3-8B MAB sh_6k base / U / base|think (thinking
budget 3072 tokens; answer after </think>) with generated-token counts; FC v3 base|rev vs base and vs U (Qwen7B); per-stratum
numbers; wall-clock prefill+answer time per arm from the logs (overhead).
**Boundary test L6 (prediction stated now: no effect):** STALE-12k, Qwen7B, U − base paired accuracy (pool_analyze on 'label');
U's gate needs a lexically repeated cue and STALE's updates are paraphrased/implicit, so we predict |Δ| small with a CI covering 0.
A CI excluding 0 in either direction will be reported as such.
No re-run, re-seed, scorer or rule change after unblinding; deviations logged. Estimated ≈ 9–10 GPU-hours on ≤ 2 GPUs (over the 6 h
ask-first line; approved by the authors).
**Correction (2026-12-08 ~01:40, no data involved):** the earlier exclusion of sliding-window models ("rif attention ignores sliding
windows") was overly conservative. On transformers 5.5.3 the per-layer masks (sliding / full) reach rif_attention, and
tests/test_rif.py::test_gemma3_sliding_window shows rif == eager (full forward and cached decoding, window 8 < sequence) and GPrefix
== full recomputation with U-type gates for source heads in full and in sliding layers (27/27 pass). Gemma-3 is therefore eligible
for later confirmations.

## Exploratory (post hoc, existing confirmation data; no new runs, no bars) — RIF hallmarks and the anatomy of the cost — 2026-12-08 ~02:50
scripts/hallmark_analyze.py, scripts/hallmark_static_source.py. Per-item transitions base → U (I FC v3; K FC-synth stest). "Intrusion"
= base answers the superseded value; "other error" = any other wrong answer.
| data | intrusions fixed by U | other errors fixed by U | correct conflict items broken (→ old) | correct static/rm broken |
|---|---|---|---|---|
| Q7 FC v3 | 0.405 [0.361, 0.452] (n=454) | 0.50 (n=8) | 0.076 (0.052) | 0.038 |
| M7 FC v3 | 0.628 [0.588, 0.670] (n=551) | 0.58 (n=12) | 0.061 (0.034) | 0.026 |
| L8 FC v3 (U') | 0.641 [0.590, 0.692] (n=354) | 0.73 (n=15) | 0.050 (0.038) | 0.013 |
| Q14 FC v3 | 0.502 [0.437, 0.567] (n=247) | 0.83 (n=6) | 0.066 (0.050) | 0.030 |
| Q7 FC-synth | 0.537 [0.463, 0.610] (n=177) | 0.257 [0.114, 0.400] (n=35) | 0.075 (0.021) | 0.099 |
| M7 FC-synth | 0.620 [0.528, 0.713] (n=108) | 0.237 [0.105, 0.368] (n=38) | 0.148 (0.022) | 0.195 |
1. **Specificity (RIF hallmark: the competitor, not memory in general, is suppressed).** Where non-intrusion errors are frequent enough
   to measure (FC-synth), U repairs intrusions at ~2.3× the rate of other errors (CIs disjoint for both models). On FC v3 nearly all base
   errors are intrusions, so the comparison is uninformative there.
2. **Anatomy of the static cost.** When U breaks a correct static answer it almost never abstains (1 blank of 218); it answers a
   *different in-context value*: Q7 41/75 and M7 95/143 from a fact about another subject, 18/75 and 25/143 from another fact about the
   same subject, the rest not in context. Of the other-subject intruders, 58% (Q7) / 61% (M7) share the question's relation words
   (random context fact: 0–5%). Reading (hypothesis, untested): the cost is a loss of *subject binding* — once the subject-specific path
   is inhibited, the relation cue alone retrieves a same-relation fact of another subject (a category-cued intrusion, as in blocking).
   This is consistent with P25's failure: the cost is not carried by template tokens that a surprisal split could spare.
**Dev-variant count (multiplicity disclosure):** across all result files there are 124 distinct arm strings; ≈97 are RII mechanism
configurations tried on dev data in rounds P0–P25 (7 gate families: none/rii, pe, gpred/gpe, cue, cw (+cap, pc), ac/aw/pw, ci (+ne,
cp, sv)); the rest are baselines (rec ×5, win ×3, abl), random-head/all-head controls, and L's prompt variants. Every confirmation
(C, R, F, G, H, I, J, K, L) used data never touched in dev, so this selection affects dev numbers only; it is disclosed because the
final arm U was chosen after many trials.

## Engineering smoke test, Gemma-3-12B-it (dev data only; 2026-12-08 ~03:00) and hardware note
scripts now read layer/head counts via config.get_text_config() (identity for every text-only model used so far — checked; needed for
Gemma3ForConditionalGeneration). CPU checks on layer-truncated real checkpoints (Gemma-3-12B, 6 layers; Qwen3-30B-A3B MoE, 2 layers):
rif with the mechanism off agrees with eager in argmax at every position; lm_head(model.model(...)) equals the logits; U changes the
logits. GPU smoke (task 960, dev only): Gemma-3-12B induction heads (gm12_heads.pt) sit in the *full-attention* layers (5, 11, 17,
29, 35, 41, 47; 15 of the top 16). Dev observations (tiny n, seen before writing M, recorded so that M's prediction is honest):
FC v1 dev ctx 0 (20 questions) base conflict 0.867 / static 1.000, U 0.800 / 0.600; HotpotQA dev seed 3 (n=8) acc 0.75 both;
PI dev seed 0 (U=24): base acc 0 with old 1.000, U acc 0 with old 0.022 / miss 0.978 — U removes the old-value intrusions but
Gemma then reports an *intermediate* update instead of the newest one. **Hardware:** the GPUs are RTX A6000 48 GB, so dense models
above ~14B in bf16 (Gemma-3-27B 52 GB, Qwen3-30B-A3B 57 GB, Qwen3-VL-32B 63 GB) need multi-device rif (not implemented), and
Llama-3.3-70B in bf16 (132 GB) does not fit on the 2 GPUs we may use; no 4-bit backend is installed. The largest model tested
therefore stays Qwen2.5-14B; scale is an open limitation.

## PREREGISTRATION M (new family with sliding-window attention: Gemma-3-12B-it) — fixed 2026-12-08 03:09 (commit b301086), BEFORE any M data
Arm: **U = g:ci30d4+frz+csk4:80:src:q unchanged** (no Gemma-specific choice; heads = top-16 of gm12_heads.pt, computed on random
tokens). Base and U both run through rif (mechanism off for base). Data never run on Gemma: FC-fresh v3 test3; HotpotQA test seed 5,
n=1000, --exclude-ids as K (F_harm_hot, G_hot_0/1, H_hot_q14_0/1, I_hot_q7_0/1); PI seeds 500–509, U=24.
**Prediction stated in advance (from the dev smoke above): M1 is more likely to fail than pass** — Gemma's base already resolves most
FC conflicts and U showed a static cost; the PI prediction is fewer old-value intrusions without a gain in accuracy.
**Primary:** M1 FC v3 test3 conflict U − base (ff_analyze, context-cluster bootstrap, B=10000): CI lower bound > 0. M2 HotpotQA
U − base (harm_analyze, margin 0.05): lower bound > −0.05.
**Secondary (reported whatever the outcome):** FC v3 static and re-mention U − base; PI 500–509 accuracy and old-value rate per arm
(rii_analyze strict); wall-clock overhead. No re-run, re-seed, scorer or rule change after unblinding; deviations logged.
Estimated ≈ 3.5 GPU-hours (queued after L).

**Correction (timestamps, 2026-12-08 03:35).** Clock times written in headings since RESULTS K were estimates and some are off by up
to ~1 h (e.g. P25 design "~00:35" was committed 00:10; PREREGISTRATION L "~01:20" was committed 00:21; the sliding-window correction
"~01:40" was committed 00:23). The authoritative times are the git commit times: P25 design a71b3b1 00:10, PREREG L 2a1668b 00:21,
P25 results 963c06b 02:48, PREREG M b301086 03:09. In every case the preregistration commit precedes the first task of its data
(first P25 task log created 00:11:14 vs commit 00:10:13; first L task logs 02:16 and 02:47 vs commit 00:21; M's tasks still pending), so no ordering
claim changes.

## DEVIATION L-1 (logged 2026-12-08 18:50, BEFORE any re-run data): Qwen3-8B PI and HotpotQA ran in thinking mode
PREREGISTRATION L specified Qwen3-8B *non-thinking*. fcfresh_run/upd_run pass enable_thinking=False (std/variants.tmpl_kwargs),
but **pi_run.py and rii_harm.py did not**, so Qwen3's template opened a `<think>` block: every HotpotQA prediction is the string
"<think>" (EM 0.000 for both arms, 1000/1000 items) and every PI answer is an unfinished reasoning trace (acc 0, miss 1.0, both arms).
These outputs carry no information about U vs base. Fix: both scripts now pass VAR.tmpl_kwargs(tok, 0) (prompt byte-identical for
Qwen2.5-7B/14B, Mistral, Llama-3.1, Gemma-3 — checked; Qwen3 gets the empty think block). **Re-run, as preregistered otherwise (same
items, seeds, arms, analyses):** L_hot_q3fix_0/1 (HotpotQA test seed 5, n=1000, same exclusions) and L_pi_q3fix (seeds 500–519).
The invalid files L_hot_q3_0/1 and L_pi_q3 are kept and reported as invalid. FC v3 and MAB Qwen3 runs used the correct template.
Also fixed: tests/test_rif.py::test_multi_device drew token ids from (1000, 20000) for a 64-token tiny model (CUDA index assert in the
2-GPU job); real-model check in the same job: Qwen7B split over 2 GPUs reproduced 64/64 single-GPU predictions on FC v1 dev ctx 0.

## RESULTS L (unblinded 2026-12-08 ~18:40; analyses as preregistered except Deviation L-1)
Item identity checked (MAB: q/gold/conflict identical between I's U rows and L's rev/CoT rows, 66+66; FC v3 gr vs U rows 947/947 per
model; HotpotQA Qwen3 1000 distinct ids, 0 overlap with excluded samples; STALE 800 qids).
| test | result | bar | verdict |
|---|---|---|---|
| L1 MAB sh_6k+32k conflict, U − base newest-first (Q7) | **+0.174 [+0.073, +0.275]** (6k 0.302 → 0.623; 32k 0.304 → 0.339), n=109 | lo > 0 | **PASS** |
| L2 same, U − base CoT | **+0.128 [+0.018, +0.229]** (6k 0.377 → 0.623; 32k 0.321 → 0.339) | lo > 0 | **PASS** |
| L3 same, U+CoT − base CoT | −0.037 [−0.156, +0.083] (6k +0.019; 32k −0.089) | lo > 0 | **FAIL** |
| L4 FC v3 conflict, U − random-head gated control (Q7 + M7) | **+0.369 [+0.331, +0.403]** (Q7 +0.239, M7 +0.499), n=1422 | lo > 0 | **PASS** |
| L5a Qwen3-8B FC v3 conflict U − base | **0.115 → 0.280, +0.165 [+0.142, +0.186]** (9/9 contexts) | lo > 0 | **PASS** |
| L5b Qwen3-8B HotpotQA U − base | re-run (L-1 fix): 0.448 → 0.419, **−0.029 [−0.045, −0.013]** (n=1000) | lo > −0.05 | **PASS** (narrowly; harm significant) |
| L6 STALE-12k (boundary), U − base paired | +0.026 [+0.006, +0.046] — **prediction "no effect" falsified** | — | see below |
Secondary:
* L4 detail: the random-head arm equals base (−0.008 [−0.030, +0.013] on conflict) — the effect requires the induction heads, on test
  data. U − gr on static ∪ rm −0.021 [−0.038, −0.004] (the static cost is also head-specific).
* L6 detail: the gain comes from the *control* items (no update; gold "yes"): 0.443 → 0.522, while updated items go 0.675 → 0.647.
  U shifts Qwen7B toward "yes" (i.e. toward "the old fact still holds") — the opposite of detecting implicit updates. So STALE is
  out of scope for U as predicted; the significant paired gain is a response-bias shift, not update handling.
* MAB static with the baselines: U − base|rev −0.130 [−0.304, +0.043]; U+CoT − base CoT −0.261 [−0.478, −0.087] (n=23).
* FC v3 newest-first ordering (Q7): base|rev conflict 0.257 vs base 0.350 (−0.093 [−0.150, −0.034]) — reordering *hurts*; U − base|rev
  +0.331 [+0.259, +0.383]; static equal.
* Qwen3-8B FC v3: static 0.995 → 0.989, rm 1.000 → 0.957. MAB sh_6k (n=53 conflict): base 0.170, U 0.377 (+0.208 [+0.094, +0.321]),
  **base with thinking 0.811** (mean 706 generated tokens, median 400, 4/66 hit the 3072 budget; U answers in ≤ 16 tokens). Static 1.0
  in all three. Reasoning mode solves most of this task at ~40× the generated tokens; U is a cheap partial fix, not a substitute.
* Qwen3-8B PI 500–519: invalid (Deviation L-1); re-run: **0.171 → 0.715, +0.545 [+0.452, +0.627]** (19/20 streams better; see RESULTS L-1).
* Overhead (wall-clock, prefill + answers, from logs): Qwen3-8B FC v3 U 1.77× base; earlier Q7 1.5–1.8×.
Reading: U beats the two obvious cheap baselines (reordering, CoT prompting) on official MAB conflict and is mechanism-specific on test
data, and replicates on a fourth family (Qwen3). It does not add to CoT, and thinking-mode reasoning beats it by a wide margin.

## RESULTS M (Gemma-3-12B-it; unblinded 2026-12-08 ~18:55; as preregistered)
| test | result | bar | verdict |
|---|---|---|---|
| M1 FC v3 conflict U − base | 0.854 → 0.880, +0.027 [−0.003, +0.060] (ctx 5 better, 4 worse) | lo > 0 | **FAIL** (as predicted) |
| M2 HotpotQA test seed 5 (n=1000) | 0.509 → 0.504, −0.005 [−0.019, +0.009] | lo > −0.05 | PASS |
Secondary: FC v3 static 0.995 → 0.968 (−0.026 [−0.048, −0.005]), rm 0.915 → 0.809 (−0.106 [−0.186, −0.038]). **PI 500–509 (strict):
0.128 → 0.526, +0.398 [+0.174, +0.617]** (old-value answers 0.43 → 0.06; 6/10 streams better, 4 tied) — the stated prediction (no
accuracy gain, from one dev seed) was wrong. Overhead 1.20× (FC v3). Reading: on a model whose base already resolves most revised
facts (0.85), U has little room on FC and still pays the static cost; on heavy interference (PI) it transfers to a fifth family with
sliding-window attention.

## 2-GPU smoke (job 73971, dev data only; 2026-12-08 13:00–13:25)
Qwen7B split over 2 GPUs reproduced 64/64 single-GPU predictions (FC v1 dev ctx 0, base and U). Induction heads: q30_heads.pt
(Qwen3-30B-A3B-Instruct-2507; top heads in layers 42, 4, 37), gm27_heads.pt (Gemma-3-27B; full-attention layers 5, 11, 17, 23, 29,
35, 47, 53, 59 dominate). Dev FC v1 ctx 0 (24 conflict q): Qwen3-30B base 0.042 (old-value answers 0.958) → U 0.167; Gemma-27B
0.750 → 0.792; statics 1.0 everywhere. Time per 30 questions incl. prefill: Q30 36 s / 61 s, G27 142 s / 195 s (base / U).

## PREREGISTRATION N (scale: Qwen3-30B-A3B-Instruct-2507 MoE, Gemma-3-27B-it dense) — fixed 2026-12-08 ~19:10, BEFORE any N data
U unchanged (g:ci30d4+frz+csk4:80:src:q), top-16 heads from q30_heads / gm27_heads (random tokens), both models split over 2 GPUs
(RIF_DEVMAP=1; equivalence shown above). Data never run on these models: FC-fresh v3 test3; PI seeds 500–509 (U=24); HotpotQA test
seed 5, n=1000, same exclusions as K/M.
**Primary (Qwen3-30B-A3B, the largest model we can run):**
* N1 FC v3 conflict U − base (ff_analyze cluster bootstrap): lo > 0.
* N2 PI 500–509 U − base (rii_analyze strict): lo > 0.
* N3 HotpotQA U − base: lo > −0.05.
**Secondary:** Gemma-3-27B FC v3 conflict / static / rm U − base (no bar; predicted small conflict gain because the 27B base is
already high on dev); scale trend of the FC v3 conflict gain over Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B, Qwen3-30B-A3B (descriptive);
static and rm costs; overhead. No re-run, re-seed or rule change after unblinding; deviations logged.
Cost: ≈ 6 h wall-clock on 2 GPUs ≈ 12 GPU-hours (over the 6 h ask-first line; approved by the authors; reported).

## PREREGISTRATION O (PI dose-response: does RII remove the log-linear decay?) — fixed 2026-12-08 ~19:15, BEFORE any O data
PI-LLM's central finding is that accuracy decays log-linearly toward 0 as updates per key grow. So far U was confirmed at 24 updates
only. Design: Qwen2.5-7B-Instruct, base vs U (unchanged), 46 keys, updates per key ∈ {4, 8, 16, 32, 64}, **fresh seeds 700–709**
(never generated before), the same 10 streams per level for both arms; strict scoring (acc field of pi_run.py). Analysis
scripts/o_analyze.py (committed now, checked on synthetic data): paired bootstrap over seeds (B=10000).
**Primary (all three predicted to pass):** O1 mean over the 5 levels of U − base: lo > 0. O2 decay slope per log2(updates),
U − base: lo > 0 (U decays less). O3 at 64 updates, U − base: lo > 0.
Secondary: the full curves (figure), old-value and miss rates per level. No re-run or rule change after unblinding. ≈ 3 GPU-hours.

## RESULTS L-1 re-runs (Qwen3-8B, non-thinking template; unblinded 2026-12-08 ~20:46; as preregistered + Deviation L-1)
Checks: HotpotQA 1000 distinct ids, 0 overlap with the 7 exclusion files, 0 predictions starting with "<think" (merged file
L_hot_q3fix.json = halves 0/2 + 1/2, rows concatenated, nothing dropped).
* **L5b HotpotQA U − base: 0.448 → 0.419, −0.029 [−0.045, −0.013]** (arm-only correct 19, base-only correct 48). Bar lo > −0.05:
  **PASS**, but by 0.005, and the harm is significantly > 0. This is the largest HotpotQA cost of any model (Q7, M7, L8, Q14, Gemma-12B
  were all within ±0.02). Reported as a real, small cost on Qwen3.
* PI 500–519 (U=24, strict): **0.171 → 0.715, +0.545 [+0.452, +0.627]**, 19/20 streams better. Base error profile: old 0.38, recent
  0.35, first 0.04; U: old 0.10, recent 0.12.

## RESULTS O (PI dose-response, Qwen2.5-7B, fresh seeds 700–709; unblinded 2026-12-08 ~20:47; as preregistered)
| updates/key | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| base | 0.467 | 0.104 | 0.059 | 0.002 | 0.002 |
| U | 0.911 | 0.748 | 0.780 | 0.500 | 0.559 |
| test | result | bar | verdict |
|---|---|---|---|
| O1 mean over levels U − base | **+0.573 [+0.502, +0.651]** | lo > 0 | **PASS** |
| O2 slope per log2(updates) U − base | +0.008 [−0.032, +0.050] (base −0.103, U −0.095) | lo > 0 | **FAIL** |
| O3 at 64 updates U − base | **+0.557 [+0.415, +0.665]** | lo > 0 | **PASS** |
Secondary (answer position, base → U, per level 4/8/16/32/64): first-value answers 0.24/0.48/0.43/0.51/0.60 → 0.01/0.01/0.01/0.08/0.05;
old (not first, not last 5) 0.00/0.11/0.40/0.42/0.32 → 0.00/0.01/0.03/0.15/0.12; missing ≤ 0.02 everywhere.
Reading: U does **not** flatten the decay — the per-doubling loss is the same in absolute terms (O2 fails; base's slope is also
floor-limited, since base is at 0 from 32 updates on). It shifts the whole curve up: base is at chance-level 0.002 at 32–64 updates
where U keeps 0.50–0.56. Post hoc (not preregistered): U at 64 updates (0.559) is above base at 4 updates (0.467). The base model's
dominant error is the *first* value ever written for the key (primacy; up to 0.60 of answers) — U removes almost all of these, the
pattern expected if the strongest early competitor is the one being suppressed. Figure: docs/figs/fig3_pi_dose.png.

## Mechanism probe (DEVELOPMENT seeds 0–4, Qwen2.5-7B, 24 updates, 230 key queries; illustration, not preregistered, no bar)
scripts/attn_probe.py: teacher-force "The current value of {key} is" after the PI stream; record the attention of the 16 source
(induction) heads at the last position. Base: 0.010 of their mass on the latest value's tokens vs 0.374 on all stale values;
latest > stale in 0/230 queries. U: 0.144 vs 0.106; latest > stale in 169/230. When U's top-1 token is right (43%), latest 0.198 vs stale
0.091; when wrong, 0.104 vs 0.117. Reading: in the base model the retrieval heads are pulled to old values (PI at the level of
attention); RII moves their mass to the current value — the intended mechanism, on dev data only. Figure: docs/figs/fig4_probe.png.

## PREREGISTRATION Q (mechanism: does RII redirect the retrieval heads, and are those heads causal for PI?) — fixed 2026-12-08 21:43, BEFORE any Q data
Motivation: the dev probe (above) showed base retrieval heads attending to stale values and RII moving them to the latest value,
on one model and dev seeds. Q tests this on six models and fresh data, and adds three **oracle** arms that use ground-truth value
positions (not label-free) to ask whether those heads are causal for the stale answer, and how much of that ceiling RII reaches.
It also asks why the PI rescue is family-dependent (large on Qwen/Gemma, small on Mistral/Llama).
Design: scripts/mech_probe.py (CPU-tested on Qwen2.5-1.5B, dev seed 0) and scripts/q_analyze.py (checked on synthetic data with
planted effects), both committed now. Models: Qwen2.5-7B, Mistral-7B, Llama-3.1-8B (U' = g:ci30d4+frz:80, as fixed in PREREG I),
Qwen3-8B (non-thinking template), Gemma-3-12B, Qwen2.5-14B. PI streams 46 keys × 24 updates, **fresh seeds 800–807** (never
generated before), the first 16 keys of each stream (stream key order), 128 queries per model. Per query the prompt is teacher-
forced with "The current value of <key> is". Arms: base; U (U' for Llama); **OT = oracle trace**: RII with perfect targeting — in
every row of the 16 source heads, each value token of every key's update i gets −80 from the first token of that key's update i+1
on (study and query rows); OH = −80 on the queried key's stale value tokens in the 16 heads at the query rows only; OA = the same
in all heads at the query rows. The oracle arms use ground-truth positions (not label-free).
Design note (dev, before this preregistration): on Qwen2.5-1.5B, dev seed 0, 3 keys, masking stale values in the 16 heads at the
readout only or at the query rows only changed no answer while U changed one; OT matched U. The readout-only arm was dropped and OT
was added as the fair ceiling.
Measures: share = latest / (latest + stale) attention of the 16 source heads at the readout; top-1 next token = first token of
the latest value (keys whose latest first token equals a stale value's first token are "ambiguous" and excluded from top-1 stats).
Statistics: per-model means; pooled = mean of per-model means; bootstrap over seeds within model, stratified (B=10000).
**Primary:**
* Q1 pooled share, U − base: lo > 0 (targeting check: the label-free trace lands on stale values and spares the latest). Predicted pass.
* Q2 share, U − base, in each of the six models: lo > 0 (reported per model). Predicted pass in all six.
* Q3 pooled top-1 latest, OT − base: lo > 0 (causality: perfectly targeted inhibition in only these 16 heads changes the answer).
  Predicted pass.
**Secondary (no bars; predictions stated):** per-model base/U/OT/OH/OA share, top-1 latest, top-1 stale; U gain as a fraction of the OT
gain; OH vs OT (does the effect need study-phase inhibition?). Prediction for the family dependence: on Mistral and Llama the OT gain
is small too (the 16 heads are not the bottleneck there) while OA is larger; on Qwen and Gemma OT is large and U reaches most of it.
If instead OT is large on Mistral/Llama, the limitation is RII's label-free trace, not the head set. Also descriptive: across the six models, the share shift vs the confirmed PI gain.
Caveat fixed now: top-1 at a teacher-forced single-key readout is a proxy, not the strict PI score.
No re-run, re-seed or rule change after unblinding. Cost ≈ 6 GPU-hours (1 GPU per task; runs after N; over the 6 h line only
cumulatively — reported).

## RESULTS N — primary (Qwen3-30B-A3B-Instruct-2507, 2 GPUs; unblinded 2026-12-09 00:18; as preregistered; G27 secondary still running)
Checks: FC v3 test3 947 questions (711 conflict / 189 static / 47 rm), 9 contexts; HotpotQA 1000 distinct ids, 0 overlap with the
exclusion files, 0 "<think" predictions; PI seeds 500–509. Multi-device unit test passed at job start.
| test | result | bar | verdict |
|---|---|---|---|
| N1 FC v3 conflict U − base | **0.056 → 0.198, +0.142 [+0.100, +0.188]** (9/9 contexts) | lo > 0 | **PASS** |
| N2 PI 500–509 (strict) U − base | **0.239 → 0.561, +0.322 [+0.143, +0.480]** (8/10 streams) | lo > 0 | **PASS** |
| N3 HotpotQA U − base | 0.411 → 0.412, +0.001 [−0.011, +0.013] | lo > −0.05 | **PASS** |
Secondary (Q30): FC v3 static 0.995 → 0.995 (+0.000), rm 0.979 → 1.000 (+0.021 [0.000, +0.071]) — **no static cost on this model**,
the first model where the cost is absent. Old-value answers on conflict (mean over the 9 per-context log lines): base 0.930 → U 0.727. PI error
profile base → U: old 0.29 → 0.03, recent 0.44 → 0.18, other-key values 0.02 → 0.23 (new intrusions from other keys). Overhead
(wall-clock, FC v3, prefill + answers): 1.62×.
Descriptive scale observation (no bar): the base conflict accuracy of the 30B MoE (0.056) is *lower* than Qwen3-8B (0.115) — the
larger model is more captured by the first-seen value, so scale does not remove this failure here; RII still lifts it.

## RESULTS N — secondary (Gemma-3-27B-it, 2 GPUs; job finished 02:13 2026-12-09, N_DONE; as preregistered, no bar)
FC v3 test3 (947 q, 9 contexts): **conflict 0.550 → 0.660, +0.110 [+0.090, +0.129]** (9/9 contexts); static 1.000 → 0.995 (−0.005
[−0.016, 0.000]); rm 0.979 → 0.936 (−0.043 [−0.102, 0.000]). Overhead 1.21×. The stated prediction ("small conflict gain because the
27B base is already high on dev") was wrong: the dev context (one, 24 q) had base 0.75, the 9 test contexts 0.55, and the gain is
the size of the 14B/30B gains. Gemma-3-12B (M1) had no gain at base 0.854.
Scale trend of the FC v3 conflict gain (descriptive): Qwen2.5-7B +0.238, Qwen3-8B +0.165, Qwen2.5-14B +0.139, Gemma-3-27B +0.110,
Qwen3-30B-A3B +0.142. Gains shrink from 7B to 14B and then hold; base accuracy does not rise monotonically with size (Q30 0.056).

## RESULTS Q (mechanism; unblinded 2026-12-09 06:52; analyses exactly as preregistered)
Checks: 6 files × 128 queries (8 seeds × 16 keys), seeds 800–807 in every file, Llama gate ci30d4+frz (U'), all tasks rc=0;
ambiguous keys excluded from top-1 stats: Q7 8, M7 11, L8 8, Q3 8, G12 5, Q14 8.
| test | result | bar | verdict |
|---|---|---|---|
| Q1 pooled share (latest / (latest+stale) attention of the 16 source heads), U − base | **+0.603 [+0.586, +0.621]** | lo > 0 | **PASS** |
| Q2 per model | Q7 +0.574 [+0.528, +0.617]; M7 +0.606 [+0.560, +0.648]; L8 +0.542 [+0.513, +0.576]; Q3 +0.656 [+0.615, +0.696]; G12 +0.602 [+0.545, +0.655]; Q14 +0.639 [+0.603, +0.678] | lo > 0 each | **PASS ×6** |
| Q3 pooled top-1 latest, OT (oracle trace, 16 heads) − base | **+0.188 [+0.169, +0.206]** | lo > 0 | **PASS** |
Secondary — top-1 = latest value (non-ambiguous keys), base / U / OT / OH / OA:
| model (confirmed PI gain) | base | U | OT | OH | OA | U gain / OT gain | base stale attn of the 16 heads |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B (+0.72) | 0.025 | 0.275 | 0.308 | 0.208 | 0.692 | 0.88 | 0.377 |
| Qwen2.5-14B (+0.67) | 0.033 | 0.500 | 0.542 | 0.367 | 0.925 | 0.92 | 0.369 |
| Qwen3-8B (+0.55) | 0.000 | 0.142 | 0.133 | 0.058 | 0.742 | 1.06 | 0.168 |
| Gemma-3-12B (+0.40) | 0.138 | 0.211 | 0.333 | 0.276 | 0.780 | 0.37 | 0.176 |
| Llama-3.1-8B (+0.09) | 0.000 | 0.008 | 0.000 | 0.000 | 0.283 | — (OT gain 0) | 0.188 |
| Mistral-7B (+0.07) | 0.000 | 0.017 | 0.009 | 0.000 | 0.162 | — (OT gain 0.009) | 0.127 |
Reading:
1. **PI is visible in attention in every model:** at the readout, base retrieval heads put 0.13–0.38 of their mass on stale values and
   0.002–0.016 on the latest; base top-1 is a stale value's first token in 75–100% of queries.
2. **RII's label-free trace hits the right targets in every model** (Q1/Q2; share rises from ≈0.02 to ≈0.6).
3. **Those heads are causal** (Q3): perfectly targeted inhibition in only these 16 heads moves answers to the latest value.
4. **On the Qwen models label-free RII reaches 88–106% of its own oracle (OT)**; on Gemma-3-12B 37%.
5. **The family dependence is explained as preregistered:** on Mistral and Llama even the oracle trace in the 16 heads changes
   nothing (+0.009, 0.000) while all-head masking at the query rows does something (0.16, 0.28). The limit there is the head set
   (selected by induction score on random tokens), not RII's targeting. The prediction "U reaches most of OT on Qwen and Gemma" held
   for Qwen, not for Gemma (0.37).
6. OH (oracle only at query rows) < OT on every model where OT works: the effect needs inhibition during the study phase, as RIF's
   "study-phase retrieval" account implies (dev hint from the 1.5B CPU test, confirmed here).
Descriptive across the 6 models (n=6; no inference): Spearman with the confirmed PI gain — OT gain 0.83, U top-1 gain 0.89, share
shift 0.14, base stale attention of the 16 heads 0.77. The share shift is near-uniform and does not predict benefit; how much the
selected heads carry the stale retrieval in the base model does. Figure: docs/figs/fig5_oracle.png.
Implication (not tested): for Mistral/Llama, heads should be selected by causal effect on the stale readout, not by induction score.

## P26 (dev): select heads by stale-retrieval load, not induction score (Mistral, Llama) — added 2026-12-09 06:54, BEFORE any P26 data
Motivation: RESULTS Q — on Mistral-7B and Llama-3.1-8B even the oracle trace in the 16 induction heads changes nothing, while the
selected heads carry little of the stale retrieval (0.13 / 0.19 of their attention vs 0.37 on Qwen2.5-7B/14B); across 6 models this
"stale load" tracks the PI gain (Spearman 0.77, descriptive). Hypothesis: choosing the 16 heads with the highest stale load makes
RII work on these families.
Head scoring (scripts/stale_heads.py, CPU-tested on Qwen2.5-1.5B): mean attention from the readout ("The current value of <key> is")
onto the key's stale value tokens, per head, on synthetic PI streams with **seeds 20–24** (never used), 8 keys each, 24 updates.
No task data; only the generator's own positions. Evaluation on PI **dev** seeds 0–4 (strict, pi_run.py, 24 updates): base, U with
induction heads (as confirmed), U with stale-load heads; same gate per model as confirmed (Mistral U, Llama U').
**Selection rule S8 (fixed now):** the stale-load head set is promising for a model if its dev strict PI accuracy exceeds U with
induction heads by ≥ 0.10. If promising for at least one of the two models, a confirmation is preregistered on fresh seeds with
FC v3 conflict/static and HotpotQA harm for that model; otherwise P26 is reported as a negative. No other head sets or k are tried
in P26. Cost ≈ 3 GPU-hours.

## P26 RESULT (dev; 2026-12-09 07:22; rule S8 as fixed) — **negative**
The new head sets differ from the induction heads (overlap 2/16 Mistral, 3/16 Llama) and carry 4× the stale load (0.51 vs 0.13;
0.60 vs 0.18, seeds 20–24). PI dev seeds 0–4 (strict, 24 updates): Mistral-7B base 0.000, U induction heads 0.000, U stale-load heads 0.009 (+0.009);
Llama-3.1-8B base 0.026, U' induction heads 0.096, U' stale-load heads 0.139 (+0.043). Neither reaches +0.10: no confirmation.
Mistral's failure is mostly format (many streams end with keys missing under both arms; miss up to 0.98).
Reading: in Mistral and Llama, picking the heads that attend most to stale values does not make RII work. Together with Q (all-head
query-row oracle reaches only 0.16 / 0.28 there), the stale value in these models seems to be carried by many heads or
written into the residual stream before the readout, not routed through a small set of heads that RII can inhibit. The family
limitation stands.

## P27 (dev): does thinking solve PI-LLM, and does RII help a reasoning model? — added 2026-12-09 17:24, BEFORE any P27 data
Motivation: on MAB sh_6k thinking mode (0.81) beat RII (0.38) at ~40× the generated tokens, and RII added nothing to CoT (L3).
PI-LLM reports that reasoning does not remove interference, but thinking has never been run on our PI streams. If thinking solves
PI, RII's relevance for reasoning models is small; if not, RII + thinking is the natural combination (the study-phase trace is
frozen and applied while the model thinks).
Design: Qwen3-8B, PI **dev** seeds 0–4, 46 keys × 24 updates, enable_thinking=True (pi_run.py --think 1, added now: scored on the
text after the last "</think>"; unfinished thinking scores as all keys missing), greedy, max 10240 new tokens. Arms: base|think and
U|think (U unchanged) under the rif backend (fp32 attention), plus a **mechanism-off control**: base|think under SDPA (memory rule:
custom attention must match the stock backend at full generation length).
**Selection rule S9 (fixed now):** (a) control valid only if |base|think rif − base|think SDPA| ≤ 0.05 strict accuracy; otherwise
P27 stops and the backend discrepancy is reported. (b) If base|think ≥ 0.80, thinking solves PI here: reported, not pursued.
(c) Else, if U|think − base|think ≥ 0.10, a confirmation is preregistered on fresh seeds; else P27 is a negative. Generated-token
counts reported for every arm. Cost: unknown (long generations at 7k context); stopped if > 4 GPU-hours.

## Novelty re-check (2026-12-09 ~17:30) and engineering for the remaining gaps (no new results)
Literature (web search + abstracts; Springer chapter paywalled, abstract only):
* Guo et al. 2609.38866 (CICM, v2 29 Oct 2026): training-free attention routing at the final position that boosts the current value
  and suppresses old values; **needs their token positions** (rule-based parser over known dialogue structure, labelled
  calibration); strongest results use per-input adaptive bias. Our oracle arms (Q: OT/OH/OA) are this label-based family; RII is
  label-free (cue repetition + information gate) and works on unstructured text (FC, MAB) where no parser exists.
* Zhou et al. 2609.33759 "Positions Are Not Facts" (analysis, 27 Sep 2026): KV masking of old records needs old/new positions; on
  natural text, detector-selected masks show no advantage over **random masks at the same rate**. → new control for us
  (random targets, same gate/rows/mass; gate part rtN, std/rif.py; test_random_target_control).
* Springer chapter 10.1007/978-981-95-9507-5_12 (IRBench): training-free *context management* (temporal-semantic segmentation with
  timestamps), not an attention intervention. Sculptor (ICLR 2026): tool-based active context management. SleepGate 2603.14517:
  trained KV gate with supersession labels, 793K-parameter toy model only. Li & Wang (ICML 2026 workshop): a different RIF
  phenomenon (elaboration-induced suppression), prompt fix. MemTrapBench 2608.20202: prompt-level, different problem.
* Conclusion: no prior label-free, cue-triggered inhibition grounded in RIF with a causal mechanism; closest is CICM (label-based).
Engineering: scripts/babilong_run.py (official BABILong prompts + compare_answers copied verbatim); std/awq_load.py + scripts/
awq_check.py (AutoAWQ 4-bit Llama-3.3-70B through vLLM's AWQ kernels into stock HF Llama with rif attention; CPU check of the
unpacking against the bf16 weights: per-column-scaled residual 0.02/0.10 with the AWQ order vs 0.95/0.97 naive); RIF_AWQ=1 loading
in the run scripts; pi_run --think. Full test suite 29/29 (incl. the new random-target test).
Multiplicity audit (scripts/holm_audit.py, docs/audit/): Holm over all 54 primary tests in C–Q (normal approximation to the
bootstrap CIs): 44 of the 46 registered passes survive (L2 MAB U − CoT and L5b Qwen3 HotpotQA do not); within the method-of-record
family (I, J, L, M, N, O, Q; 28 tests) all 24 registered passes survive.

### P27 note (2026-12-09 18:17, written AFTER seeing partial P27 logs: rif seeds 0–1, SDPA seeds 0–3; rule S9 unchanged)
Greedy decoding in Qwen3 thinking mode often loops: so far 4 of 6 rif runs and 3 of 4 SDPA runs never close </think> within 10,240
tokens (scored as all keys missing). Qwen3's model card advises against greedy decoding in thinking mode (recommended T=0.6,
top-p 0.95). Base|think under rif and under SDPA also land on different trajectories per seed (seed 0: rif finishes 0.304, SDPA loops;
seed 1: the reverse), i.e. long greedy generations diverge chaotically under tiny numerical differences, so the S9(a) control can only
be judged on the aggregate. P27 will be reported under S9 as fixed; whatever the outcome, any confirmation for reasoning models will
use the recommended sampling with several samples per stream, not greedy decoding.

## PREREGISTRATION V (controls reviewers will ask for) — parts V-B, V-C, V-D fixed 2026-12-09 18:40, BEFORE any V data
Method of record unchanged: U = `g:ci30d4+frz+csk4:80:src:q` (top-16 induction heads, files as in I/L/M). No parameter below was
tuned on any V data; the instruction text (pi_run INSTR) and the rt0 control (std/rif.py `_rand_targets`, permutation seed 0) were
fixed in commit 12f9b80 before this preregistration. Part V-A (BABILong) will be fixed separately after the development check d1
(items 0–99 only) and before any BABILong test item (100–399) is run.

**Data.** PI-LLM seeds 900–909 (U=24, 46 keys; in no result file, checked: highest seed used so far is 807). FC-fresh v3 split test3
(9 contexts): already used to evaluate U vs base on Q7 and M7 (PREREG I); the rt0 arm and the grid arms have never been run on it.

**V-B random-target control** (is the gain from *where* the inhibition lands, or from damping induction heads by the same amount?).
RT = `g:ci30d4+frz+csk4+rt0:80:src:q`: same heads, same gated rows, same total inhibition mass per row, same protected sinks; only the
targets inside each row are permuted (std/rif.py `_rand_targets`).
* V-B1: FC v3 test3 conflict, U − RT, pooled Q7 + M7 (k_analyze, `--cats conflict`, context-cluster bootstrap, B=10000): CI lo > 0.
* V-B2: PI 900–909, U − RT, pooled Q7 + Q14 (v_pi_analyze, equal model weights, stream bootstrap, B=10000): CI lo > 0.
* Secondary (reported, no bar): RT − base on both tasks; FC static U − RT.

**V-C prompt-instruction baseline** (does a plain instruction to use the latest value already do this?). base|instr and U|instr = the
same runs with pi_run `--instr 1`, which appends the fixed INSTR sentence after the question. Models Q7, Q14, Q3 (Qwen3-8B,
non-thinking template), G12 (Gemma-3-12B); PI 900–909; v_pi_analyze pooled with equal model weights.
* V-C1: U − base|instr: CI lo > 0 (RII without instruction beats the instruction alone).
* V-C2: U|instr − base|instr: CI lo > 0 (RII still adds on top of the instruction).
* Secondary (no bar): base|instr − base per model. Note: the FC/MAB/BABILong prompts already contain recency instructions, so
  those confirmed gains are already measured on top of an instruction.

**V-D robustness grid** (is U a knife-edge?). Qwen2.5-7B; θ (ci threshold, nats) ∈ {2, 3, 4} × β ∈ {40, 80, 160}; the 8 neighbours
of U (θ=3, β=80) are `g:ci{20,30,40}d4+frz+csk4:{40,80,160}:src:q` minus U. Tasks PI 900–909 (v_pi_analyze, arm − base) and FC v3
test3 conflict (k_analyze, arm − base).
* V-D: in EACH task, at least 6 of the 8 neighbours have CI lo > 0. Every cell is reported (heat-map), pass or fail.

**Decision rules.** Each of V-B1, V-B2, V-C1, V-C2, V-D passes or fails on its bar; no bar is relaxed; Holm over the V family
(V-B1, V-B2, V-C1, V-C2, plus V-A tests once fixed) is reported alongside. If a run crashes, the fix and rerun are logged as a deviation.
Expected cost ≈ 7 GPU-hours (over the 6-hour ask threshold; approved by the authors, reported).
Analysis commands (fixed now):
```
k_analyze.py --pair V_ff_q7.json::RT::U V_ff_m7.json::RT::U --cats conflict              # V-B1
v_pi_analyze.py --pair V_pi_q7.json::RT::V_pi_q7.json::U V_pi_q14.json::RT::V_pi_q14.json::U    # V-B2
v_pi_analyze.py --pair V_pi_{m}_instr.json::base::V_pi_{m}.json::U  (m = q7 q14 q3 gm12)        # V-C1
v_pi_analyze.py --pair V_pi_{m}_instr.json::base::V_pi_{m}_instr.json::U                       # V-C2
v_pi_analyze.py --pair V_pi_q7.json::base::V_grid_pi_q7.json::ARM ; k_analyze.py --pair V_grid_ff_q7.json::base::ARM --cats conflict   # V-D
```

## BABILong development check d1 (Qwen2.5-7B, items 0–99 only; 2026-12-09 18:41; dev, no bar)
qa1 4k (68 conflict / 32 static; who moved 2–7 times): conflict base 0.897 → U 0.926 (+0.029 [−0.044, +0.103]); stale-value errors
0.103 → 0.059; static 0.969 → 0.938 (−0.031 [−0.094, 0]). qa3 4k (50 items, "where was X before Y", which needs a superseded
location): 0.400 → 0.380 (−0.020 [−0.160, +0.100]). qa1 16k items 0–4: base 5/5, U 4/5. Timing per item (base + U): ~6 s at 4k,
~52 s at 16k. Pipeline checks: official prompts/metric, parser mismatches 0, gate fires (U output ≠ base on 12/100 qa1 items, correctness differs on 7; corrected 19:08 from a mistyped "13" after recomputation).
Reading: BABILong qa1 is near ceiling for this model because each person moves only a few times, far below the PI regime where RII
helps (≥ 8 updates). RII halves stale errors but the absolute room is small, so V-A is expected to be underpowered; it is run anyway
because it is the standard benchmark reviewers will ask for, and qa3 is a direct test of harm on questions that need the old value.

## PREREGISTRATION V-A (BABILong) — fixed 2026-12-09 19:05, after d1 (dev items 0–99) and BEFORE any test item (100–399)
Method U unchanged. HF RMT-team/babilong-1k-samples, official prompts and metric (scripts/babilong_run.py), items 100–399.
Runs: qa1 4k and qa3 4k on Q7, Q14, Q3, G12; qa1 16k on Q7 only (cost: ~4.3 GPU-h for 300 items at 16k).
Analysis: bab_analyze.py, strata = (model, length), equal weights, item-cluster bootstrap within model, B=10000.
* V-A1: qa1 conflict subset (babilong_run `conflict`: the queried person has an earlier, different location; n_moves ≥ 2), U − base pooled over the 5 strata: CI lo > 0.
* V-A2: qa1 static subset (one location statement): CI lo > −0.05.
* V-A3: qa3 4k (all items) pooled over 4 models: CI lo > −0.05 (no material harm on questions about a superseded location).
* Secondary (no bar): per-stratum effects; stale-value error rates; 16k vs 4k.
Prediction (from d1): V-A2 and V-A3 likely pass; V-A1 is a coin flip because base is near ceiling. All outcomes reported.
Commands: `bab_analyze.py --pair V_bab_{m}_qa1.json::base::U ... --subset conflict|static`; `--pair V_bab_{m}_qa3.json::base::U --subset all`.
Total V cost incl. V-A ≈ 15 GPU-h (over the ask threshold; approved by the authors; reported).

## P27 RESULT (dev; 2026-12-09 20:10; rule S9 applied exactly as fixed)
Qwen3-8B thinking mode, greedy, PI dev seeds 0–4 (46 keys × 24 updates), max 10,240 new tokens.
| arm | acc (mean of 5) | finished `</think>` | generated tokens |
|---|---|---|---|
| base, rif backend | 0.061 | 1/5 | 1840, 10240, 10240, 10240, 10240 |
| U, rif backend | 0.161 | 1/5 | 2237, 10240, 10240, 10240, 10240 |
| base, SDPA backend | 0.017 | 1/5 | 10240, 887, 10240, 10240, 10240 |
* S9(a) |base rif − base SDPA| = 0.043 ≤ 0.05: control valid (but both are near 0 because of truncation, so the check is weak).
* S9(b) base|think = 0.061 < 0.80: thinking does not solve PI here.
* S9(c) U|think − base|think = +0.100 (exactly 23/46/5) ≥ 0.10: **rule says preregister a confirmation.** Honest caveat: the whole
  difference comes from seed 0 (base 0.304 → U 0.804, both finished); the other 4 streams are truncated in both arms (0 vs 0).
* Why runs truncate: in the unfinished base runs the model copies the stream into its reasoning entry by entry (1,104 entries) and
  runs out of budget; one U run (seed 2) loops on repeated text. In the two base runs that did finish, thinking did NOT fix PI:
  acc 0.304 and 0.087, with stale-value rates 0.652 and 0.913 (the same failure as non-thinking mode).

## P28 (dev): a testable design for the S9(c) confirmation — added 2026-12-09 20:25, BEFORE any P28 data
Problem: at 46 keys a thinking model cannot finish within budget, so a confirmation on that stream would mostly measure truncation.
Design (changed from P27 only where needed, decided before seeing any P28 data): Qwen3's recommended thinking-mode sampling
(temperature 0.6, top-p 0.95, top-k 20; new `--sample`, generator seed 1000·seed + sample, shared by all arms), 2 samples per stream,
12 keys × 24 updates (288 entries), max 12,288 new tokens; dev seeds 0–2; arms base|think and U|think (rif), base|think (SDPA), plus
greedy non-thinking base and U on the same streams (does the PI regime exist at 12 keys?).
**Rule S10 (fixed now):** the design is valid if base|think (rif) finishes in ≥ 80% of runs AND |base rif − base SDPA| ≤ 0.10
(looser than S9(a) because sampled runs differ by design). If valid, PREREG T uses exactly this design on fresh seeds, whatever the dev
U − base gap is (the decision to confirm does not depend on the dev effect). If base finishes < 80%, retry once with 6 keys; if still
invalid, report the reasoning-model question as untestable within budget and stop.

## RESULTS V-B (random-target control; unblinded 2026-12-09 21:15 on complete files e1–e4; analysis exactly as preregistered)
| test | result | bar | verdict |
|---|---|---|---|
| V-B1 FC v3 test3 conflict, U − RT (Q7+M7) | **+0.148 [+0.113, +0.177]** (Q7 +0.136, M7 +0.159; n=1422) | lo > 0 | **PASS** |
| V-B2 PI 900–909, U − RT (Q7+Q14) | **+0.442 [+0.345, +0.534]** (18/20 streams better) | lo > 0 | **PASS** |
Secondary (no bar): base → RT → U. FC conflict Q7 0.350 → 0.451 → 0.588; M7 0.208 → 0.533 → 0.692; pooled RT − base +0.213
[+0.193, +0.233], U − base +0.361 [+0.328, +0.391]. PI Q7 0.022 → 0.196 → 0.630; Q14 0.143 → 0.183 → 0.633; pooled RT − base
+0.107 [+0.034, +0.172], U − base +0.549 [+0.442, +0.643]. FC static: RT − base −0.026 (Q7), −0.048 (M7); U − RT +0.024 [+0.003, +0.045].
**Reading (honest):** *where* the inhibition lands matters: aiming it at previously retrieved positions beats the same amount of
inhibition at random positions on both tasks. On PI, targeting accounts for ~80% of the gain (0.442 of 0.549). On FC, about 59% of the
gain (0.213 of 0.361) is already obtained by damping the gated rows of the induction heads at random positions, especially on
Mistral (67%), so on FC part of RII's effect is "turn down copy heads when the cue has been seen before" rather than targeting per se;
random damping also costs more on statics than U. The paper must state this decomposition.
Note: tasks from e5 on load std/rif.py after commit 3148775 (seeded sampling added; the greedy path is identical by construction,
`pick` = argmax when no sampling config is set; 30/30 tests).

## P28 RESULT (dev; 2026-12-10 03:35; rule S10 as fixed) — design invalid at 12 keys; one retry at 6 keys
Qwen3-8B, 12 keys × 24 updates, dev seeds 0–2, 2 samples (T 0.6, top-p 0.95, top-k 20), max 12,288 new tokens.
| arm | acc | old | miss | finished |
|---|---|---|---|---|
| greedy non-thinking base | 0.139 | 0.861 | 0 | – |
| greedy non-thinking U | 0.583 | 0.417 | 0 | – |
| base|think (rif) | 0.125 | 0.042 | 0.833 | 1/6 (tokens 12279, 12288, 12288, 12288, 4790, 12288) |
| U|think (rif) | 0.069 | 0.097 | 0.833 | 1/6 (12288 ×5, 1109) |
| base|think (SDPA) | 0.083 | 0.083 | 0.833 | 1/6 |
S10: base|think finishes 1/6 < 80% → design invalid → retry once with 6 keys (same seeds, samples, budget). To save GPU time the retry
runs base|think first and runs U|think and SDPA only if base finishes ≥ 5/6 (the rule's 80%); this ordering does not change the rule.
Observation (qualitative, dev): the unfinished thinking traces degenerate into repetition. E.g. seed 0 sample 1 alternates
"fruit: lanzones (before …) / fruit: jambul (before …)" 368 times, i.e. the reasoning itself oscillates between competing values of one
key, a form of proactive interference inside the chain of thought. The PI regime exists at 12 keys without thinking (greedy base 0.139,
stale 0.861; U 0.583).

## RESULTS V-C and V-D (unblinded 2026-12-10 03:30 on complete files e1–e8; analysis exactly as preregistered, scripts/v_analysis.sh)
| test | result | bar | verdict |
|---|---|---|---|
| V-C1 PI U − base|instr (Q7, Q14, Q3, G12) | **+0.353 [+0.273, +0.433]** (Q7 +0.583, Q14 +0.343, Q3 +0.404, G12 +0.080) | lo > 0 | **PASS** |
| V-C2 PI U|instr − base|instr | **+0.546 [+0.465, +0.616]** (Q7 +0.722, Q14 +0.398, Q3 +0.500, G12 +0.563; 37/40 streams) | lo > 0 | **PASS** |
| V-D grid, PI (Q7): neighbours with lo > 0 | **8/8** (+0.274 … +0.737) | ≥ 6/8 | **PASS** |
| V-D grid, FC v3 conflict (Q7): neighbours with lo > 0 | **8/8** (+0.226 … +0.256; U +0.238) | ≥ 6/8 | **PASS** |
Secondary (no bar):
* base|instr − base: +0.070 [+0.031, +0.107] pooled (Q7 +0.026, Q14 +0.146, Q3 +0.115, G12 −0.007). The explicit instruction helps a
  little; RII helps 5× more; together they are best (Q7 0.770, Q3 0.813). On Gemma-3-12B, U alone is weak on these seeds (0.128 → 0.202;
  M's seeds gave 0.526) but U|instr reaches 0.685: the instruction and RII are complementary there.
* Grid PI gain grows with β and falls with θ (θ=2: +0.463/+0.667/+0.737 for β 40/80/160; θ=4: +0.274/+0.391/+0.520). U (θ=3, β=80:
  +0.609) is not the PI optimum. FC is flat across the grid (+0.23 to +0.26). Static cost (FC static, n=189) rises with β and lower θ:
  −0.005 (θ≥3, β=40) to −0.026 [−0.048, −0.005] (θ=2, β=160); U −0.011. The method is not a knife-edge; β trades PI gain for static cost.

## P28 retry RESULT (dev; 2026-12-10 06:40; rule S10 as fixed) — invalid → reasoning-model question closed as untestable here
Qwen3-8B, 6 keys × 24 updates, dev seeds 0–2, 2 samples (T 0.6 / top-p 0.95 / top-k 20), max 12,288 new tokens.
| arm | acc | old | finished | generated tokens |
|---|---|---|---|---|
| greedy non-thinking base | 0.389 | 0.556 | – | – |
| greedy non-thinking U | 0.667 | 0.333 | – | – |
| base|think (rif) | 0.778 | 0.056 | 5/6 | 6528, 6741, 4090, 2441, 3260, 12288 |
| U|think (rif) | 0.472 | 0.028 | 3/6 | 12288, 12288, 3257, 12288, 4734, 3887 |
| base|think (SDPA) | 0.944 | 0.056 | 6/6 | 6180, 7218, 3155, 2809, 7113, 9431 |
S10: base|think finishes 5/6 ≥ 80% (passes), but |base rif − base SDPA| = 0.167 > 0.10 (fails) → design invalid; this was the one allowed
retry, so per S10 the reasoning-model question is **reported as untestable within budget, and no confirmation is run.** (The gap comes
from one rif sample that never finished; with 6 sampled runs per arm the backends cannot be shown to agree.)
What the dev data do say (descriptive, n = 6 runs, no inference):
* When the stream is short enough for thinking to finish, thinking largely solves PI (0.78–0.94 vs 0.39 without thinking), and the
  answers it gets wrong are rarely stale values.
* RII on top of thinking did not help: U|think 0.472, with 3/6 runs not finishing (vs 1/6 for base). Study-phase inhibition may
  disturb the model's re-reading of the stream during reasoning. RII should not be applied to reasoning traces without further work.
* Paper position: RII is a cheap fix for non-reasoning inference (≤ 16 generated tokens, 1.2–1.8× prefill). Where a model can afford
  to reason over the whole stream, reasoning wins and RII adds nothing (consistent with L3: no gain on top of CoT).

## P29 (dev): fix the family limit by applying the induction-head trace at causal destination heads — added 2026-12-10 08:30, BEFORE any P29 data
Motivation (from Q, on test data already unblinded): on Mistral-7B and Llama-3.1-8B, RII's trace *targets* correctly (Q2: the
latest-value share of the 16 induction heads rises significantly), but inhibiting those 16 heads does not move the answer: even a
perfect oracle trace on them gains nothing (OT +0.009 / 0.000), while masking stale values in all heads at the query gains 0.16 / 0.28.
P26 (choosing other heads by stale-attention load, for both trace and inhibition) failed. P29 keeps the label-free induction-head
trace and moves only the *destination* of the inhibition (std/rif.py `dst_spec`: `src` | `all` | `L<a>.<b>` = every head of those
layers; arm syntax `g:GATE:80:<dst>:q`). Code: commit below; test_dst_spec (31/31).
**Step A (localisation; mech_probe; dev seeds 30–34, 8 keys each = 40 queries; U=24):** arms base, U, U:all, OT, OT:all, OT:L0…OT:L31
(oracle trace applied to all heads of one layer). Layer score = mean gain over base in the readout margin lp(latest) − max lp(stale),
non-ambiguous queries (scripts/p29_layers.py). Ltop2 / Ltop4 = the 2 / 4 best layers.
**Step B (evaluation on different dev seeds):** PI seeds 40–49 (U=24, 46 keys) and FC v1 dev contexts 0–7; arms base, U (src),
U:all, U:Ltop2, U:Ltop4 (Mistral: gate ci30d4+frz+csk4; Llama: ci30d4+frz, i.e. U′).
**Rule S11 (fixed now).** A candidate X ∈ {Ltop2, Ltop4, all} is promising for a model if (i) PI: X − U ≥ +0.10; (ii) FC dev static:
X − base ≥ −0.05; (iii) FC dev conflict: X − base ≥ (U − base) − 0.05. Among promising candidates the one with the fewest destination
heads is chosen (Ltop2 < Ltop4 < all). If one is chosen for a model, a confirmation is preregistered for that model on fresh data
(PI seeds 1000–1019, FC v3 test3 conflict and static, HotpotQA harm) before it is run. Otherwise the family limit stands and is reported.
Cost ≈ 3 GPU-h (dev).

## RESULTS V-A (BABILong, official prompts/metric, items 100–399; unblinded 2026-12-10 09:15 on complete files; as preregistered)
| test | result | bar | verdict |
|---|---|---|---|
| V-A1 qa1 conflict, U − base, 5 strata | **+0.037 [+0.019, +0.057]** (Q7 4k +0.052, Q14 +0.010, Q3 −0.021, G12 +0.088, Q7 16k +0.057; n=194 each) | lo > 0 | **PASS** |
| V-A2 qa1 static | **−0.030 [−0.049, −0.013]** (Q7 −0.028, Q14 0.000, Q3 −0.009, G12 −0.047, Q7 16k −0.066) | lo > −0.05 | **PASS (by 0.001)** |
| V-A3 qa3 4k ("before" questions) | **+0.001 [−0.018, +0.020]** (Q7 +0.057, Q14 −0.023, Q3 +0.017, G12 −0.047) | lo > −0.05 | **PASS** |
Secondary: stale-value error rate on qa1 conflict falls in 4 of 5 strata (Q7 4k 0.124 → 0.072, G12 0.222 → 0.119, Q7 16k 0.196 → 0.129,
Q14 0.062 → 0.052; Q3 0.129 → 0.134). The gain is larger where the base makes more stale errors (G12, 16k), as in PI.
**Reading:** on the standard benchmark the effect is small because the base is near ceiling (people move only a few times), but it is
significant and in the predicted direction. My preregistered prediction called V-A1 a coin flip; it passed. The static cost is real and
V-A2 passed only marginally (lower bound −0.049 against −0.05), largest at 16k (−0.066), the same trade-off as everywhere else. RII does
not harm questions that require a superseded location (qa3).

## P29 RESULT — Llama-3.1-8B (dev; 2026-12-10 11:40; rule S11 as fixed)
Step A (mech_probe, dev seeds 30–34): Ltop2 = L27.24, Ltop4 = L27.24.30.2 (p29_layers ranking in the task log). Step B (PI dev seeds
40–49 strict, U=24; FC v1 dev ctx 0–7, conflict n=632, static n=168):

| arm (gate ci30d4+frz, β 80) | PI | FC conflict | FC static | (i) X − U ≥ +0.10 | (ii) static X − base ≥ −0.05 | (iii) conflict margin ≥ 0 |
|---|---|---|---|---|---|---|
| base | 0.004 | 0.517 | 0.970 | | | |
| U′ (dst src) | 0.050 | 0.772 | 0.958 | | | |
| Ltop2 L27.24 | 0.337 | 0.628 | 0.970 | +0.287 ok | +0.000 ok | −0.094 FAIL |
| Ltop4 L27.24.30.2 | 0.474 | 0.722 | 0.935 | +0.424 ok | −0.036 ok | −0.001 FAIL (strict; not rounded) |
| **all** (all heads, all layers) | **0.607** | **0.850** | 0.929 | **+0.557 ok** | **−0.042 ok** | **+0.128 ok** |

**S11 selects X = `g:ci30d4+frz:80:all:q` for Llama** (only promising candidate). Warning seen on dev (secondary, not an S11
criterion): re-mention questions (old value re-stated later, n=30) fall under `all` in 6 of 8 contexts (ctx 0 and 7: 1.0 → 0.0; pooled base 1.000, U′ 0.967, X 0.600).
Mistral result pending (its own S11 decision; logged separately).

## PREREGISTRATION P29-C (Llama-3.1-8B, X = g:ci30d4+frz:80:all:q) — fixed 2026-12-10 11:45, BEFORE any P29-C data
Heads l8_heads.pt (top-16 induction heads, unchanged); gate as U′; only the destination changes (all heads of all layers instead of
the 16 source heads). Arms: base, U′ (g:ci30d4+frz:80:src:q), X. Data never run with X; PI seeds 1000–1019 never generated before;
HotpotQA test seed 5 (n=1000, same 7 exclusion files as L-1) never run on Llama.
**Primary:**
* C1 PI seeds 1000–1019 (U=24, strict), X − U′ (v_pi_analyze.py --pair F::U′::F::X): lo > 0.
* C2 FC v3 test3 conflict, X − base (k_analyze.py --cats conflict, context cluster bootstrap): lo > 0.
* C3 FC v3 test3 static, X − base (k_analyze.py --cats static): lo > −0.05.
* C4 HotpotQA test seed 5 EM, X − base (harm_analyze.py, margin 0.05; halves merged by concatenating rows): lo > −0.05.
**Secondary (no bar):** PI X − base; FC conflict X − U′ (dev: +0.078); FC rm X − base (dev predicts a cost, reported whatever it
is); old-value rates; HotpotQA F1; overhead. Holm: P29-C forms its own family (4 tests) in holm_audit and is added to the all-tests
count. No re-run, re-seed or rule change after unblinding; deviations logged. Cost ≈ 4 GPU-hours (1 GPU).

## P29 RESULT — Mistral-7B (dev; 2026-12-10 13:18; rule S11 as fixed) — **no candidate; family limit stands for Mistral**
Step A: Ltop2 = L19.28, Ltop4 = L19.28.31.21. Step B (PI dev 40–49 strict; FC v1 dev ctx 0–7; gate ci30d4+frz+csk4, β 80):

| arm | PI | FC conflict | FC static | rm (n=30) | (i) | (ii) | (iii) |
|---|---|---|---|---|---|---|---|
| base | 0.000 | 0.163 | 0.994 | 0.933 | | | |
| U (dst src) | 0.000 | 0.638 | 0.958 | 0.867 | | | |
| Ltop2 L19.28 | 0.000 | 0.372 | 0.988 | 0.933 | +0.000 FAIL | −0.006 ok | −0.216 FAIL |
| Ltop4 L19.28.31.21 | 0.141 | 0.411 | 0.988 | 0.933 | +0.141 ok | −0.006 ok | −0.176 FAIL |
| all | 0.589 | 0.343 | 0.476 | 0.267 | +0.589 ok | −0.518 FAIL | −0.244 FAIL |

Reading: on Mistral, damping every head does break PI (0.589), but it destroys static recall (0.994 → 0.476) and costs FC conflict
relative to U; layer-restricted destinations keep static recall but lose most of U's FC gain. No P29 confirmation for Mistral.
The paper's family limit is restated as: lifted for Llama if P29-C passes; stands for Mistral.

## P30 (dev, post-hoc — motivated by the P29 Mistral failure): dose of the all-heads destination on Mistral — added 2026-12-10 13:30, BEFORE any P30 data
Why: on Mistral `all` at β 80 lifted PI (0.589) but broke static recall (0.476). β is the logit penalty each destination head subtracts
(scores −= β·I); β 80 was chosen for 16 destination heads, and applying it at all 1024 heads is a much larger total intervention.
Hypothesis: a smaller β at all heads keeps part of the PI gain without the static collapse. This is the only follow-up tried for
Mistral; one dimension (β), three values fixed now.
Design: Mistral-7B, m7_heads.pt, gate ci30d4+frz+csk4. Arms: base, U (β 80, dst src), all at β ∈ {10, 20, 40}. PI dev seeds
**50–59** (never used; strict, U=24); FC v1 dev ctx 0–7 (dev, as in P29).
**Rule S12 (fixed now):** an arm is promising if it meets S11 (i)–(iii) on these data (PI X − U ≥ +0.10; FC static X − base ≥ −0.05;
FC conflict X − base ≥ (U − base) − 0.05). Among promising arms the smallest β is chosen. If one is chosen, a confirmation (PI
seeds 1020–1039, FC v3 test3 conflict/static, HotpotQA test seed 5) is preregistered before it is run; otherwise the Mistral family
limit stands and no further Mistral variants are tried. Cost ≈ 1.6 GPU-hours.

## RESULTS P29-C (Llama-3.1-8B, X = g:ci30d4+frz:80:all:q; unblinded 2026-12-10 13:45 on complete files; scripts/p29c_analysis.sh as committed in 179fd58)
Checks: PI 20 streams × 3 arms; FC v3 test3 711 conflict / 189 static / 47 rm, 9 contexts; HotpotQA halves merged, 1000 distinct ids.

| test | result | bar | verdict |
|---|---|---|---|
| C1 PI 1000–1019, X − U′ | 0.082 → 0.414, **+0.333 [+0.153, +0.511]** (wins 10, ties 4, losses 6) | lo > 0 | **PASS** |
| C2 FC v3 conflict, X − base | 0.481 → 0.879, **+0.398 [+0.329, +0.470]** | lo > 0 | **PASS** |
| C3 FC v3 static, X − base | 0.968 → 0.910, **−0.058 [−0.095, −0.021]** | lo > −0.05 | **FAIL** |
| C4 HotpotQA EM, X − base | 0.393 → 0.369, **−0.024 [−0.041, −0.008]** | lo > −0.05 | **PASS** (harm significant) |

Secondary: PI X − base +0.358 [+0.172, +0.542]; FC conflict X − U′ +0.087 [+0.055, +0.121]; **re-mention X − base −0.426
[−0.583, −0.273]** (0.957 → 0.532, n=47; the dev warning replicated).
**Verdict: P29-C fails as registered (C3).** The all-heads destination is not adopted for Llama; U′ stays the method of record and
the family limit stands as stated, now with a sharper description: on Llama, damping the induction-head trace at all heads does
break PI on fresh streams (+0.33 over U′) and adds +0.09 FC conflict accuracy over U′, but it pays with static recall (−0.058),
re-mentioned values (−0.43) and HotpotQA (−0.024). The gain is bought by suppressing the old value everywhere, including where it
is still correct. No re-run, re-seed or rule change.
Holm audit updated (65 tests): 52 of 56 registered passes survive; adding P29-C pushes K1 (static+rm W − U, a secondary-variant
test) below its Holm threshold in the all-tests family, in addition to L2, L5b and V-A2. U family unchanged (29/31). P29-C family:
3/3 registered passes survive.

## P31 (dev, post-hoc — motivated by the P29-C C3 failure): dose of the all-heads destination on Llama — added 2026-12-10 13:55, BEFORE any P31 data
Why: P29-C failed only on static recall (−0.058, bar −0.05), with a large re-mention cost; dev (−0.042) under-predicted the test cost.
Same reasoning as P30: β 80 at all heads is a large total intervention. One dimension (β), two values fixed now: 20, 40.
Design: Llama-3.1-8B, l8_heads.pt, gate ci30d4+frz. Arms: base, U′, all at β 20 and 40. PI dev seeds **60–69** (never used; strict,
U=24); FC v1 dev ctx 0–7.
**Rule S13 (fixed now; stricter than S11 because dev under-predicted the static cost):** an arm is promising if (i) PI X − U′ ≥ +0.10;
(ii) FC static X − base ≥ −0.025; (iii) FC conflict X − base ≥ (U′ − base) − 0.05; (iv) FC rm X − base ≥ −0.10. Among promising
arms the one with the higher dev PI is chosen. If one is chosen, confirmation P31-C is preregistered before it is run: PI seeds
1040–1059 (X − U′ lo > 0), FC v3 test3 conflict (lo > 0) and static (lo > −0.05), HotpotQA test seed 5 (lo > −0.05) — the same
four bars as P29-C. Disclosure: FC v3 test3 and HotpotQA seed 5 were already used for P29-C on Llama; P31-C would be a second look
at those test sets with a different arm, and is counted in the Holm audit. Otherwise the Llama family limit stands and no further
Llama variants are tried. Cost ≈ 1.3 GPU-hours.

## P31 RESULT — Llama (dev; 2026-12-10 15:15, complete files; rule S13 as fixed) — **no candidate; Llama family limit stands**
PI dev seeds 60–69 strict (n=10 streams/arm); FC v1 dev ctx 0–7 (conflict 632, static 168, rm 30).

| arm | PI | FC conflict | FC static | rm | (i) X − U′ ≥ .10 | (ii) static ≥ −.025 | (iii) margin ≥ 0 | (iv) rm ≥ −.10 |
|---|---|---|---|---|---|---|---|---|
| base | 0.015 | 0.517 | 0.970 | 1.000 | | | | |
| U′ (β 80, src) | 0.085 | 0.772 | 0.958 | 0.967 | | | | |
| all, β 20 | 0.548 | 0.929 | 0.970 | 0.800 | +0.463 ok | +0.000 ok | +0.207 ok | **−0.200 FAIL** |
| all, β 40 | 0.235 | 0.900 | 0.940 | 0.733 | +0.150 ok | **−0.030 FAIL** | +0.178 ok | **−0.267 FAIL** |

No arm is promising, so no P31-C is run and no further Llama variants are tried (as fixed in S13). Descriptive only: all-heads at β 20
has no static cost on dev and the best FC conflict of any arm (0.929); its sole failure is re-mentioned values (6 of 30 lost). PI is
not monotone in β (β 20 0.548, β 40 0.235, β 80 0.607 on other seeds in P29) — 10 streams per arm are noisy. The trade-off stated
after P29-C stands: suppressing the stale trace at all heads costs values that are re-stated and still correct.

## P30 RESULT — Mistral (dev; 2026-12-10 15:40, complete files; rule S12 as fixed) — **no candidate; Mistral family limit stands**
PI dev seeds 50–59 strict; FC v1 dev ctx 0–7 (conflict 632, static 168, rm 30).

| arm | PI | FC conflict | FC static | rm | (i) X − U ≥ .10 | (ii) static ≥ −.05 | (iii) margin ≥ 0 |
|---|---|---|---|---|---|---|---|
| base | 0.000 | 0.163 | 0.994 | 0.933 | | | |
| U (β 80, src) | 0.150 | 0.638 | 0.958 | 0.867 | | | |
| all, β 10 | 0.354 | 0.403 | 0.625 | 0.333 | +0.204 ok | −0.369 FAIL | −0.184 FAIL |
| all, β 20 | 0.604 | 0.465 | 0.649 | 0.367 | +0.454 ok | −0.345 FAIL | −0.122 FAIL |
| all, β 40 | 0.663 | 0.381 | 0.518 | 0.300 | +0.513 ok | −0.476 FAIL | −0.206 FAIL |

Even β 10 at all heads costs a third of static recall: on Mistral, the all-heads destination is not a dose problem. No further Mistral
variants are tried (as fixed in S12). Note: U itself reaches PI 0.150 on these seeds (0.000 on seeds 40–49), so Mistral's U PI is
not exactly zero but small and seed-dependent.

## 70B DEV (engineering; job 74464, 2026-12-10 16:26–17:05; no test data)
AWQ check PASS: dequantisation rel. err 1.7e-3 (layers 0 and 79); rif backend in off mode vs stock SDPA on the AWQ model — greedy 64/64
identical (the registered criterion), max |logit diff| 7.75 on a 167-token prompt (caveat, reported); 3 factual probes correct.
Induction heads (l70_heads.pt, random tokens): top score 0.876 (L18 H45), median 1.7e-4. Dev (FC v1 dev ctx 0–1, PI dev seeds 0–1),
base → U′: PI 0.109 → 0.152, 0.196 → 0.348; FC conflict 0.759 → 0.848, 0.620 → 0.696; static 1.000 → 1.000. Timing ≈ 4–7 min per FC
context per arm, 2–6 min per PI stream per arm.

## PREREGISTRATION X (scale: Llama-3.3-70B-Instruct, AWQ 4-bit) — fixed 2026-12-10 17:15, BEFORE any 70B test data
U′ unchanged (g:ci30d4+frz:80:src:q, the Llama-family method of record), top-16 heads from l70_heads.pt; model split over 2 GPUs
(std/awq_load.py, RIF_AWQ=1). Data never run on this model: FC v3 test3 (9 contexts); HotpotQA test seed 5, n=1000, same 7
exclusion files as L-1/P29-C (4 quarters, rows concatenated, 1000 distinct ids checked); PI seeds 1100–1109 (never generated).
**Primary:**
* X1 FC v3 test3 conflict, U′ − base (k_analyze.py, context cluster bootstrap): lo > 0.
* X2 HotpotQA EM, U′ − base (harm_analyze.py, margin 0.05): lo > −0.05.
**Secondary (no bar):** FC v3 static and rm U′ − base; PI 1100–1109 (U=24, strict) U′ − base (v_pi_analyze.py); old-value rates;
HotpotQA F1; overhead; the scale trend of the FC v3 conflict gain across Llama-3.1-8B (I) and Llama-3.3-70B (descriptive; different
model generations). Holm: X1, X2 join the U family and the all-tests family. Caveat stated in advance: 4-bit weights, so a null
could reflect quantisation; the AWQ check above is the evidence that the rif backend itself is faithful.
No re-run, re-seed or rule change after unblinding; deviations logged. Cost ≈ 6 h wall-clock on 2 GPUs ≈ 12 GPU-hours (over the
6 GPU-h ask-first line; approved by the authors;
reported).

## RESULTS X (Llama-3.3-70B-Instruct AWQ, U′; unblinded 2026-12-10 23:20 on complete files; scripts/x_analysis.sh as committed in 4985a31)
Checks: FC v3 test3 711 conflict / 189 static / 47 rm, 9 contexts; HotpotQA 4 quarters merged, 1000 distinct ids; PI 10 streams × 2 arms;
no tracebacks (jobs 74605, 74606).

| test | result | bar | verdict |
|---|---|---|---|
| X1 FC v3 conflict, U′ − base | 0.705 → 0.842, **+0.138 [+0.107, +0.170]** | lo > 0 | **PASS** |
| X2 HotpotQA EM, U′ − base | 0.396 → 0.401, **+0.005 [−0.002, +0.012]** (arm-only 9, base-only 4) | lo > −0.05 | **PASS** |

Secondary: FC static −0.011 [−0.026, +0.000]; rm −0.021 [−0.065, +0.000]; **PI 1100–1109 0.196 → 0.370, +0.174 [+0.115, +0.241],
wins 10/10**. Scale (descriptive, different generations): Llama-3.1-8B FC v3 conflict +0.31 (I), Llama-3.3-70B +0.14; the 70B base
is higher (0.705 vs 0.481) and it still makes stale errors that RII removes (old-value errors fall). RII transfers to a 70B model
without retuning, with no detectable HotpotQA cost.

## PREREGISTRATION B (published training-free baselines: H2O KV eviction, DoLa decoding) — fixed 2026-12-11, BEFORE any B data
Why: we compared U with recency bias, sliding window, head ablation, random/all heads, reordering, CoT and an instruction, but not
with published training-free methods a reviewer would name. Two families: (1) **H2O** (Zhang et al. 2023), the canonical
"forgetting" method for LLM memory — after the context is read, each head keeps only its heavy hitters (largest accumulated
attention) plus the most recent tokens; questions and answers see only the kept context (std/rif.py mode h2o; tests
test_h2o_baseline: scores equal eager attention column sums, evicted keys get exactly zero attention, keep-all equals base).
(2) **DoLa** (Chuang et al. 2024), contrastive layer decoding for factuality — final-layer log-probs minus those of the
premature layer with maximal Jensen–Shannon divergence (HF candidate-layer convention, logit lens with the final norm), adaptive
plausibility α = 0.1, no repetition penalty (answers are short) (test_dola_baseline: cached decoding equals full recompute).
Models: Qwen2.5-7B (U), Mistral-7B (U), Llama-3.1-8B (U′) — three families.
**Dev selection (each baseline gets its own best setting per model; scripts/b_select.py):** H2O budget 20 / 50 / 80 % of the
context, split equally heavy/recent (h2o:0.1:0.1, h2o:0.25:0.25, h2o:0.4:0.4); DoLa layers high / low. Dev data: PI seeds
**70–74** (never used; U=24, strict) and FC v1 dev ctx 0–3. Score = (PI accuracy + FC conflict accuracy) / 2; ties → first listed.
**Test (fresh):** FC v3 test3 and PI seeds **1200–1219** (never used); arms base, U (U′ Llama), H2O*, DoLa*.
**Primary (pooled over the 3 models, equal weights):**
* B1 FC v3 conflict, U − H2O* (k_analyze.py, context cluster bootstrap): lo > 0.
* B2 FC v3 conflict, U − DoLa*: lo > 0.
* B3 PI 1200–1219, U − H2O* (v_pi_analyze.py): lo > 0.
* B4 PI 1200–1219, U − DoLa*: lo > 0.
Prediction: all four pass. DoLa targets parametric factuality, not in-context staleness. H2O keeps what was attended most, and a
value that was retrieved many times (a stale value) is by construction heavily attended, so H2O may keep stale values.
**Secondary (no bar):** each baseline − base on FC conflict / static / rm and PI; static U − baseline; chosen settings; overhead.
Holm: family B (4 tests) and the all-tests family. No re-run, re-seed or rule change after unblinding; deviations logged.
Cost ≈ 3 GPU-h dev + 6.5 GPU-h test ≈ 10 GPU-hours (over the 6 GPU-h ask-first line; approved by the authors; reported).

## RESULTS B (published baselines H2O / DoLa; unblinded 2026-12-11 09:05 on complete files; scripts/b_analysis.sh as committed in c21d4bc)
Checks: per model FC v3 test3 947 questions × 4 arms (9 contexts), PI 20 streams × 4 arms; all tasks rc=0. Reproducibility: base and
U on FC v3 conflict equal the earlier confirmed values exactly in all three models (Q7 0.350 → 0.588, M7 0.208 → 0.692, L8
0.481 → 0.792; deterministic greedy), so the new code paths leave existing arms unchanged.
Dev selection (B_sel_*.txt, b_select.py): H2O budget Q7 50 %, M7 20 %, L8 80 %; DoLa Q7 high, M7 high, L8 low.

| test (pooled over Q7, M7, L8) | result | bar | verdict |
|---|---|---|---|
| B1 FC v3 conflict, U − H2O* | **+0.390 [+0.361, +0.418]** (Q7 +0.241, M7 +0.574, L8 +0.354) | lo > 0 | **PASS** |
| B2 FC v3 conflict, U − DoLa* | **+0.338 [+0.314, +0.360]** (Q7 +0.236, M7 +0.487, L8 +0.290) | lo > 0 | **PASS** |
| B3 PI 1200–1219, U − H2O* | **+0.257 [+0.206, +0.309]** (Q7 +0.621 20/20 wins, M7 +0.104, L8 +0.047) | lo > 0 | **PASS** |
| B4 PI 1200–1219, U − DoLa* | **+0.258 [+0.206, +0.310]** (Q7 +0.605 20/20, M7 +0.118, L8 +0.050) | lo > 0 | **PASS** |

Secondary (no bar): **H2O* − base**: conflict −0.045 [−0.068, −0.023], static −0.224 [−0.265, −0.183], PI +0.005 [−0.006, +0.019] —
evicting by attention mass does not remove stale values (PI unchanged) but removes unchanged facts (static −0.13 to −0.28 per model);
as predicted, attention-mass forgetting keeps what was retrieved often, which includes the stale values. **DoLa* − base**: conflict
+0.007 [−0.010, +0.024], static −0.004, PI +0.004 — contrastive layer decoding does not touch in-context staleness. U − H2O* static
+0.217 [+0.173, +0.261]; U − DoLa* static −0.004 [−0.014, +0.005]. (The "FAIL" printed by v_pi_analyze for baseline − base is its
default bar, not a registered test.) Reading: neither published family reproduces RII; forgetting must be *targeted at what a
cue retrieved*, not at what is weakly attended.

## 72B DEV (engineering; Qwen2.5-72B-Instruct-AWQ, revision 698703e, downloaded to /path/to/models/q72awq; no test data)
Loader generalised to Qwen2 (q/k/v biases, d5ffb71). Job 74686: the new checks failed on two bugs in the checks themselves (check [1]
compared a biased layer with an unbiased reference; [4a] printed the cumulative flag) while the model was healthy (perplexity 5.20,
probes correct, 64/64 greedy); fixed in c8eb553 and re-run (job 74687): **AWQ CHECK PASS** — dequantisation rel. err 1.7e-3 (layer 0
q_proj incl. bias, layer 79 down_proj); rif-off vs stock SDPA greedy 64/64 identical, max |logit diff| 14.219 on 162 tokens
(fp32 vs bf16 attention; caveat); 240 attention biases loaded; perplexity 5.20 on a 151-token encyclopedic passage; 3 probes correct.
Induction heads (q72_heads.pt): top 0.987 (L62 H58), median 4.6e-4. Dev (PI seeds 0–1, FC v1 dev ctx 0–1), base → U:
PI 0.457 → 0.565, 0.457 → 0.630; FC conflict 0.684 → 0.797, 0.722 → 0.797; static 1.000 → 1.000. Timing ≈ 4.7–8 min per FC context
per arm, 2.4–3 min per PI stream per arm. Note: the 72B base already scores ~0.46 on PI (Qwen2.5-7B: 0.017).

## PREREGISTRATION Y (scale, second family: Qwen2.5-72B-Instruct, AWQ 4-bit) — fixed 2026-12-11, BEFORE any 72B test data
U unchanged (g:ci30d4+frz+csk4:80:src:q, the method of record for Qwen), top-16 heads from q72_heads.pt (random tokens); 2 GPUs
(RIF_AWQ=1). Data never run on this model: FC v3 test3; PI seeds **1300–1319** (never generated; U=24, strict); HotpotQA test seed 5,
n=1000, same 7 exclusion files (4 quarters, 1000 distinct ids checked).
**Primary:**
* Y1 FC v3 test3 conflict, U − base (k_analyze.py, context cluster bootstrap): lo > 0.
* Y2 PI 1300–1319, U − base (v_pi_analyze.py, stream bootstrap): lo > 0.
* Y3 HotpotQA EM, U − base (harm_analyze.py, margin 0.05): lo > −0.05.
Predictions: all pass; the PI gain is smaller than at 7B/14B because the 72B base is already ~0.46 on dev.
**Secondary (no bar):** FC static and rm; old-value rates; HotpotQA F1; overhead; scale trend within Qwen2.5 (7B, 14B, 72B;
descriptive). Holm: Y1–Y3 join the U family and the all-tests family. Same caveat as X (4-bit weights). No re-run, re-seed or rule
change after unblinding; deviations logged. Cost ≈ 7.5 h wall-clock on 2 GPUs ≈ 15 GPU-hours (over the 6 GPU-h line; the authors
approved this; reported).

### Exploratory: Proposition 1 (latest-value exemption) — trace by update age (scripts/trace_age.py), 2026-12-11
Not preregistered; PI DEV seeds only. Claim (follows from the gate definition + frz): a value token of key K's i-th update can only
receive gated trace from rows whose matched suffix equals the context within D tokens before it, i.e. later mentions of K's cue;
so the latest value (no later mention in the study phase) receives none, and stale value i receives trace from exactly k-i rows.
Deviations = other cues sharing a suffix with K's cue (partial-cue leakage; the category-competitor route of the cost).
CPU PREVIEW, Qwen2.5-1.5B (own top-16 heads, h15_ind.pt), 16 keys x 8 updates, dev seed 0, gate ci30d4+frz+csk4, T=852:
| later mentions | 0 (latest) | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| mean trace per value | 0.0147 | 0.0701 | 0.1145 | 0.1638 | 0.1912 | 0.3306 | 0.5019 | 0.7576 |
| frac. values with trace < 1e-6 | 0.875 | 0.312 | 0.188 | 0.188 | 0.125 | 0.125 | 0.062 | 0.125 |
Spearman(later, trace | stale) = 0.623. Mass shares (sinks excluded): latest 0.003, stale 0.489, other 0.507 (key / separator tokens).
GPU run on the six Q models (dev seeds 0-2, 46 keys x 24 updates) queued as trace_age_dev (after Y, to stay within 2 GPUs).

## RESULTS Y (Qwen2.5-72B-Instruct AWQ; unblinded 2026-12-11 17:40 on complete files; scripts/y_analysis.sh exactly as preregistered)
Jobs 74706 (FC v3 test3 + PI 1300–1319) and 74707 (HotpotQA, 4 quarters, 1000 distinct ids asserted); 0 tracebacks; FC 9 contexts ×
947 questions per arm, PI 20 streams per arm.
| test | result | bar | verdict |
|---|---|---|---|
| Y1 FC v3 conflict U − base | 0.774 → 0.842, **+0.069 [+0.051, +0.097]** (n=711, 9 contexts) | lo > 0 | **PASS** |
| Y2 PI 1300–1319 U − base | 0.457 → 0.664, **+0.208 [+0.168, +0.247]** (20/20 streams improve) | lo > 0 | **PASS** |
| Y3 HotpotQA EM U − base | 0.478 → 0.478, **+0.000 [−0.009, +0.009]** (10 vs 10 discordant) | lo > −0.05 | **PASS** |
Secondary (no bar): FC static 1.000 → 0.995, −0.005 [−0.016, +0.000] (n=189); re-mention 0.957 → 0.957, +0.000 (n=47); old-value rate on
FC conflict 0.222 → 0.152; PI old-value rate 0.482 → 0.288 (miss 0 in both); HotpotQA F1 0.689 → 0.691; overhead U/base wall-clock 1.70×
on FC (4559 s / 2679 s), 1.20× per PI stream (179 s / 150 s).
Prediction "PI gain smaller than at 7B/14B" held. Scale trend within Qwen2.5 (descriptive; different seeds/rounds for 7B/14B): FC conflict
gain +0.238 (7B) / +0.139 (14B) / +0.069 (72B) with base .350/.644/.774; PI gain +0.715 / +0.666 / +0.208 with base .017/.097/.457.
The gain shrinks as base improves, but at 72B RII still removes a third of stale answers on FC (0.222 → 0.152) and 40% on PI
(0.482 → 0.288), with no cost on unchanged facts, re-mentions or HotpotQA. Holm: Y1–Y3 join the U family and the all-tests family.
GPU: ≈ 6.4 h wall-clock on 2 GPUs ≈ 13 GPU-hours (under the 15 estimated).
GPU RUN (task trace_age_dev, job 74722, 2026-12-11 17:37–17:50; exploratory; PI dev seeds 0–2, 46 keys × 24 updates; U, U′ for Llama;
each model's own top-16 heads). Per model: 138 latest values, 3174 stale values.
| model | mean trace, latest | frac. latest exactly 0 | mean trace, stale | stale/latest | trace at 1 / 5 / 10 / 23 later mentions | Spearman(later, trace) | mass share latest / stale / other |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 0.0012 | 0.551 | 0.455 | 379× | 0.036 / 0.143 / 0.277 / 1.592 | 0.87 | 0.0001 / 0.464 / 0.536 |
| Qwen2.5-14B | 0.0011 | 0.558 | 0.499 | 454× | 0.046 / 0.177 / 0.330 / 1.325 | 0.89 | 0.0000 / 0.494 / 0.506 |
| Qwen3-8B | 0.0016 | 0.623 | 0.528 | 330× | 0.067 / 0.197 / 0.349 / 1.716 | 0.83 | 0.0001 / 0.506 / 0.494 |
| Gemma-3-12B | 0.0013 | 0.297 | 0.358 | 275× | 0.042 / 0.138 / 0.245 / 0.971 | 0.82 | 0.0001 / 0.462 / 0.538 |
| Mistral-7B | 0.0103 | 0.464 | 0.483 | 47× | 0.060 / 0.192 / 0.351 / 1.334 | 0.85 | 0.0004 / 0.459 / 0.540 |
| Llama-3.1-8B (U′) | 0.0023 | 0.457 | 0.375 | 163× | 0.049 / 0.170 / 0.286 / 0.938 | 0.83 | 0.0001 / 0.504 / 0.496 |
Reading: Proposition 1 holds approximately in all six models. Latest values get at most 0.0004 of the trace mass (stale 0.459–0.506) and
47–454× less trace per value than stale ones. Trace grows monotonically with later mentions. The exemption is not exact: only 0.297–0.623
of latest values get exactly zero, the leakage that (A) allows. Targeting is equally clean on Mistral and Llama, consistent with Q
(their limit is which heads carry the stale value, not RII's targeting). "other" = key / separator tokens.

## ENGINEERING FB (fast path std/rif_fast.py: cost vs context length; PI DEV seed 0 streams; scripts/fast_bench.py; jobs 74873, 2026-12-11)
Arms: fbase = stock SDPA; fg = fast RII (U; U′ for Llama); base / g = reference fp32-eager implementation (≤32k). One stream per length;
answer capped at 64 new tokens (cost only: 64 tokens cover a few of 46 keys, so strict accuracy is ~0 for every arm and is not a result;
where non-zero, fg = g: 0.087/0.087 at 8k, 0.022/0.022 at 32k on Qwen). Wall-clock (prefix + answer, s) and peak GPU memory (GiB):
| model | T | fbase | fg | base (ref) | g (ref) | fg/fbase | g/fg |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | 4.1k | 3.7 s, 15.0 | 5.5 s, 15.2 | 4.8 s, 16.5 | 7.1 s, 16.8 | 1.49× | 1.29× |
| Qwen2.5-7B | 8.1k | 3.9 s, 15.7 | 6.3 s, 16.1 | 9.2 s, 18.9 | 14.5 s, 19.6 | 1.63× | 2.29× |
| Qwen2.5-7B | 15.6k | 5.4 s, 17.1 | 11.0 s, 21.2 | 22.1 s, 23.4 | 40.1 s, 25.3 | 2.04× | 3.66× |
| Qwen2.5-7B | 31.2k | 8.9 s, 20.0 | 24.5 s, 22.3 | 73.3 s, 33.5 | 140.5 s, 39.0 | 2.76× | 5.73× |
| Llama-3.1-8B | 4.1k | 5.0 s, 15.9 | 6.8 s, 15.9 | 6.6 s, 17.9 | 9.1 s, 18.4 | 1.36× | 1.35× |
| Llama-3.1-8B | 8.1k | 4.5 s, 16.9 | 6.9 s, 16.9 | 10.7 s, 20.8 | 17.7 s, 22.0 | 1.53× | 2.57× |
| Llama-3.1-8B | 15.6k | 5.5 s, 18.6 | 10.7 s, 20.1 | 28.4 s, 26.4 | 51.3 s, 29.2 | 1.96× | 4.79× |
| Llama-3.1-8B | 31.1k | 11.0 s, 22.2 | 25.4 s, 22.5 | 96.3 s, 38.7 | 183.6 s, 46.1 | 2.30× | 7.23× |
| Llama-3.1-8B | 62.0k | 24.3 s, 29.4 | 66.5 s, 30.3 | — | — | 2.74× | — |
| Llama-3.1-8B | 100.7k | 49.8 s, 38.5 | 146.6 s, 40.6 | — | — | 2.94× | — |
(100.7k = longest stream the PI dictionary allows, 400 updates/key; the 128k target is unbuildable, fb_l8 failed there after saving.)
Reading: the fast path makes RII cheaper than the *reference baseline* at every length ≥ 8k, keeps memory within 2.1 GiB of stock
attention at 100k tokens (40.6 vs 38.5 GiB; the reference trace is dense T×T), and runs RII at 100k tokens on one GPU. Its overhead over
stock SDPA grows from 1.4–1.5× (4k) to 2.7–2.9× (62–100k): the gate events grow ~quadratically in the number of repeated cues
(38M events at 100k). Further speed-up is engineering (fused event kernel), not claimed.
Fidelity (StateBench DEV v2, Qwen2.5-7B, 192 rows, job 74872): fbase vs base predictions agree 186/192, fg vs g 186/192 — the fast/ref
disagreement under RII equals the bf16-SDPA vs fp32-eager disagreement without it. Exact equality in fp32: tests/test_rif.py
test_fast_matches_reference (gates ci30d4+csk4+frz and three others, three nin values; logits atol 1e-4, greedy answers equal).
StateBench DEV v2 (Qwen2.5-7B, 4 rows per config × stratum; engineering only): base / U(ref) / fbase / fg accuracy — aperiodic
0.66/0.69/0.66/0.66 (n=80), r-trivial 1.00 all (n=80), solvable 0.31/0.38/0.25/0.38 (n=32). Per-row seconds for fbase+fg ≈ 1.7 / 3.0 /
4.9 / 9.9 at under_2k / 4k / 8k / 16k (reference pair 2.5 / 5.4 / 12.1 / 42.6).

## PREREGISTRATION SB (StateBench: an independent, third-party state-tracking benchmark) — fixed 2026-12-11, BEFORE any SB test data
Benchmark: allenai/state-bench revision ceb0bbf5 (Petty, Merrill & Sabharwal 2026), never used to design or tune RII. Scoring fixed in
scripts/statebench_run.py (commit before this one): multiple choice over the five given final states by summed log-probability
(raw text, single-space joiner, no chat template); RII study phase = the prefix up to the final answer line ("Final colors:"), or the
whole prefix where there is none (integer-code). Split: TEST = sha256(source_example_id) % 5 ≠ 0 (DEV rows were the only ones scored).
Rows: per (config, stratum), the first **24** TEST rows by sha256(example_id) (identical across models). --max-tokens 24000 (longest
selected prefix in any of the six tokenizers: 22,471, Mistral; token boundaries checked clean on all 1,232 selected rows × 5 tokenizers
without scoring). Configs: all five formats × {aperiodic, r-trivial} + both solvable formats (integer-code, spreadsheet-cells).
Strata: tokens_under_2k, 4k, 8k, 16k.
**Models and arms (fixed; same heads/gates as confirmed before, no tuning):** Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B, Mistral-7B: U =
g:ci30d4+frz+csk4:80:src:q; Llama-3.1-8B: U′ = g:ci30d4+frz:80:src:q. These five run on the **fast path** (fbase vs fg; same
attention backend in both arms) — deviation from earlier preregs, justified by the exact fp32 equivalence test and the DEV agreement
above, needed to fit 16k contexts in the budget. Gemma-3-12B (sliding-window layers, not supported by the fast path): reference
implementation, base vs g:U, strata ≤ 8k only (cost).
**Primary** (scripts/sb_analysis.sh, fixed now; sb_analyze.py, cluster bootstrap over source traces within model, B=10,000, seed 0):
* SB1 aperiodic (reassignment by value = proactive interference), pooled over the six models: U − base, **lo > 0**.
* SB2 r-trivial (values never change; harm check), pooled over the six models: U − base, **lo > −0.05**.
Predictions: SB2 passes (DEV base is at ceiling 1.00). SB1 is genuinely uncertain: DEV on Qwen2.5-7B was +0.03 (reference) / +0.00
(fast), n=80; StateBench aperiodic streams have only 3–5 variables with many reassignments of a *small shared value set* (values
recur across variables), unlike PI/FC where values are distinct — the ci gate sees cue matches, but stale values of one variable are
current values of another, so inhibition can hit correct answers. A FAIL will be reported as a boundary of the method.
**Secondary (no bar):** per-model, per-format, per-stratum differences (sb_analyze printout); solvable (x ← x+d mod n): U − base,
prediction no gain or a loss (the latest value is computed from the stale ones, so inhibiting them should not help); fidelity on
TEST (Qwen2.5-7B, aperiodic, under_2k + 4k: reference base and g arms also run; agreement fg↔g and fbase↔base, and U − base under
the reference implementation); long context (Llama-3.1-8B, cube-painting aperiodic + r-trivial, tokens_32k, first 40 TEST rows,
--max-tokens 40000, fast path: U′ − base with CI, descriptive); per-row cost fg/fbase.
Holm: SB1–SB2 join the U family and the all-tests family. No re-run, re-seed, row change or rule change after unblinding; deviations
logged. Note: one source trace is rendered in all five formats (example_id is shared across formats), so rows sharing a trace are correlated; the bootstrap resamples whole traces (≈ 24 per stratum per model). Pre-data fix: sb_analyze.py keyed rows on example_id alone, which a dry run on DEV stand-in files exposed; the key is now (config, example_id). Cost ≈ 14 GPU-hours (≈ 7 h wall-clock on 2 GPUs; over the 6 GPU-h line — the authors asked for this optional experiment; reported).

## RESULTS SB (StateBench, 6 models; unblinded 2026-12-12 03:15 on complete files; scripts/sb_analysis.sh exactly as preregistered)
Jobs 74872/74873 (tasks sb_gm12, sb_q14, sb_q7, sb_q3, sb_m7, sb_l8, sb_q7ref, sb_l8_32k), 2026-12-11 20:25 – 2026-12-12 03:14; 0
tracebacks; 0 rows skipped; 1152 rows per model (Gemma 864, ≤8k). Full printout: $O/SB_analysis.txt.
| test | result | bar | verdict |
|---|---|---|---|
| SB1 aperiodic U − base, pooled 6 models | 0.790 → 0.823, **+0.033 [+0.023, +0.044]** (n=2760, 127 traces/model) | lo > 0 | **PASS** |
| SB2 r-trivial U − base, pooled 6 models | **−0.002 [−0.004, +0.000]** (n=2760) | lo > −0.05 | **PASS** |
SB1 per model (descriptive; per-model CIs computed after unblinding with the same bootstrap, not preregistered):
Qwen2.5-7B .752→.802 +0.050 [+0.022, +0.079]; Qwen2.5-14B .823→.831 +0.008 [−0.013, +0.030]; Qwen3-8B .806→.819 +0.013
[−0.011, +0.036]; Mistral-7B .777→.833 +0.056 [+0.024, +0.089]; Llama-3.1-8B (U′) .704→.760 +0.056 [+0.032, +0.082];
Gemma-3-12B (ref., ≤8k) .906→.917 +0.011 [−0.003, +0.027]. All six point estimates positive; three individually significant.
Per format: cube-painting +0.071, spreadsheet +0.040, people-in-rooms +0.024, integer-code +0.016, status-lights +0.016 (all
positive). Per stratum: under_2k +0.035, 4k +0.019, 8k +0.029, 16k +0.053 (base 0.625 at 16k).
Secondary (no bar): solvable −0.013 [−0.035, +0.009] (n=1104) — as predicted, no gain (the latest value is computed from stale
ones); fidelity on TEST (Qwen2.5-7B aperiodic ≤4k): fbase=base 236/240, fg=g 235/240, and the reference implementation gives
+0.046 [+0.013, +0.081] (fast path on the whole Q7 file +0.050); long context (Llama-3.1-8B cube-painting 32k, n=40): base 0.250
(near chance 0.2; floor) → 0.250, r-trivial 0.975 → 1.000 — uninformative for benefit; cost fg/fbase 1.82–1.99× per row (2.20× at 32k).
Reading: on a third-party benchmark never used in development, RII removes ~16% of errors on value-reassignment tracking (error
0.210 → 0.177) with no cost on immutable values. My preregistered worry (shared value sets would make inhibition hit current values)
did not materialise. Notably the two families where PI rescue was weak (Mistral, Llama-8B) gain the most here (+0.056 each); the
gain is again smallest where base accuracy is highest (Qwen2.5-14B, Gemma). Holm: SB1–SB2 join the U family (42 tests, 38 passed,
36 survive) and the all-tests family (76 tests, 67 passed, 63 survive); both SB tests survive. GPU ≈ 6.8 h wall on 2 GPUs ≈ 13.6 GPU-h.

## PLAN S (semantic extension: inhibition without a lexically repeated cue) — fixed 2026-12-12 ~12:30, BEFORE any S data
Motivation: U's gate needs an exactly repeated, informative cue; on paraphrased updates (LongMemEval, STALE) it does not fire.
Idea (prediction-error-gated inhibition; memory updating is driven by prediction error, e.g. Sinclair & Barense 2019): when the
next token surprises the model, what its retrieval heads were retrieving at that moment is the likely stale competitor, so it is
inhibited — no lexical match needed. Gate part seX (fast path only): row s (s + 1 < nin) fires iff surprisal(x_{s+1}) ≥ X/10 nats;
its targets are the non-local, non-sink tokens j (N ≤ j ≤ s − 16) that the source heads attend to with mean probability ≥ 0.005;
weight = that attention (as for every RII event). Union with the ci events (deduplicated); cskN then applies to the union.
Data built for this before any model saw it: **FC-para** (scripts/fcpara_build.py; FC-fresh v1 DEV and v3 test3 contexts with every
update fact rewritten by a fixed hand-written paraphrase of its relation, no shared content word; sha256 b424f003…; questions and
golds unchanged, so each item has a lexical twin). Natural-text development: OAKS-Novel DEV books (P24, P12, P13, P11).
**Dev candidates** (Qwen2.5-7B; Llama-3.1-8B with N = 0 as for U′): S1 = se60, S2 = se40, S3 = ci30d4 ∪ se60, S4 = ci30d4 ∪ se40
(all +frz, csk4 for Qwen, β 80, :q), against fbase and U. Dev data: FC-para dev (8 contexts), FC-fresh v1 dev (lexical, 8
contexts), PI dev seeds 0–4, OAKS-N DEV ≤ 30k, HotpotQA dev seed 6 (n = 300, harm).
**Selection rule (fixed now):** eligible iff, on BOTH models, FC v1 dev conflict gain ≥ U's − 0.05, PI dev gain ≥ U's − 0.10,
FC static and re-mention change ≥ −0.05 vs base, HotpotQA dev EM change ≥ −0.02. Among eligible, pick the largest mean (over the two
models) of FC-para dev conflict gain + OAKS DEV "updated" gain. **Go/no-go:** S goes to a preregistered test only if the pick beats
U on FC-para dev conflict by ≥ +0.03 on average; otherwise S is reported as a negative development result.

## RESULTS S-dev (PLAN S, DEV data only; scripts/sdev_select.py exactly as committed; jobs 74980/74981, 2026-12-12/13)
Full table: $O/SD_select.txt. Gains vs fbase (Qwen2.5-7B / Llama-3.1-8B):
| arm | FC-para dev conflict | FC v1 dev conflict | FC v1 rm | PI dev | HotpotQA dev EM | OAKS DEV updated |
|---|---|---|---|---|---|---|
| U (Llama U′) | +0.122 / +0.285 | +0.226 / +0.247 | −0.033 / +0.000 | +0.457 / +0.070 | −0.007 / −0.003 | +0.014 / −0.014 |
| se60 | +0.057 / collapse | +0.131 / collapse | −0.033 | +0.396 | −0.023 | +0.000 |
| se40 | +0.055 / collapse | +0.142 / collapse | −0.100 | +0.674 | −0.037 | +0.004 |
| ci30d4 ∪ se60 | +0.146 / collapse | +0.210 / collapse | −0.133 | +0.474 | −0.020 | +0.014 |
| ci30d4 ∪ se40 | +0.149 / collapse | +0.209 / collapse | −0.167 | +0.770 | −0.027 | +0.000 |
("collapse": on Llama every se arm scores 0 on every task — answers drift into restating the question. Probable cause, not
verified: with N = 0 (no csk, as for U′) the se targets include the BOS attention sink, which Llama's source heads attend to heavily,
so the sink is inhibited; PLAN S meant "non-sink" targets but specified them as j ≥ N. A design flaw of the plan.)
**Verdict by the committed rule: no candidate eligible → S is a negative development result; no S test.** The verdict does not
depend on the Llama flaw: on Qwen2.5-7B alone every candidate already fails an eligibility bar (se60/se40: FC v1 conflict below
U − 0.05; the ci ∪ se unions: re-mention cost −0.133/−0.167). The prediction-error gate adds PI rescue (+0.770 vs +0.457) but buys it
with collateral inhibition of re-mentioned facts and gains only +0.027 over U on paraphrased updates.
**Unexpected (exploratory, DEV):** U itself helps on paraphrased updates: FC-para dev conflict +0.122 (Qwen2.5-7B) and +0.285 (Llama),
vs +0.226 / +0.247 on the lexical twins. The repeated *subject* name is an informative cue: its later mention re-retrieves the old
fact, whose value lies within the window after the earlier mention. Confirmed below on untouched FC-para TEST contexts (PREREG FP).
**OAKS-N DEV (≤ 30k tokens; 4 books, 88 questions):** U − base on updated items: Q7 +0.014 [−0.033, +0.069], L8 −0.014, Q14 +0.036,
Q3 −0.014, M7 −0.039 (all CIs cover 0); all items −0.026 / −0.004 / +0.000 / −0.004 / +0.005. Base updated accuracy 0.55–0.65 (no floor).
Cost: Q7 "cannot answer" items −0.060 [−0.096, −0.030]; M7 first-state items −0.057 [−0.100, −0.020].

## PREREGISTRATION OK (OAKS-Novel: natural, paraphrased knowledge updates in novels) — fixed 2026-12-14, BEFORE any OAKS TEST data
Data: adobe-research/OAKS @0bbc4b3 (sha256 in /path/to/data/oaks/MANIFEST_0bbc4b3.sha256), TEST books = the 15 with
sha256(bid) % 5 ≠ 0. Protocol fixed in scripts/oaks_run.py (official prompts kaistAI/OAKS @c1a76e6; letter scored by likelihood after
'{"answer": "'; every time step whose book-so-far + longest question fits --cap; one pass per book, exact checkpoints).
Models/arms (fast path, as confirmed before): Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B, Mistral-7B with U; Llama-3.1-8B with U′; cap 30000.
**Primary** (scripts/oaks_analyze.py, question-cluster bootstrap within model, pooled over the five models):
* OK1 updated items (an earlier, different answer state exists), U − base: **lo > 0**.
* OK2 non-updated items (first ∪ cannot), U − base: **lo > −0.05** (harm).
Predictions (from DEV): **OK1 FAILS** (no effect in narrative text, where the old state is rarely re-cued lexically); OK2 passes.
**Secondary (no bar):** per model, per book, per category; official OAKS simple accuracy; Llama-3.1-8B at cap 100000 (≈ 50 time steps
per book, many more updates): U′ − base on updated and non-updated items; cost.
Holm: OK1–OK2 join the U family and the all-tests family. Cost ≈ 8 GPU-hours.

## PREREGISTRATION FP (paraphrased updates: FC-para TEST) — fixed 2026-12-14, BEFORE any FC-para TEST data
Data: /path/to/data/upd/fcfresh/fcpara.json split test3 (9 contexts; built 2026-12-12 by scripts/fcpara_build.py,
sha256 b424f003…; never run by any model): FC-fresh v3 contexts whose every update fact is a fixed paraphrase (no shared content word
with the original relation phrase; object first in 10 of 40 relations); questions and golds unchanged.
Models/arms: Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B, Mistral-7B (U), Llama-3.1-8B (U′); fast path; fcfresh_run.py (greedy, ≤ 16 tokens).
**Primary** (scripts/k_analyze.py, context-cluster bootstrap within model, pooled over the five models):
* FP1 conflict questions, U − base: **lo > 0**. Prediction: PASS (DEV +0.122 / +0.285).
* FP2 static questions, U − base: **lo > −0.05**. Prediction: PASS.
**Secondary:** re-mention; per model; old-answer rate; and the lexical twins: the same five models, arms and backend on FC-fresh v3
test3 (already unblinded with the reference implementation), to report paraphrase retention = gain(FC-para) / gain(FC v3) per model.
Holm: FP1–FP2 join the U family and the all-tests family. Cost ≈ 4 GPU-hours. No re-run, re-seed or rule change after unblinding.
**FP addendum (2026-12-14, while FP jobs ran, BEFORE any FP result was looked at): mechanism check on DEV falsifies my hypothesis.**
Hypothesis: on paraphrased updates U works because the repeated subject fires the ci gate and the old value lies in the D = 4 window
after the earlier subject mention. Test (scripts/fp_mech.py; "near" iff ≤ 3 words between {s} and {o} in the original template, 25 of
40 relations): FC-para DEV conflict gain near/far: Qwen2.5-7B +0.116 (n=268) / +0.126 (n=364); Llama +0.265 / +0.299; pooled near − far
−0.023 [−0.064, +0.019]. The window hypothesis is wrong: the gain does not depend on whether the value is inside the window. fp_mech.py
is kept as a descriptive FP secondary with the prediction "near ≈ far". The actual route is open; a trace-by-token-role diagnostic on
DEV (old subject / old relation words / old value / other) is planned after the FP and OK jobs.
**FP addendum 2 (2026-12-14, BEFORE any FP result was looked at; FP files for L8/M7 exist but are unopened): entity-name hypothesis.**
DEV trace-by-role diagnostic (scripts/fc_roles.py, CPU, Qwen2.5-1.5B own heads, context 0, U): mean trace per token on the OLD fact's
subject / relation words / value vs the NEW fact's subject — lexical FC v1: 0.328 / 0.241 / 0.106 vs 0.011; FC-para: 0.296 / 0.129 /
0.091 vs 0.010. Under paraphrase the trace on the old relation words halves but the old *subject mention* keeps ~30× the trace of the
new one. Hypothesis: a later mention of a multi-token name fires the ci gate on its first token(s) and inhibits the rest of the EARLIER
mention of the name, so retrieval for the entity goes to its latest mention wherever the value sits (consistent with near ≈ far).
DEV check (FP_SPLIT=subjtok fp_mech.py; subject of ≥ 2 tokens vs 1 token, model tokenizer): Qwen2.5-7B +0.131 (n=590) vs +0.000
(n=42); Llama +0.295 vs +0.143; pooled difference +0.141 [+0.066, +0.213]. Caveat: single-token subjects are few and may differ in
kind (e.g. countries). **FP secondary prediction (no bar):** on FC-para TEST, gain(multi-token subject) > gain(single-token subject)
pooled over the five models (CI of the difference reported).

## RESULTS FP (FC-para TEST, paraphrased updates; unblinded 2026-12-14 10:05 on complete files; k_analyze.py as preregistered)
Jobs 75253/75254; 0 tracebacks; 9 contexts × 5 models. Printout: $O/FP_analysis.txt.
| test | result | bar | verdict |
|---|---|---|---|
| FP1 conflict U − base, pooled 5 models | **+0.188 [+0.174, +0.203]** (n=3555) | lo > 0 | **PASS** |
| FP2 static U − base, pooled 5 models | **−0.010 [−0.019, +0.000]** (n=945) | lo > −0.05 | **PASS** |
Per model (conflict base → U): Qwen2.5-7B .222→.364 (+0.142); Qwen2.5-14B .380→.513 (+0.134); Qwen3-8B .127→.211 (+0.084);
Mistral-7B .338→.627 (+0.290); Llama-3.1-8B (U′) .433→.726 (+0.293). Old-answer rate base → U: .761→.558, .609→.450, .847→.759,
.634→.323, .540→.233.
Secondary: re-mention −0.064 [−0.098, −0.030] (n=235; the known cost). Lexical twins (same contexts with lexical updates, same backend):
+0.271 [+0.253, +0.288]; retention gain(para)/gain(lex) = 0.142/0.255 (56%), 0.134/0.139 (96%), 0.084/0.170 (49%), 0.290/0.480 (60%),
0.293/0.309 (95%); pooled 69%. Mechanism: window near − far −0.022 [−0.051, +0.008] (predicted ≈ 0 after the DEV falsification: held);
subject ≥ 2 tokens vs 1 token +0.193 vs +0.099, difference **+0.094 [+0.049, +0.139]** (predicted > 0: held).
Exploratory DEV trace by role (fc_roles.py, own heads, 8 contexts): mean trace per token old subject / old relation / old value / new
subject — Qwen2.5-7B lexical 0.361 / 0.260 / 0.106 / 0.012, paraphrased 0.330 / 0.128 / 0.082 / 0.014; Llama lexical 0.237 / 0.192 /
0.061 / 0.010, paraphrased 0.218 / 0.094 / 0.049 / 0.012.
Reading: U's dependence on lexical repetition is narrower than stated before. It needs the *entity* to be named again, not the update
to be worded like the original: a later mention of a multi-token name inhibits the earlier mention of that name (16–30× more trace on
the old subject mention than on the new), so retrieval for the entity is steered to its latest mention. 69% of the lexical gain
survives full paraphrase of the relation. Supersedes the claim "needs a lexically repeated cue" (LongMemEval/STALE): there the updated
entity is often not re-named, or is referred to by pronoun/description.

## RESULTS OK (OAKS-Novel TEST, 15 books; unblinded 2026-12-14 10:05; oaks_analyze.py as preregistered)
| test | result | bar | verdict |
|---|---|---|---|
| OK1 updated items U − base, pooled 5 models (cap 30k) | **+0.003 [−0.008, +0.015]** (n=3413, 104 questions/model) | lo > 0 | **FAIL** (predicted) |
| OK2 non-updated items U − base, pooled | **−0.005 [−0.009, −0.000]** (n=22976) | lo > −0.05 | **PASS** |
Per model, updated items base → U: Qwen2.5-7B .449→.476; Qwen2.5-14B .541→.548; Qwen3-8B .473→.471; Mistral-7B .499→.503; Llama .549→.531.
Official OAKS simple accuracy base → U: .755→.739, .825→.819, .772→.774, .526→.538, .681→.673. Secondary: first-state −0.003, "cannot
answer" −0.005 (Qwen2.5-7B −0.053).
Reading: on natural narrative state changes ("they landed at Reykjavik" after "they lived in Hamburg") RII has no effect and no
meaningful cost. Consistent with the entity-name account: the tracked variable ("where they are") is not re-cued by a repeated name
followed by its old value. A boundary of the method, now confirmed on a third-party benchmark. Llama 100k (secondary): see below.
Holm: FP1, FP2, OK1, OK2 join the U family (46 tests, 41 passed, 39 survive) and the all-tests family (80, 70, 66).

Paper figure 4 (fig9_scope.png, scripts/make_figs.py): one row per preregistered pooled test on update benchmarks (I1, FP1, J1, V-A1,
SB1, OK1, J2) plus the FP lexical-twins secondary (marked †). Numbers copied from the RESULTS tables above. The two groups ("updated
entity is named again" / "boundaries") are a post-hoc reading, labelled as such in the figure and caption. LongMemEval-KU (S3,
exploratory) is left out because it was not preregistered.

## REPRO R1 — clean-supplement reproduction of I1 (written 2026-12-14, before running)
Goal: check that the anonymous supplement alone reproduces a headline number. Source: rii_supplement.zip built by
scripts/make_supplement.py at commit HEAD, unzipped to an empty directory (/path/to/repro/clean); nothing from the
working repo or the results directory is used except model weights and the PI-LLM dictionary (verified against DATA_SHA256.txt).
Steps: (a) tests/test_rif.py on CPU with RII_PI_DICT set; (b) scripts/pi_heads.py on Qwen2.5-7B-Instruct → fresh head file;
(c) scripts/pi_run.py, seeds 400–419, 24 updates, arms base and U, with the fresh heads; (d) rii_analyze-style stream bootstrap.
Criteria (fixed now): R1a all tests pass; R1b fresh top-16 head set equals the one in q7_heads.pt; R1c pooled U − base within
±0.02 of the I1 value (+0.715) and base/U accuracies within ±0.02 of 0.017/0.733. Bit-exact equality is not required (GPU
kernels are not deterministic across runs); per-stream differences are reported.

### RESULTS OK secondary — Llama-3.1-8B (U′) at cap 100000 (finished 2026-12-14 12:24; 39,196 s on one GPU)
Secondary, no bar (as preregistered). oaks_analyze.py, question-cluster bootstrap; $O/OK_l8_100k_analysis.txt.
* Updated items U′ − base: **−0.028 [−0.042, −0.016]** (n=8223, 281 questions; 0.458 → 0.430), negative in 13 of 15 books. A
  small but significant **harm**, not the null seen at 30k (Llama 30k: −0.018, n=712).
* Non-updated items (first ∪ cannot): −0.008 [−0.018, +0.001] (n=10019). Official simple accuracy 0.554 → 0.537.
Exploratory breakdown by time step T (descriptive, no CI; not preregistered):
updated −0.017 / −0.019 / −0.035 at 0–30k / 30–60k / 60–100k; first-state −0.009 / −0.024 / −0.055; "cannot answer" −0.006 /
+0.005 / +0.063. The pooled non-updated number hides a growing loss on answerable first-state items, offset by gains on "cannot
answer" items. 0–30k slice agrees with the 30k run (−0.017 vs −0.018).
Reading: on long narrative text (> 60k tokens) without re-named updates, RII′ on Llama costs 3–6 points on answerable items and the
cost grows with length (the trace keeps accumulating; there is nothing for it to redirect to). This is a real cost of the method in
its out-of-scope regime and goes into the paper's limitations. Mechanism untested; one model only.
Budget: this run 10.9 GPU-hours alone (preregistration estimated ≈ 8 GPU-hours for all of OK) — overrun, reported.

## RESULTS R1 (clean-supplement reproduction of I1; 2026-12-14 12:50)
* R1a tests/test_rif.py from the clean unzip, CPU, RII_PI_DICT set (sha256 53386c85… matches DATA_SHA256.txt): **37 pass, 0 skipped → PASS**.
* R1b scripts/pi_heads.py → fresh head scores **bit-identical** to q7_heads.pt (max |diff| 0.0; same top-16 in the same order) → **PASS**.
* R1c scripts/pi_run.py seeds 400–419, base and U, fresh heads: base 0.017, U 0.733, U − base **+0.715 [+0.655, +0.771]**, 20/20
  streams → **PASS** (criterion ±0.02). All 40 per-stream answer strings are identical to the original I1 outputs (I_pi_q7_a/b.json).
Cost 0.5 GPU-hours. The released code reproduces the headline PI result exactly, from scratch including head selection.

Correction (2026-12-14, while drawing the paper figure): the old/new subject-mention trace ratio quoted above as "16–30×" was a loose
range from rounded per-token values. Exact ratios from ROLES_q7.json / ROLES_l8.json: Qwen2.5-7B lexical 29.0×, paraphrased 23.5×;
Llama-3.1-8B lexical 23.0×, paraphrased 17.5×. The paper now says 18–29× (23–29× lexical, 18–24× paraphrased). No conclusion changes.

## TEASER PROBE (descriptive; 2026-12-14; not a test, no decision depends on it)
Purpose: real data for the teaser figure instead of a schematic. scripts/teaser_probe.py re-runs arms base and U of PREREG Q on the
same test streams (Qwen2.5-7B-Instruct, seeds 800–807, first 16 keys, same heads/gate/β/prompt) and records, per key, the readout
attention of the 16 source heads on each of the 24 updates' values, which update's value the greedy token begins, and (first key of
each stream) the full attention row. It asserts that every row reproduces the logged Q_q7.json totals (stale, latest; tol 2e-3) and
top-1 outcome. CPU e2e test: Qwen2.5-1.5B, dev seed 0, U=4, stand-in heads (code path only), check path tested on self-made totals.
GPU task a1_TP_q7 (1 GPU, est. <0.5 GPU-h). Output: /path/to/results/rii/TP_q7.json.
TEASER PROBE result (2026-12-14, task a1_TP_q7, job 75574, 0.45 GPU-h): 128/128 queries, 256/256 rows reproduce the logged Q_q7.json
totals and top-1 (0 mismatches). Means: base stale 0.377 / latest 0.009, U 0.091 / 0.126 (as RESULTS Q). Descriptive, new: the base
readout attention per update is largest on the key's FIRST value (0.115 at update 1, 0.032 at 2, ~0.009–0.013 at 3–24), and with U it
peaks at the latest (0.126 at 24, 0.030 at 23, ≤0.012 elsewhere). Top-1 (non-ambiguous): base begins the first value in 69.6% of
queries and the latest in 2.5%; U: first 39.6%, latest 27.5% (latest = logged Q top-1). Used in the teaser (paper Figure 1b).
Teaser panel (a) human data (not ours; cited): Anderson, Bjork & Bjork (1994, JEP:LMC 20(5):1063–1087), Experiment 1, n = 36,
category-cued recall after 20 min: Rp+ 73.6%, Nrp 48.4%, Rp− 37.5% (text p. 1068; Table 1 strong 81.0/56.0/40.3, weak 66.2/41.0/34.7);
practice = category + two-letter stem ("Fruit Or__"), three times each; stimuli Fruits orange/banana, Drinks scotch from Appendix B.
Verified 2026-12-14 against the original PDF (bjorklab.psych.ucla.edu; kept out of the repo).
Teaser (a) final: practiced item drawn as banana (stem "ba__"), competitor orange, baseline scotch. Practice assignment was
counterbalanced in Anderson et al. (banana and orange are in different counterbalancing sets), so this is one valid instance; the
recall percentages are their pooled Experiment 1 means, not item-specific values. Pictograms drawn in code; line icons Tabler (MIT).
Teaser (a) redesigned (2026-12-14, user: pictograms looked generated): parallel cue→associate diagrams for human RIF (same Anderson et al. Exp. 1 values) and RII (TP means base .377/.009, U .091/.126, asserted vs Q). Icons and pictograms removed.

## ANSWER POSITIONS (descriptive; existing PI-LLM test files, no new runs; scripts/answer_positions.py; 2026-12-16)
Every answer is matched to the key's 24 values (parser of std/pidata.score). Share of answers, base -> RII (same files as Table 1):
| model | first value | outdated (updates 1-23) | latest | other value | no answer |
|---|---|---|---|---|---|
| Qwen2.5-7B | 0.521 -> 0.041 | 0.937 -> 0.222 | 0.017 -> 0.733 | 0.046 -> 0.041 | 0.000 -> 0.004 |
| Qwen2.5-14B | 0.040 -> 0.008 | 0.853 -> 0.226 | 0.097 -> 0.763 | 0.003 -> 0.011 | 0.047 -> 0.000 |
| Qwen2.5-72B | 0.003 -> 0.000 | 0.482 -> 0.288 | 0.457 -> 0.664 | 0.062 -> 0.048 | 0.000 -> 0.000 |
| Qwen3-8B | 0.040 -> 0.033 | 0.776 -> 0.257 | 0.171 -> 0.715 | 0.004 -> 0.028 | 0.049 -> 0.000 |
| Qwen3-30B-A3B | 0.013 -> 0.002 | 0.743 -> 0.211 | 0.239 -> 0.561 | 0.017 -> 0.228 | 0.000 -> 0.000 |
| Mistral-7B | 0.610 -> 0.198 | 0.820 -> 0.386 | 0.012 -> 0.085 | 0.016 -> 0.160 | 0.152 -> 0.370 |
| Llama-3.1-8B (U') | 0.301 -> 0.027 | 0.686 -> 0.673 | 0.018 -> 0.110 | 0.001 -> 0.000 | 0.295 -> 0.217 |
| Llama-3.3-70B (U') | 0.000 -> 0.000 | 0.696 -> 0.526 | 0.196 -> 0.370 | 0.109 -> 0.104 | 0.000 -> 0.000 |
| Gemma-3-12B | 0.046 -> 0.007 | 0.663 -> 0.089 | 0.128 -> 0.526 | 0.011 -> 0.091 | 0.198 -> 0.293 |
CORRECTION: a paper draft said that with RII the first value makes up "at most 8%" of answers. That number is from the dose experiment
(RESULTS O, Qwen2.5-7B only) and does not hold for Mistral-7B (0.198). The sentence is replaced by the table's content (paper Fig. 5).
Per-model intervals for FC-para (same bootstrap as RESULTS FP, per model, descriptive; scripts/make_extra_tables.py): Qwen2.5-7B +0.142
[+0.111, +0.173], Qwen2.5-14B +0.134 [+0.103, +0.166], Qwen3-8B +0.084 [+0.072, +0.096], Mistral-7B +0.290 [+0.256, +0.323], Llama-3.1-8B +0.293 [+0.248, +0.333].

## PLAN GR-PI (random-heads control on PI-LLM; fills an empty cell of the paper's baseline table) — fixed 2026-12-16, BEFORE any of this data
The control gr (the same rule driven by, and applied to, 16 random low-induction heads) was run on FC-fresh (RESULTS L) but not on PI-LLM.
Run: Qwen2.5-7B, arm gr:ci30d4+frz+csk4:80:src:q, 24 updates, seeds 900-909, i.e. the streams of the random-position control (V-B), whose
base and RII rows (V_pi_q7.json) are paired with it. Same head sample as in RESULTS L (random.Random(0); checked identical).
Report: strict accuracy, RII - gr and gr - base, paired by stream (percentile bootstrap, B = 10,000). Prediction: gr ~ base. The result is
reported whatever it is; one run, no variants. Cost: about 0.3 GPU-hours. Engineering change: scripts/pi_run.py accepts "gr" exactly as
scripts/fcfresh_run.py does; arm "g" is unchanged.

## PREREGISTRATION T1 (complete Table 1 with the method of record) — fixed 2026-12-16 01:30, BEFORE any of this data
Two gaps in the paper's main table: Gemma-3-27B has FC-fresh only (secondary of N), and the HotpotQA values of Qwen2.5-14B, Mistral-7B and
Llama-3.1-8B are from PREREG H, i.e. from the earlier gate (cw5d4), not from U. The authors approved the runs on 2026-12-16. U and U' unchanged.
**T1-G (Gemma-3-27B, U, 2 GPUs, gm27_heads; never run on either data set):** protocol of M and N. PI seeds 500-509, 24 updates, strict;
HotpotQA test seed 5, n = 1000, the 7 exclusion files of K/L/M/N.
* T1-1 PI U - base (rii_analyze, bootstrap over streams): lo > 0.   * T1-2 HotpotQA EM U - base (rii_harm_analyze, margin 0.05): lo > -0.05.
**T1-H (HotpotQA with the method of record):** same 1000 items. Never run with U / U' on these three models. Disclosure: Llama-3.1-8B saw the
same items in P29-C with another arm (all heads); its base value (0.393) is therefore already known.
* T1-3 Qwen2.5-14B, U; T1-4 Mistral-7B, U; T1-5 Llama-3.1-8B, U': each EM arm - base, lo > -0.05.
**Reporting rule:** the new values replace the footnoted ones in Table 1 whatever they are, including significant losses; the PREREG H values
stay in this log. One run each; no re-seeding, no settings changed. The five tests join the U family and the all-tests family in the Holm
audit (README ledger: 85 tests). Predictions: T1-1 positive, probably between 0.2 and 0.5 (Gemma-3-12B: +0.398); T1-2 to T1-5 within +-0.02.
Cost estimate from logged run times: T1-G 6.8 h on 2 GPUs (about 14 GPU-h), T1-H 2.2 GPU-h.
T1 queued 2026-12-16: 75738 -> 75991 (GR-PI) -> 75992 (T1-H: Llama-8B, Mistral); 75739 -> 75993 (T1-H: Qwen-14B); then 75994 (T1-G, 2 GPUs); Never more than 2 GPUs.

## RETRIEVAL MAP (descriptive, Figure 1a; scripts/retrieval_map.py, CPU fp32, Qwen2.5-7B, the 128 keys of the teaser probe; 2026-12-16)
Check against the bf16 GPU probe (one key per stream, 24 updates): largest deviation 0.0057 over the 8 streams (tolerance 0.02).
Attention of the 16 retrieval heads from mention j of a key to its earlier values grows from 0.306 (2nd mention) to 0.562 (24th).
Final gated trace per value, mean over 128 keys: first value 1.000, second 0.722, mean of the 23 outdated values 0.261, latest 0.001
(exactly zero for 47 of 128 keys, maximum 0.031). The figure therefore says "almost no trace", not "no trace": assumption (A) of
Proposition 1 holds up to small leakage from other cues. Panel (a) top: cortical surface fsaverage5 with the region locations of Wimber et
al. 2015 (scripts/render_cortex.py); recall data of Anderson, Bjork & Bjork 1994, Exp. 1.

## PAPER RESTRUCTURING (2026-12-16)
The paper no longer carries test codes, bars or pass/fail verdicts; the ledger of all planned tests is in README.md (scripts/make_readme_ledger.py). Cells that
were never run are no longer printed as dashes: Gemma-3-27B (FC-fresh only) leaves Table 1 and is named in the caption; the controls "newest first" and
"random heads" (FC-fresh only) are reported in the text; GR-PI and T1 fill these gaps. New in the main text: answer positions (Fig. 5),
FC-para and StateBench per model (Table 3), cost (Table 4), settings grid (Fig. 8).

## RESULTS GR-PI (job 75991, 2026-12-17, 10 streams, 24 updates, one run; analysis as planned)
Head sets and stream lengths identical to V_pi_q7.json (asserted). Mean accuracy on seeds 900-909: base 0.022, random heads 0.024, RII 0.630.
RII - gr = +0.607 [+0.446, +0.733]; gr - base = +0.002 [-0.065, +0.072]. Prediction (gr ~ base) holds. The non-zero values come from one
stream each (gr: seed 900, 0.239; base: seed 908, 0.217). The row "Trace from 16 random heads" is back in the paper's Table 2.
Correction to Table 2's caption: PI-LLM streams differ between rows, and the printed RII value (0.733, the 20 streams of RESULTS I) is the highest
of the three sets. RII on the H2O/DoLa streams is 0.621, on the V-B/GR-PI streams 0.630; the caption now says so.

## RESULTS T1 (one run each; entries added as the jobs finish; analysis as preregistered)
* **T1-3 Qwen2.5-14B, U, HotpotQA (job 75993, 2026-12-17): PASS.** EM 0.508 -> 0.506, diff -0.002 [-0.015, +0.011]; F1 -0.001 [-0.011, +0.010].
  1000 distinct items, no overlap with the 7 exclusion files; 21 answers gained, 23 lost.
* **T1-4 Mistral-7B, U, HotpotQA (job 75992, 2026-12-17): PASS.** EM 0.128 -> 0.118, diff -0.010 [-0.025, +0.005]; F1 0.431 -> 0.431, -0.000
  [-0.012, +0.012]. 25 gained, 35 lost. Caveat: the base EM is only 0.128 (long answers), so the 0.05 margin is wide relative to it; F1 is the
  more informative measure here and does not move.
* **T1-5 Llama-3.1-8B, U', HotpotQA (job 75992, 2026-12-17): PASS.** EM 0.393 -> 0.393, diff +0.000 [-0.011, +0.010]; F1 -0.002 [-0.012, +0.008].
  15 gained, 15 lost. Both: 1000 distinct items, identical to T1-3's, no overlap with the 7 exclusion files.
* Consequence for Table 1: the PREREG H values (Q14 +0.014, M7 -0.005, L8 +0.009; two of them significant gains) are replaced. None of the three
  models gains or loses significantly with the method of record.
* **T1-1 Gemma-3-27B, U, PI-LLM (job 75994, 2026-12-17, seeds 500-509, 24 updates, strict): PASS.** 0.202 -> 0.776, +0.574 [+0.489, +0.659], 10 wins,
  0 ties, 0 losses. Above the predicted range (0.2 to 0.5).
* **T1-2 Gemma-3-27B, U, HotpotQA: PASS.** EM 0.515 -> 0.515, diff +0.000 [-0.010, +0.010]; F1 +0.002 [-0.006, +0.009]; 13 gained, 13 lost.
  1000 distinct items, the same set as T1-3 to T1-5 (halves concatenated: T1_hot_gm27.json).
* Answer positions, Gemma-3-27B (descriptive): first 0.100 -> 0.000; outdated 0.793 -> 0.222; latest 0.202 -> 0.776; other 0.004 -> 0.002; none 0 -> 0.
* **Verdict: T1 5/5 PASS.** Table 1 is complete: ten models, three tasks, the method of record everywhere. Holm audit: 85 tests, 75 pass, 71 survive
  (same four as before do not); U family 51 tests, 46 pass, 44 survive.
* CORRECTION (2026-12-17): the paper's appendix gave the length of 24-update streams as 6,300-7,100 tokens. With the Gemma tokenizer they have
  5,969-6,046; over all Table 1 runs the range is 5,969-7,072. The text now says 6,000-7,100.

## REVIEW CHECKS on existing data (2026-12-17; descriptive, CPU, scratch script then scripts/review_checks.py; no new runs)
An AI-written mock review of the paper raised concerns. Checks on the existing FC-Fresh test files (Table 1 models):
* Strict scoring (correct value present AND no outdated value in the answer) changes every RII - base gain on changed facts by at most
  0.003 (e.g. Qwen2.5-7B +0.236 strict vs +0.238). Answers that contain both values: at most 0.003 of answers for any model and arm.
* Sign test over the 9 FC-Fresh contexts: all 9 improve for 9 of 10 models (exact one-sided p = 0.002 each); Gemma-3-12B 5 up, 4 down.
* All 947 questions (changed + unchanged + re-mentioned), RII - base: Qwen2.5-7B +0.169 [+0.137, +0.200], Qwen2.5-14B +0.097, Qwen2.5-72B
  +0.051, Qwen3-8B +0.120, Qwen3-30B-A3B +0.108, Mistral-7B +0.358, Llama-3.1-8B +0.234, Llama-3.3-70B +0.100, Gemma-3-27B +0.079
  (all intervals above 0); Gemma-3-12B +0.010 [-0.015, +0.037].
* Review points judged not valid or already answered: containment scoring (above); 9 contexts (sign test above); matched-cost reasoning
  (Qwen3-8B reasoning already reported); latest-value extraction pipelines and Guo et al. (they need parsed positions and labeled
  calibration, arXiv 2609.38866 Sec. 6/8: a rule-based parser finds current and old values; routing acts at the final prompt position).
  Valid points addressed in the text: "oldest value is inhibited most" did not follow from Proposition 1 (now: an exact odds statement
  plus the measurement); "these heads cause the stale answer" overstated (now: they carry part of it; the all-head oracle does more).

## PREREGISTRATION R (review controls) — fixed 2026-12-17, BEFORE any of this data. User approved up to 24 GPU-hours.
Code: std/rif.py gate parts cnt (each gated pair adds 1 instead of the heads' attention; causal; only rows that carry trace), ao (inhibit
only rows >= nin: question and answer), co (only rows < nin: re-reading the context); recency mode with dst (arm rech:S = rec:S in the 16
retrieval heads only); runner destination "other" (g: retrieval-head trace applied to the 16 random heads; gr: random-head trace applied
to the 16 retrieval heads). Tests: tests/test_rif.py::test_review_controls (exact against stepwise recomputation). U and U' unchanged.
New data: FC-Sel (scripts/fcsel_build.py, seed 2027, sha256 fba72f48...3972): every tested person is mentioned 4 times; conditions
replace / reinforce (same value 4 times) / add (city once, then three other attributes) / history (as replace, asks the FIRST city);
12 people per condition per context; 2 dev and 20 test contexts (240 test questions per condition). Same prompt and scoring as FC-Fresh.
**R-A Is the retrieval heads' attention needed? (Qwen2.5-7B U; Llama-3.1-8B U').** Controls: CNT = same gate, every gated pair counts 1;
RECH = recency bias in the same 16 heads. Strength chosen on dev only (scripts/r_select.py: max of PI dev accuracy, seeds 0-4, + FC-Fresh
v1 dev changed accuracy; generous to the control, side effects ignored; ties -> smaller): CNT beta in {0.25,0.5,1,2,4,8,16}, RECH slope
in {1,4,16,64,256,1024} per 1000 tokens. Test: PI seeds 400-409 and FC-Fresh v3 test3, base and U rerun in the same job.
* R1 (per model): U - CNT on PI, lo > 0.  * R2 (per model): U - CNT on FC changed, lo > 0.
* R3 (per model): U - RECH on PI, lo > 0. * R4 (per model): U - RECH on FC changed, lo > 0.   (8 tests)
  Side effects (unchanged, re-mentioned) reported for every arm. If a chosen value lies at the edge of its grid, this is stated.
**R-B Where does inhibition act? (Qwen2.5-7B U; Llama-3.1-8B U'; descriptive):** AO and CO vs base and vs U, share of U's gain kept.
No prediction.
**R-C Which heads? (Qwen2.5-7B; descriptive):** 2 x 2 on the same streams and contexts: trace source {retrieval, random} x target
{retrieval, random} = U, g:other, gr:other, gr. Reported with intervals; no bars.
**R-D FC-Sel (Qwen2.5-7B U, Mistral-7B U, Llama-3.1-8B U', Qwen2.5-14B U), U - base per condition, contexts resampled within model,
pooled = mean of the four models:**
* R5 replace: lo > 0.  * R6 reinforce: lo > -0.05.  * R7 add: lo > -0.05.  * R8 history: predicted loss, hi < 0.
  Floor rule (fixed now): a model whose base accuracy on the history questions of the 2 dev contexts is below 0.30 is reported but
  left out of the pooled history estimate (the prompt asks for the newest fact, which may prevent any model from answering).
**R-E Table 2 pairing (Qwen2.5-7B):** U on PI seeds 200-219 (the streams of the forgetting-by-age rows), so that every PI-LLM row of
Table 2 has RII on the same streams. Descriptive.
Reporting: all values go to the paper whatever they are (a control that matches RII changes the paper's claim that the heads' own
retrieval is the signal). R1-R8 (12 tests) join the all-tests and U families in the Holm audit. Scripts: scripts/r_analyze.py (mech,
sel). Jobs: /path/to/jobs/r_q7.sbatch, r_l8.sbatch (copies in docs/audit/tasks). Estimated 15 GPU-hours.
* CPU end-to-end (Qwen2.5-1.5B, 2026-12-17): all eight test arms run on PI-LLM and on FC-Sel dev context 0 (the last arm in a separate run after a test timeout).

### Amendment R-A2 (2026-12-17, 23:35 PST; written BEFORE any data of the new arm)
Seen so far: the dev grids of jobs 76433 (complete) and 76434 (nearly complete), and a few console lines of the Qwen2.5-7B test run; no
test summary has been computed. Finding on dev: RECH fails on Llama-3.1-8B at EVERY slope (PI 0.000, changed facts <= 0.002, unchanged
facts <= 0.016), although the text it writes is fluent ("I have learned the facts and I will answer..."). On Qwen2.5-7B it degrades gradually
(chosen slope 4, inside the grid). Likely cause (not tested separately): the penalty also removes the first token, the attention sink of
Llama's heads, the same failure as plain RII on Llama (C5 above). The code was checked; this is how RECH was defined, not a bug. Beating a broken
control shows nothing, so a stronger control is added.
* New arm RECHS = RECH with the first 4 positions exempt from the penalty (as in the sliding-window baseline). Arm rechs:S, REG key psink;
  test_review_controls part 4 (matches recomputation; 38 tests pass). Code on branch r-amend (worktree, so that the running jobs keep
  their code); merged when they end.
* Both models. Slope in {0.25,1,4,16,64,256}, chosen by the same dev rule; same test seeds and contexts; U, U' and base from the main jobs.
* R3s (per model): U - RECHS on PI, lo > 0. R4s (per model): U - RECHS on FC changed, lo > 0. (4 tests; R now has 16.)
* R1-R8 are unchanged and stay in the audit. R3 and R4 on Llama are marked uninformative: passing them says nothing about recency.
  The paper's comparison with recency in the same heads uses RECHS, whatever its result.
* Job rii_ramend, after 76433, about 4 GPU-hours; total for R stays within the approved 24.
* Submitted as job 76441 (2026-12-17); the CPU end-to-end check of rechs ran on both runners (Qwen2.5-1.5B). User jobs 76317 (after 76434) and 76318 (after 76441) re-pointed: at most 2 GPUs.

### RESULTS R, part 1: Qwen2.5-7B (job 76433, RQ7_DONE 2026-12-18 00:08; scripts/r_analyze.py mech q7)
Chosen on dev: CNT beta 4, RECH slope 4; both inside their grids. Test: PI seeds 400-409, FC-Fresh v3 test3 (9 contexts).
| arm | PI | changed | unchanged | re-mentioned |
|---|---|---|---|---|
| base | 0.000 | 0.350 | 1.000 | 0.979 |
| U | 0.715 | 0.588 | 0.989 | 0.830 |
| CNT:4 | 0.330 | 0.443 | 0.931 | 0.723 |
| RECH:4 | 0.378 | 0.402 | 0.915 | 0.681 |
| AO (question and answer rows only) | 0.730 | 0.591 | 0.995 | 0.872 |
| CO (context rows only) | 0.000 | 0.349 | 0.995 | 0.936 |
| retrieval trace -> random heads | 0.020 | 0.339 | 1.000 | 0.957 |
| random trace -> retrieval heads | 0.033 | 0.364 | 0.995 | 0.915 |
| random -> random | 0.022 | 0.349 | 1.000 | 0.936 |
* **R1 PASS** U - CNT on PI +0.385 [+0.233, +0.539]. **R2 PASS** U - CNT on changed +0.145 [+0.107, +0.184].
* **R3 PASS** U - RECH on PI +0.337 [+0.248, +0.422]. **R4 PASS** U - RECH on changed +0.186 [+0.148, +0.222].
* R-B (descriptive): the whole effect arises while the question is read and answered. AO keeps 102% (PI) and 101% (changed) of U's gain; CO keeps 0%.
  AO - U: PI +0.015 [-0.030, +0.076], changed +0.003 [-0.024, +0.030], re-mentioned +0.043 [+0.000, +0.088].
* R-C (descriptive): the gain needs both the trace of the retrieval heads and inhibition in those heads; the other three combinations give <= +0.033 on PI.
* Scorer check (post hoc; lenient scorer of scripts/pi_rescore.py, as used for earlier Llama PI tests): U 0.711, CNT 0.391, RECH 0.376, AO 0.726; no change.

### Clarification of R-A2 (2026-12-18, after ONE dev seed of job 76441 on Llama; no test data of RECHS exists)
* RECH on Llama is also 0.000-0.004 on PI dev under the lenient scorer, so its failure is not a matter of answer format.
* RECHS at slope >= 16 on Llama answers "key: value", which the strict scorer counts as missing (seed 0: strict 0.000, lenient 0.174 at slope 16;
  slope 4: 0.196 under both). The job chooses with the strict scorer. Rule fixed now: the choice is repeated with the lenient PI score on
  the same dev data. If it picks another slope, that arm is also run on the test sets, and R3s / R4s use whichever of the two arms scores higher
  on each test set (generous to the control). PI results for Llama are reported with both scorers.

### RESULTS R, part 2: Llama-3.1-8B (job 76434, mechanism part) and RECHS on both models (job 76441, RAMEND_DONE 2026-12-18 02:44)
Chosen on dev: Llama CNT beta 0.5, RECH slope 64 (broken at every slope), RECHS slope 4; Qwen2.5-7B RECHS slope 1. CNT and RECHS choices lie
inside their grids. Repeating the choice with the lenient PI score picks the same arms, so no extra arm is run (rule of the clarification).
Same test sets as part 1. Strict scorer; lenient PI in brackets.
| Llama-3.1-8B arm | PI | changed | unchanged | re-mentioned |
|---|---|---|---|---|
| base | 0.033 (0.059) | 0.481 | 0.968 | 0.957 |
| U' | 0.091 (0.161) | 0.792 | 0.974 | 0.957 |
| CNT:0.5 | 0.222 (0.222) | 0.702 | 0.931 | 0.894 |
| RECH:64 | 0.000 (0.000) | 0.000 | 0.011 | 0.043 |
| RECHS:4 | 0.333 (0.333) | 0.475 | 0.815 | 0.894 |
| AO | 0.013 (0.013) | 0.650 | 0.968 | 0.936 |
| CO | 0.050 (0.057) | 0.592 | 0.974 | 1.000 |

| Qwen2.5-7B arm | PI | changed | unchanged | re-mentioned |
|---|---|---|---|---|
| RECHS:1 (U: 0.715 / 0.588 / 0.989 / 0.830) | 0.157 | 0.487 | 0.989 | 0.830 |

| test | Qwen2.5-7B | Llama-3.1-8B |
|---|---|---|
| R1 U - CNT, PI | PASS +0.385 [+0.233, +0.539] | **FAIL** -0.130 [-0.226, -0.028] (lenient -0.061 [-0.154, +0.033]) |
| R2 U - CNT, changed | PASS +0.145 [+0.107, +0.184] | PASS +0.090 [+0.052, +0.124] |
| R3 U - RECH, PI | PASS +0.337 [+0.248, +0.422] | PASS +0.091 [+0.026, +0.167], uninformative (broken control) |
| R4 U - RECH, changed | PASS +0.186 [+0.148, +0.222] | PASS +0.792 [+0.762, +0.817], uninformative (broken control) |
| R3s U - RECHS, PI | PASS +0.559 [+0.396, +0.707] | **FAIL** -0.241 [-0.374, -0.122] (lenient -0.172 [-0.298, -0.054]) |
| R4s U - RECHS, changed | PASS +0.101 [+0.072, +0.128] | PASS +0.316 [+0.278, +0.350] |
* On updated FACTS the retrieval heads' own attention is the better signal in both models, against counting and against recency. On the PI
  key-value stream it is better on Qwen2.5-7B and WORSE on Llama-3.1-8B, where recency in the same heads is the best arm (0.333) and counting
  the second. U' does not reliably improve Llama PI on these 10 streams (+0.059 [-0.017, +0.148]; lenient +0.102 [-0.002, +0.217]; the
  20 streams of record gave +0.091 [+0.039, +0.145], lenient).
* RECHS's price on Llama: unchanged facts -0.153 [-0.212, -0.090], and no gain on changed facts (-0.006 [-0.065, +0.056]).
* R-B, revision of part 1: "the whole effect acts while the question is read and answered" holds for Qwen2.5-7B ONLY. On Llama AO keeps 54% of
  the gain on changed facts and CO 36%; both passes are needed. A one-pass variant is therefore NOT adopted.
* The paper must say: the heads' own retrieval beats counting and recency on updated facts in both models and on the stream in Qwen, not on
  the stream in Llama. R3 and R4 on Llama stay in the audit but are not used as evidence.
* R5-R8 (FC-Sel) follow when job 76434 ends.

### RESULTS R, part 3: FC-Sel, when is inhibition wanted? (job 76434, RL8_DONE 2026-12-18 03:37; scripts/r_analyze.py sel; 20 test contexts, 240 questions per cell)
| | replace (updated) | reinforce (repeated) | add (other facts added) | history (first value asked) |
|---|---|---|---|---|
| Qwen2.5-7B | 0.221 -> 0.613, +0.392 [+0.325, +0.463] | 1.000 -> 0.967, -0.033 [-0.058, -0.013] | 0.600 -> 0.338, **-0.263** [-0.312, -0.212] | 0.287 -> 0.125, -0.163 |
| Mistral-7B | 0.362 -> 0.679, +0.317 [+0.250, +0.383] | 0.992 -> 0.967, -0.025 [-0.046, -0.008] | 0.654 -> 0.292, **-0.362** [-0.425, -0.300] | 0.329 -> 0.092, -0.237 |
| Llama-3.1-8B (U') | 0.058 -> 0.321, +0.263 [+0.208, +0.312] | 0.408 -> 0.658, +0.250 [+0.146, +0.350] | 0.312 -> 0.254, -0.058 [-0.158, +0.033] | 0.150 -> 0.104, -0.046 |
| Qwen2.5-14B | 0.508 -> 0.721, +0.212 [+0.150, +0.279] | 1.000 -> 0.996, -0.004 [-0.013, +0.000] | 0.742 -> 0.675, -0.067 [-0.108, -0.025] | 0.304 -> 0.229, -0.075 |
| pooled | +0.296 [+0.265, +0.328] | +0.047 [+0.021, +0.073] | **-0.188 [-0.220, -0.155]** | -0.075 [-0.138, -0.017] (Qwen2.5-14B only, floor rule) |
* **R5 PASS. R6 PASS. R7 FAIL. R8 PASS** (the predicted loss).
* R6 pooled is carried by Llama, whose base often writes no answer but copies the prompt ("[Knowledge Pool] 1. ..."): 58% of its reinforce questions. Without Llama the
  differences are -0.033, -0.025, -0.004, each inside the bar. Llama's base numbers on FC-Sel measure format as much as memory; say so.
* **R7 is a real limitation.** If a person is mentioned again with OTHER facts (employer, language, sport), RII treats the old, still valid city as outdated. The
  model then mostly names another person's city (Qwen2.5-7B 0.600 -> 0.338, Mistral 0.654 -> 0.292; small for Qwen2.5-14B). The reviewer's concern W3 is right:
  renewed retrieval of a fact is not proof that it changed. Exact repetition is handled (R6); new attributes of the same entity are not.
* The unchanged facts of Table 1 hid this, because most of their subjects are mentioned once. The paper must state it in the main text.

## PREREGISTRATION K (how many heads?) — fixed 2026-12-18, requested by the authors, BEFORE any of this data
Question: every model uses K = 16 heads, although models have 768 to 5,120. Is 16 a good choice, and can K be set per model by a simple rule?
Known before (existing head scores only; scripts/fig_heads.py, docs/figs/head_maps.json): the number of heads with score >= 0.5 is 7 to 23 in
all ten models and does not follow model size (Qwen2.5-7B 12 of 784, Qwen2.5-72B 22 of 5,120, Llama-3.3-70B 7 of 5,120). An early version of
the method (no gate, beta 10-60) was unstable at K = 32 on Qwen2.5-7B.
**K1 sweep.** K in {1,4,8,16,32,64,128}; the K heads with the highest scores both record and receive; all else as U (U' on Llama). The trace is
the MEAN over the K heads, so beta keeps its meaning. Models, in this order: Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, Qwen3-8B, Qwen2.5-14B (all
but the first need the authors' approval of the GPU time; Qwen2.5-72B at fewer sizes is optional). Measures, RII minus base:
  updated / unchanged / re-mentioned facts: FC-Fresh v3 test3 (9 contexts, as Table 1); ordinary question answering: HotpotQA EM and F1, the
  first quarter (250 questions) of each model's existing n = 1000 draw; cost: fast path, Qwen2.5-7B, scripts/fast_bench.py at 8k and 32k tokens.
  Base and K = 16 are reused from the runs of record (same items, same code path): R_ff_q7, I_ff_l8, I_ff_m7, I_ff_q14, L_ff_q3; I_hot_q7_0,
  T1_hot_l8, T1_hot_m7, T1_hot_q14, L_hot_q3fix_0. Item identity is asserted.
**K2 adaptive K by conformal risk control** (scripts/k_select.py; tests/test_k_select.py). Calibration: K-Cal (scripts/kcal_build.py, seed 2028,
  sha256 501ecd61...31ed), 60 synthetic contexts x 24 questions, no human labels. Harm of a context = share of its 18 never-updated questions that
  base answers correctly and RII does not. Khat = largest size whose conformal bound on the running-maximum harm is <= alpha; K* = the size
  <= Khat (or 0 = RII off) with the best accuracy on updated calibration facts, ties to the smaller. alpha = 0.05 (primary), 0.10 (reported).
  Guarantee: expected harm <= alpha on a new context exchangeable with K-Cal. It does NOT transfer to other data; there harm is measured.
**Analysis.** For each model and size, differences with 95% intervals (contexts resampled; questions for HotpotQA). Adaptive against fixed:
  updated facts at K* minus at 16, per model and pooled (mean over models, contexts resampled within model). lo > 0 = "adaptive is better",
  hi < 0 = "worse", else "no difference found". K* uses K-Cal only; FC-Fresh and HotpotQA never enter the choice.
**Status.** Descriptive ablation: no pass/fail bars, not in the Holm audit. The method of record and Table 1 stay at K = 16 whatever the result.
All sizes and models that are run are reported.

## New model families: gpt-oss-20b and Muse-Glimmer-30B (requested by the authors, 2026-12-18). Engineering notes BEFORE any of their data
Code: branch newfam (std/newfam.py; tests test_gpt_oss, test_muse_glimmer, test_newfam_prompts). Full suite: 41/41 with transformers 5.20.2
(separate folder libs_tf520, needed for Muse only), 40/40 + 1 skipped with 5.5.3 (library of record; used for gpt-oss).
* gpt-oss (24 layers x 64 heads, MoE, every second layer sees only the last 128 tokens): every head has a LEARNED SINK, a logit that absorbs
  attention but is no position. Our attention ignored it; the test rif == eager caught this. It is now kept, never inhibited, never in the trace.
  Weights are expanded from MXFP4 to bf16.
* Muse Glimmer (52 x 32, dense; three of four layers see only the last 2,048 tokens): the model rescales and soft-caps its logits after
  lm_head. Our surprisal read lm_head directly; now it equals the model's own logits (tested).
* Both reason before answering and document no off switch. All other models answer directly, so both use the lowest documented reasoning level
  and a prompt that opens the final-answer channel. This is not their default use and will be stated. The date in the template is pinned.
* Arm: U unchanged (g:ci30d4+frz+csk4:80:src:q, top-16 heads by the same score); no setting is chosen for these models.
* First step, dev data only: scripts/newfam_smoke.py + 2 FC v1 dev contexts, 2 PI dev streams, 20 HotpotQA dev items, for function and run time.
  The preregistration for the test data follows after it, with U fixed as above whatever the dev numbers are.

## PREREGISTRATION S (two new families: gpt-oss-20b, Muse-Glimmer-30B) — fixed 2026-12-18, BEFORE any run of these models (dev or test)
User approved about 56 GPU-hours on 2026-12-18 for PREREG K (four more models) and for this. Models, prompts and code: see the notes above.
Arm U = g:ci30d4+frz+csk4:80:src:q, top-16 heads of the same induction score; nothing is chosen for these models. Protocol of M, N and T1:
FC-Fresh v3 test3; PI-LLM seeds 500-509, 24 updates, strict scorer; HotpotQA test seed 5, n = 1000, the same 7 exclusion files.
**Primary, per model (6 tests):** S1 changed facts U - base, lo > 0. S2 PI-LLM U - base, lo > 0. S3 HotpotQA EM U - base, lo > -0.05.
**Secondary (no bars):** unchanged and re-mentioned facts; lenient PI scorer; StateBench (rows, configs and strata of Gemma-3-12B in PREREG SB);
mechanism probe (PREREG Q: seeds 800-807, 128 queries, arms base, U, OT, OH, OA); head-count sweep and conformal K (PREREG K).
**Eligibility, fixed now:** the direct-answer prompt is not the default use of these models. If base answers fewer than half of the UNCHANGED
questions of the two dev contexts correctly, direct answers do not work for that model; this is reported and its test runs are not made.
No other dev result can stop or change a test run.
**Concerns stated in advance.** gpt-oss: half of its layers see only 128 tokens, and its learned sinks may absorb the attention that
inhibition releases. Muse: three of four layers see 2,048 tokens, so heads there cannot look back at distant facts even if they score high.
Both could reduce the gain. No directional prediction beyond S1-S3.
**Reporting.** Both models enter the main table whatever the result. The 6 tests join the all-tests and U families of the Holm audit.
One run each. Job: newfam_test.sbatch (parts main, mech, sb, sweep), submitted after the engineering check of each model.
* Gate (2026-12-18 01:05, before any run): scripts/newfam_gate.py (branch newfam) starts the test runs of a model only if its check finished, the
  next token with the mechanism off equals stock attention at >= 95% of positions, base passes the eligibility rule, and RII ran on all three
  dev tasks. RII's accuracy is not a criterion. Queue: 76452 -> 76457 (gpt-oss main, mech, sb) -> 76453; 76451 -> 76454 -> 76456; then 76455 (Muse check,
  2 GPUs) -> 76458 (Muse, 2 GPUs) -> 76459 (gpt-oss sweep). At most 2 GPUs at any time; user jobs 76317 / 76318 after 76458 / 76459.

### Amendment S-A1 (2026-12-18 ~03:00, gate criterion 2; BEFORE any parity number of gpt-oss exists; no test item has been run)
The check of gpt-oss (job 76452) could not compute criterion 2: the stock eager attention ran out of memory at 6,273 tokens next to the weights on
one GPU, so the gate would have stopped the run for a reason that has nothing to do with the model. scripts/newfam_parity.py (job 76460) repeats the
comparison at full length with the layers waiting in CPU memory. Also found while testing it: on Qwen2.5-1.5B (CPU, 530 tokens), where our code is known to
be correct, bf16 agreement is only 0.917, because stock eager computes its scores in bf16; with both in float32 agreement is 1.000 with gap 0.
Rule fixed now: criterion 2 passes at >= 95% in the deployment dtype (unchanged) OR at >= 99% with both attentions in float32 on >= 3,000 tokens.
The float32 comparison is the stricter test of the code. All numbers are reported. 76457 now waits for 76460. Criteria 1, 3 and 4 are unchanged.
* Dev observation (job 76452, 12 dev questions of one context, gpt-oss base, no RII): on the 8 changed facts the direct prompt is right once; the model's own
  low reasoning is right 7 times (the 8th ran into the 400-token limit), at 6.5-28 s against 5.5-5.8 s per question. Too few to conclude, but if it holds
  on the test set, gpt-oss can repair outdated answers by reasoning, and the paper must say that the gpt-oss result concerns direct answers.
  A base arm with low reasoning on the test contexts is needed for this; to be preregistered before it is run.

### RESULTS, engineering check of gpt-oss-20b (jobs 76452 and 76460, DEV only, 2026-12-18 03:09)
* Parity: bf16 0.894, float32 **1.000** (gap 0.0) at all 6,273 positions. The code computes the same function; bf16 differences are rounding. Gate passed by S-A1.
* 2 dev contexts, base / U: changed 0.405 / 0.519, unchanged 0.905 / 0.905. HotpotQA dev (20): identical EM 0.60.
* PI dev (2 streams): base refuses one ("I'm sorry, but I can't provide that."), answers the other as a markdown table and ends in a loop; U answers
  one with three values repeated for all keys, and refuses the other. The strict and lenient scorers read no table row, so both give 0.000.

### Amendment S-A2 (2026-12-18 03:12; PI dev seen as above, no PI test stream of gpt-oss or Muse has been run)
S2 keeps its registered bar, scorer and place in the audit. With the strict scorer it can only be 0 - 0 for a model that answers in tables, so it would be a
fail that says nothing about memory. Therefore scripts/pi_table_score.py (tests/test_pi_table_score.py) is reported next to it for both new models: the
lenient scorer, plus '*' and '`' removed and table rows read, the last report of a key counting. It changes nothing for Qwen2.5-7B and Llama-3.1-8B (equal to
lenient on every arm). Missing keys and refusals are reported. If base and U both stay near zero for lack of answers, S2 is called uninformative, not a success.

## PREREGISTRATION T (gpt-oss-20b: RII against the model's own reasoning) — fixed 2026-12-18 03:15, BEFORE any of this data (seen: 12 dev questions, above)
Question: gpt-oss repairs many outdated answers when it may reason first. What does RII add, with and without reasoning, and at what cost?
Data: FC-Fresh v3 test3, the 9 contexts and all questions of S1. Arms: base and U, each with the lowest documented reasoning level, the channel NOT pre-opened,
greedy, at most 512 new tokens; the answer is the text of the final channel, scored as before; no final channel within the limit = wrong (share reported).
The direct arms are those of S1 (same contexts and questions). Reported with 95% intervals (contexts resampled): changed, unchanged, re-mentioned;
new tokens and seconds per question; base(low) - base(direct); U(direct) - base(low); U(low) - base(low).
Descriptive, no bars, not in the Holm audit. All values are reported whatever they are. Expected from dev: base(low) is above U(direct) on changed facts.
In that case the paper says that for a reasoning model RII is a cheaper, weaker remedy for direct answers, not a replacement for reasoning.
Cost: about 4 to 6 GPU-hours, one GPU. Muse: decided after its own check, with its measured speed.
* T submitted as job 76461 (branch newfam 03944bc; after 76457, before 76453; at most 2 GPUs). CPU end-to-end with a tiny random gpt-oss; 41 tests pass, 1 skipped (Muse, needs the newer library).

### RESULTS S, part 1: gpt-oss-20b on FC-Fresh (job 76457, test part finished 2026-12-18 ~03:38; PI-LLM and HotpotQA still running)
* **S1 PASS** changed facts 0.350 -> 0.444, +0.094 [+0.055, +0.138], better in 9 of 9 contexts. Unchanged 0.947 -> 0.926, -0.021 [-0.053, +0.016].
  Re-mentioned 0.957 -> 0.851, -0.106 [-0.171, -0.042]. Direct answers; low reasoning follows in PREREG T.

### RESULTS S, part 2: gpt-oss-20b (job 76457, ended 2026-12-18 ~06:00; StateBench part failed, see below)
* **S2 FAIL** (registered strict scorer): 0.000 -> 0.000. No arm writes sentences the strict scorer reads. Markdown scorer (S-A2): 0.054 -> 0.157, +0.102 [+0.004, +0.211];
  base names no key in 6 of 10 streams ("I'm sorry, but I can't provide that."), U in 2 of 10. Most of the difference may come from U refusing less, not from
  better memory, and both arms stay low. By the rule of S-A2 it is called uninformative; no PI gain is claimed for gpt-oss.
* **S3 PASS** HotpotQA EM 0.367 -> 0.366, -0.001 [-0.017, +0.015]; F1 0.594 -> 0.584, -0.010 [-0.022, +0.002].
* Mechanism probe (secondary): the 16 heads move to the latest value (share 0.054 -> 0.335, +0.281 [+0.234, +0.325]), but the next-token choice hardly follows
  (latest 0.158 -> 0.175). Even the oracle in the same heads adds only +0.100 [+0.073, +0.134]; the oracle in ALL heads reaches 0.650. So in gpt-oss,
  as in Mistral and Llama-3.1-8B, heads outside the set carry most of the stale value.
* StateBench: out of memory at the first 8k-token rows (the runner used 1024 attention rows at a time, every other gpt-oss run 256). Fixed
  (memory only; also applies to Muse) and rerun in full as job 76462; the 48 finished rows are kept aside in SB_oss20_partial.json and not used.

### RESULTS K, part 1: Qwen2.5-7B (job 76451, KSWEEP_DONE 2026-12-18 06:00). FC-Fresh v3 test3, HotpotQA 250 questions, U - base
| K | changed | unchanged | re-mentioned | HotpotQA EM | extra memory at 31k tokens |
|---|---|---|---|---|---|
| 1 | +0.072 [+0.056, +0.086] | +0.000 | -0.064 | +0.008 [-0.012, +0.032] | 0.3 GiB |
| 4 | +0.212 [+0.186, +0.241] | -0.005 | -0.106 | -0.012 [-0.040, +0.016] | 0.3 |
| 8 | +0.208 [+0.190, +0.226] | -0.005 | -0.106 | -0.024 [-0.056, +0.008] | 0.3 |
| **16** | +0.238 [+0.194, +0.278] | -0.011 [-0.032, +0.000] | -0.149 | -0.012 [-0.048, +0.020] | 2.3 |
| 32 | +0.377 [+0.332, +0.421] | -0.026 [-0.053, -0.005] | -0.149 | +0.000 [-0.036, +0.036] | 8.8 |
| 64 | +0.380 [+0.332, +0.429] | -0.063 [-0.090, -0.037] | -0.191 | +0.008 [-0.028, +0.044] | 17.2 |
| 128 | +0.392 [+0.349, +0.439] | -0.079 [-0.122, -0.042] | -0.170 | -0.032 [-0.076, +0.012] | 25.1 |
* K = 16 is not the best K for updated facts here: 32 gains 0.139 more at 0.015 more loss on unchanged facts; above 32 only the losses grow. Method of record unchanged (rule of PREREG K).
* Conformal choice: alpha 0.05 -> K* = 1; alpha 0.10 -> K* = 8. Against fixed 16 on updated facts: -0.166 [-0.203, -0.127] and -0.030 [-0.059, +0.007].
  On K-Cal the harm at K = 16 is 0.118, far above the -0.011 measured on FC-Fresh, so the guarantee forces small K. The rule is valid but conservative.

### RESULTS K, part 2: Qwen3-8B (job 76454, KSWEEP_DONE 2026-12-18 09:21). Same design as part 1; base changed 0.115
| K | changed | unchanged | re-mentioned | HotpotQA EM |
|---|---|---|---|---|
| 1 | +0.003 [-0.004, +0.008] | +0.000 | +0.000 | +0.000 [-0.012, +0.012] |
| 4 | +0.035 [+0.025, +0.044] | +0.000 | +0.000 | -0.004 [-0.020, +0.012] |
| 8 | +0.037 [+0.027, +0.048] | -0.016 [-0.032, -0.005] | +0.000 | -0.016 [-0.040, +0.004] |
| **16** | +0.165 [+0.142, +0.186] | -0.005 [-0.021, +0.011] | -0.043 [-0.098, +0.000] | -0.012 [-0.044, +0.020] |
| 32 | +0.198 [+0.177, +0.218] | -0.011 [-0.026, +0.000] | -0.043 [-0.098, +0.000] | -0.040 [-0.080, -0.004] |
| 64 | +0.477 [+0.451, +0.502] | -0.032 [-0.053, -0.011] | -0.085 [-0.154, -0.022] | -0.060 [-0.104, -0.020] |
| 128 | +0.612 [+0.578, +0.643] | -0.048 [-0.079, -0.021] | -0.149 [-0.273, -0.050] | -0.028 [-0.076, +0.016] |
* Unlike Qwen2.5-7B, the gain does not level off at 32: it more than doubles from 32 to 64 and keeps rising. K = 32 is no clear improvement over 16 here.
* Ordinary questions pay: HotpotQA EM falls reliably at 32 and 64 (not reliably at 128; 250 questions, so the ordering between K is noisy).
* Conformal choice: alpha 0.05 -> K* = 4 (Khat 8), against fixed 16 on changed facts -0.129 [-0.143, -0.115]; alpha 0.10 -> K* = 16, the fixed value.

### Audit update (2026-12-18): 104 planned tests
The 16 tests of PREREG R (block RV in the audit, because R was already the name of an earlier block) and the 3 gpt-oss tests of PREREG S were added to
docs/audit/primary_tests.csv. 90 passed as registered, 84 remain after Holm over all 104. New failures: RV1 and RV3s on Llama-3.1-8B, RV7, S2.
New passes that do not survive Holm: RV3 on Llama-3.1-8B (already marked uninformative) and RV8. The three Muse tests follow when that run ends.

### RESULTS T: gpt-oss-20b with and without its own reasoning (job 76461, NEWFAM_REASON_DONE 2026-12-18). FC-Fresh v3 test3, 9 contexts, 947 questions per arm
| | changed | unchanged | re-mentioned | no final answer within 512 tokens |
|---|---|---|---|---|
| base, direct | 0.350 | 0.947 | 0.957 | |
| U, direct | 0.444 | 0.926 | 0.851 | |
| base, low reasoning | **0.890** | **0.958** | 0.745 | 41 of 947 |
| U, low reasoning | 0.857 | 0.921 | 0.574 | 56 of 947 |
* base(low) - base(direct): changed +0.540 [+0.489, +0.596]; unchanged +0.011 [-0.032, +0.053]; re-mentioned -0.213 [-0.333, -0.065].
* U(direct) - base(low): changed -0.446 [-0.496, -0.395]; unchanged -0.032 [-0.074, +0.000]; re-mentioned +0.106 [-0.061, +0.245].
* U(low) - base(low): changed **-0.034 [-0.059, -0.011]**; unchanged **-0.037 [-0.063, -0.005]**; re-mentioned -0.170 [-0.409, +0.042].
* Cost: 107 new tokens per question for base(low), 112 for U(low). Seconds per question (whole run divided by questions, shared
  context read once): direct base 0.55, direct U 0.95, low base 6.25, low U 7.43.
* Reading: RII does not help this model when it may reason, it does a little harm. Reasoning reads the facts and compares their numbers, which needs the older
  facts too. In three failures read by hand the U trace misquotes the list (another entity's value, or a fact that is not there), while the base trace quotes
  it correctly; the gold answers are right. Three cases, not a count. The paper must say: RII is for direct answers. For a model that can reason, reasoning is
  far more accurate and also far slower; RII should be off then.

### Dev note F (2026-12-18): can RII tell an update from an added fact? (repair attempt for R7, requested by the authors)
Feasibility only, CPU, Qwen2.5-1.5B, DEV contexts only (FC-Sel dev 2, FC-Fresh v1 dev 4, FC-Para dev 4; script simfeas.py, not part of the method).
Cosine of context-centred mean hidden states of the earlier and the later sentence about one subject. AUC against added facts, layer 7 of 28: replaced 0.858,
repeated 0.985, FC-Fresh updates 0.992, paraphrased updates 0.899; other layers are better on one kind and worse on another (embeddings: replaced 0.955, paraphrased 0.557).
FC-Fresh and FC-Para differ from FC-Sel in more than the kind of update, so only the comparisons inside FC-Sel are clean. Next: the name left out of the
average, and a question-relative version. The method of record and all its results stay as they are. A repair counts only if it is fixed on dev and passes
a new preregistered test on new contexts, including no loss on FC-Fresh, FC-Para and PI-LLM.
**Dev note F, outcome: not adopted.** Code and scripts: branch compete-dev (std/compete.py, scripts/dev_compete/). No GPU run, no test data.
* Comparing whole sentences with the name left out separates updates from added facts almost perfectly (layer 10 of 28: AUC 1.000 replaced, 0.992 paraphrased; only 24 added-fact
  pairs, first against last mention). A question-relative version fails at every layer.
* The gate works on single cue matches, not on sentence pairs, and there the separation is weaker: at cosine 0.2 and layer 7 it keeps 0.60 of the matches in added facts, 0.92 in replaced
  facts and only 0.38 in PI-LLM updates, because a PI-LLM entry is only a value and has no relation to compare.
* Last version (the whole shared span left out; fewer than 4 remaining words = no check). Bar fixed and announced before the run: keep at most 0.25 of the added-fact matches and at
  least 0.90 of every kind of update. 180 settings (3 surprisal cuts x 4 minimum lengths x 3 layers x 5 thresholds), Qwen2.5-1.5B, dev contexts. **None meets it.** Best with all updates
  at or above 0.90: layer 7, cosine 0.2, 4 words: added 0.35; replaced 1.00, repeated 1.00, FC-Fresh 1.00, paraphrased 0.90, PI-LLM 1.00. The bar is not lowered. R7 stands as a limitation.
* What it shows: the information needed to tell the two cases apart is present in the model. What is missing is a rule that reads it reliably for every text format.

### Paper, Table 2 (2026-12-18): PI-LLM is now paired
Every row shows the method and RII on the same streams: seeds 200-219 (window, recency in every head, heads off; RII from R_pi_q7_F.json, 0.611), 1200-1219 (H2O, DoLa; 0.621),
900-909 (random positions, random heads; 0.630), 400-409 (count, recency in the 16 heads; 0.715), 400-419 (base; 0.733). Three rows added from PREREG R: count, recency, recency with
the first tokens exempt. The table is Qwen2.5-7B only; the text next to it says that on Llama-3.1-8B recency and counting beat RII on PI-LLM.

### RESULTS S, part 3: gpt-oss-20b on StateBench (job 76462, PART_DONE 2026-12-18 11:36; 864 rows, none skipped; secondary, no bars)
| family | base | U | U - base |
|---|---|---|---|
| aperiodic (variables reassigned, the interference case; 360 rows, 91 traces) | 0.542 | 0.517 | -0.025 [-0.070, +0.020] |
| r-trivial (the control; 360 rows, 98 traces) | 0.931 | 0.825 | **-0.106 [-0.142, -0.071]** |
* **RII harms gpt-oss here.** No gain where the six earlier models gain (+0.033 pooled), and a clear loss on the control, which would fail the bar that SB2 had (lo > -0.05). The
  loss is largest in people-in-rooms (0.708 -> 0.389) and at 8k tokens (-0.150), but all five formats and all three lengths lose on the control.
* So for gpt-oss-20b the record is: gain on changed facts (+0.094), HotpotQA unchanged, PI-LLM uninformative, worse with reasoning, worse on StateBench. The paper's sentence "no
  model loses" on StateBench holds for the six models of PREREG SB only and must say so; the loss of gpt-oss is stated next to it.
* The rerun differs from the failed first attempt in the attention chunk size only; the 48 rows of SB_oss20_partial.json are not used.

## PLAN W-dev (RII and reasoning models; requested by the authors) — fixed 2026-12-18 13:10, BEFORE any of this data
Known (RESULTS T, L, P27, P28): with RII on while the model reasons, accuracy falls a little (gpt-oss) or thinking runs on (Qwen3-8B). Full thinking beats direct answers by far on
changed facts. Seen and exploratory only: in gpt-oss, answers finished within 96 tokens are slightly more often right with RII (0.655 against 0.615); test3, so no evidence.
**Idea 1, RII only for the answer ("late").** The model thinks without RII; thinking stops after at most B tokens; the answer is given with RII. At B = 0 this is RII as in the paper. Question:
from which budget on is RII useless, and is it harmless at full thinking?
**Idea 2, thinking on demand.** In the brain, detected conflict calls for more control (conflict monitoring, Botvinick et al. 2001). RII's trace marks a question whose cue brings back
content that later mentions have overridden. Think only then; answer directly with RII otherwise. Needs no training and no labels, like the confidence gates of arXiv 2510.21007, which are the baselines.
Trivial baseline: how often the cue of the question occurred before (repeats).
**Dev data only:** FC-Fresh v1 dev, first 4 contexts, 20 changed + 20 unchanged + all re-mentioned per context (seeded). Models: Qwen3-8B (thinking; arm "all" too), gpt-oss-20b (low; no arm "all", known from T).
Budgets 32, 64, 128, 256, 512, full (at most 2,048 / 512 tokens). Scripts think_run.py, think_analyze.py as committed. One GPU, at most 3 hours.
**Decisions on dev, then a preregistered test on other contexts:**
* D1: idea 1 goes on if late - base on changed facts is > 0 at two or more budgets above 0 in Qwen3-8B, and late - base at full thinking is >= -0.03 on changed and on unchanged facts.
* D2: idea 2 goes on if the best of v_max, v_mean, p_max has AUROC >= 0.80 in both models and beats the best confidence signal in both. That signal is then frozen. If `repeats` is as good or
  better, this is said and the simple count is the method: it would then be a result about cue repetition, not about RII's trace.
* An idea that fails its rule is reported and dropped. No second grid.
* Submitted as job 76517 (one GPU, after 76456, before the Muse check 76455; commit 6e477c0).
* Check of the code (CPU, Qwen3-0.6B, 9 dev questions, fast path against reference path): the trace signals agree on 9 of 9, direct answers on 8 of 9, the base model's own
  thinking text on 7 of 9. The text also differs in the arm without RII, so the cause is rounding (bf16 scores in the fast path, fp32 in the reference path), not the mechanism.

## PREREGISTRATION NW (two of the newest open models: Qwen3.8-27B, Gemma-4-31B-it) — fixed 2026-12-18, BEFORE any run of these models (dev or test)
Why: a reader may object that the models of the paper are old (user, 2026-12-18). Both were chosen because they are the newest large chat models on our server that answer directly by
a documented switch (thinking off), not because of any result. No other new model was tried first. Code support was tested only on Qwen3.5-4B, on tiny random models and in unit tests.
Arm U = g:ci30d4+frz+csk4:80:src:q, top-16 heads of the same induction score; nothing is chosen for these models. Protocol of PREREG S: FC-Fresh v3 test3; PI-LLM seeds
500-509, 24 updates, strict scorer; HotpotQA test seed 5, n = 1000, the same 7 exclusion files. Thinking off in every arm.
**Primary, per model (6 tests):** NW1 changed facts U - base, lo > 0. NW2 PI-LLM U - base, lo > 0. NW3 HotpotQA EM U - base, lo > -0.05.
**Secondary (no bars):** unchanged and re-mentioned facts; lenient and markdown PI scorers; mechanism probe (seeds 800-807).
**Gate:** scripts/newfam_gate.py with the rules of S and S-A1, unchanged. RII's accuracy on dev is not a criterion and no dev result can change a test run.
**Concerns stated in advance.** Qwen3.8 is a hybrid: 48 of 64 layers are linear attention with a recurrent state. RII can only act in the 16 attention layers; an old value that
travels through the recurrent state is out of its reach. Gemma 4: 50 of 60 layers see 1,024 tokens only. Newer models may also leave less to gain, because base is better. No directional
prediction beyond NW1-NW3.
**Reporting.** Both models enter the main table whatever the result, and the 6 tests join the Holm audit. One run each. Job: /path/to/jobs/newest.sbatch (parts check, main, mech).
The check parts use dev data only. The test parts start only after the authors approve their GPU time, estimated from the check.
* Checks submitted: 76520 (Qwen3.8-27B) after the Muse check 76455, then 76521 (Gemma-4-31B), then 76458 (Muse full run). 2 GPUs, one job at a time. Worktree wt_newest at 4dcef40.
* User approved up to 24 GPU-hours for the test parts (2026-12-18). Submitted: 76522 (Qwen3.8 main, mech), then 76523 (Gemma 4 main, mech), 2 GPUs and at most 6 h each; both start with the gate. 76458 (Muse) now follows 76523.
* The authors lifted the 24 GPU-hour limit (2026-12-18). The four jobs were cancelled while pending and resubmitted with longer time limits, nothing else changed: checks 76524 (Qwen3.8), 76525 (Gemma 4); tests 76526, 76527; then 76458 (Muse).
* Code note (before any NW job started): scripts/rii_harm.py now saves every 20 questions and continues after an interruption. Test on 23 items: an interrupted and an uninterrupted run give
  identical rows. No other change. wt_newest moved to this commit. CPU parity on the real Qwen3.5-4B (same design as Qwen3.8, 540 tokens): bf16 0.985, float32 1.000 with gap 0.

### Amendment NW-A1 (2026-12-18, BEFORE any run of Qwen3.8-27B or Gemma-4-31B, dev or test): reply format on PI-LLM
Seen only in the CPU code test: Qwen3.5-4B (same family as Qwen3.8) does not answer in the requested sentence "The current value of <key> is <value>." but explains in markdown. The strict scorer
then reads nothing in any arm, as with gpt-oss (S-A2), and the test says nothing about memory.
* Second form of the test ("started reply"): the reply of every arm begins with the fixed words "The current value of" (pi_run.py --prefill). These words come from the prompt, are the same for
  base and U, and carry no key and no value. Prompt, streams, seeds and strict scorer stay as they are.
* Both forms are run and reported for both models (dev seeds 0, 1; test seeds 500-509).
* Which form is the primary test NW2 is decided by the BASE model on the two dev streams alone: the standard form if base reports at least half of the keys in it (strict scorer, mean missing
  rate <= 0.5), otherwise the started reply. RII's dev result plays no part.
* If the started reply is used, the main table says so in a note.

## PREREGISTRATION PF (started reply for gpt-oss-20b and Muse-Glimmer-30B) — fixed 2026-12-18, BEFORE any run in this form
S2 of gpt-oss was uninformative: refusals and tables, 0.000 in both arms. It stays a failed test in the audit. Question here: does RII reduce interference in these models when the reply
follows the requested format? Same form as NW-A1, arm U, strict scorer, 24 updates, 10 streams. gpt-oss: new seeds 510-519 (500-509 were seen). Muse: seeds 500-509, the same as its S2.
**Tests (2):** U - base, lo > 0, per model. They join the Holm audit. Condition for reading them: base reports at least half of the keys; otherwise "uninformative" again.
Dev run first (seeds 0, 1) to see that the form works; nothing is tuned and the test runs follow whatever the dev accuracy is. Cost about 1 to 2 GPU-hours.
* Change of NW-A1 and PF, still before any run of the models they concern: in the CPU code test Qwen3.5-4B continued "The current value of" with "each key is determined by ..." and went back
  to its own format. The started reply is now "The current value of <first key> is", with the first key of the list in the prompt. It carries no value. Nothing else changes.

### RESULTS K, part 3: Qwen2.5-14B (job 76456, KSWEEP_DONE 2026-12-18 ~14:05). FC-Fresh v3 test3, HotpotQA 250 questions, U - base
| K | changed | unchanged | re-mentioned | HotpotQA EM |
|---|---|---|---|---|
| 1 | -0.031 [-0.060, -0.006] | -0.016 [-0.032, +0.000] | +0.000 | +0.008 [-0.012, +0.028] |
| 4 | -0.008 [-0.034, +0.015] | -0.016 [-0.032, +0.000] | +0.000 | +0.004 [-0.016, +0.024] |
| 8 | +0.094 [+0.076, +0.115] | -0.005 [-0.016, +0.000] | -0.043 | +0.000 [-0.020, +0.020] |
| **16** | +0.139 [+0.117, +0.173] | -0.021 [-0.037, -0.005] | -0.064 | +0.000 [-0.028, +0.028] |
| 32 | +0.146 [+0.125, +0.173] | -0.026 [-0.048, -0.005] | -0.043 | +0.000 [-0.028, +0.028] |
| 64 | +0.225 [+0.188, +0.264] | -0.032 [-0.074, +0.000] | -0.064 | -0.008 [-0.036, +0.020] |
| 128 | +0.246 [+0.197, +0.298] | -0.037 [-0.058, -0.016] | -0.106 | -0.016 [-0.040, +0.008] |
* One head is worse than none here (-0.031). Gains grow up to 128 heads; losses on unchanged and re-mentioned facts grow too.
* Conformal choice: alpha 0.05 -> K* = 8; against fixed 16: changed -0.045 [-0.068, -0.025], unchanged +0.016 [+0.005, +0.032]. alpha 0.10 -> K* = 64: changed +0.086 [+0.060, +0.115],
  unchanged -0.011 [-0.048, +0.021]. Method of record unchanged (K = 16).
* CPU test of the started reply on Qwen3.5-4B (8 keys, 4 updates): all keys reported in the requested sentence in both arms. Jobs resubmitted so that they carry it (none had started): 76530 gpt-oss PF (1 GPU), then 76455 Muse check, 76531 / 76532 checks of Qwen3.8 / Gemma 4, 76533 / 76534 their tests, 76535 Muse PF, 76458 Muse main, 76459.

### RESULTS W-dev (job 76517, ended 2026-12-18 17:47; DEV contexts, 4 contexts, 80 changed + 80 unchanged + 13 re-mentioned questions per model)
Changed facts, accuracy by thinking budget (tokens). base: direct or cut-off thinking, answer without RII. late: the same thinking, answer with RII. all: thinking and answer with RII.
| budget | Qwen3-8B base | late | late - base | all - base | gpt-oss base | late | late - base |
|---|---|---|---|---|---|---|---|
| 0 | 0.050 | 0.237 | +0.188 [+0.075, +0.325] | | 0.338 | 0.450 | +0.113 [+0.050, +0.175] |
| 32 | 0.025 | 0.163 | +0.138 [+0.100, +0.175] | +0.138 | 0.237 | 0.300 | +0.062 [+0.000, +0.125] |
| 64 | 0.050 | 0.212 | +0.163 [+0.113, +0.225] | +0.150 | 0.775 | 0.762 | -0.013 [-0.050, +0.025] |
| 128 | 0.487 | 0.537 | +0.050 [+0.013, +0.087] | +0.125 | 0.887 | 0.912 | +0.025 [+0.000, +0.075] |
| 256 | 0.825 | 0.850 | +0.025 [+0.000, +0.050] | -0.062 | 0.900 | 0.900 | +0.000 |
| 512 | 0.887 | 0.912 | +0.025 [+0.000, +0.050] | -0.037 | 0.875 | 0.887 | +0.013 |
| full | 0.912 | 0.912 | +0.000 | -0.062 | 0.875 | 0.887 | +0.013 |
Unchanged facts: late - base between -0.025 and 0 at every budget in both models, 0.000 at full thinking.
* **D1 met.** late - base > 0 at five budgets above 0 in Qwen3-8B; at full thinking 0.000 on changed and on unchanged facts. Idea 1 goes to a preregistered test.
* **D2 not met.** Best trace signal (v_mean) AUROC 0.841 in Qwen3-8B, better than every confidence signal (0.702), but 0.532 in gpt-oss, where entropy reaches 0.762. Idea 2
  (thinking on demand from the trace) is dropped, as fixed in advance. `repeats` is at 0.40 and 0.39, worse than chance.

### RESULTS PF, part 1: gpt-oss-20b, started reply (job 76530, 2026-12-18 18:54; seeds 510-519)
* **FAIL.** Strict scorer: base 0.098, U 0.072, -0.026 [-0.098, +0.043]; better in 2 streams, worse in 4. Base leaves 0.196 of the keys out, so the condition for reading the test holds and this
  is a real null, not an uninformative one. Markdown scorer (reported, no bar): 0.167 -> 0.070, -0.098 [-0.196, -0.015]: worse.
* Outdated answers fall (0.315 -> 0.224) but are replaced by empty ones: with RII the model writes "??? (no recent update)" or repeats the key name in place of the value.
* Both arms stay near zero: gpt-oss cannot do this task with a direct answer, and RII does not change that.

### RESULTS K, part 4: Mistral-7B, Llama-3.1-8B (job 76453), gpt-oss-20b (job 76459, ended 2026-12-19 00:06). U - base, changed / unchanged / HotpotQA EM
| K | Mistral-7B | Llama-3.1-8B | gpt-oss-20b |
|---|---|---|---|
| 1 | +0.034 / +0.000 / -0.004 | +0.008 / +0.000 / +0.016 | +0.013 / +0.011 / -0.012 |
| 4 | +0.136 / +0.005 / +0.000 | +0.082 / +0.011 / +0.020 | +0.015 / +0.005 / -0.012 |
| 8 | +0.236 / +0.005 / +0.004 | +0.111 / +0.011 / +0.012 | +0.089 / +0.005 / -0.024 |
| **16** | +0.484 / -0.016 / +0.020 | +0.311 / +0.005 / +0.008 | +0.094 / -0.021 / -0.040 |
| 32 | +0.541 / -0.053 / -0.004 | +0.347 / +0.005 / +0.008 | +0.100 / -0.053 / -0.032 |
| 64 | +0.532 / -0.053 / +0.032 | +0.439 / -0.021 / +0.008 | +0.193 / -0.127 / -0.052 |
| 128 | +0.505 / -0.032 / +0.028 | +0.439 / -0.016 / +0.000 | +0.080 / -0.238 / -0.072 |
* Re-mentioned facts of Llama fall by 0.319 at 64 and 0.234 at 128 heads, 0.000 at 16. Intervals: KS_analysis_<tag>.json.
* Conformal choice, alpha 0.05 / 0.10: Mistral 0 / 4 (0 = RII off), Llama 16 / 16, gpt-oss 1 / 1.
  Against fixed 16 on changed facts at alpha 0.10: Mistral -0.347 [-0.398, -0.297], Llama +0.000, gpt-oss -0.082 [-0.117, -0.049].
* Over the six models: the gain grows up to 16 heads (one step of -0.004, Qwen2.5-7B from 4 to 8) and, beyond 16, at a growing cost. K = 16 is a sound middle, not an optimum. The conformal rule keeps its promise by giving up
  much of the gain (at alpha 0.05 it picks fewer than 16 heads in five of six models); it is an option for users who need a bound on harm, not a better default.

### Crash of the two-GPU checks (jobs 76455, 76531, 76532; "illegal memory access"; no test data touched; the gate stopped 76458, 76533, 76534, 76535)
All three stop right after the first long forward pass of newfam_smoke.py on two GPUs. Likely cause (not yet confirmed on GPU): the script calls empty_cache without waiting for the second GPU, and with
expandable segments this unmaps memory in use. The runners read the answer tokens first, which waits; earlier two-GPU runs had no such crash. Fix: std/rif.py makes empty_cache wait for all devices.
The check falls back to the standard allocator if it still crashes, and then to a blocking run that shows the place. Memory handling only; no change of arithmetic. All jobs now use wt_newest.

## PREREGISTRATION W (RII for the answer of a reasoning model) — fixed 2026-12-19, BEFORE any "late" answer on these contexts
Arm "late" of W-dev, unchanged: the model reads and thinks without RII; thinking stops after at most B tokens; the answer is given from the context as RII reads it. Nothing is tuned.
Data: FC-Fresh v3 test3, 9 contexts, per context 20 changed + 20 unchanged + all re-mentioned questions (seeded as in dev). Seen before on these contexts: direct answers of both models; gpt-oss with its full
low reasoning, base and "all" (PREREG T). Never seen: any answer after cut-off thinking and any "late" answer. Models: Qwen3-8B (at most 2,048 thinking tokens), gpt-oss-20b (low, at most 512). Budgets as in dev.
**Tests, per model (6):** W1 changed facts, late - base averaged over the budgets 32, 64 and 128, lo > 0. W2 changed facts at full thinking, late - base, lo > -0.03. W3 unchanged facts at full
thinking, lo > -0.03. Intervals: contexts resampled, B = 10,000, seed 0. They join the Holm audit (W2, W3 as non-inferiority tests).
Expected from dev: W1 clear for Qwen3-8B, uncertain for gpt-oss (dev mean +0.025). Secondary: all budgets, re-mentioned facts, tokens and seconds. The arm "all" is not run again.
If W passes, the paper says: with a small thinking budget RII still helps, and used for the answer only it does no harm when the model thinks freely. It must also say that full thinking is far more accurate than
RII without thinking. Cost: about 5.5 GPU-hours on one GPU. The same test for Qwen3.8-27B and Muse is decided after their checks, before any such run, with the same statistics.

## PREREGISTRATION X2 (experiments still missing for the four newest models) — fixed 2026-12-19, BEFORE any of this data
Requested by the authors (GPU time approved 2026-12-19). Models: gpt-oss-20b, Muse-Glimmer-30B, Qwen3.8-27B, Gemma-4-31B. Arm U and the 16 heads of each
model exactly as in S and NW; direct answers; reference path. No setting is chosen. Each model runs only if its gate passed (newfam_gate.py).
**Parts.** para: FC-Para test3 (PREREG FP, same file, sha256 b424f003...), all four. sb: StateBench, the 864 rows of PREREG S, Qwen3.8 and Gemma 4 (gpt-oss done, Muse queued in S).
sweep: head counts and conformal K (PREREG K), Qwen3.8 and Gemma 4.
**Primary (4 tests):** per model, changed facts of FC-Para, U - base, lo > 0 (scripts/k_analyze.py, contexts resampled).
**Secondary (no bars):** unchanged and re-mentioned facts and the outdated-answer rate on FC-Para; StateBench per family (sb_analyze.py); the sweep (ksweep_analyze.py).
The pooled FP1, FP2, SB1 and SB2 of the earlier models stay as registered; the new models are never added to those pooled tests, only shown per model.
**Known before.** gpt-oss: FC-Fresh +0.094 on changed facts, StateBench control -0.106. Muse, Qwen3.8, Gemma 4: nothing. Concerns as in S and NW. In Qwen3.8, 128 heads are a third of its 384
attention heads, so the largest sizes of the sweep are a much larger share there than in other models. No directional prediction beyond the four tests.
**Reporting.** Every result enters the table or figure of its experiment, good or bad. One run each, no re-run after unblinding. Job: /path/to/jobs/newfam_extra.sbatch.
* Jobs (2026-12-19 01:56): 76643 gpt-oss para (one GPU, after 76318, before the checks); after the Muse sweep 76641: 76644 Muse para, 76645 Qwen3.8 para + sb, 76646 Gemma 4 para + sb, 76647
  and 76648 their sweeps. Collection for all tables and figures: scripts/newmodels.py (tested on the logged gpt-oss results), then NEW=... for the figure scripts.
* CPU checks on Qwen3.5-4B (same hybrid design as Qwen3.8; bf16): StateBench with our code against one plain pass of the stock model, 4 dev rows: same choice on 4 of 4, choice scores within 1.2 nats
  (gaps between the best and second choice 2.5 to 30). think_run.py with --effort medium runs through on one context. No other change before X2.

### RESULTS X2, part 1: gpt-oss-20b on FC-Para test3 (job 76643, 2026-12-19 03:00; 711 changed, 189 unchanged, 47 re-mentioned; k_analyze.py)
* **Primary: changed facts 0.167 -> 0.260, +0.093 [+0.066, +0.120]: PASS.** Same size as on FC-Fresh (+0.094). Outdated answers 0.688 -> 0.586, -0.101 [-0.129, -0.075].
* Unchanged facts +0.016 [-0.005, +0.042]; re-mentioned -0.021 [-0.095, +0.048].

### Addition to PREREG X2 (2026-12-19 03:10, BEFORE any run of this model on FC-Para): Gemma-3-12B
FC-Para test3 for Gemma-3-12B, base and U, as in PREREG FP; it has StateBench but no FC-Para result. It uses a GPU that is idle until the reasoning test ends (about 1.5 GPU-hours).
One more primary test: changed facts, lo > 0. Expectation stated now: small and perhaps not significant, as on FC-Fresh (+0.027 [-0.003, +0.060], base already 0.854). Reported whatever it is;
the pooled FP1 and FP2 of the five earlier models stay as registered. Job: /path/to/jobs/para_gm12.sbatch.

### RESULTS X2, part 2: Gemma-3-12B on FC-Para test3 (job 76649, 2026-12-19 04:21; k_analyze.py)
* **Primary: changed facts 0.530 -> 0.609, +0.079 [+0.034, +0.118]: PASS.** My stated expectation (small, perhaps not significant) was too low: paraphrased updates are harder for the base model
  than the original wording (0.530 against 0.854), so there is room. Outdated answers 0.446 -> 0.325.
* Unchanged facts 0.989 -> 0.974, -0.016 [-0.032, -0.005]: a small but significant loss (3 of 189 questions). Re-mentioned -0.021 [-0.071, +0.000].

### RESULTS W (job 76633, 2026-12-19 06:11; FC-Fresh v3 test3, 9 contexts, 180 changed, 180 unchanged, 47 re-mentioned; think_analyze.py)
Late = the model reads and thinks without RII, only the answer is given with RII.
* **Qwen3-8B.** W1 changed facts, mean over 32, 64 and 128 thinking tokens: **+0.139 [+0.109, +0.169], PASS.** W2 changed, full thinking +0.006 [0.000, +0.017], PASS. W3 unchanged, full thinking 0.000, PASS.
* **gpt-oss-20b.** W1 **+0.013 [-0.015, +0.039], FAIL.** W2 -0.006 [-0.022, +0.011], PASS. W3 0.000, PASS.
* Changed facts, base / late by budget. Qwen3-8B: 0 .106/.333, 32 .078/.250, 64 .111/.289, 128 .417/.483, 256 .861/.878, 512 .889/.894, full .900/.906.
  gpt-oss: 0 .350/.428, 32 .206/.228, 64 .744/.772, 128 .922/.911, 256 .922/.911, 512 .922/.917, full .922/.917.
* **Cost (secondary).** Re-mentioned facts at full thinking: gpt-oss 0.915 -> 0.830, -0.085 [-0.182, -0.018], a significant loss (4 of 47 questions); Qwen3-8B 0.000.
  W has no test on re-mentioned facts, so "no harm at full thinking" holds for changed and unchanged facts only, and for gpt-oss the re-mentioned loss must be said.
* **Reading.** Thinking solves most of the problem by itself once it is long enough: about 256 tokens for Qwen3-8B, about 128 for gpt-oss. Below that, thinking does not help Qwen3-8B at all (.078 to .111 against .106 without),
  and RII does. Full thinking is far more accurate than RII without thinking (.900 against .333; .922 against .428). RII is not a substitute for thinking; it helps when thinking is absent or cut short, in one of two models.
* Tokens used at full thinking: Qwen3-8B mean 502, median 311 (32 of 407 unfinished at 2,048); gpt-oss mean 96, median 70 (19 of 407 unfinished at 512).
* Thinking on demand stays dropped (decided after W-dev). The test contexts agree: the signals differ between models, with no common winner (v_mean AUROC .807 and .639, entropy .636 and .683).
* Audit after W and the first two X2 tests: 113 tests, 97 passed, 90 survive Holm. New among the passes that do not survive: W2 of gpt-oss-20b (a non-inferiority check).

### RESULTS, engineering check of Muse-Glimmer-30B (job 76634, DEV only, 2026-12-19 06:50; 39 minutes on 2 GPUs)
* The two-GPU crash of 76455 / 76531 / 76532 did not return: the fix in std/rif.py (wait for all devices before empty_cache) works with expandable segments on.
* Parity in bf16: same next token as stock eager 0.995, stock sdpa 0.997 at 6,298 positions. Base on unchanged dev questions 42/42. **Gate passed**, so the tests of PREREG S, PF and X2 run as registered.
* FC dev, 2 contexts, 158 changed facts: base **0.684**, U **0.633** (3 answers gained, 11 lost; the lost ones go back to the older, well-known fact); outdated 0.310 -> 0.354; unchanged 1.000 in both.
* PI dev, 2 streams: 0.000 -> 0.652 and 0.565 -> 0.348. The model uses the requested format by itself (nothing missing; the started reply gives the same numbers). HotpotQA dev (20): 0.60 / 0.55.
* Checked because of these numbers: test_muse_glimmer, rerun on CPU, passes (cached decoding equals full recomputation with the gates of record, heads in full and in sliding layers; surprisal equals the
  model's own logits). No sign of an error in the code. Noted: 13 of the 16 heads sit in full layers (which have no rotary positions in this model), 3 in layer 5, which sees 2,048 tokens.
* **Stated before any Muse test data:** S1 and the FC-Para test may well fail for Muse, with a loss on changed facts. Nothing is changed for it; the result enters every table as it comes.

### RESULTS, engineering check of Qwen3.8-27B (job 76635, DEV only, 2026-12-19 07:19; 28 minutes on 2 GPUs)
* No crash. Parity in bf16 0.985 (eager), 0.987 (sdpa) at 7,529 positions. Base on unchanged dev questions 42/42. **Gate passed**; the registered tests run unchanged.
* FC dev, 158 changed facts: base **0.823**, U **0.791** (6 gained, 11 lost); outdated 0.019 -> 0.057; unchanged 1.000 in both. 24 of the 158 answers in each arm are not answers: the model begins
  "To determine ..., I need to find" and the 16-token limit cuts it off (never on unchanged facts). Among direct answers base has 0.970, U 0.933: this model has almost no outdated answers left to repair here.
* PI dev, standard form: base 0.000 / 0.522, U 0.196 / 0.087 (in one stream U reports 39 of 46 keys not at all); started reply: base 0.109 / 0.565, U 0.022 / 0.370. HotpotQA dev (20): 0.90 / 0.90.
* **NW-A1 applied:** base's mean missing rate in the standard form is 0.0, so the STANDARD form is the primary test NW2 for Qwen3.8; the started reply is reported too.
* Where the wrong answers come from (dev, 2 streams each): Muse and Qwen3.8 mostly report one of the last updates (20 to 23 of 24), not the first one; exceptions: in one stream Muse base gives the first value
  for all 46 keys, and Qwen3.8 base gives values of other keys. Too little data to conclude.
* **Stated before any test data of this model:** NW1 and NW2 may well fail for Qwen3.8. Nothing is changed for it.

### Amendment NW-A2 (2026-12-19 07:30, BEFORE any test data of Muse, Qwen3.8 or Gemma 4; the dev results above, of both arms, were seen)
Cut-off explanations count as wrong answers and say nothing about memory. Secondary test, no bar, never replacing NW1 / S1: FC-Fresh v3 test3 again, base and U, with every reply started by "Answer:"
(fcfresh_run.py --prefill). Run for each of the new models whose BASE gives a cut-off explanation on more than 5% of the changed dev questions: gpt-oss 0/158 no, Muse 1/158 no, Qwen3.8 24/158 yes,
Gemma 4 after its check. The registered form stays the primary test and the number in the main table; both forms are reported. About 1.5 GPU-hours per model.
* CPU end-to-end test of --prefill (Qwen2.5-1.5B, 1 dev context, 3 questions, both arms): runs, replies follow the started words. Without the option the code path is unchanged.
* Submitted 07:47 as job 76651 for Qwen3.8 (worktree wt_pfx at 38f78ab, after 76648).

### RESULTS, engineering check of Gemma-4-31B (job 76636, DEV only, 2026-12-19 08:18; 60 minutes on 2 GPUs)
* No crash. Parity in bf16 0.943 (sdpa), 0.940 (eager), below 0.95; with both in float32 **1.000, gap 0.0** at all 7,419 positions, so criterion 2 holds by S-A1 (bf16 rounding). Base on unchanged 42/42. **Gate passed.**
* FC dev, 158 changed facts: base **1.000**, U **1.000**; unchanged 1.000 in both. No outdated answer exists, so RII cannot gain here.
* PI dev, standard form: base 0.565 / 0.478, U 0.630 / 0.435; started reply: base 0.543 / 0.478, U 0.630 / 0.478. Wrong answers are mostly one of the last updates (18 to 23 of 24). HotpotQA dev (20): 0.50 / 0.55.
* **NW-A1 applied:** base's missing rate in the standard form is 0.0: the STANDARD form is the primary test NW2 for Gemma 4. **NW-A2 applied:** 0 of 158 cut-off explanations, so its started reply on FC-Fresh is not run.
* **Stated before any test data:** NW1 and the FC-Para test of Gemma 4 can hardly pass if the test contexts are as easy for base as the dev contexts; NW2 is open and small at best.
* **Reading of the three checks (dev, hypothesis only).** The newest models repair revised facts by themselves far more often than the ten models of the paper, and their PI errors are near misses of the last updates, not
  early values. If the mechanism probe (seeds 800-807, queued) shows that their retrieval heads already prefer the latest value in the base model, then these models have learned what RII adds from outside. If it shows
  stale attention as in the older models, this reading is wrong. Either way it is reported. The registered rule for K can also answer 0 (RII off), so the sweep shows whether the rule recognises such models in advance.

### RESULTS NW, part 1: Qwen3.8-27B on FC-Fresh test3 (job 76637, FC part done 2026-12-19 08:51; read while the job went on)
* 711 changed facts: base 0.911, U 0.890; outdated 0.030 -> 0.044; 43 / 48 cut-off explanations; among direct answers 0.970 / 0.955. NW1 will be computed with its interval when the job ends; it cannot pass.

### RESULTS NW, part 2: Qwen3.8-27B, main run complete (job 76637, 11:24)
scripts/newfam_row.py, paired percentile bootstrap, B = 10,000. base -> U, difference [95% interval]:
* **NW1 changed facts: 0.911 -> 0.890, -0.021 [-0.041, 0.000]: FAIL** (2 contexts better, 6 worse). Unchanged 0.974 -> 0.974, re-mentioned 1.000 -> 1.000.
* **NW2 PI-LLM, standard form: 0.426 -> 0.326, -0.100 [-0.239, +0.074]: FAIL.** Started reply: 0.433 -> 0.311, -0.122 [-0.228, -0.015]: RII lowers accuracy here.
* **NW3 HotpotQA EM: 0.662 -> 0.660, -0.002 [-0.013, +0.009]: PASS.** F1 -0.005 [-0.013, +0.003].
So RII does not help this model and probably costs a little on updated facts. Reported as it is.

## DX (dev, diagnosis): why does RII not help the newest models? — fixed 2026-12-19 09:43, BEFORE any DX data of the three models
Motivation: the checks and the Qwen3.8 test. First look on Qwen3.5-4B (CPU, 12 keys, 3 probes): the 16 heads put 0.21 to 0.57 of their attention on outdated values; U moves it to 0.00 to 0.02 and raises the latest value
from 0.04-0.40 to 0.20-0.54, but the most likely answer does not change. So the hypothesis written after the checks ("these models have learned what RII adds") is NOT supported here: the heads do look at outdated values, but
they do not decide the answer alone. On short streams (6 keys, 6 updates, 4 probes) an oracle that hides outdated values from ALL heads raises the margin of the latest value by 9 to 12 nats in every probe; in the 16 heads it does not.
Same picture as Llama and Mistral (RESULTS Q), where inhibition in all heads worked for Llama but cost unchanged facts (P29-C).
**Data:** PI-LLM dev seeds 0, 1, 2, the first 8 keys each, 24 updates (24 probes per model). Models: Qwen3.8-27B, Muse-Glimmer-30B, Gemma-4-31B. Script: scripts/dev_profile.py.
**Arms:** base; trace of the 16 heads as in U, inhibition in the 16 heads (= U), in the 64 heads of highest retrieval score, in all heads with beta 80 and 20; oracle trace in the 16 heads and in all heads; oracle at the
question in all heads. Also stored: the attention of every head on outdated and latest values.
**Rule DX1 (fixed now).** A label-free arm other than U is a candidate for a model if its share of probes with the latest value on top exceeds base by at least 0.10 AND exceeds U. At most one candidate per model, the one with the highest
share (ties: the higher mean margin, then fewer heads). A candidate then goes to a dev test of whole answers (PI dev seeds 60-64, never generated; FC dev contexts 0, 1; FC-synth sdev for unchanged and re-mentioned facts;
HotpotQA dev) and only then, preregistered, to fresh test data. If no arm qualifies, the limitation stands and is reported. If the all-heads oracle does not help either, attention is not where the error sits.
The registered tests (NW, S, PF, X2) go on unchanged and are reported whatever comes out of this. Cost: about 4 GPU-hours.
**Amendment, 12:39, before any DX data (job 76652 still pending).** Seen so far: the Qwen3.8 test results above and 96 of 128 probes of its mechanism run (seeds 800-805, PI-LLM). In those, U lowers the attention of the 16 heads on
the LATEST value to less than half of base in 62% of the probes (gpt-oss 43%; the six models where RII works: 0 to 0.8%), while the oracle trace raises it (0.051 -> 0.138). In the test answers of Qwen3.8 the latest value falls
(0.43 -> 0.33) and values from the middle of the stream rise (0.17 -> 0.27).
First idea, checked on CPU with scripts/trace_origin.py (dev seed 0, 46 keys, 24 updates): the trace marks the latest value by mistake. NOT supported on Qwen3.5-4B (mean trace 0.002, 0 of 46 above 0.05) nor on Qwen2.5-1.5B (0.001, 0 of 46).
So the diagnosis now also stores where the 16 heads look in every arm (12 highest positions, question, introduction) and has two more label-free arms: UR (as U, but only the rows of the question and answer are inhibited) and
US (only the rows of the study phase). Both are label-free and count as candidates under rule DX1; the rule itself is unchanged.

**RESULTS mechanism of Qwen3.8 (Q_q38.json, 128 probes, job 76637).** Latest value on top: base 0.312, U 0.266 (-0.047 [-0.148, +0.047]), oracle trace in the 16 heads 0.297, oracle in all heads 0.719 (+0.406 [+0.336, +0.484]).
Attention of the 16 heads on the latest value: 0.051 -> 0.030 with U, 0.136 with the oracle trace; halved by U in 60% of the probes.

**Correction, 12:50: the first DX probe of the real Qwen3.8 (seed 0, "fruit")** shows trace 0.49 on the latest value (39 nats at beta 80), unlike the small sibling. The check on Qwen3.5-4B above therefore does not carry over to Qwen3.8.
In the same probe the heads read the ";" that ends long outdated values; it carries no trace (it lies more than D = 4 tokens after the key).
**Hypothesis TO (descriptive, dev seeds 0-2):** the gate measures the information of a cue by the model's own surprisal on the user turn; in the newest, heavily tuned models this may be badly calibrated, so template tokens count as
informative cues and the latest value is marked. Job: scripts/trace_origin.py on Qwen3.8, Muse, Gemma 4, gpt-oss and, as reference, Qwen3-8B: origin of the trace, surprisal of key / colon / value / separator tokens, and the marks
under three sources of cue information (model surprisal; -log frequency of the token in the context; the smaller of both) and windows D = 4 and 8. Nothing is chosen from this alone; a repair needs a dev test of whole answers and a
preregistered test on fresh data. About 1 to 2 GPU-hours.

### RESULTS DX, Qwen3.8-27B (DX_q38.json, 23 unambiguous probes), logged 13:17
| arm | latest value on top | margin (nats) | 16 heads: outdated / latest |
|---|---|---|---|
| base | 0.435 | -2.16 | 0.388 / 0.056 |
| U (16 heads) | 0.304 | -2.64 | 0.049 / 0.016 |
| UR, answer rows only | 0.261 | -2.73 | 0.050 / 0.017 |
| US, study rows only | 0.391 | -2.00 | 0.385 / 0.057 |
| 64 heads | 0.348 | -1.60 | 0.049 / 0.016 |
| all heads, beta 80 / 20 | 0.000 / 0.174 | -5.25 / -2.46 | |
| oracle trace, 16 heads | 0.304 | -1.94 | 0.000 / 0.134 |
| **oracle trace, all heads** | **0.826** | **+2.32** | 0.000 / 0.216 |
| oracle at the question, all heads | 0.783 | +1.54 | 0.000 / 0.160 |

**Rule DX1: no label-free arm qualifies for Qwen3.8.** The trace is not selective in this model: the latest value carries trace in every probe looked at (mean about 0.3, i.e. 25 nats at beta 80), so inhibition in more heads removes the answer too.
With a correct trace, inhibition in all heads works well. So this model needs a selective trace AND more heads; neither alone helps.
**Prepared before the TO data:** gate parts cx (cue information = rarity of the token in the text read so far, log((t+1)/count), causal, no model needed) and cn (the smaller of that and the model's surprisal), in both code paths; 42 tests pass.
A CPU screen on Qwen2.5-1.5B (not a model of the paper; HotpotQA dev n = 150, PI dev seeds 60-62, FC dev contexts 0, 1) is running for base, U, U+cx, U+cn.

## DX2 (dev): one repair for all models? Fixed 13:30, before any data of it and before the TO data
**Data:** PI-LLM dev seeds 3, 4, 5 (never generated before for the new four; Qwen3-8B, the reference, ran seeds 3 and 4 in a thinking-mode dev run, P27), first 8 keys, 24 updates. Models: Qwen3.8-27B, Muse, Gemma 4, gpt-oss (the "new four") and Qwen3-8B as reference, where RII already works.
**Arms:** base; U; gates cx and cn (ci30d4 otherwise unchanged, beta 80) with inhibition in the 16 heads, the 64 highest-scoring heads, or all heads; oracle trace in all heads as a ceiling. Six label-free candidates.
**Rule DX2:** one configuration for all models. Among the six candidates, take those whose share of probes with the latest value on top is not more than 0.05 below U on Qwen3-8B and not below base on any of the new four; of these the one
with the highest mean share over the new four (ties: higher mean margin, then fewer heads). It is a candidate only if that mean exceeds base's mean by at least 0.10 and exceeds U's. Otherwise the repair fails and the limitation stands.
**Next step for a candidate:** dev test of whole answers with fixed bars (written down before that run): PI dev seeds 60-64, FC dev contexts 0 and 1, unchanged and re-mentioned facts, HotpotQA dev. Then a preregistration and fresh test data.
A configuration chosen this way is a new method version. It never replaces the registered results of U; those stay reported for every model.

**Revision of DX2, 13:44, before any DX2 or TO data (job 76718 cancelled while pending, resubmitted).** Reason: scripts/mark_stats.py on Qwen2.5-1.5B (CPU, dev data; share of tokens with at least 1 nat of inhibition):
| | model (record) | cx | cn | ng | nm |
|---|---|---|---|---|---|
| FC overridden objects (should be marked) | 0.916 | 1.000 | 0.916 | 0.968 | 0.874 |
| FC latest objects (should not) | 0.453 | 0.916 | 0.442 | 0.737 | 0.379 |
| FC tokens of other facts (should not) | 0.404 | 0.774 | 0.397 | 0.726 | 0.338 |
| PI outdated / latest values | 0.983 / 0.022 | 1.000 / 0.065 | 0.983 / 0.022 | 1.000 / 0.022 | 0.979 / 0.022 |
| HotpotQA tokens (should not) | 0.214 | 0.624 | 0.209 | 0.569 | 0.188 |

Rarity alone (cx) sums up repeated phrases ("is a citizen of") and marks most of an ordinary text; a selection on PI-LLM alone would not have seen this. New: ng = -log p of an n-gram model learned online from the text itself (how
predictable a token is from the text so far), nm = the smaller of ng and the model's surprisal: a token is an informative cue only if neither the model nor the text predicts it. Both tested against brute force, causal, exact in both paths.
The PI and HotpotQA parts of the CPU screen were stopped or are uninformative (Qwen2.5-1.5B answers "not specified" for every key under every RII arm).
**Arms now:** base; U with 16 / 64 / all heads; nm with 16 / 64 / all heads; cn with all heads; oracle trace in all heads. **Rule DX2 as above, with one more condition:** a gate qualifies only if, averaged over the five models, it marks no
more of the FC latest objects and no more of the HotpotQA tokens than the gate of record (mark_stats, FC dev context 0, 20 HotpotQA dev items). The job runs mark_stats first for every model. About 5 GPU-hours.

### RESULTS DX, Muse-Glimmer-30B (DX_muse30.json, 23 unambiguous probes), logged 13:57, before any DX2 data
| arm | latest value on top | margin (nats) | 16 heads: outdated / latest |
|---|---|---|---|
| base | 0.130 | -3.83 | 0.315 / 0.018 |
| U (16 heads) | 0.217 | -3.29 | 0.076 / 0.085 |
| UR / US | 0.261 / 0.087 | -2.82 / -3.74 | |
| **64 heads** | **0.522** | -0.01 | 0.071 / 0.097 |
| all heads, beta 80 / 20 | 0.435 / 0.174 | +1.53 / -1.16 | |
| oracle trace, 16 / all heads | 0.304 / 0.826 | -3.50 / +5.52 | |
| oracle at the question, all heads | 0.826 | +2.74 | |

**Rule DX1: candidate for Muse = trace of the 16 heads, inhibition in the 64 highest-scoring heads** (0.522; base + 0.10 and U both exceeded). Here the trace is selective enough, and the number of heads is what is missing.
Its dev test of whole answers waits for DX2, which tests the same arm on new streams and asks for one configuration for all models. scripts/dx2_analyze.py applies rule DX2 and was committed before its data.

## DV (dev): whole answers for the candidate of rule DX2 — bars fixed 13:57, before any DX2 data
**Runs only if DX2 gives a candidate C.** Models: Qwen3.8-27B, Muse, Gemma 4, gpt-oss and Qwen3-8B. Arms: base and C (gpt-oss, Qwen3-8B: also U). Dev data only: PI-LLM seeds 60-64 (gpt-oss: started reply, as its primary test), FC-Fresh v1 dev
contexts 0, 1 (158 changed, 42 unchanged, 6 re-mentioned), FC-synth sdev contexts 0, 1 (120 changed, 80 unchanged, 80 re-mentioned), HotpotQA dev, 120 items, seed 3. About 6 GPU-hours. Job file: dv.sbatch.
**All bars must hold (point estimates, C - base unless stated):**
* DV1 PI-LLM: mean gain over the new four >= +0.10, and no model below -0.05.
* DV2 changed facts (FC-Fresh dev and FC-synth pooled): mean over the new four >= -0.01, no model below -0.05.
* DV3 unchanged and re-mentioned facts (both sets pooled): mean change over the five models >= -0.02, no model below -0.05.
* DV4 HotpotQA EM pooled over the five models (600 items) >= -0.02.
* DV5 Qwen3-8B against U: PI-LLM not below U by more than 0.05, changed facts not below U by more than 0.03.
If a bar fails, there is no second candidate from this round: the repair is reported as not working and the limitation stands. If all hold: preregistration of C on fresh data. Fresh for the new four: FC-Fresh v2 test2 (never run on them),
PI-LLM seeds 600-609, new HotpotQA validation items; for the models of the paper, where v2 was used before, new contexts have to be built.

### RESULTS DX, Gemma-4-31B (DX_gm4.json, 23 unambiguous probes), logged 14:52
Latest value on top (margin): base 0.609 (+0.90); U 0.652 (+2.27); UR 0.522; US 0.652; 64 heads 0.478 (+2.60); all heads 0.043 (beta 80), 0.348 (beta 20); oracle trace in 16 heads 0.739 (+5.01), in all heads **0.957** (+11.58); oracle at the
question 0.870. **Rule DX1: no candidate for Gemma 4.** U lowers the attention on the latest value (0.056 -> 0.020), as in Qwen3.8; the oracle trace raises it (0.119).

### RESULTS TO, first model: Qwen3.8-27B (TO_q38.json, seed 0; job 76699 goes on)
Surprisal on the user turn (median nats; share >= 3): key 28.5 (0.86), **colon 5.8 (0.93)**, value 10.5 (0.81), **separator 11.3 (1.00)**. On Qwen2.5-1.5B the colon has 0.0005 nats, the separator 0.05 (small stream).
So the template tokens alone pass the 3-nat gate in Qwen3.8, and every ":" retrieves every value. Share of keys whose latest value is marked (trace > 0.05): gate of record **0.935**, cue information from rarity or min(model, rarity) **0.022**;
outdated values marked: 0.999 / 0.978. **The hypothesis is confirmed for this model:** the selectivity of the trace rests on calibrated surprisal, which this model does not have on user text.

**Second revision of DX2, 14:52, before any DX2 or MS data (job 76720 cancelled while pending, resubmitted):** nm in the 16 heads is dropped (the DX oracle shows that 16 heads are not enough for the new models), cn in 64 heads is added. Reason: on Qwen3.5-4B
with only 12 keys (CPU, 7 probes) nm misses outdated values, because with few keys a key carries less than 3 nats in the text (log 12 = 2.5). Rule and safety condition unchanged.

### RESULTS TO, all five models (TO_*.json, dev seeds 0-2, 46 keys, 24 updates; job 76699), logged 14:57
Median surprisal in nats (mean of the three streams) and share of keys whose latest / outdated values carry trace > 0.05:
| model | colon | separator | key | latest marked, gate of record | outdated marked | latest marked, min(model, rarity) | outdated marked |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 0.0000 | 0.0005 | 3.9 | 0.014 | 0.959 | 0.014 | 0.959 |
| Muse-Glimmer-30B | 0.0000 | 0.0017 | 3.7 | 0.029 | 0.927 | 0.029 | 0.927 |
| gpt-oss-20b | 2.1229 | 2.5547 | 11.3 | 0.217 | 0.999 | 0.043 | 0.988 |
| Gemma-4-31B | 0.0000 | 16.7539 | 16.1 | 0.877 | 0.997 | 0.036 | 0.937 |
| Qwen3.8-27B | 4.6385 | 11.2917 | 28.9 | 0.942 | 1.000 | 0.014 | 0.982 |

**Reading (dev, descriptive):** in the two models with calibrated surprisal on template tokens (Qwen3-8B, Muse) the trace is selective and the text check changes almost nothing. In Gemma 4 and Qwen3.8 the separator (and in Qwen3.8 the colon)
costs many nats although it is fully predictable, the gate opens on it, and about nine of ten latest values are marked; gpt-oss lies in between. The text check removes most of these marks and keeps most of the outdated ones.
This separates two needs of the new models: a selective trace (Qwen3.8, Gemma 4, partly gpt-oss) and more heads (all, by the oracles of DX and Q). Whether both together improve the answer is what DX2 tests.

### RESULTS DX2, first model: Qwen3.8-27B (DX2_q38.json, 23 unambiguous probes, new dev seeds 3-5), logged 15:31 while the job goes on
Latest value on top (margin in nats): base 0.348 (-1.35); gate of record: 16 heads 0.174 (-2.43), 64 heads 0.304 (-1.52), all heads 0.043 (-3.95); nm: 64 heads 0.522 (-0.24), all heads 0.696 (+4.51); cn: 64 heads 0.435 (-0.14),
**all heads 0.826 (+5.09)**; oracle trace in all heads 0.826 (+3.13). Marks (share >= 1 nat; record / cn / nm): FC latest objects 0.905 / 0.895 / 0.674, HotpotQA tokens 0.587 / 0.574 / 0.507, PI latest values 1.000 / 0.087 / 0.065.
The choice follows rule DX2 over all five models, not this model. On FC-Fresh and HotpotQA the marks stay broad in Qwen3.8 under every gate, so the costs of inhibition in all heads must be measured on whole answers (stage DV).

**Plan if one setting does not fit all models, written 15:34** (known so far: DX2 of Qwen3.8 only; Muse's marks; no whole answers). The text check and the number of inhibited heads are separate questions. If the DX2 winner fails DV, its
configuration is reported as failed and not re-tuned. The only follow-up allowed then is the selection rule that the paper already has (scripts/k_select.py, conformal risk control on the calibration set, K = 0 included), applied to the number
of INHIBITED heads (16, 64, all) with the text check in every arm: the number is chosen per model on calibration data under the same risk bound, with no new parameter. It needs its own preregistration and calibration runs, and the authors'
approval if it costs more than 6 GPU-hours. No other variant of gate, strength, window or head set will be tried on the basis of DV.

### RESULTS DX2, second model: Muse-Glimmer-30B (DX2_muse30.json, 23 unambiguous probes), logged 16:22
Latest value on top (margin): base 0.217 (-1.17); record: 16 heads 0.348 (-1.54), 64 heads 0.739 (+1.27), all heads 0.391 (+1.47); nm: 64 heads 0.739 (+1.15), all 0.391 (+1.48); cn: **64 heads 0.783 (+1.23)**, all 0.391 (+1.29);
oracle trace in all heads 0.870 (+6.60). The gain of 64 heads found in DX (0.522 against 0.130) repeats on new streams. The text check changes nothing here, as predicted from TO. Muse does best with 64 heads, Qwen3.8 with all heads
(384 in total, since only every fourth layer has attention; Muse has 1,664).

### RESULTS DX2, third model: Gemma-4-31B (DX2_gm4.json, 23 unambiguous probes), logged 17:17
Latest value on top (margin): base 0.391 (-2.71); record: 16 heads 0.478 (-1.54), 64 heads 0.478 (-0.51), all heads 0.000 (-9.65); nm: **64 heads 0.696 (+6.31)**, all 0.696 (+6.16); cn: 64 heads 0.696 (+6.46), all 0.478 (+5.96);
oracle trace in all heads 0.913 (+10.40). PI latest values marked (>= 1 nat): record 0.978, cn and nm 0.087. The text check turns inhibition in many heads from harmful (0.000) to helpful.

### RESULTS DX2, all five models, and the choice (job 76748; scripts/dx2_analyze.py as committed before the data), logged 18:18
Share of probes with the latest value on top / margin in nats (23 unambiguous probes per model, dev seeds 3-5):
| arm | Qwen3.8 | Muse | Gemma 4 | gpt-oss | Qwen3-8B (reference) | mean of the new four |
|---|---|---|---|---|---|---|
| base | 0.348 / -1.35 | 0.217 / -1.17 | 0.391 / -2.71 | 0.174 / -3.68 | 0.000 / -12.42 | 0.283 |
| U, 16 heads (record) | 0.174 / -2.43 | 0.348 / -1.54 | 0.478 / -1.54 | 0.217 / -4.20 | 0.043 / -10.52 | 0.304 |
| record gate, 64 heads | 0.304 / -1.52 | 0.739 / +1.27 | 0.478 / -0.51 | 0.261 / -4.05 | 0.174 / -4.54 | 0.446 |
| record gate, all heads | 0.043 / -3.95 | 0.391 / +1.47 | 0.000 / -9.65 | 0.130 / -2.71 | 0.304 / +0.28 | 0.141 |
| nm, 64 heads | 0.522 / -0.24 | 0.739 / +1.15 | 0.696 / +6.31 | 0.435 / +0.67 | 0.217 / -4.55 | 0.598 |
| **nm, all heads** | 0.696 / +4.51 | 0.391 / +1.48 | 0.696 / +6.16 | 0.652 / +5.01 | 0.261 / +0.35 | **0.609** |
| cn, 64 heads | 0.435 / -0.14 | 0.783 / +1.23 | 0.696 / +6.46 | 0.478 / +0.83 | 0.217 / -4.57 | 0.598 |
| cn, all heads | 0.826 / +5.09 | 0.391 / +1.29 | 0.478 / +5.96 | 0.652 / +4.71 | 0.174 / +0.84 | 0.587 |
| oracle trace, all heads | 0.826 | 0.870 | 0.913 | 0.783 | 0.913 | 0.848 |

Marks, mean of the five models (record / cn / nm): PI latest values 0.591 / 0.074 / 0.057; FC latest objects 0.718 / 0.709 / 0.577; HotpotQA tokens 0.450 / 0.440 / 0.399; PI outdated values 0.990 / 0.989 / 0.989. Both checks pass the safety condition.
**Rule DX2 chooses C = g:ci30d4+nm+frz+csk4:80:all:q** (text check nm, inhibition in all heads): safe, not below U - 0.05 on Qwen3-8B, not below base on any new model, +0.326 over base and +0.305 over U on average.
The lead over the 64-head versions is about one probe in 92; the four versions with a text check are practically tied. The rule decides, not this remark: C alone goes to stage DV. Its main risk is the cost of inhibition in all heads.

### RESULTS DV: the repair C FAILS (Qwen3.8-27B, jobs 76758-76760), logged 19:33
Qwen3.8, dev data, base -> C: PI-LLM 0.391 -> 0.535 (streams 60-64: 0.370 0.457 0.022 0.457 0.652 -> 0.891 0.891 0.022 0.870 0.000). Stream 62: both arms explain instead of answering; stream 64: C does (base answers).
**Facts, base -> C:** changed FC-Fresh 0.823 -> 0.620 (158), FC-synth 0.950 -> 0.683 (120); unchanged 1.000 -> 0.452 (42), 0.988 -> 0.550 (80); re-mentioned 1.000 -> 0.167 (6), 0.988 -> 0.662 (80).
Often the answer says that the fact is not in the pool: the trace also covers facts that were never updated (mark_stats: 0.71 of the tokens of other facts in this model, 0.35 in the calibrated Muse), and inhibition in all heads hides them everywhere.
**DV2 and DV3 fail** (no model below -0.05; here about -0.23 on changed and -0.45 on unchanged and re-mentioned facts), so the verdict is fixed whatever the other models give. The jobs were stopped at that point (HotpotQA of Qwen3.8 and the
other four models not run) to save about 8 GPU-hours. **C is reported as failed and is not re-tuned.**
**Lesson:** the probes of DX and DX2 (PI-LLM only) and the mean mark rate were not enough to see this; the safety condition compared marks with the gate of record, which acts in 16 heads only.

## PREREGISTRATION KD: the number of inhibited heads by conformal risk control — fixed 19:33, before any data of it
The follow-up announced before DV. Trace from the 16 heads, text check nm in every arm, beta 80. Sizes of the inhibited set: 16, 64, all heads; 0 = RII off. Rule and code unchanged (scripts/k_select.py; K-Cal, 60 synthetic contexts, 360 updated and
1,080 never-updated questions; harm = never-updated facts lost against base; alpha = 0.05; largest updated accuracy among the admissible sizes, ties to the smaller). The calibration set has not been run on Muse; gpt-oss ran it for the K sweep of X2
with the gate of record. Models now: Muse and gpt-oss (about 4 GPU-hours). Qwen3.8 and Gemma 4 only if the authors approve the extra time. Files KD_cal_*, KD_pick_*; job file kd.sbatch.
**What follows:** a size above 16 for a model goes to a preregistered test on fresh data (FC-Fresh v2 test2, PI-LLM seeds 600-609, new HotpotQA items), compared with base and with U. Size 16 or 0: no repair for that model, reported as such.
The result is reported for both models whatever it is.

## ROUND CS (dev): calibrated surprisal at its source — opened 19:40, rules fixed before any data of the models of the paper
**Departure from the plan, stated openly.** Before DV I wrote that no other variant of the gate would be tried on the basis of DV. This round does try one. Reasons: (1) the cause it addresses, miscalibrated surprisal on the user turn, was found in TO,
before DV; (2) the authors asked for the main failure to be repaired; (3) C treated the symptom (it vetoed predictable tokens) and left the bad surprisal in place. It is the second attempt at a repair, is reported as such, and C stays reported as failed.
**Idea.** Chat models are trained on their own turns, not on the user's, so their predictions of user text drift. The gate needs only "how predictable is this token given the text so far". So the same model reads the same study tokens once more outside the
user turn: `plain` = after the first token of the prompt only, as a document without roles; `asst` = in its own turn. Trace weights, heads, threshold (3 nats), window and beta stay as they are.
**First look (CPU, Qwen3.5-4B, 12 keys, 2 HotpotQA items):** mean nats per token user turn 3.08, plain 2.30, asst 2.05; HotpotQA tokens marked 0.383 / 0.251 / 0.243; PI outdated values marked 0.992 / 0.962 / 0.727, latest 0 for all.
**CS1 (marks only; scripts/mark_stats.py; Qwen3.8, Gemma 4, gpt-oss, Muse, Qwen3-8B; FC dev context 0, PI dev stream 3, 20 HotpotQA dev items; about 1.5 GPU-hours).**
* The source is chosen without any answers, by a proper score: the one of plain / asst with the lower mean surprisal over the five models (equal weight per text kind and model as the script averages them).
* It goes on only if, averaged over Qwen3.8, Gemma 4 and gpt-oss, it marks <= 0.50 of the FC tokens of other facts (record 0.817, Qwen3-8B 0.380) and >= 0.90 of the PI outdated values and <= 0.15 of the PI latest values. Otherwise this round ends.
  If the source alone misses the bar on latest values, its version with the text check (min with ng) is judged by the same bars; no other combination.
**CS2 (dev, whole answers), if CS1 passes:** the new gate with 16, 64 and all inhibited heads on facts AND PI-LLM together, on the same dev data as DV. Per model the size is chosen by the rule of KD on K-Cal, not on these data. Bars: those of DV, unchanged.
If they fail, there is no third attempt: the limitation is reported. If they hold: preregistration and fresh test data.

### RESULTS CS1 (CS1_*.json, job 76763, 0.6 GPU-hours), logged 20:06: PASSED
Mean surprisal of the study text (nats per token; Qwen3.8 / Gemma 4 / gpt-oss / Muse / Qwen3-8B, mean): user turn 7.02 8.87 7.75 1.82 2.19 (5.53); plain 2.83 8.55 5.41 1.69 2.16 (4.13); **own turn 1.91 2.76 6.72 1.76 2.09 (3.05)**.
The source is therefore `asst`. Share of tokens or values with at least 1 nat of inhibition:
| | Qwen3.8 | Gemma 4 | gpt-oss | Muse | Qwen3-8B | mean of the first three | bar |
|---|---|---|---|---|---|---|---|
| FC other facts: record / asst / asst+nm | .864 / .361 / .325 | .784 / .413 / .345 | .803 / .820 / .657 | .390 / .383 / .350 | .380 / .395 / .325 | .817 / .532 / **.442** | <= .50 |
| PI outdated values | 1.000 / .999 / .998 | 1.000 / .940 / .935 | 1.000 / 1.000 / 1.000 | .961 / .974 / .972 | .989 / .981 / .980 | 1.000 / .980 / **.978** | >= .90 |
| PI latest values | 1.000 / .457 / .065 | .978 / .109 / .087 | .870 / .913 / .043 | .043 / .043 / .043 | .065 / .065 / .043 | .949 / .493 / **.065** | <= .15 |
| HotpotQA tokens | .587 / .223 / .191 | .614 / .303 / .258 | .564 / .534 / .472 | .239 / .231 / .208 | .245 / .231 / .207 | .588 / .353 / .307 | |

The source alone misses the bars on latest values and other facts; with the text check all bars hold, as provided for in the rule. **Gate of this round: ci30d4+at+nm+frz+csk4.** Two of the three miscalibrated models are repaired at the source; gpt-oss
stays poorly calibrated in every reading and is helped by the text check only. The calibrated models change little.

**Amendment to CS2, 20:06, before any of its data.** (1) The size rule: the widest inhibited set (16, 64, all) whose conformal harm bound is <= 0.05 on K-Cal (Khat), where harm counts ALL calibration questions that base answers correctly and the arm does
not, updated ones included (k_select.py --widest). Reason: the rule of the paper maximises accuracy on updated calibration facts with ties to the smaller size; strong new models can be at the ceiling there, and the rule would turn RII off
although wider inhibition is harmless. (2) Order: Qwen3.8 first (about 4.5 GPU-hours), because the last repair broke there. If it misses a "no model below" bar, the round ends without running the other models. (3) KD (gate nm, jobs 76761 and 76762)
is cancelled: Muse had its base rows and 2 of 60 contexts with RII in 16 heads (corrected; first written as "no RII row"; those rows were not looked at before this amendment); CS2 asks the same question with the repaired gate.

## FREEZE: one method, one final run — written 20:35, 2026-12-19, before any RII answer of CS2 on PI-LLM, FC or HotpotQA (seen: K-Cal of Qwen3.8 in 16 heads, 15 of 60 contexts, 2 of 360 answers lost)
The authors asked for one rigorous method and an end to repeated re-runs. From here:
1. **The method is fixed.** RII = trace from the 16 retrieval heads; a retrieval counts when its cue carries >= 3 nats; a token's information is the smaller of the model's own-turn surprisal and the n-gram surprisal of the text; inhibition (beta 80) in the
   widest head set whose conformal harm bound on K-Cal is <= 0.05, or off. One rule for every model, nothing chosen by hand per model. No further change of gate, threshold, window, strength, sizes or bars, whatever CS2 gives.
2. **CS2 decides between two outcomes, once.** (a) All bars hold: this version is THE method of the paper. (b) A bar fails: the method of record (U) stays, with its measured scope, and the newest models are reported as its limitation. No third attempt.
3. **In case (a) there is exactly one more run,** preregistered before it starts: the main table only (FC-Fresh, PI-LLM, HotpotQA) on every model of the paper. Greedy base answers on the same items are deterministic and are reused, so only the new
   arm is computed; the four new models get fresh items for both arms. In case (b) no further model runs are needed except what the limitation itself requires.
4. **Paused now (held, not cancelled):** 76638-76641, 76644-76648, 76651, the registered runs of the old gate on Gemma 4, Muse and Qwen3.8. Reason: compute; in case (a) they would have to be repeated. Seen of them: base rows of FC-Fresh test3 for Gemma 4,
   contexts run in 4 minutes; no RII row. If they are dropped in the end, that is reported as a deviation from PREREG NW, S, PF and X2. The complete Qwen3.8 run of the old gate stays reported (a failure).
5. **CS2 costs less, same decisions:** a size stops as soon as its harm bound is exceeded (harms are >= 0, so it cannot recover; equal to the full rule in 60 of 60 simulated cases); a model is run only while no earlier model has broken a "no model
   below -0.05" bar (scripts/cs2_analyze.py --guard). Order: Qwen3.8, Gemma 4, Muse, then gpt-oss and Qwen3-8B side by side. User approved the four further models (about 15 GPU-hours at most).

## PREREGISTRATION AP: can one tell beforehand, without labels, on which models RII works? — fixed before any of its data (about 20:50, 2026-12-19)
Holds whichever way CS2 goes; no change of the method follows from it. **Already seen:** the marks of Qwen3.8, Gemma 4, gpt-oss, Muse and Qwen3-8B (CS1); the idea was formed on them, so they are not a test. Also known: the answers of all paper models
under the gate of record. **Not seen:** marks or own-turn surprisal of the other nine models (Qwen2.5-7B, 14B, 72B, Llama-3.1-8B, Llama-3.3-70B, Mistral-7B, Gemma-3-12B, 27B, Qwen3-30B-A3B). On all nine RII raises PI-LLM accuracy in the paper.
**Measure:** scripts/mark_stats.py with the settings of CS1 (FC dev context 0, PI dev stream 3, 20 HotpotQA dev items, 16 heads, gate of record for `model`). No answers are generated. Files CS1_TAG.json, job ap.sbatch, about 1.5 GPU-hours, after CS2.
* **AP1 (calibration):** mean surprisal of the study text on the user turn minus that on the model's own turn, averaged over texts as the script does, is <= 0.5 nats on each of the nine (seen: 0.06 to 0.10 on Muse and Qwen3-8B, 1.03 to 6.11 on the other three).
* **AP2 (selectivity):** the gate of record marks <= 0.15 of the latest PI values on each of the nine (seen: .043 and .065 against .870 to 1.000).
Each is reported as the number of the nine models that agree; it passes only with nine of nine. A model that disagrees is named. The AP1 number is the practical one: it needs two forward passes over the user's own text and no labels or keys.
**Limits fixed now:** one context and one stream per model, so no claim about the size of the gain, only about which side a model is on; the nine contain no model on which RII fails, so AP can refute the check but cannot estimate how often it misses a failure.

## PREREGISTRATION FR: the final run of the frozen method — fixed before its data and before the CS2 verdict (2026-12-19, about 21:00)
Seen at this point: CS2 K-Cal of Qwen3.8 in 16 heads, 36 of 60 contexts. No dev answer of CS2. **The run starts by itself, and only if every bar of CS2 holds** (fr.sbatch checks the verdict of cs2_analyze.py); otherwise nothing of it is run.
The authors approved all GPU time on 2026-12-19.
**Method:** as in FREEZE, one rule for all 14 models, Llama included (earlier it ran without the sink rule). Number of inhibited heads: 16, 64 or all by the harm bound on K-Cal, or off; for Qwen3.8, Gemma 4, Muse, gpt-oss and Qwen3-8B it is the choice of CS2.
**Data.** Ten models of the paper: the items of the main table (FC-Fresh v3 test3; their PI-LLM seeds; their 1,000 HotpotQA questions), new arm only, base answers of the paper reused. These items are not new for those models; the gate, the size rule and
every setting were fixed without looking at test answers of the new arm, and none exist. Four new models: items never run on them, base and new arm: FC-Fresh v2 test2 (14 contexts; 1,106 changed, 294 unchanged, 103 re-mentioned), PI-LLM seeds 600-609,
1,000 HotpotQA questions with seed 9, disjoint from all earlier ones. PI-LLM reply format: standard (gpt-oss: started reply, as its earlier primary test).
**Check of the reuse:** base is repeated on one FC-Fresh context and one PI stream per model. If fewer than 98% of the FC answers are the same, the base answers of that model are run again in full and replace the old ones for this comparison.
**Outcomes per model** (scripts/fr_analyze.py; 95% percentile bootstrap over contexts, streams, questions): FR1 changed facts, lower bound > 0. FR2 PI-LLM, lower bound > 0. FR3 unchanged and re-mentioned facts, lower bound > -0.05. FR4 HotpotQA exact match, lower
bound > -0.05. A model with RII off counts as no gain and no harm. All 14 models are reported in the main table whatever the result, with losses in their colour. Holm over the family as in the audit.
**Secondary:** difference to the method of record on the same items for the ten models.
**What follows.** The new arm is then the method of the main table. Controls, dose response, mechanism and the other benchmarks were measured with the first version of the gate and stay labelled as such; they are not repeated. If the new arm is clearly worse than
the method of record on the ten models (mean over models of the difference below -0.05 on changed facts or on PI-LLM), this is said in the paper, and the method of record stays the method for calibrated models, with the new gate reported as its extension to
models that are not calibrated. No other choice is made after seeing the data.
**Analysis code checked** on the old answers relabelled as the new arm: it returns the main table of the paper exactly, all ten rows.

### RESULTS CS2: FAILED (Qwen3.8, job 76764), logged 2026-12-19, 23:00
K-Cal chose 64 heads (bounds 0.0205, 0.0389, 0.3620 for 16, 64, 384 heads; accuracy on updated calibration facts 0.975 base, 0.961, 0.942, 0.772). Dev answers, base -> new method with 64 heads:
PI-LLM 0.391 -> 0.470 (+0.078; streams 60-64: 0.370 0.457 0.022 0.457 0.652 -> 0.391 0.500 0.478 0.587 0.391; most of the gain is stream 62, where base explains instead of answering); changed facts 0.878 -> 0.795 (**-0.083, bar -0.05: broken**); unchanged and
re-mentioned 0.990 -> 0.962 (-0.029); HotpotQA 0.833 -> 0.833. As fixed beforehand the other four models were not run (76765 to 76768 stopped by the guard).
**Outcome (b) of FREEZE: the method of record (U) stays the method of the paper. The new gate is reported as a failed repair; there is no third attempt.** Better than repair C on every measure except PI-LLM (changed -0.083 against about -0.23, unchanged -0.029 against about -0.45),
so the calibration of the gate and the harm bound do work, but not enough. K-Cal bounds lost answers on its own distribution; FC-Fresh is harder, and the loss there was larger.
**FR is not run:** 76770 to 76776 cancelled while pending; its condition is not met. The preregistration stays in this log.

## PREREGISTRATION AP3 and release of the held runs — fixed 23:05, 2026-12-19
**AP3, a forward test of the applicability check.** Rule: if the mean surprisal of the study text is more than 0.5 nats higher on the user turn than on the model's own turn, RII with the gate of record is not recommended for that model (threshold as fixed in AP1). From
CS1: Gemma 4 6.11 (not recommended), Muse 0.06 (recommended). Their PI-LLM test answers (seeds 500-509) do not exist yet. **Prediction:** S2 on Muse has its lower bound > 0; NW2 on Gemma 4 has its lower bound <= 0. Both must hold for AP3.
Seen before: dev only. Muse 0.283 -> 0.500 and Gemma 4 0.522 -> 0.533 on two streams (smoke), and the probes of DX in the same direction, so this is a confirmation on test data, not a blind prediction. Known and not counted: Qwen3.8 (gap 5.11, PI-LLM -0.100) and gpt-oss
(gap 1.03, started reply 0.098 -> 0.072) agree with the rule on PI-LLM. On changed facts gpt-oss gains (+0.094) although its gap is above the threshold, so the rule is about interference, and it is cautious rather than exact.
Also seen when this was written: the first lines of AP for Qwen2.5-7B (gap about 0.00). AP1 and AP2 stay as registered.
**Held runs.** U is the method of the paper, so its registered runs are needed after all and none of them repeats anything. Released, in this order after AP: 76638 (Gemma 4 main, mech), 76639 (Muse main, mech, StateBench), 76640 (Muse started reply), 76644 (Muse FC-Para),
76645 and 76646 (Qwen3.8 and Gemma 4: FC-Para, StateBench), 76641 (Muse head sweep). **Every registered primary test is run.**
**Dropped, a deviation:** 76647 and 76648 (head sweeps of Qwen3.8 and Gemma 4) and 76651 (second reply format of Qwen3.8, amendment NW-A2). All three are secondary, without bars. Reason: compute, and the sweep asks for the best size of a method that the main test or the check
already marks as unsuitable there. None has any data.

### RESULTS AP (job 76769, CS1_TAG.json), logged 2026-12-19, 23:27: AP1 PASSED 9 of 9, AP2 PASSED 9 of 9
Mean surprisal of the study text, nats per token, user turn minus own turn (bar 0.5): Qwen2.5-7B -0.01, 14B -0.01, 72B -0.02, Qwen3-30B-A3B -0.02, Mistral-7B -0.02, Llama-3.1-8B +0.09, Llama-3.3-70B +0.19, Gemma-3-12B +0.24, Gemma-3-27B +0.10.
Share of latest PI values marked by the gate (bar 0.15): .022, .043, .022, .043, .109, .043, .022, .065, .065. Outdated values marked: .965 to .991.
With the five seen before: Muse +0.06 / .043 and Qwen3-8B +0.10 / .065 on the same side; gpt-oss +1.03 / .870, Qwen3.8 +5.11 / 1.000, Gemma 4 +6.11 / .978 on the other. No model lies between 0.24 and 1.03, or between .109 and .870.
All models are scored with the gate of record incl. the sink rule; for the two Llama models the paper uses the version without it.
**Remarks, post hoc.** (1) The gap is an average over 22 texts, 20 of them HotpotQA. For gpt-oss it is positive because of HotpotQA (+1.25); on the PI stream its own turn is even less predictable (-2.01). So the gap catches it, but its cause there is not only the user turn.
(2) The plain user-turn surprisal separates the models as well: 1.61 to 2.46 nats on the eleven, 7.02 to 8.87 on the three. This was not registered.
(3) All nine are models where RII works, so this shows no false alarm; whether the check finds failures is tested by AP3 (Gemma 4, running) on one model only.

### RESULTS NW, Gemma-4-31B, parts FC-Fresh and PI-LLM (job 76638, HotpotQA and the probe still running), logged 2026-12-20, 02:25
* **NW1 changed facts: 1.000 -> 0.994, -0.006 [-0.010, -0.001]: FAIL.** Base answers all 711 questions correctly, so no gain is possible; RII loses 4. Unchanged 1.000 -> 1.000, re-mentioned 1.000 -> 1.000.
* **NW2 PI-LLM, standard form: 0.530 -> 0.593, +0.063 [-0.015, +0.146]: FAIL** (10 streams, 6 better, 4 worse). Started reply (secondary): running.
* **AP3, Gemma half: holds** (lower bound <= 0, as predicted). The estimate is positive, so this says "no reliable gain", not "harm". AP3 is decided with Muse.
* Figure draft: scripts/fig_check.py (gain on PI-LLM against the surprisal gap; marks of current and outdated values).

## PREREGISTRATION RM (dev): the frozen gate of CS2, measured on finished answers — fixed 2026-12-20, 03:38, before any of its data
**What was wrong with CS2 (found 2026-12-20 by reading its answers; post hoc).** Replies were cut at 16 tokens. On the FC-Fresh dev questions Qwen3.8 often explains first ("To determine the position ..., I need to find ..."), and a cut-off explanation counts as wrong:
25 of 158 changed questions in base, 42 of 158 with the new gate. All of those count as errors. Among finished replies the accuracy is 0.977 in base and 0.983 with the gate, outdated answers 3 and 2. On FC-synth there are only 1 and 2 cut-off replies and the loss is real (0.958 -> 0.907 of the
finished replies). In PI-LLM base explained instead of listing values on stream 62 and scored 0.022. Amendment NW-A2 (2026-12-19 07:30, before any test data) had foreseen this: a model whose base cuts off more than 5% of the changed dev questions gets every reply started by "Answer:". Qwen3.8 was on that
list (24/158), and the rule was not applied to CS2. The guard then stopped the other models, so the gate has no whole answers on Gemma 4 or gpt-oss.
**Departure, stated openly.** FREEZE said: no third attempt. CS2 stays reported as failed. RM changes nothing in the method (gate ci30d4+at+nm+frz+csk4, beta 80, sizes 16 / 64 / all by the harm bound on K-Cal); it repairs the measurement, on dev data that none of these models has seen. The authors asked for the
failure to be examined again. If RM fails, the gate is not measured a third time.
**Scope.** Only the models that the applicability check (gap > 0.5 nats, threshold fixed in AP1) marks as unsuitable for the gate of record: Qwen3.8, Gemma 4, gpt-oss. On all other models the method of record stays and nothing is run again. The rule of the paper would then be: check the gap; if it is above 0.5,
take the surprisal from the model's own turn and the text, and the number of inhibited heads from the calibration set.
**Data (new for these models):** FC-Fresh v1 dev contexts 2 to 5; FC-synth sdev contexts 2 and 3; PI-LLM dev seeds 65 to 74; HotpotQA dev, 120 items, seed 3 (Qwen3.8 has these: 0.833 -> 0.833). Arms: base and the new gate.
**Reply format, alike in both arms:** PI-LLM with the started reply for all three (as gpt-oss from the beginning). Facts: "Answer:" for Qwen3.8 only, by NW-A2 (Gemma 4 0/158, gpt-oss 0/158 stay in the official form).
**Number of heads.** Qwen3.8: 64, as chosen in CS2. The cut-off replies cannot have changed that choice: they only add harm, 64 was admissible with them, and for all 384 heads the harm stays above 0.05 even if every cut-off reply were counted as correct. Gemma 4, gpt-oss: K-Cal as in FR.
**Bars, per model (point estimates, new gate - base):** RM1 PI-LLM >= +0.10. RM2 changed facts (both sets pooled) >= -0.05. RM3 unchanged and re-mentioned facts >= -0.05. RM4 HotpotQA >= -0.05. These are the per-model bars of DV, with the PI-LLM bar now asked of each model; the bars of DV on means over models do not apply,
because each model is decided alone. A chosen size of 0 counts as a fail.
**What follows.** A model that meets all four goes to ONE test on fresh data (FC-Fresh v2 test2, PI-LLM seeds from 600, HotpotQA seed 9), preregistered separately, with intervals. A model that misses one keeps "not recommended". Claims rest on the fresh test only. Attempts so far on these models, all reported: U (failed),
C (failed), CS2 (failed).
**Order of the queue:** after 76638, before the remaining runs of Muse. scripts/rm_analyze.py, rm.sbatch.

### Check of cut-off replies in all main results (2026-12-20, 03:55, post hoc, no new data)
Cut-off = at least 10 words and wrong. FC-Fresh, changed facts, U - base, all questions against questions finished in both arms: Qwen2.5-14B +0.139 / +0.139, Llama-3.1-8B +0.311 / +0.311, Mistral +0.484 / +0.489, Qwen3-8B +0.165 / +0.164, Qwen3-30B-A3B +0.142 / +0.145, Gemma-3-12B +0.027 / +0.027,
Gemma-3-27B +0.110 / +0.110, Llama-3.3-70B +0.138 / +0.138, Qwen2.5-72B +0.069 / +0.069, gpt-oss +0.094 / +0.099. The main table does not depend on them.
**A flaw found on the way: the K-Cal run of Llama-3.1-8B is invalid.** In base 0.011 of the updated and 0.040 of the never-updated calibration questions are right, because the model repeats the fact list ("[Knowledge Pool] 1. ...") until the cut. The choice K = 16 for Llama in RESULTS K therefore means nothing. The
other K-Cal runs are sound (never-updated accuracy 0.850 to 0.998). FC-Fresh answers of Llama are sound (see above).

### PREREGISTRATION KL: K-Cal of Llama-3.1-8B with a started reply — fixed 2026-12-20, 03:55, before its data
As in PREREG K (same 60 contexts, K = 0, 1, 4, 8, 16, 32, 64, 128, rule of k_select.py, alpha 0.05 and 0.10), with every reply started by "Answer:" in all arms. It replaces the invalid choice whatever it gives; the paper states the K it picks. If never-updated base accuracy stays below 0.80, the calibration is called
unusable for Llama and the paper says that the rule could not be applied to it. 1 GPU. Files KL_cal_l8_*, KL_pick_l8; kl.sbatch.

### RESULTS NW, Gemma-4-31B, started reply (secondary), logged 03:55
PI-LLM 0.552 -> 0.613, +0.061 [+0.002, +0.117], 10 streams. The standard form, which is primary, gave +0.063 [-0.015, +0.146]; NW2 stays a fail. Both forms point to a small gain with U on Gemma 4, so "not recommended" there means little benefit, not harm.

## PREREGISTRATION RT: the one test on fresh data for a model that passes RM — fixed 2026-12-20, 03:55, before any RM data
**Runs for a model only if RM passes for it** (the job reads the verdict of rm_analyze.py). Arms: base and the gate of RM with the same number of heads. Reply formats as in RM.
**Data, never run on these models:** FC-Fresh v2 test2 (14 contexts; 1,106 changed, 294 unchanged, 103 re-mentioned); PI-LLM seeds 600 to 619 (20 streams, since 10 left an interval of about +-0.08 on Gemma 4); 1,000 HotpotQA questions, seed 9, disjoint from all earlier ones.
**Bars, 95% percentile bootstrap over contexts, streams, questions:** RT1 PI-LLM, lower bound > 0. RT2 changed facts, lower bound > -0.05. RT3 unchanged and re-mentioned facts, lower bound > -0.05. RT4 HotpotQA exact match, lower bound > -0.05. The extension is recommended for a model only if all four hold.
RT2 asks for no harm, not for a gain: base is at or near the ceiling on Gemma 4 and Qwen3.8 (1.000 and 0.977 of the finished replies). A gain there is claimed only if its lower bound is > 0.
**Secondary:** PI-LLM in the standard reply form, seeds 600 to 609 (not for gpt-oss, which ignores that form). Reported, no bar.
**Reported whatever comes out;** Holm over the family as in the audit. No further version of the gate for these models after this. scripts/rt_analyze.py, rt.sbatch.

### RESULTS NW, Gemma-4-31B, HotpotQA and probe: run complete (job 76638), logged 2026-12-20, 06:42
* **NW3 HotpotQA EM: 0.563 -> 0.561, -0.002 [-0.013, +0.009]: PASS.** F1 0.000 [-0.007, +0.008]; 14 questions won, 16 lost. Summary for Gemma 4 with U: NW1 fail (-0.006, base at 1.000), NW2 fail (+0.063, interval includes 0), NW3 pass.
* **Probe (Q_gm4.json, 123 unambiguous probes, 8 streams; 95% bootstrap over streams; descriptive, no bar).** Share with the latest value on top: base 0.545; U 0.610 (+0.065 [-0.025, +0.140]); oracle trace in the 16 heads 0.821 (+0.276 [+0.223, +0.339]);
  oracle at the question in the 16 heads 0.789 (+0.244 [+0.197, +0.296]); oracle in all heads 0.902 (+0.358 [+0.281, +0.444]).
  Same probe on Qwen3.8-27B: U -0.050 [-0.160, +0.050]; oracle trace, 16 heads -0.025 [-0.107, +0.059]; oracle in all heads +0.408 [+0.333, +0.487].
* Reading: the two models fail for different reasons. In Gemma 4 the 16 heads carry enough (perfect targeting there gives most of the gain), so the gate is the weak part. In Qwen3.8 even perfect targeting of the 16 heads changes nothing, while all heads do, so there the number of heads is the limit.
  The gate of RM changes both parts. This was read before any RM result and changes nothing in RM or RT.

### RESULTS RM, Qwen3.8-27B (job 76782), logged 2026-12-20, 07:46: FAIL
New gate with 64 heads, started replies, no reply cut off in either arm (436 changed, 258 unchanged and re-mentioned questions, 10 streams, 120 HotpotQA questions). base -> gate:
* **RM1 PI-LLM 0.402 -> 0.404, +0.002 (bar +0.10): MISSED.** Five streams up, five down; 95% bootstrap over streams [-0.111, +0.122] (descriptive).
* RM2 changed 0.998 -> 0.991, -0.007: met. RM3 unchanged and re-mentioned 0.992 -> 0.984, -0.008: met. RM4 HotpotQA 0.833 -> 0.833: met.
* With every reply finished, the loss on changed facts seen in CS2 (-0.083) is gone (-0.007; new contexts and the reply starter both differ from CS2). The gain on PI-LLM in CS2 (+0.078, 5 streams, most of it from stream 62) is also gone on 10 new streams. The gate is harmless on this model and does not help it.
* Consequences, as fixed before the data: no RT for Qwen3.8 (job 76786 stops by itself), the gate is not measured again on it, and the paper keeps "not recommended" for Qwen3.8 with one short sentence in the limitations. Attempts on this model, all reported: U, C, CS2, RM.

### RESULTS RM, Gemma-4-31B (job 76783), logged 2026-12-20, 11:14: FAIL (HotpotQA)
K-Cal chose 64 heads (harm bound 0.0205; all 1,920 heads stopped early, bound exceeded). base -> gate:
* **RM1 PI-LLM 0.528 -> 0.837, +0.309 (bar +0.10): met.** All ten streams better; 95% bootstrap over streams [+0.259, +0.352] (descriptive). Development data, not a claim.
* RM2 changed 1.000 -> 0.979, -0.021: met. RM3 unchanged and re-mentioned 1.000 -> 0.981, -0.019: met.
* **RM4 HotpotQA EM 0.717 -> 0.650, -0.067 (bar -0.05): MISSED.** 0 questions won, 8 lost; [-0.117, -0.025]. F1 -0.041 [-0.079, -0.009].
* Reading of the 8 lost answers (post hoc, does not change the verdict): four name the right thing in a longer or shorter form ('The word fish.', 'German nationality', 'The song "Easy"', 'F-111 Aardvark'), one gives the person's real name instead of the stage name ('Michael Williams'),
  three are wrong ('Beau Bridges', 'the Parkville campus', and a refusal). So the exact-match loss overstates the loss of content, but there is a loss: no question was won, and F1 also falls.
* Consequences, as fixed before the data: no RT for Gemma 4 (job 76787 stops by itself), and the verdict "not recommended" stays. The bar is not moved and the answers are not rescored.
* What it shows: in Gemma 4 the failure of the gate of record on PI-LLM comes from the gate, as the probe suggested. With marks on the right values the interference is largely removed, at a cost on ordinary questions.

### RESULTS RM, gpt-oss-20b (job 76784), logged 2026-12-20, 11:20: FAIL (calibration switches RII off)
K-Cal with the new gate stopped in the smallest size (16 heads) after 21 of 60 contexts because the harm bound was exceeded: never-updated facts 0.844 -> 0.741 (378 questions), changed facts 0.563 -> 0.667 (126). Chosen number of heads 0, which counts as a fail. No dev test, no RT (job 76788 stops by itself).
Check of the answers, so that no scoring fault hides here: base answers 0.850 of all never-updated questions correctly, replies are short and complete, and the broken answers name the value of another person (Nantes -> Seville), with one N/A. The harm is real.
**RM is complete: 0 of 3 models pass.** Qwen3.8: no harm, no gain. Gemma 4: large gain on PI-LLM (+0.309, dev), HotpotQA over the limit. gpt-oss: harm on unchanged facts. By the rule of this registration all three keep "not recommended", which is what the label-free check said before. The method of the paper stays U; no extension is claimed.

### RESULTS KL, Llama-3.1-8B calibration with a started reply (job 76785), logged 2026-12-20, 12:08
The run is valid: base answers 0.974 of the 1,080 never-updated questions correctly (floor 0.80; 0.040 in the invalid run), changed 0.286. Harm and bound by K: 1 0.000 / 0.016, 4 0.016 / 0.032, 8 0.038 / 0.057, 16 0.082 / 0.104, 32 0.106 / 0.135, 64 0.210 / 0.228, 128 0.172 / 0.236.
Changed facts on the calibration set: base 0.286; K = 1 to 8: 0.275, 0.283, 0.242; 16: 0.361; 64: 0.767. **The rule picks K = 0 (RII off) at both limits:** the sizes it allows (up to 4 at 5%, up to 8 at 10%) gain nothing over base, and 16 heads miss the 10% limit by 0.004.
This replaces K = 16 in RESULTS K. On FC-Fresh, where 16 heads gain 0.311 on changed facts, following the rule would give that gain up. Appendix text corrected (five of six models -> all six below 16 heads at 5%). The number 16 was fixed before any of this and stays.

### RESULTS S, Muse-Glimmer-30B, FC-Fresh and PI-LLM (job 76639; HotpotQA, probe and StateBench still running), logged 2026-12-20, 13:37
Paired bootstrap, B = 10,000 (contexts / streams). base -> U:
* **S1 changed facts: 0.661 -> 0.662, +0.001 [-0.034, +0.042]: FAIL.** Unchanged 0.995 -> 0.989 (-0.005 [-0.021, +0.011]); re-mentioned 0.979 -> 0.979. 4 of 9 contexts better, 5 worse.
* **S2 PI-LLM (standard form, strict scorer): 0.400 -> 0.515, +0.115 [-0.052, +0.246]: FAIL.** 7 streams better, 2 worse, 1 equal.
  Read for faults: all replies are in the requested sentence form, nothing cut off. In stream 501 U answers every key with an outdated value (0.500 -> 0.000); base does the same in stream 505 (0.000 in both arms). This all-or-nothing switch is
  the model's behaviour, not the scorer's; the interval reflects it. Without stream 501 the mean would be +0.183, but the stream stays in.
* Head placement checked against the concern stated in S: 13 of the 16 heads lie in full-attention layers (3 in sliding layer 5), so the short windows do not explain the null.
* **AP3: FAILS.** Its Gemma half held (NW2 lower bound <= 0), its Muse half did not (S2 lower bound -0.052, not > 0). The applicability check is therefore one-sided: in all three models above the threshold RII brings no reliable gain on PI-LLM,
  but a gap below the threshold does not guarantee one. The paper may only say the first.
* Reporting, as fixed in S and NW: Muse, gpt-oss, Qwen3.8 and Gemma 4 enter the main table whatever the result. (My plan of 11:20 today to put the flagged models in an appendix would have broken that rule; it is withdrawn.)

### Decisions after RM and S, 2026-12-20 13:59
* RT jobs 76786-76788 cancelled: RM passed for no model, so each would only have stopped itself. 76640 (Muse started reply) now waits for 76639 directly.
* No fresh-data run of the new gate on Gemma 4. It would be a second method; the authors asked to fix shortcomings without redesigning the method or re-running.
* The paper keeps U. The newest four are reported in the main table (S, NW). Their outcome is explained with data already in hand (probes Q: oracle in the same 16 heads, oracle in all heads), with no new runs:
  inhibiting outdated values helps every probed model when it is perfectly targeted (all heads: 9 of 9 so far, Muse pending), and U falls short either because the 16 heads do not carry the outdated value (Qwen3.8, Llama, Mistral) or because the label-free gate misses targets (Gemma 4, gpt-oss in part).

### CROSS (descriptive, post hoc): the probe explains the gain across nine models — scripts/q_cross.py, Q_cross.json, logged 2026-12-20 13:59
Gain in 'latest value is the top token' over base (95% bootstrap over the 8 streams), against the registered PI-LLM gain:
| model | PI-LLM gain | U | oracle, same 16 heads | oracle, all heads |
|---|---|---|---|---|
| Qwen2.5-7B | +0.715 | +0.250 [+0.213, +0.292] | +0.283 [+0.208, +0.345] | +0.667 [+0.562, +0.771] |
| Qwen2.5-14B | +0.666 | +0.467 [+0.395, +0.550] | +0.508 [+0.459, +0.559] | +0.892 [+0.853, +0.933] |
| Qwen3-8B | +0.545 | +0.142 [+0.076, +0.208] | +0.133 [+0.074, +0.198] | +0.742 [+0.680, +0.800] |
| Gemma-3-12B | +0.398 | +0.073 [-0.008, +0.146] | +0.195 [+0.171, +0.218] | +0.642 [+0.574, +0.702] |
| Llama-3.1-8B | +0.091 | +0.008 [+0.000, +0.025] | +0.000 | +0.283 [+0.252, +0.317] |
| Mistral-7B | +0.073 | +0.017 [+0.000, +0.042] | +0.009 [+0.000, +0.025] | +0.162 [+0.113, +0.213] |
| gpt-oss-20b | -0.026 (PF) | +0.017 [-0.025, +0.059] | +0.100 [+0.073, +0.134] | +0.492 [+0.381, +0.598] |
| Qwen3.8-27B | -0.100 | -0.050 [-0.161, +0.050] | -0.025 [-0.107, +0.059] | +0.408 [+0.333, +0.492] |
| Gemma-4-31B | +0.063 | +0.065 [-0.024, +0.140] | +0.276 [+0.223, +0.336] | +0.358 [+0.281, +0.444] |
Spearman with the PI-LLM gain: U 0.87 (n 9), oracle in the 16 heads 0.70, oracle in all heads 0.65.
Reading: (1) Hiding outdated values from attention moves the answer to the latest value in every model, the newest included (all heads: 9 of 9 lower bounds > 0). The principle holds; what varies is how much of it RII's 16 heads and label-free gate capture.
(2) Two separate limits: the head set (oracle in the 16 heads gains ~0: Llama, Mistral, Qwen3.8) and the gate's targeting (the 16 heads could do much more than U: Gemma-3-12B, Gemma 4, gpt-oss). (3) The probe needs only 128 synthetic queries with known answers, and U's probe gain ranks the PI-LLM gains of the nine models (0.87), so it is a cheap check before use. Post hoc, n = 9, descriptive.
**Forward prediction for Muse, written before Q_muse30.json exists (its PI-LLM gain +0.115 is known):** (a) oracle in all heads, lower bound > 0; (b) U's probe gain between 0 and +0.142 (Qwen3-8B), i.e. small, in line with its PI-LLM gain. Both reported whatever comes out.
* (Muse, 16:24) **S3 HotpotQA EM: 0.484 -> 0.489, +0.005: PASS** [-0.005, +0.016]; F1 +0.007 [-0.003, +0.016]. Probe and StateBench still running.

### RESULTS Muse probe and StateBench (job 76639 ended 2026-12-20 ~20:00; logged 20:10)
**Forward prediction outcome (Q_muse30.json, read only after the job ended):**
* (a) oracle in all heads: +0.655 [+0.622, +0.694], lower bound > 0. **Held.** Now 10 of 10 models.
* (b) U's probe gain: **+0.176 [+0.089, +0.264]**, above the predicted range [0, +0.142]. **Missed (too high).** U's probe gain is clearly positive, larger than Qwen3-8B's, yet Muse's PI-LLM
  gain (+0.115) is small and uncertain. So for Muse the probe overstates the PI-LLM gain; stated as a miss, not explained away. Oracle in the same 16 heads: +0.134 [+0.042, +0.203]
  (U does as well as the oracle in its heads, so neither limit of CROSS applies to the probe; the gap is between the probe and PI-LLM).
* CROSS rerun with ten models (scripts/q_cross.py $O muse30=0.115): Spearman with the PI-LLM gain: U 0.87 (p 0.0012), oracle in 16 heads 0.70, oracle in all heads 0.73. Post hoc, descriptive.
**StateBench, Muse (secondary, no bars; 864 rows, none skipped; same rows and strata as gpt-oss):**
| family | base | U | U - base |
|---|---|---|---|
| aperiodic (360 rows, 91 traces) | 0.947 | 0.950 | +0.003 [-0.008, +0.017] |
| r-trivial (control, 360 rows, 98 traces) | 1.000 | 1.000 | +0.000 |
| solvable (144 rows) | 0.549 | 0.569 | +0.021 [-0.021, +0.062] |
* Muse is near ceiling on aperiodic, so there is little to gain; no loss anywhere. Cost U/base per row 2.13x (dense-attention reference path, as for gpt-oss).

### Paper update: all 14 models (2026-12-20, committed 20:26)
* Table 1: the four newest models added as their own block ("added after the method was fixed"), failures visible (n.s. grey, Gemma-4-31B's
  -0.006 on changed facts in purple). gpt-oss PI-LLM row uses the started-reply form (footnote b, PREREG PF).
* Figures with all 14 (NEW=oss20,muse30,q38,gm4): teaser panel c (n.s. deltas grey, fact strip "tested on 14 models"), Fig FC (labels re-laid out,
  open = n.s., purple = significant loss), Fig mechanism (10 probed models), answers figure (moved to the appendix to keep 8 pages), head map (WITH=muse30,q38,gm4).
* Text: abstract "ten of fourteen models from five families"; mechanism section rewritten for ten models: RII cuts stale attention 76-91% in every
  model, latest wins for most queries in 7/10; oracle in all heads helps 10/10 (0.162-0.892); head-set limit (Mistral, Llama, Qwen3.8) vs trace limit
  (Gemma 4, gpt-oss); probe ranks PI gains (Spearman 0.87, labelled as post hoc); Muse named as the exception. Outdated answers fall in 13/14 (rise for Qwen3.8).
  Limitations: "The four newest models gain little." Details stay in the README.
* Still to add when their runs end: FC-Para and StateBench rows for the new models (jobs 76644-76646), K sweep for Muse (76641).

### RESULTS PF, part 2: Muse-Glimmer-30B, started reply (job 76640, ended 2026-12-20 21:07; seeds 500-509)
* **PF2 FAIL.** Strict scorer: base 0.426, U 0.515, +0.089 [-0.074, +0.211]; better in 7 streams, worse in 2. Base reports every key (missing 0.0), so the test is readable: a real null.
* Same pattern as S2 (standard form, +0.115): stream 501 again goes to 0.000 with RII (every key answered with an outdated value), stream 505 is 0.000 in both arms.
* Audit: PF2 added (123 tests, 100 passed, 93 survive Holm in the all-tests family; PF stays outside family U as PF1 was). README Muse bullet updated. Paper: Muse's PI row stays the
  standard form (primary under NW-A1/S: base misses nothing in the standard form).

### RESULTS X2, part 3: Muse-Glimmer-30B on FC-Para test3 (job 76644, ended 2026-12-20 21:46; k_analyze.py as registered)
* **Primary: changed facts 0.481 -> 0.439, -0.042 [-0.077, -0.006]: FAIL (a significant loss).** Better in 2 of 9 contexts (ctx 3, 4 in the log), worse in the rest.
* Outdated answers 0.513 -> 0.543, +0.030 [-0.010, +0.069] (newmodels.py). Unchanged 1.000 -> 1.000; re-mentioned 1.000 -> 1.000.
* With FC-Fresh (+0.001), PI-LLM (+0.115 n.s., started reply +0.089 n.s.) and StateBench (near ceiling), RII does not help Muse in any test, and hurts it here. No re-run, no change.
* Audit after X2 Muse: all tests 124 / 100 / 93; family U 88 / 71 / 65 (W2 of gpt-oss-20b, a non-inferiority check, no longer survives Holm in family U because the family grew).

### Fix (2026-12-20, committed 22:01): FC intervals of the newest models now computed exactly as registered
scripts/newmodels.py used a numpy bootstrap for FC-Fresh / FC-Para; the registered analysis is scripts/k_analyze.py (random.Random(0), contexts sorted). Third-decimal
differences resulted (Muse changed facts printed [-0.034, +0.041] in Table 1, registered [-0.034, +0.042]). newmodels.py now uses k_analyze's procedure for FC; all FC intervals
of the newest models match the logged registered values. PI-LLM, HotpotQA and StateBench intervals already matched. No verdict changes. newmodels.py also no longer reads a
result file that is still being written (FP_q38 was incomplete during job 76645; the assert stopped before any value was computed). Gemma-3-12B added to newmodels.py
(FC-Para and StateBench only) for Table 3; Table 3 with all models is generated after jobs 76645/76646.

### RESULTS X2, part 4: Qwen3.8-27B on FC-Para test3 (job 76645, PART_DONE para before 22:52 2026-12-20; k_analyze.py as registered)
* **Primary: changed facts 0.460 -> 0.422, -0.038 [-0.066, -0.010]: FAIL (a significant loss).** Better in 2 of 9 contexts (3, 7), worse in 7.
* Outdated answers 0.381 -> 0.408, +0.027 [-0.006, +0.053]. Unchanged 0.979 -> 0.984, +0.005 [0.000, +0.016]; re-mentioned 1.000 -> 1.000.
* Paraphrased updates are much harder for the base model than the original wording (0.460 against 0.911 on FC-Fresh), so there is room, but RII does not use it: as on
  FC-Fresh (-0.021) and PI-LLM (-0.100), it lowers accuracy slightly. Consistent with the mechanism finding (the 16 heads do not carry the outdated value in Qwen3.8). StateBench part running.
* Audit after X2 Qwen3.8: all tests 125 / 100 / 93; family U 89 / 71 / 65.
* (2026-12-20 22:55) Re-checked the drop of 76647/76648 against the authors' request to show all models everywhere. It stays dropped: the sweep's measure is FC-Fresh changed facts,
  where the base already scores 0.911 (Qwen3.8) and 1.000 (Gemma 4), so it cannot show much; the head map covers all 14 models, and Muse (base 0.661) keeps its sweep (76641).
  The head-count figure's caption must name its models and this reason.
* (2026-12-20 23:26) Supplement test build: make_supplement.py refused to build (job scripts in docs/audit/tasks named worktree and library paths). Added substitutions for libs_tf520, wt_* and a catch-all for the project root; now 432 files, 4.0 MB, no identifying string (own scan: only the generic 'partition=gpu').

### Paper: failures of the newest models addressed by the applicability check (paper text only, no new data; 2026-12-21 01:31)
Reason: the authors asked that the failures be addressed rigorously without changing the method. No result, bar or setting changed; nothing was run on GPU.
* The check of PREREG AP (results logged 2026-12-19 23:27) is now in the main text (Section 6, "A check before use", Figure 7 = docs/figs/paper_fig_check_col.pdf from scripts/fig_check.py, same data as fig_check.json).
  Stated as found after the first failures; the 0.5-nat threshold fixed before the nine Table-1 models were measured (AP1/AP2 9 of 9), Gemma 4 flagged before its test data (AP3, Gemma half).
  The Muse half of AP3 failed and the text says so ("Passing does not guarantee a gain, as Muse-Glimmer-30B shows").
* Mechanism behind the check, from logged dev data (RESULTS TO, AP): template tokens 2.1 to 16.8 nats in gpt-oss / Qwen3.8 / Gemma 4, about 0 in Qwen3-8B; latest PI values marked .870-1.000 vs <= .109.
* Not a matter of age (from release dates): gpt-oss-20b (arXiv 2508) fails, Qwen3-30B-A3B-Instruct-2507 passes (PI +0.322); Muse-Glimmer-30B (arXiv 2610) passes.
  Interference is not solved by the newest models: base PI-LLM 0.098 to 0.530.
* Table 1: dagger on gpt-oss-20b, Qwen3.8-27B, Gemma-4-31B ("fails the check, RII not recommended"). Limitations: one sentence on the failed own-turn repair (CS2, RM; details in README).
* Moved to the appendix for space: the names figure and its paragraph. Shortened: answers paragraph, dose paragraph, Llama/Mistral limitation sentence (Section 6 covers it),
  the non-significant MemoryAgentBench CoT comparison (README ledger keeps it). Fig 6 height 2.2 in. Main text exactly 8 pages; numcheck 0 not found.
* 01:35: teaser panel (c) marks the same three models with a dagger (caption: fails the check before use); set read from the same gap > 0.5 rule.

### RESULTS X2, part 5: Qwen3.8-27B on StateBench (job 76645, EXTRA_DONE 2026-12-21 ~02:00; logged 2026-12-21 02:04; secondary, no bars; 864 rows, none skipped; scripts/sb_analyze.py as registered)
* aperiodic (360): 0.964 -> 0.953, -0.011 [-0.023, -0.003]; r-trivial (360): +0.011 [0.000, +0.025]; solvable (144): -0.014 [-0.061, +0.033].
* Near ceiling, a small loss on aperiodic. Qwen3.8 fails the check before use (gap 5.11), so this is the expected side of the check. No re-run, no change.
* Next: 76646 Gemma 4 (FC-Para primary X2 + StateBench) running since 02:03; then 76641 Muse sweep;

### RESULTS X2, part 6: Gemma-4-31B on FC-Para test3 and StateBench (job 76646, EXTRA_DONE 2026-12-21 08:57; logged 2026-12-21 08:59; k_analyze.py / sb_analyze.py as registered)
* **Primary: changed facts 0.820 -> 0.879, +0.059 [+0.028, +0.093]: PASS** (survives Holm). Unchanged 1.000 -> 1.000; re-mentioned 1.000 -> 0.979, -0.021 [-0.065, 0.000]; outdated answers 0.181 -> 0.120.
* StateBench (secondary, 864 rows, none skipped): aperiodic 0.825 -> 0.783, -0.042 [-0.074, -0.011]; r-trivial -0.022 [-0.048, +0.003]; solvable -0.035 [-0.111, +0.042].
* Gemma 4 fails the check before use (gap 6.11), yet gains on paraphrased updates, where its base has room (0.820 against 1.000 on FC-Fresh). As with gpt-oss on FC-Fresh (+0.094), the check is about interference
  and cautious on changed facts (noted in AP3). Reported as is; no change.
* Fix (no data change): scripts/newmodels.py now computes StateBench intervals exactly as sb_analyze.py (sbwide: traces in first-appearance order, random.Random(0)); before, numpy bootstrap, off by 0.001
  at gm4 aperiodic lo (-0.073 vs -0.074) and gpt-oss aperiodic lo (-0.069 vs -0.070). All five models re-checked against sb_analyze.py: identical.
* Audit: 126 tests, 101 passed, 94 survive Holm; family U 90 / 72 / 66. Ledger assert (126, 101, 94).
* Next: Table 3 with all models (NEW=gm12,oss20,muse30,q38,gm4), paraphrase paragraph, layout. Muse sweep 76641 running since 08:58.

### Paper: Table 3 with all models (2026-12-21 09:03; no new data)
* Table 3 now has Gemma-3-12B and the four newest models (NEW=gm12,oss20,muse30,q38,gm4; $^c$ = 360 StateBench questions of up to 8k tokens; dagger = fails the check). Title "in most models".
* make_extra_tables.py: outdated-answer columns of the new rows bold only where their interval excludes zero (Muse and Qwen3.8 rises are n.s., so no bold). The first five rows keep value-based bold;
  checked now with the registered bootstrap (contexts, random.Random(0)): all five decreases exclude zero (q7 -0.203 [-0.239,-0.166], q14 -0.159 [-0.186,-0.134], q3 -0.087 [-0.108,-0.066],
  m7 -0.311 [-0.347,-0.276], l8 -0.307 [-0.350,-0.260]).
* Text: FC-Para gains in eight of ten models (Muse -0.042, Qwen3.8 -0.038); outdated answers rarer in all eight. StateBench: of the newer models only the two that fail the check lose (Qwen3.8 -0.011, Gemma 4 -0.042).
* Check paragraph: "Given the correct positions, inhibition in all heads still helps these three models, by 0.358 to 0.492" = Q_cross.json OA (oracle in all heads, top-1 latest gain): gm4 0.358, q38 0.408, oss20 0.492.
* Layout: Table 4 (cost) moved to Appendix D; two Section 5.3 sentences restored and one cost sentence shortened to fill page 6. Main text exactly 8 pages; numcheck 0 not found; largest leftover stretch about one line (p5 col0).

### Note (logged 2026-12-21 12:35): sweep 76641 progress
* At 10:25, while checking progress, the last three per-context lines of the Muse sweep log were printed (calibration, K = 16 arm, three contexts; per-context scores visible). Secondary analysis, no bars; nothing was decided from them. Since then only row counts and file times are read.
* Calibration done 11:36 (KS_pick_muse30.json written, not read yet); test parts take about 36 min per K (6 K values), so the job should end about 15:15.

## RESULTS K sweep, Muse-Glimmer-30B (job 76641 ended 15:21; analysed and logged 2026-12-21 15:26) — descriptive, no bars (PREREG K of 2026-12-18)
* Same code (commit dbe46e2, worktree of job 76639) and same arguments as the runs of record S_ff_muse30 / S_hot_muse30 except --k; item identity asserted.
  K = 1 reproduces base (+0.004), so the sweep path matches the base rows.
* `KOUT=$O/KS_analysis_muse30.json python scripts/ksweep_analyze.py $O muse30`. Base changed 0.661. RII - base, changed / unchanged / re-mentioned / HotpotQA EM:
  K 1 +0.004 [-0.006, +0.015] / 0 / 0 / +0.000; K 4 +0.028 [+0.003, +0.051] / 0.000 / 0 / +0.016; K 8 +0.165 [+0.142, +0.191] (0.826) / -0.011 [-0.032, +0.011] / 0 / +0.012 [-0.004, +0.032];
  K 16 (record) +0.001 [-0.034, +0.042] / -0.005 / 0 / +0.016; K 32 +0.079 [+0.052, +0.113] / 0.000 / -0.021 / +0.020; K 64 +0.249 [+0.200, +0.302] / -0.048 [-0.074, -0.021] / -0.149 [-0.260, -0.059] / +0.004;
  K 128 +0.245 [+0.190, +0.302] / -0.090 [-0.148, -0.042] / -0.191 [-0.286, -0.095] / +0.004.
* Conformal choice (K-Cal only): K* = 8 at alpha 0.05 (Khat 32) and at 0.10 (Khat 128). K-Cal updated accuracy is near ceiling for every K (0.944-0.964), so the choice of 8 rests on
  small calibration differences. Adaptive minus fixed 16: changed +0.163 [+0.134, +0.191] ("adaptive is better" by the registered reading), unchanged -0.005 [-0.016, +0.000].
  Muse is the only one of seven models where adaptive beats 16 at alpha 0.05 (at 0.10 also Qwen2.5-14B, +0.086).
* Not measured: PI-LLM with K = 8 (no run; not claimed). The method of record and all tables stay at K = 16.
* Paper: Muse added to fig:ksweep (rings mark each model's pick at the 10% limit; Llama "rule: off"); appendix text "seven models", Muse picks and +0.163; main text, changed facts:
  "Muse-Glimmer-30B does not gain with 16 heads. With the 8 heads that a calibration rule picks on synthetic contexts, it gains 0.165 [0.142, 0.191]". Three short trims kept
  the main text at 8 pages (stale definition, "not significantly", "multi-hop questions"). Check figure caption now states the axis scale (log above 0.3 nats).

### Paper: appendix layout (logged 2026-12-21 17:43)
* Appendix now one column on a fresh page (ICML template practice), floats kept inside their section (placeins), pages of floats start at the top, reference columns balanced.
* New section B "Which value the model reports" holds the answers and names figures (text unchanged; one connecting sentence added); Section C order: settings, chosen heads, number of heads, conformal choice.
  Former column figures shown at their designed size (names .56, think .50 of the text width); head map and K sweep at .88. Section E sets its text beside Table 4.
* No text or number changed: word multisets of the appendix compared before and after; main pages differ only in cross-reference numbers (Figure 8/9 swapped, 11/12 swapped, Appendix B-D -> C-E).
  15 -> 14 pages, every appendix page full except the end of the references and beside Section E. Main text exactly 8 pages; numcheck 0 not found.
* Last page (17:47): Appendix D wraps its text around Figure 13 (designed size, half width); Table 4 transposed to full width (rows: time and memory,
  columns: lengths per model), written by scripts/make_cost_wide.py from paper/tab_cost.tex (cells copied, checked identical). No text changed.

## PREREGISTRATION RV (external review of 2026-12-21) — fixed 2026-12-21 18:10, BEFORE any of its data
A review of the draft written by a language model (score 4/6) was used to find gaps; we fix what applies. Method frozen (U, U' on Llama, K = 16): nothing below changes it. All parts are
descriptive (no pass/fail bars, not in the Holm audit) unless stated. Every result is reported whatever it is. Worktree: the repo at the commit that adds this entry.
**RV-A FC-Mix (W1: does RII tell an update from added information?).** New data scripts/fcmix_build.py (seed 2029; sha256 2b28a81c...6f5121): 24 people per context,
three attributes each (city, employer, language) stated once, then exactly three later mentions per person; each later mention is an update of one attribute
(same wording, new value) or a fact of a fourth kind (sport, instrument, pet). Exactly round(72p) of the 72 later mentions are updates, p in {0, .25, .5, .75, 1};
4 test contexts per p (1,440 questions; all three attributes of every person asked, current value). Models and arms as FC-Sel: Qwen2.5-7B U, Mistral-7B U,
Qwen2.5-14B U, Llama-3.1-8B U'; base and RII on the same questions (scripts/fcfresh_run.py --rm 0). Analysis scripts/mix_analyze.py (written and tested on
synthetic rows before any data): per p, RII - base on all questions, changed and kept attributes (contexts resampled within p); break-even rate p* from a line
through the per-context gains, stratified bootstrap. Predictions (from FC-Sel, fixed now): gain rises with p; loss at p = 0; gain at p = 1; kept attributes lose
at every p; pooled p* between 0.2 and 0.6 (the review's back-of-envelope value is 0.39).
**RV-B Which parts are needed (W3).** Same streams and questions as the controls of record (PI-LLM seeds 400-409, FC-Fresh test3; base and U rows reused from
R_pi_TAG / R_ff_TAG; item identity asserted), Qwen2.5-7B and Llama-3.1-8B, three new arms each:
  A0 attention only: g:frz:80:src:q (every attention of the 16 heads adds to the trace; no cue match, no surprisal gate)
  A1 attention + cue match, no surprisal gate: g:cw1d4+frz+csk4:80:src:q (Llama: g:cw1d4+frz:80:src:q)
  A2 the other sink setting: Qwen g:ci30d4+frz:80:src:q (no sink rule); Llama g:ci30d4+frz+csk4:80:src:q (with it)
The fourth cell (cue match without attention) is the counting control of record. Report each arm and its difference to U (contexts / streams resampled).
**RV-C Muse-Glimmer-30B with the calibrated number of heads (W7).** K = 8 (KS_pick_muse30, both limits, chosen on K-Cal only) on PI-LLM seeds 500-509 and FC-Para
test3, paired with the base rows of record (S_pi_muse30, FP_muse30). Secondary and descriptive: the method of record stays at 16; reported as the calibration
rule applied to one more model, not as a new method.
**RV-D Cost (W4, 5.4).** scripts/fast_bench.py with --warmup 1 --repeats 3 (prefix and answer timed separately, GPU name recorded): Qwen2.5-7B 4k-31k and
Llama-3.1-8B 4k-100k (replaces the single timings of Table 4), Qwen3-8B at 7.8k tokens (the length of the reasoning test). scripts/cost_reason.py combines
the Qwen3-8B timings with the accuracies of the reasoning test of record into seconds per question for base at each thinking budget and RII without reasoning,
for 1 question per context and for the 45 of the test. Timing streams are PI-LLM streams (denser in repeated cues than FC-Fresh, so RII's cost is not
understated).
**Writing fixes (no data):** conformal procedure stated exactly (monotone envelope, finite-sample term, selection under Khat; as implemented in scripts/k_select.py);
a margin version of Proposition 1 for imperfect traces; the check's claim scoped to interference; one-sided sign test; settings table; cost wording.
About 8 GPU-hours.

### RV setup (2026-12-21 18:17)
Analysis of RV-B written before its data: scripts/abl_analyze.py (commit after f464802; PI-LLM per stream, FC-Fresh changed / unchanged / re-mentioned; differences
to base and to RII; streams or contexts resampled, B = 10,000, seed 0; item identity asserted). Worktree /path/to/worktrees/wt_rv at f464802 (runners identical
to HEAD). Job script /path/to/jobs/rv.sbatch (parts mix:TAG, abl:TAG, ct:TAG, musek8). Muse K = 8 runs in /path/to/worktrees/wt_newest (dbe46e2),
the code of its rows of record (S_pi_muse30, FP_muse30, KS sweep); the runner changes since then only add options and do not touch the src arms.
Margin section (writing fix): the mark shares it quotes come from CS1_TAG.json (share of PI values whose user-turn minus own-turn surprisal is >= 1 nat):
passing eleven models, outdated values 0.961-0.991 and latest values 0.022-0.109; failing models gpt-oss-20B 1.0 / 0.87, Qwen3.8-27B 1.0 / 1.0, Gemma-4-31B
1.0 / 0.978. Other writing fixes in the paper (uncommitted until the RV results are in): abstract and contributions scope the check to interference; one-sided
sign test named; random-position control stated as "same total trace at random positions gives about 59% of the gain"; Prop. 1 followed by the case without (A);
conformal procedure stated with its chain of inequalities; settings table (Appendix A).
CPU end-to-end test of all RV parts passed (Qwen2.5-1.5B on CPU, dev data only, 2026-12-21 19:05): FC-Mix runner, the three ablation arms on FC-Fresh and
PI-LLM, PI-LLM with --k 8, fast_bench with warm-up and repeats. Seen on the toy model: the cue-match-only arm (cw1d4) marks nearly every position, and the
1.5B model then echoes the answer template of the instructions (PI acc 0); this is the arm as specified, not a bug. Submitted 19:12: 76867 (mix q7 m7,
abl q7, ct q7 q3; after 76630), 76869 (Muse K = 8, 2 GPUs, after both);
re-pointed to afterany:76869.
RV jobs 76867/76868 started 20:39.
Deviation (2026-12-21 20:40): while checking that 76867/76868 had started, I printed the first log lines, which show per-context scores of FC-Mix contexts 100-101 (q7) and 100 (l8), all p = 0. The analysis (mix_analyze.py) and predictions were fixed before; nothing is changed by this. Later checks count rows only.

### RESULTS RV-A FC-Mix (2026-12-21 21:30; RV_mix_TAG.json, RV_mix_analysis_all.json; scripts/mix_analyze.py as fixed)
RII - base on all questions by update share p = 0 / .25 / .5 / .75 / 1, and break-even p* [95%]:
  Qwen2.5-7B   -0.101 +0.031 +0.115 +0.174 +0.288   p* 0.22 [0.17, 0.28]
  Mistral-7B   -0.125 -0.010 +0.003 +0.066 +0.177   p* 0.42 [0.34, 0.50]
  Qwen2.5-14B  -0.035 +0.014 -0.010 +0.031 +0.080   p* 0.34 [0.18, 0.45]
  Llama-3.1-8B -0.142 +0.021 +0.031 +0.156 +0.042   p* 0.39 [0.22, 0.55]   (base falls 0.882 -> 0.201)
  pooled       -0.101 +0.014 +0.035 +0.107 +0.147   p* 0.33 [0.28, 0.38]
Pooled changed attributes +0.311 / +0.245 / +0.225 / +0.230 (p = .25..1); kept attributes -0.101 / -0.077 / -0.125 / -0.072 / -0.065 (all intervals below 0).
Predictions: gain rises with p - holds (pooled and every model's slope > 0); loss at p = 0 - holds in all four; gain at p = 1 - holds pooled and in three
models (Llama +0.042, interval includes 0); kept attributes lose at every p - holds pooled; per model the exceptions are Llama at p = .25 (-0.037, includes 0),
p = .75 (+0.096) and p = 1 (includes 0), Qwen2.5-7B at p = 1 (includes 0), Qwen2.5-14B at p = .75 (upper limit 0.000); pooled p* in [0.2, 0.6] - holds (0.33).
Figure: scripts/fig_mix.py -> docs/figs/paper_fig_mix.pdf.

### RESULTS RV-B ablation, Qwen2.5-7B (2026-12-21 21:54; RV_pi_q7, RV_ff_q7; scripts/abl_analyze.py -> RV_abl_analysis_q7.json)
PI-LLM seeds 400-409 / FC-Fresh test3 changed, unchanged, re-mentioned: base 0.000 / 0.350 1.000 0.979; U 0.715 / 0.588 0.989 0.830.
  A2 no sink rule (ci30d4+frz)     0.709 / 0.591 0.989 0.809; vs U: PI -0.007 [-0.022, +0.007], changed +0.003 [-0.007, +0.011], unchanged 0.000
  A1 cue match, no surprisal (cw1d4) 0.674 / 0.495 0.968 0.787; vs U: PI -0.041 [-0.185, +0.078], changed -0.093 [-0.125, -0.065], unchanged -0.021 [-0.037, -0.005]
  A0 attention only (frz)          0.589 / 0.426 0.915 0.766; vs U: PI -0.126 [-0.317, +0.046], changed -0.162 [-0.195, -0.127], unchanged -0.074 [-0.132, -0.016]

### RESULTS RV-D cost, part 1 (2026-12-21 23:04)
Fix in scripts/cost_reason.py (analysis bug, found on reading its first output): the full-thinking budget (b = None) was read as 0 thinking tokens; now
E[ntok] = 547.3 for the 180 changed questions. CT_q3 (A6000, T 7,574, 3 repeats): reading 1.36 s base / 3.37 s RII; 36.4 / 42.9 ms per answer token.
Seconds per question (one question per context / 45.2 sharing it) and changed-fact accuracy: base no thinking 2.52 / 1.19, 0.106; RII no thinking
4.75 / 1.45, 0.333; base 64 tokens 4.85 / 3.52, 0.111; base 128 tokens 7.18 / 5.85, 0.417; base 256 tokens 11.73 / 10.40, 0.861; base full thinking
22.43 / 21.10, 0.900. RII on the answer after thinking: 128 tokens 0.483 (10.76 / 6.13 s), full 0.906 (26.01 / 21.38 s).
CT_q7 (A6000, 3 repeats, sd <= 0.02 s): total standard / RII 2.29 / 3.53 s (4.1k), 2.99 / 5.21 (8.1k), 4.51 / 9.13 (15.6k), 8.43 / 20.25 (31.2k);
reading ratio 2.4-2.8x, answering ratio 1.2x. Table 4 now from CT files (scripts/make_extra_tables.py: means of 3 repeats, reading and answering ratios).

### RESULTS RV-B ablation, Llama-3.1-8B (2026-12-21 23:05; RV_pi_l8, RV_ff_l8 -> RV_abl_analysis_l8.json)
base 0.033 / 0.481 0.968 0.957; U' (no sink rule) 0.091 / 0.792 0.974 0.957.
  A2 with the sink rule (ci30d4+frz+csk4)  0.000 / 0.000 0.000 0.000: output format breaks (FC-Fresh: every answer starts "To answer your question, I have
     learned the facts..." and the 16 tokens end before an answer; PI-LLM: bold numbered lists the planned scorer does not read). Confirms the dev choice.
  A1 cue match, no surprisal (cw1d4+frz)   0.196 / 0.786 0.958 0.915; vs U': PI +0.104 [+0.028, +0.163], changed -0.006 [-0.034, +0.023], unchanged -0.016 [-0.037, +0.000]
  A0 attention only (frz)                  0.000 / 0.000 0.000 0.000: same format break as A2.
Reading across both models: the gate is needed in both (without it Qwen loses 0.162 on changed facts and Llama's output breaks); the surprisal filter helps
Qwen (changed -0.093 without it) and not Llama (PI better without it, +0.104; changed equal); the sink rule is neutral on Qwen and breaks Llama.
Scoring is as planned; no lenient re-scoring of the broken formats was done.

### RESULTS RV-D cost, part 2: Llama-3.1-8B (2026-12-21 23:46; CT_l8, CT_l8_long; A6000, 3 repeats, sd <= 0.06 s)
Total standard / RII (s): 2.56 / 4.00 (4.1k), 3.43 / 5.98 (8.1k), 5.28 / 10.50 (15.6k), 10.24 / 23.52 (31.1k), 24.28 / 64.76 (62.0k), 50.17 / 145.93 (100.7k).
Ratio 1.6 1.7 2.0 2.3 2.7 2.9; reading alone 2.4 2.5 2.6 2.7 3.0 3.1; writing the answer 1.3 1.2 1.2 1.2 1.2 1.1. Reading 100.7k tokens: 44.63 s / 139.58 s.
Extra peak memory at most 4.05 GiB (Qwen2.5-7B, 15.6k). Correction: with 64 answer tokens the total ratio understates the reading cost; the paper now gives both.
Reproduction note: scripts/make_extra_tables.py needs NEW=gm12,oss20,muse30,q38,gm4 for the full Table 2; the README command lacked it (fixed; output checked identical).
The reasoning test's contexts are 7.6k tokens in the timing stream (T = 7,574).

### Correction and post-hoc check: answers the PI-LLM scorer cannot read (2026-12-21 23:47, rule fixed BEFORE it was run on any file)
Correction to RV-B Llama: read over all outputs now, not a few. FC-Fresh: 0 of 947 answers of A2 and of A0 contain the gold string; openings are 6 (A2) and
2 (A0) fixed phrases. PI-LLM: A2 has 10 of 10 streams unread, A0 9 of 10 (seed 406 is read: old 0.783). "Every answer" was too strong for PI-LLM A0.
Seen while checking (seeds 400-409): the scorer of record reads only "The current value of X is Y". Llama-3.1-8B also writes "key: value" lists; then all keys count as
missing, in base (3 of 10 streams) as in U' (2 of 10). This could distort PI-LLM of any model. Post-hoc sensitivity check, all models with stored answers of record:
  tolerant score = scorer of record; for a key it does not find, the last line of the form [bullet or number] [**]KEY[**]: VALUE (value as in the scorer of
  record, bold marks removed). Same gold, same exact match. Report base, RII and the paired difference (streams resampled, B = 10,000, seed 0) next to the strict
  numbers for every model, whatever comes out. The strict score stays the score of record; the paper mentions the check if it changes a conclusion.

Result of the post-hoc check (2026-12-21 23:48; scripts/pi_tolerant.py -> PI_tolerant.json). Strict = score of record:
q7     n=20  strict 0.017->0.733 +0.715 [+0.655, +0.772] missing 0.000/0.004  | tolerant 0.017->0.733 +0.715 [+0.655, +0.772] missing 0.000/0.004
q14    n=20  strict 0.097->0.763 +0.666 [+0.618, +0.713] missing 0.047/0.000  | tolerant 0.097->0.763 +0.666 [+0.618, +0.713] missing 0.047/0.000
q72    n=20  strict 0.457->0.664 +0.208 [+0.170, +0.246] missing 0.000/0.000  | tolerant 0.457->0.664 +0.208 [+0.170, +0.246] missing 0.000/0.000
q3     n=20  strict 0.171->0.715 +0.545 [+0.452, +0.626] missing 0.049/0.000  | tolerant 0.171->0.715 +0.545 [+0.452, +0.626] missing 0.049/0.000
q30    n=10  strict 0.239->0.561 +0.322 [+0.146, +0.476] missing 0.000/0.000  | tolerant 0.239->0.561 +0.322 [+0.146, +0.476] missing 0.000/0.000
m7     n=20  strict 0.012->0.085 +0.073 [+0.003, +0.161] missing 0.152/0.370  | tolerant 0.012->0.085 +0.073 [+0.003, +0.161] missing 0.152/0.361
l8     n=20  strict 0.018->0.110 +0.091 [+0.040, +0.146] missing 0.295/0.217  | tolerant 0.062->0.160 +0.098 [+0.025, +0.171] missing 0.008/0.000
l70    n=10  strict 0.196->0.370 +0.174 [+0.113, +0.241] missing 0.000/0.000  | tolerant 0.196->0.370 +0.174 [+0.113, +0.241] missing 0.000/0.000
gm12   n=10  strict 0.128->0.526 +0.398 [+0.176, +0.626] missing 0.198/0.293  | tolerant 0.128->0.613 +0.485 [+0.261, +0.702] missing 0.002/0.000
gm27   n=10  strict 0.202->0.776 +0.574 [+0.491, +0.657] missing 0.000/0.000  | tolerant 0.202->0.776 +0.574 [+0.491, +0.657] missing 0.000/0.000
oss20  n=10  strict 0.098->0.072 -0.026 [-0.100, +0.043] missing 0.196/0.293  | tolerant 0.098->0.072 -0.026 [-0.100, +0.043] missing 0.196/0.293
muse30 n=10  strict 0.400->0.515 +0.115 [-0.048, +0.246] missing 0.000/0.000  | tolerant 0.400->0.515 +0.115 [-0.048, +0.246] missing 0.000/0.000
q38    n=10  strict 0.426->0.326 -0.100 [-0.239, +0.076] missing 0.000/0.000  | tolerant 0.426->0.326 -0.100 [-0.239, +0.076] missing 0.000/0.000
gm4    n=10  strict 0.530->0.593 +0.063 [-0.015, +0.146] missing 0.002/0.000  | tolerant 0.530->0.593 +0.063 [-0.015, +0.146] missing 0.002/0.000
l8 base                               strict 0.033 -0.059 [-0.148, +0.017]  tolerant 0.059 -0.104 [-0.220, -0.004]
l8 g:ci30d4+frz:80:src:q              strict 0.091 +0.000 [+0.000, +0.000]  tolerant 0.163 +0.000 [+0.000, +0.000]
l8 g:ci30d4+frz+cnt:0.5:src:q         strict 0.222 +0.130 [+0.028, +0.226]  tolerant 0.224 +0.061 [-0.030, +0.154]
l8 rech:64                            strict 0.000 -0.091 [-0.167, -0.026]  tolerant 0.000 -0.163 [-0.257, -0.078]
l8 g:ci30d4+frz+ao:80:src:q           strict 0.013 -0.078 [-0.133, -0.026]  tolerant 0.013 -0.150 [-0.235, -0.074]
l8 g:ci30d4+frz+co:80:src:q           strict 0.050 -0.041 [-0.117, +0.026]  tolerant 0.057 -0.107 [-0.204, -0.013]
l8 rechs:4                            strict 0.333 +0.241 [+0.122, +0.374]  tolerant 0.333 +0.170 [+0.057, +0.293]
l8 g:frz:80:src:q                     strict 0.000 -0.091 [-0.167, -0.026]  tolerant 0.000 -0.163 [-0.257, -0.078]
l8 g:cw1d4+frz:80:src:q               strict 0.196 +0.104 [+0.028, +0.163]  tolerant 0.196 +0.033 [-0.091, +0.139]
l8 g:ci30d4+frz+csk4:80:src:q         strict 0.000 -0.091 [-0.167, -0.026]  tolerant 0.015 -0.148 [-0.246, -0.061]
q7 base                               strict 0.000 -0.715 [-0.802, -0.626]  tolerant 0.000 -0.715 [-0.802, -0.626]
q7 g:ci30d4+frz+csk4:80:src:q         strict 0.715 +0.000 [+0.000, +0.000]  tolerant 0.715 +0.000 [+0.000, +0.000]
q7 g:ci30d4+frz+csk4+cnt:4:src:q      strict 0.330 -0.385 [-0.539, -0.233]  tolerant 0.393 -0.322 [-0.493, -0.165]
q7 rech:4                             strict 0.378 -0.337 [-0.422, -0.248]  tolerant 0.378 -0.337 [-0.422, -0.248]
q7 g:ci30d4+frz+csk4+ao:80:src:q      strict 0.730 +0.015 [-0.030, +0.076]  tolerant 0.730 +0.015 [-0.030, +0.076]
q7 g:ci30d4+frz+csk4+co:80:src:q      strict 0.000 -0.715 [-0.802, -0.626]  tolerant 0.000 -0.715 [-0.802, -0.626]
q7 g:ci30d4+frz+csk4:80:other:q       strict 0.020 -0.696 [-0.780, -0.611]  tolerant 0.020 -0.696 [-0.780, -0.611]
q7 gr:ci30d4+frz+csk4:80:other:q      strict 0.033 -0.683 [-0.770, -0.596]  tolerant 0.033 -0.683 [-0.770, -0.596]
q7 gr:ci30d4+frz+csk4:80:src:q        strict 0.022 -0.693 [-0.778, -0.609]  tolerant 0.022 -0.693 [-0.778, -0.609]
q7 rechs:1                            strict 0.157 -0.559 [-0.707, -0.396]  tolerant 0.157 -0.559 [-0.707, -0.396]
q7 g:frz:80:src:q                     strict 0.589 -0.126 [-0.317, +0.046]  tolerant 0.589 -0.126 [-0.317, +0.046]
q7 g:cw1d4+frz+csk4:80:src:q          strict 0.674 -0.041 [-0.185, +0.078]  tolerant 0.674 -0.041 [-0.185, +0.078]
q7 g:ci30d4+frz:80:src:q              strict 0.709 -0.007 [-0.022, +0.007]  tolerant 0.709 -0.007 [-0.022, +0.007]
Reading: no conclusion of Table 1 changes (12 of 14 models have the same accuracies; Llama-3.1-8B +0.091 -> +0.098, Gemma-3-12B +0.398 -> +0.485). On Llama, the PI-LLM leads of counting and of
cue match without the filter over RII are partly format: they are no longer significant with the tolerant score (counting +0.061, cue match +0.033).

### RESULTS RV-C Muse-Glimmer-30B with K = 8 (2026-12-22 00:22; RV_pi_muse30_k8, RV_fp_muse30_k8; scripts/muse_k8.py, written before its data)
PI-LLM strict, vs base             0.400 -> 0.772  +0.372 [+0.283, +0.483]
PI-LLM tolerant, vs base           0.400 -> 0.772  +0.372 [+0.283, +0.483]
PI-LLM outdated, vs base           0.600 -> 0.226  -0.374 [-0.487, -0.283]
PI-LLM strict, vs K=16             0.515 -> 0.772  +0.257 [+0.115, +0.443]
PI-LLM tolerant, vs K=16           0.515 -> 0.772  +0.257 [+0.115, +0.443]
PI-LLM outdated, vs K=16           0.483 -> 0.226  -0.257 [-0.450, -0.113]
FC-Para changed (n=711), vs base   0.481 -> 0.558  +0.077 [+0.041, +0.113]
FC-Para unchanged (n=189), vs base 1.000 -> 1.000  +0.000 [+0.000, +0.000]
FC-Para re-mentioned (n=47), vs base 1.000 -> 0.979  -0.021 [-0.058, +0.000]
FC-Para changed (n=711), vs K=16   0.439 -> 0.558  +0.120 [+0.096, +0.146]
FC-Para unchanged (n=189), vs K=16 1.000 -> 1.000  +0.000 [+0.000, +0.000]
FC-Para re-mentioned (n=47), vs K=16 1.000 -> 0.979  -0.021 [-0.058, +0.000]
Secondary and descriptive, as registered: K = 8 was chosen on K-Cal only (both limits), but the method of record stays K = 16 and Table 1 keeps its rows. Limits to state with it: the same
rule gives up most of Mistral-7B's gain and switches RII off on Llama-3.1-8B, and its gain on FC-Fresh (+0.165) was already known when these two tests were registered.
Paper after RV (2026-12-22 00:24): 8 main pages, 16 in total; Muse K = 8 results in 5.1, 5.2 and Appendix E, marked as calibrated heads; numcheck 0 missing.

## Second review (5/6, low end): plan (written 2026-12-22 00:52, before any of the new runs)

**Break-even sensitivity (post hoc, CPU, scripts/mix_sensitivity.py -> RV_mix_sensitivity.json).** The reviewer asked whether the FC-Mix
break-even depends on the straight line. It does. Pooled: line 0.329 [0.276, 0.385]; interpolation between the five levels 0.220 [0.173, 0.356];
monotone regression 0.220 [0.178, 0.358]. R2 of the line .817 (contexts) and .950 (means), lack-of-fit p .247. Per model (line / between levels):
q7 .225/.191, q14 .338/.179, m7 .418/.438, l8 .393/.218 (lack of fit p .030 for l8). The paper will give the range 0.22 to 0.33 and call it an
estimate for this test only.

**Choice of a realistic chat test.** Two public sets were read for their structure only (no model saw them). StateMemBench (arXiv 2608.19652): not used,
because its answers follow from applying a rule or arithmetic to the changed state, so the value asked for is mostly not stated; RII acts on which
stated value is read. MemConflict (arXiv 2605.20926, commit ec51d5d): used, because users state changes of city, work and relationship in natural
dialogue and the labels give the value after each change.

### PREREGISTRATION MA: does the margin of Proposition 2 predict what inhibition does?
Script scripts/margin_probe.py, analysis scripts/ma_analyze.py (both fixed here). PI-LLM streams (46 keys, 24 updates), fresh seeds 8200-8207, all 46 keys,
one next-token question per key, method of record per model (Llama models without the sink rule), 14 models. For every question the attention of the
inhibited heads WITHOUT inhibition and the trace give a fixed-logit prediction of the odds latest : stale; no outcome of the inhibited model enters it.
- MA1. Predicted and measured order (which of latest / stale has more attention under inhibition) agree in at least 85% of the questions, mean over models.
- MA2. Among questions the base model answers wrongly, the predicted log odds separate those RII corrects from those it does not: AUROC > 0.5 with the
  lower bound above 0.5 (mean over the models with at least 10 of each). Also reported: the difference to the margin alone.
- MA3. Across models, the predicted gain in correct order goes with the PI-LLM gain in the main table: Spearman above 0.5 (14 models).
- Reported without a bar: the distribution of trace differences (stale minus latest) per model, which replaces a sentence of the appendix that
  does not follow from the data ("however large beta is"); questions the base model gets right (does a small margin predict damage?); beta 10-160 in six
  models; K = 1, 4, 8, 16, 64 in Muse.
- Expectation: MA1 holds. MA3 may fail through Mistral and Llama, where other heads also carry the stale value: the margin is then necessary, not sufficient.

### PREREGISTRATION NS: RII without the sink rule in every model
In the method of record the first four tokens (attention sinks) pass the gate exactly when some other position does; the Llama models run without this rule. Arm g:ci30d4+frz:80:src:q on the streams (PI-LLM) and
contexts (FC-Fresh test3) of record, same code path and prompts; base and RII rows are reused. Models: q14, q72, q3, q30, m7, gm12, gm27, oss20 (PF form),
muse30, q38, gm4 (q7 is known from RV-B; the Llama models never use the rule). Analysis scripts/ns_analyze.py.
- NS1. No worse than RII of record: lower bound of the paired difference above -0.05 (changed and unchanged facts) and above -0.10 (PI-LLM), per model.
- This is a test of robustness. The method and all main numbers stay as they are whatever comes out. If NS1 holds in all models, the paper will say that the
  rule can be left out everywhere; if not, it will name the models that need it.

### PREREGISTRATION MC: chats in which the user's situation changes (MemConflict)
scripts/memconflict_build.py -> mc_v1.json (sha256 5e6394da...): 30 simulated users, two contexts each (first half of the sessions, all sessions), the first four
exchanges of every session (about 20,000 tokens in the long contexts). 306 questions on values that changed (city, company, title, industry, marital status,
partner), 250 on preferences tied to one situation, which are never revised. No development run on this data, no tuning. Models q7, q14, q3, m7, l8 (fast path) and
gm12 (reference path; it has sliding windows). Muse is left out for cost (about 12 h). Arms: base, RII, and rw = the same model first writes a profile with the latest state only
and answers from it alone (at most 1,500 tokens). Greedy, 24 tokens, substring score. Analysis scripts/mem_analyze.py, clusters = users.
- MC1 (primary). Pooled gain of RII over base on changed values > 0, lower bound above 0.
- MC2. Pooled change on stable preferences above -0.10 (lower bound). Risk named in advance: users state several preferences of the same kind, and the
  FC-Mix result says such still-valid neighbours lose accuracy.
- Reported: all questions together; RII against rw in accuracy and seconds; the rate of earlier values.
- The result is reported in the paper whichever way it goes.

### PREREGISTRATION RW: rewriting the context as a baseline on FC-Fresh
Same runner, FC-Fresh test3 (9 contexts, 900 questions), models q7, q14, q3, m7, l8, arms base, RII, rw (at most 10,000 tokens). No bar; accuracy on changed and
unchanged facts and seconds per context are reported. Expectation: rewriting costs much more time than RII; no prediction on accuracy.
An exact parser needs no test: on PI-LLM, "take the last value after each key" is correct by construction, but only because the format is known.

### Paper: changes for the second review that need no new runs (2026-12-22 00:56)
* Appendix B: removed "then gamma - epsilon is near zero and inhibition cannot favor the latest value, however large beta is". It did not follow from the share of marked
  current values. The text now says only that the difference is no longer assured; PREREG MA measures it.
* Proposition 2 is Eq. 6 of the main text. Figure 4b is now FC-Mix (was: gain against headroom, a function of panel a). Figure 8 shows each model with both break-even estimates.
* Break-even given as 0.22 to 0.33 (three curve shapes) and named an estimate for this test; the comparison of shapes is marked as made after seeing the data.
* Table 1 has a separate row for Muse-Glimmer-30B with 8 calibrated heads, marked as not the fixed method (rows KS_ff_muse30_8, RV_pi_muse30_k8, KS_hot_muse30_8: 250 HotpotQA questions).
* Notes: Figure 1b n = 120 of 128, Table 5 streams differ from Table 1, Appendix F says where RII acts at each budget. Abstract wording as the reviewer asked.
* Left out of the main text for space (still in this log): headroom panel, sign of the outdated-answer rule (0.003), oracle in all heads for the three failing models, the category-practice sentence.

### PREREG MA: development check and a sharper statement (2026-12-22 01:00, before any test data; jobs 77027-77029 pending)
Qwen2.5-1.5B on CPU, dev seed 0 (43 unambiguous questions; not one of the 14 models): share of questions with the latest value ahead: base 0.000, predicted 0.721, measured 0.721
(beta 20: 0.070 / 0.093; K 4: 0.605 / 0.628); sign agreement 0.767; correlation of the log odds 0.87. The pipeline works. The bar of MA1 (0.85) stays as registered.
The quantity gamma - eps of the old Proposition 2 is tiny (median 0.004), because the value just before the latest has been retrieved rarely; the bound is correct but loose. The prediction of
margin_probe.py is not the bound but the exact fixed-logit value. Proposition 2 in the paper is therefore now the identity log o' = log o + Delta, with the old bound as its second part. No analysis changes.

### Jobs 77027-77029: one memory failure (2026-12-22 06:21, no scores read)
MC on Gemma-3-12B (job 77027) ran out of memory in its second context (21,537 tokens): the reference path keeps two caches next to the weights, 45 of 48 GB before the attention step.
Rerun as job 77107 on two GPUs (layers split, as for Gemma-3-27B); same code, arms and data. The four finished context rows (context 0 all arms, context 1 base) are kept.
Job 77106 (one GPU) takes the last parts of 77028 (ns:oss20 ma:oss20 ns:q3 ns:m7) while that GPU would be idle; a marker keeps the two jobs from running the same part. No other change.

### RESULTS RW: rewriting the context on FC-Fresh (2026-12-22 09:11; five models complete, 45 contexts x 3 arms; scripts/mem_analyze.py -> RW_analysis.json)
Changed facts (n = 711), base / RII / rewriting; rewriting time per context and tokens written:
| model | base | RII | rewriting | rewriting minus base | RII minus rewriting | s | tokens |
|---|---|---|---|---|---|---|---|
| Qwen2.5-7B | .347 | .596 | .108 | -.239 [-.295, -.186] | +.488 [+.411, +.563] | 236 | 8316 |
| Qwen2.5-14B | .648 | .790 | .547 | -.101 [-.363, +.142] | +.243 [+.006, +.501] | 469 | 7830 |
| Qwen3-8B | .108 | .278 | .111 | +.003 [.000, +.008] | +.167 [+.142, +.190] | 318 | 7250 |
| Mistral-7B | .214 | .688 | .143 | -.070 [-.114, -.025] | +.544 [+.491, +.596] | 321 | 9125 |
| Llama-3.1-8B | .484 | .790 | .428 | -.056 [-.172, +.051] | +.363 [+.248, +.488] | 223 | 6792 |
| mean | | | | -.093 [-.129, -.061] | +.361 [+.314, +.414] | | |
Unchanged facts: RII minus base -.013 [-.018, -.007], rewriting minus base -.056 [-.092, -.023]. Reading the context once costs 1.2 to 2.4 s for base and 2.8 to 5.5 s for RII, so RII adds
1.6 to 3.1 s per context where rewriting adds 223 to 469 s.
Fairness checks (post hoc, scripts/rw_check.py): 11 of 45 rewrites reached the 10,000-token limit (q7 3, q14 2, m7 5, l8 1); on finished rewrites alone the order is the same
(base / RII / rewriting: q7 .335/.584/.141, q14 .622/.774/.627, m7 .237/.696/.149, l8 .479/.788/.424). The models mostly copy: 78 to 100% of the written lines are input lines unchanged, and the
rewrites hold about as many lines as the input. Only the latest value is left for 24% of the changed facts in Qwen2.5-14B and for 0 to 2% in the others. Where it is, the answer is right
(.97 for Qwen2.5-14B). So a clean state would solve the task, but models of this size do not write it from one instruction. Limits: one prompt, one pass, no larger writer model, same model writes and reads.

### RESULTS MA: the margin of Proposition 2 (2026-12-22 10:46; all 14 models complete, 368 questions each, 345 to 356 unambiguous; MA_analysis.json; post hoc parts scripts/ma_post.py -> MA_post.json)
* MA1 PASS: predicted and measured order agree in 91.0% [90.2, 91.7] of the questions (mean over models; bar 85%). Lowest gemma-3-27b .826 and gemma-3-12b .848. Correlation of the log odds .91 to 1.00.
* MA2 PASS: AUROC of the prediction for corrected against not corrected errors .718 [.692, .742] (13 models). But the margin alone does better by .059 [.032, .090]: which errors get
  corrected is mostly decided by how far the latest value was behind. The paper must not claim that the trace term adds to this.
* MA3 PASS: Spearman of the predicted gain in correct order with the PI-LLM gain .62 (p .019, 14 models). Next-token gain on the same streams .53 (p .054).
* Sweeps: predicted and measured order rise together over beta 10 to 160 in six models and over K 1 to 64 in Muse (largest gaps: gemma-3-27b .169 and gemma-3-12b .135 at the setting of record; all other settings within .10).
* Trace: the median trace is at most .0001 on the latest value and .064 to .126 on stale values in the 11 models that pass the check; a stale value lies above the latest in 95 to 98% of the cases.
Post hoc. The three models that fail the check have the three lowest predicted shares of all (.239, .237, .194; the others .379 to .807). Their latest values already carry trace (median .029, .239, .110)
and a stale value lies above the latest in only 64 to 75%. So the attention of the uninhibited model alone tells that RII cannot work there. Caution: MA3 rests on this contrast; within the 11 passing
models the correlation is .22 (p .52), so the prediction does not rank the models that pass (Mistral and Llama: high predicted order, small gain, as expected in the registration: other heads carry the stale value too).
Damage on questions the base model gets right: 11 passing models lose 29 of 433, failing models 87 of 356.

### RESULTS NS: RII without the sink rule (2026-12-22 17:44; all 11 models complete, same streams, contexts and gold answers as the rows of record; scripts/review2_analysis.sh ns -> NS_analysis.json)
**NS1 FAILS: the rule cannot be left out.** All three margins hold only in q38 and gm4, two models in which RII does not work anyway. Within the margin: PI-LLM 6 of 11, changed facts 6 of 11, unchanged facts 11 of 11.
| model | PI-LLM RII / no rule | difference | changed RII / no rule | difference | unchanged, difference |
|---|---|---|---|---|---|
| q14 | 0.763 / 0.668 | -0.095 [-0.168, -0.045] | 0.783 / 0.740 | -0.044 [-0.080, -0.011] | +0.016 [+0.000, +0.032] |
| q72 | 0.664 / 0.585 | -0.079 [-0.113, -0.048] | 0.842 / 0.837 | -0.006 [-0.020, +0.007] | +0.005 [+0.000, +0.016] |
| q3 | 0.715 / 0.751 | +0.036 [-0.090, +0.147] | 0.280 / 0.225 | -0.055 [-0.079, -0.034] | +0.000 [-0.016, +0.016] |
| q30 | 0.561 / 0.641 | +0.080 [-0.076, +0.276] | 0.198 / 0.111 | -0.087 [-0.111, -0.062] | -0.005 [-0.021, +0.011] |
| m7 | 0.085 / 0.162 | +0.077 [-0.016, +0.186] | 0.692 / 0.473 | -0.219 [-0.248, -0.190] | +0.000 [-0.021, +0.021] |
| gm12 | 0.526 / 0.422 | -0.104 [-0.433, +0.224] | 0.880 / 0.872 | -0.008 [-0.018, +0.000] | +0.000 [-0.016, +0.016] |
| gm27 | 0.776 / 0.715 | -0.061 [-0.102, -0.028] | 0.660 / 0.641 | -0.018 [-0.030, -0.007] | +0.005 [+0.000, +0.016] |
| muse30 | 0.515 / 0.524 | +0.009 [-0.024, +0.039] | 0.662 / 0.632 | -0.031 [-0.053, -0.011] | +0.000 [-0.016, +0.016] |
| oss20 | 0.072 / 0.033 | -0.039 [-0.130, +0.052] | 0.444 / 0.423 | -0.021 [-0.035, -0.008] | -0.016 [-0.042, +0.011] |
| q38 | 0.326 / 0.335 | +0.009 [-0.039, +0.054] | 0.890 / 0.880 | -0.010 [-0.027, +0.006] | +0.000 [+0.000, +0.000] |
| gm4 | 0.593 / 0.615 | +0.022 [-0.013, +0.054] | 0.994 / 0.992 | -0.003 [-0.007, +0.000] | +0.000 [+0.000, +0.000] |
Mean difference: PI-LLM -0.013, changed -0.046, unchanged +0.001. Without the rule 8 of 11 models are significantly worse on at least one of the two tasks (changed facts: 7; PI-LLM: 3);
none is significantly better on any of them. Largest loss: Mistral-7B, changed facts .692 -> .473. Most of the gain does not come from the rule: without it the gain on changed facts over base is still
significant in q14 +.096, q72 +.063, q3 +.110, q30 +.055, m7 +.264, gm27 +.091 and oss20 +.073, and on PI-LLM in q14 +.572, q72 +.128, q3 +.580, q30 +.402, m7 +.150, gm27 +.513 and gm4 +.085.
gm12 loses its (small) significance on changed facts, +.018 [-.006, +.046], and on PI-LLM, +.293 [-.039, +.611].
As registered, the method and main numbers stay. The paper names the rule as a needed part outside the Llama family.

### RESULTS MC: MemConflict chats (2026-12-23 03:02; six models complete, 60 contexts x 3 arms, the same 556 questions in every arm and model; scripts/review2_analysis.sh mc -> MC_analysis.json)
**MC1 PASS** (changed values +0.039 [+0.022, +0.055]). **MC2 PASS by its bar** (stable preferences -0.075 [-0.093, -0.055], bar -0.10) **but the loss is significant and larger than the gain.** All questions together: -0.012 [-0.029, +0.005], no net change.
| model | changed base / RII / rewriting | RII - base | stable base / RII / rewriting | RII - base | all, RII - base | s added by RII | s of rewriting |
|---|---|---|---|---|---|---|---|
| q7 | 0.725 / 0.765 / 0.742 | +0.039 [+0.007, +0.071] | 0.620 / 0.564 / 0.156 | -0.056 [-0.086, -0.030] | -0.004 [-0.025, +0.019] | 4.3 | 17 |
| q14 | 0.791 / 0.820 / 0.797 | +0.029 [+0.006, +0.056] | 0.812 / 0.692 / 0.232 | -0.120 [-0.162, -0.073] | -0.038 [-0.066, -0.006] | 7.3 | 32 |
| q3 | 0.650 / 0.660 / 0.778 | +0.010 [-0.010, +0.029] | 0.532 / 0.476 / 0.108 | -0.056 [-0.099, -0.012] | -0.020 [-0.044, +0.004] | 5.0 | 31 |
| m7 | 0.712 / 0.791 / 0.673 | +0.078 [+0.029, +0.129] | 0.464 / 0.352 / 0.104 | -0.112 [-0.159, -0.072] | -0.007 [-0.050, +0.034] | 5.2 | 26 |
| l8 | 0.729 / 0.765 / 0.725 | +0.036 [+0.009, +0.064] | 0.828 / 0.772 / 0.204 | -0.056 [-0.082, -0.029] | -0.005 [-0.027, +0.017] | 4.5 | 42 |
| gm12 | 0.657 / 0.696 / 0.810 | +0.039 [-0.003, +0.078] | 0.684 / 0.636 / 0.260 | -0.048 [-0.105, +0.003] | +0.000 [-0.034, +0.032] | 27.7 | 351 |
Rewriting: changed against base +0.044 [+0.000, +0.089], RII minus rewriting -0.005 [-0.045, +0.034]; stable against base -0.479 [-0.530, -0.433], RII minus rewriting +0.405 [+0.359, +0.453]; all, RII minus rewriting +0.179 [+0.149, +0.210]. So a written profile
keeps the current state about as well as RII but drops most preferences. Caveats: 141 of 360 profiles reached the 1,500-token limit, among them all 60 of Gemma-3-12B; Gemma-3-12B ran in the reference code on two GPUs, so its seconds do not compare with the others.
Mean context 14,900 to 17,000 tokens.
Reading: this is the risk named in the registration (still-valid neighbours lose accuracy, as in FC-Mix). RII should not be recommended for chats in which many similar preferences stay valid.
Post hoc (not registered). (a) scripts/mc_lenient.py: some lost answers are the right preference in fewer words ("cold brew" for "Cold Brew Coffee"). If an answer whose words are a subset or superset of the correct ones also counts, in every arm:
changed +0.040 [+0.023, +0.056], stable -0.065 [-0.086, -0.047]. The loss is real. (b) scripts/mc_post.py: preferences lost 140, won 28; loss on the first half of the sessions -0.053, on all sessions -0.084; gain on changed values 0.032 and 0.046.
Only 13 of the 140 name another preference that was also asked.

### Third external review: plan for the CPU-only work (2026-12-23 10:19, written before any of these numbers was computed; no new GPU runs)
Everything here is POST HOC: the data of MA, RW, MC and the FC runs exist and their main results are known.
**MB, baselines for the prediction of MA** (scripts/ma_baselines.py; same questions, 14 models, eight streams; target: sign of the measured log odds LO1).
Predictors: (a) always latest; (b) majority class of the model (in-sample, so favourable to the baseline); (c) sign of LO0, attention without inhibition; (d) trace alone: the same formula with equal attention on
all value tokens; (e) LO0 with a cut-off fitted per model on the other seven streams; (f) trace alone with a cut-off fitted in the same way; (g) the fixed-logit prediction LOp (nothing fitted).
Metrics: accuracy, balanced accuracy, AUROC, mean over models; confusion matrix per model; accuracy on the questions whose order changes and whose order does not; error in log odds (median absolute error, and for LO0 and LO0 plus the model's mean shift).
Difference of (g) to every other predictor with 95% intervals (streams resampled, 4,000 draws). Reported whichever way it comes out.
**Necessity.** Share of corrected errors in which the latest value leads in the 16 heads (measured), against the errors that stay. The word "necessary" goes from the paper in any case.
**Table 1 against Table 6.** Row by row: which answers differ between the reference path and the fast path, same prompts or not.
**Profiles in MemConflict.** Scores with finished and with cut-off profiles apart (the larger budget the review asks for needs a GPU and is not run).
**Break-even over question kinds in MemConflict** with an interval over users.

### PREREGISTRATION SEL: how much could a more selective trace gain? (2026-12-23 10:32; CPU only; no test context has been run)
The third review asks whether inhibition could depend on the question, and names an oracle that inhibits superseded facts only. This is an analysis, not a change of the method. Two small models that fit on the CPU and are NOT among the
14 models of the paper: Qwen2.5-1.5B-Instruct and Qwen3-1.7B (32-bit, 16 heads chosen as in the paper, method of record). Data: the 20 FC-Mix test contexts, 1,440 questions, prompts and score of the paper. Scripts scripts/select_probe.py, scripts/select_analyze.py.
Arms: base; rii; and, acting only while the question is answered: ans (full trace), super (oracle: superseded facts only), rel (facts with the asked relation only), ent (only retrievals made while reading facts about the asked person).
rel and ent use the known boundaries of the facts, so they are best cases of a question-dependent factor r(q, j), not new methods.
Seen before this was written: six questions of development context 0 (code test; the cached version reproduces the plain one in 72 of 72 answers). They suggested that a kept fact is marked by facts of OTHER people with the same relation.
Predictions (mean of the two models): SEL1 super - ans > 0 on kept attributes (lower bound > 0). SEL2 super - base > 0 on changed attributes (lower bound > 0). SEL3 rel gives back less than half of what super gives back on kept attributes. ent: no prediction.
Limits stated in advance: small models; if RII itself does not gain on changed attributes here (rii - base), the study says nothing about the models of the paper and is reported in this log only.

### RESULTS of the third review's CPU checks (2026-12-23 10:33; all POST HOC)
**MB baselines** (scripts/ma_baselines.py -> MB_baselines.json; 14 models, 4,942 questions; mean over models [95%]):
| predictor of the order under RII | accuracy | balanced accuracy | AUROC |
|---|---|---|---|
| always latest | .635 [.625, .646] | .500 | .500 |
| majority class of the model (in-sample) | .737 [.727, .747] | .500 | .500 |
| attention without RII | .370 [.359, .381] | .505 | .663 |
| trace alone | .462 [.451, .473] | .574 | .783 |
| attention, cut-off fitted on the other streams | .760 [.751, .769] | .566 | |
| trace, cut-off fitted on the other streams | .776 [.766, .786] | .642 | |
| fixed-logit prediction (nothing fitted) | .910 [.902, .917] | .904 [.895, .912] | .976 |
Prediction minus the best baseline (fitted trace): accuracy +.134 [.122, .146], balanced accuracy +.262 [.247, .275]. It is the best predictor in 14 of 14 models on both metrics.
The order changes in 3,109 questions (3,095 to the latest value, 14 to a stale one): predicted correctly .873 there and .936 where it does not change. Log odds: median absolute error 0.35 nats, against 3.97 for the
attention without RII and 1.29 if the mean shift of the model is added; the prediction is too low by 0.20 nats.
**Necessity: not supported.** The latest value leads in the 16 heads for 699 of 795 corrected errors (88%) and for 1,912 of 3,358 that stay wrong (57%). So 12% are corrected although it does not lead. The word goes from the paper.
**Aggregation.** The code (margin_probe.py) applies the identity to each head with its own normaliser and then adds the predicted attention over the 16 heads, before the ratio is taken; now stated in the paper.
**Tables 1 and 6** (review3_checks.py -> R3_checks.json): same prompts and questions. Table 1 uses the reference code (attention in 32-bit), Table 6 the sparse code (standard fused attention in the 16-bit type of the model).
13 to 56 of 900 answers differ in any character (1.4% to 6.2%); scores on changed facts differ by at most .009, in both directions. Every comparison inside a table uses one code.
**Profiles in MemConflict.** 219 of 360 profiles ended by themselves (five models; none of Gemma-3-12B). On these, base / RII / profile: changed .730 / .768 / .768, preferences .656 / .583 / .161. The loss on preferences is thus not caused by the length limit.
A larger limit would need a GPU and was not run.
**Break-even over kinds of questions in MemConflict:** RII breaks even if .659 [.529, .793] of the questions concern changed facts; here it is .550 (306 of 556).
**Where inhibition acts** (arms co and ao of PREREG R, run 2026-12-18 or earlier, never put in the paper; scripts/where_analyze.py -> R3_where.json). Accuracy base / only while reading / only while answering / both:
| | PI-LLM (10 streams) | changed | unchanged | re-mentioned |
|---|---|---|---|---|
| Qwen2.5-7B | .000 / .000 / .730 / .715 | .350 / .349 / .591 / .588 | 1.000 / .995 / .995 / .989 | .979 / .936 / .872 / .830 |
| Llama-3.1-8B | .033 / .050 / .013 / .091 | .481 / .592 / .650 / .792 | .968 / .974 / .968 / .974 | .957 / 1.000 / .936 / .957 |
Answering only minus both: Qwen changed +.003 [-.024, +.028], PI-LLM +.015 [-.033, +.078]; Llama changed -.142 [-.174, -.107], PI-LLM -.078 [-.133, -.033]. Reading only minus base: Qwen changed -.001 [-.017, +.013], Llama +.111 [+.090, +.138].
**The check** (CS1_TAG.json): 22 texts per model (1 FC-Fresh and 1 PI-LLM development context, 20 HotpotQA development questions). With 5 random HotpotQA texts instead (5,000 draws) the decision is the same in every draw for 13 models and in 85% of the draws for gpt-oss-20b.

### RESULTS SEL (2026-12-23 13:01; CPU; scripts/select_analyze.py -> SEL_analysis.json; 2 models x 1,440 questions, all 20 contexts)
Registered condition met: rii - base on changed attributes +.203 [.182, .225] (mean of the two models), so the study can be used. These are small models outside the 14 of the paper.
| accuracy, mean of the two models | base | rii | ans | super | rel | ent |
|---|---|---|---|---|---|---|
| changed | .285 | .489 | .503 | .505 | .457 | .435 |
| kept | .665 | .492 | .522 | .716 | .629 | .536 |
| all | .514 | .491 | .515 | .632 | .561 | .495 |
SEL1 HOLDS: super - ans on kept +.194 [.175, .211]. SEL2 HOLDS: super - base on changed +.220 [.194, .245].
SEL3 FAILED: rel gives back +.107 [.087, .126] on kept, 55% of the +.194 of super; registered was less than half. It also costs on changed: rel - ans -.045 [-.063, -.028].
Other differences: super - ans on changed +.003 [-.017, +.021]; super - base on kept +.051 [.031, .071], on all +.118 [.100, .136]; rel - base on all +.047 [.029, .065], on kept -.036 [-.053, -.018]; ent - base on kept -.129 [-.149, -.110]; rii - base on kept -.173 [-.193, -.154], on all -.023 [-.039, -.008].
Per model, base / rii / super / rel / ent: Qwen2.5-1.5B changed .126 / .325 / .328 / .304 / .225, kept .467 / .193 / .536 / .439 / .203; Qwen3-1.7B changed .445 / .653 / .682 / .611 / .644, kept .863 / .791 / .896 / .819 / .869.
super minus base on all questions at 0, 25, 50, 75, 100% updates: +.061, +.085, +.104, +.153, +.189; rii minus base: -.170, -.062, -.042, +.047, +.111.
Share of the full trace that remains: super 36%, rel 28 to 29%, ent 4%.
Reading: the marks on superseded facts (36% of the trace) carry the whole gain; the other 64% carry the whole loss. super needs to know which facts are superseded, and rel and ent need the fact boundaries, so none of them is a method. ent differs between the models: it keeps the loss in Qwen2.5-1.5B (-.264) and not in Qwen3-1.7B (+.006).
