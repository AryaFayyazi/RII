# Experiments
Data, commands and the complete record of planned tests. Start with the [README](../README.md).

## Data
Third-party data are not redistributed. Download them from the official releases (PI-LLM, MemoryAgentBench, MQuAKE, LongMemEval,
BABILong, STALE, HotpotQA) and check them against `DATA_SHA256.txt`.
- StateBench: Hugging Face `allenai/state-bench`, revision `ceb0bbf5e992d2012432a82ef28a76c44ce908ef`. Set `RII_STATEBENCH` to its `data/`
  directory.
- OAKS-Novel: `github.com/adobe-research/OAKS` at `0bbc4b3` (Adobe Research license, noncommercial) with the official prompts from
  `github.com/kaistAI/OAKS` at `c1a76e6`. Set `RII_OAKS` to a directory that holds `oaks/` and `oaks_code/`.
- FC-Mix: rebuild with `scripts/fcmix_build.py` (sha256 `2b28a81c158ea318866980a85aa8a041261f3bb584856582f5f31ce4af6f5121`).
- MemConflict: `Data/Step4_4.jsonl` of the official repository (arXiv 2605.20926) at commit `ec51d5d`. Then run `python -I scripts/memconflict_build.py Step4_4.jsonl mc_v1.json`
  (sha256 `5e6394dae8c4421c6c708cf6fad06a4fd7852f923d0ab997e2784b32853473cf`).
- FC-Para: rebuild with `scripts/fcpara_build.py` (sha256 `b424f00313c3c45c2b7eb5f138c85447cad08e8b91392d46d4a4055c811ac320`).

## Reproducing the paper
`docs/audit/REPRO.md` maps each result to its job script. As a check, we rebuilt the headline result from a clean copy of the
code: the head scores were bit-identical, and the PI-LLM run on Qwen2.5-7B (seeds 400–419) gave 0.017 → 0.733 again, with all 40
outputs identical.

```bash
python scripts/fig_cis.py RESULTS_DIR            # confidence intervals for the figures; asserts every mean against the log
python scripts/make_paper_figs.py
python scripts/make_baseline_table.py RESULTS_DIR
python scripts/answer_positions.py RESULTS_DIR    # which update each PI-LLM answer reports (run before make_paper_figs.py)
NEW=gm12,oss20,muse30,q38,gm4 python scripts/make_extra_tables.py RESULTS_DIR   # paraphrase / StateBench table (without NEW: first five models only) and cost table
python scripts/make_cost_wide.py                 # cost table, full width
python scripts/abl_analyze.py RESULTS_DIR q7 RESULTS_DIR/RV_abl_analysis_q7.json   # parts of the gate; same for l8
python scripts/make_abl_table.py RESULTS_DIR
python scripts/mix_analyze.py RESULTS_DIR/RV_mix_analysis_all.json q7=RESULTS_DIR/RV_mix_q7.json m7=RESULTS_DIR/RV_mix_m7.json q14=RESULTS_DIR/RV_mix_q14.json l8=RESULTS_DIR/RV_mix_l8.json
python scripts/mix_sensitivity.py RESULTS_DIR RESULTS_DIR/RV_mix_sensitivity.json
python scripts/fig_mix.py RESULTS_DIR    # appendix figure and docs/figs/fcmix.json (Figure 4b); run before make_paper_figs.py
python scripts/cost_reason.py q3 RESULTS_DIR     # time per question against reasoning
python scripts/ma_analyze.py RESULTS_DIR/MA_analysis.json TAG=PI_GAIN:RESULTS_DIR/MA_TAG.pt ...   # does Proposition 2 predict RII? (14 models; PI_GAIN from Table 1)
python scripts/ma_post.py RESULTS_DIR/MA_post.json ...       # same arguments; analyses made after the result
python scripts/fig_margin.py RESULTS_DIR                     # margin figure
python scripts/ma_baselines.py RESULTS_DIR/MB_baselines.json TAG=RESULTS_DIR/MA_TAG.pt ...   # simpler rules against the prediction (post hoc); then make_margin_table.py
python scripts/review3_checks.py RESULTS_DIR OUT.json         # reference against sparse code, finished profiles, break-even in the chats (post hoc)
python scripts/where_analyze.py RESULTS_DIR OUT.json          # inhibition only while reading or only while answering
python scripts/select_probe.py --help                         # FC-Mix with a filtered trace (oracle, asked attribute, asked person); two small models, runs on a CPU
python scripts/select_analyze.py RESULTS_DIR/SEL_analysis.json q15=FILE,FILE,... q17=FILE,FILE,...   # then make_select_table.py RESULTS_DIR/SEL_analysis.json paper/tab_select.tex
python scripts/mark_stats.py --model M --heads H --fc 0 --pi 3 --hot 20 --out OUT.json   # the check before use (surprisal in the user's turn against the model's own turn)
scripts/review2_analysis.sh RESULTS_DIR FCFRESH_V3_JSON rw    # rewriting the context; then ns (no sink rule), mc (chats), tables
python scripts/mc_lenient.py OUT_DIR RESULTS_DIR/MC_*.json     # chats, looser score (made after the result); then mem_analyze.py
python scripts/mc_post.py mc_v1.json OUT.json TAG=RESULTS_DIR/MC_TAG.json ...   # chats, what is lost
python scripts/paper_numcheck.py                 # every decimal in the paper must occur in the log
python scripts/make_readme_ledger.py             # refreshes the test table below
```

## How the experiments were run
- **Development and test data were separate.** Development used PI-LLM seeds 0–4, the development contexts of FC-Fresh and HotpotQA
  development samples. About 97 configurations were tried over 26 rounds. Each round had a selection rule written before its results.
- **Tests were planned before they were run.** Each block of tests below was committed to version control, with its data, analysis and
  pass criterion, before any of its data were run. There were no re-runs, new seeds or scoring changes after looking at the results.
  Deviations are logged; the main one is that Qwen3-8B first ran in thinking mode by mistake and was re-run without it (log, Deviation
  L-1).
- **Pass criteria.** A benefit passes if the lower end of its 95% interval is above 0. A harm check passes if the lower end is above −0.05
  (−0.03 in the first block).
- **Qwen3.8-27B.** RII as in the paper does not help this model. Changed facts 0.911 → 0.890 (−0.021 [−0.041, 0.000]), PI-LLM 0.426 → 0.326
  (−0.100 [−0.239, 0.074]; with the first words of the reply given −0.122 [−0.228, −0.015]), HotpotQA 0.662 → 0.660. Paraphrased updates (FC-Para):
  0.460 → 0.422 (−0.038 [−0.066, −0.010]), a small loss although the base model has room here. StateBench (reassigned variables, 360 questions):
  0.964 → 0.953 (−0.011 [−0.023, −0.003]), near ceiling. The model fails the check before use (gap 5.11 nats), so none of this is unexpected.
- **Gemma-4-31B.** No reliable gain on PI-LLM; a gain on paraphrased updates. On changed facts the base model answers all 711 questions correctly, so nothing can be gained (−0.006
  [−0.010, −0.001]). PI-LLM 0.530 → 0.593 (+0.063 [−0.015, 0.146]; with the first words of the reply given +0.061 [0.002, 0.117]).
  Paraphrased updates (FC-Para): 0.820 → 0.879 (+0.059 [0.028, 0.093], passes and survives Holm); outdated answers 0.181 → 0.120. StateBench
  (360 questions): 0.825 → 0.783 (−0.042 [−0.074, −0.011]); variables that never change −0.022 [−0.048, 0.003]. The model fails the check before use (gap 6.11 nats).
- **Muse-Glimmer-30B.** No reliable gain: changed facts 0.661 → 0.662 (+0.001 [−0.034, 0.042]), PI-LLM 0.400 → 0.515 (+0.115 [−0.052, 0.246];
  7 streams better, 2 worse; in one stream RII makes the model give an outdated value for every key). HotpotQA unchanged (+0.005). With the first words of the reply given,
  the same streams give 0.426 → 0.515 (+0.089 [−0.074, 0.211]); the same stream fails again. StateBench: near ceiling, no change.
  On paraphrased updates (FC-Para) RII lowers changed-fact accuracy: 0.481 → 0.439 (−0.042 [−0.077, −0.006]).
  Head-count sweep (descriptive, no bars): the gain is not monotone in K (K = 8: +0.165 [0.142, 0.191]; K = 16: +0.001; K = 32: +0.079; K = 64: +0.249 with
  unchanged −0.048 and re-mentioned −0.149). The calibration rule (K-Cal only, fixed 2026-12-18) picks K = 8 at both limits: +0.163 [0.134, 0.191] over K = 16 on
  changed facts, unchanged −0.005 [−0.016, 0.000], HotpotQA EM +0.012 [−0.004, 0.032]. PI-LLM was not run with K = 8. The method of record stays at 16.
- **Why, and how to see it in advance.** In these models the text of a user message is far more surprising than the same text in the model's own
  turn (5.1 and 6.1 nats on average; −0.02 to +0.24 in the ten models of the paper). The gate reads surprise, so it also opens on
  current values. The gap needs no labels. If it exceeds 0.5 nats, we do not recommend RII as it is. The check is one-sided: Muse has a small gap (0.06) and still gains nothing reliable.
  A test with the true answers shows two different limits. Perfect targeting in the same 16 heads helps Gemma 4 (latest value on top 0.545 → 0.821)
  but not Qwen3.8 (0.325 → 0.300), which needs all heads (0.733).
- **Attempts to repair the gate for these models** (development data only, all reported). (1) A text check on every mark and inhibition in all heads:
  it gained on single-step probes but cost Qwen3.8 half of its unchanged facts (1.00 → 0.45). (2) Surprise measured in the model's own turn, the text
  check, and the number of heads from the calibration set: changed facts fell by 0.083 on Qwen3.8, over our limit of 0.05. Many of these errors were
  explanations cut off at 16 tokens. (3) The same gate measured again on new data with the reply started: no harm on Qwen3.8 (changed facts −0.007,
  unchanged facts −0.008, HotpotQA 0.000), but no gain either (PI-LLM 0.402 → 0.404, our limit was +0.10). On Gemma 4 the interference is largely
  removed (PI-LLM 0.528 → 0.837, all ten streams better), with small losses on changed (−0.021) and unchanged facts (−0.019), but HotpotQA falls from
  0.717 to 0.650 (−0.067, over our limit of 0.05; 8 of 120 questions lost, none won). It therefore failed too and had no test on fresh data.
  On gpt-oss-20b the calibration rule switches RII off: even 16 heads break too many unchanged facts (0.844 → 0.741 on the calibration contexts read so far).
- **What the prediction of Proposition 2 is worth** (14 models, 4,942 questions; comparison made after the result). It is right for 91.0% of the questions; the best simpler rule, a cut-off on the trace
  fitted on other streams, for 77.6% (balanced accuracy 0.904 against 0.642). It is a rule about attention: the latest value leads in the 16 heads for 88% of the corrected errors and for 57% of the others, so it is
  neither required for a correction nor enough for one.
- **When inhibition acts.** Qwen2.5-7B keeps the full gain if inhibition acts only while it answers (changed facts 0.591 against 0.588) and none if only while it reads (0.349). Llama-3.1-8B needs both (0.650, 0.592, together 0.792).
- **A more selective trace (study SEL, two small models on a CPU).** An oracle that keeps only marks on superseded facts holds the gain on changed attributes (+0.220 over base) and removes the loss on valid ones (+0.051 over base; RII -0.173). Two of three registered predictions held. The third failed: a filter by the asked attribute gives back 55% of what the oracle gives back, and less than half was predicted. None of the filters is a usable method.
- **Statistics.** Paired percentile bootstrap with 10,000 resamples, clustered by context or stream.

## All planned tests
<!-- LEDGER:BEGIN -->
126 tests in 28 blocks. 101 passed and 25 failed. After Holm's correction over all 126, 94 of the 101 passes remain. The seven that do not are RII against chain-of-thought, the HotpotQA check for Qwen3-8B, the BABILong check on people who did not move, one test of a variant we did not adopt, the comparison with a broken recency rule on Llama-3.1-8B, the predicted loss on questions about the past, and the check of gpt-oss-20b after full thinking.

U is RII as in the paper. P, V and F2 name earlier gated versions, `rii:20` the first version, RT the random-position control.

| Block | Test | Estimate | 95% interval | Criterion | Result | p | Holm |
|---|---|---|---|---|---|---|---|
| **C** | *First version of RII (no gate), Qwen2.5-7B* | | | | | | |
| | H1 PI seeds 100-119 rii:20 - base | +0.303 | [+0.212, +0.395] | > 0 | pass | <0.0001 | yes |
| | H2 rii:20 - rand heads | +0.290 | [+0.198, +0.383] | > 0 | pass | <0.0001 | yes |
| | H2 rii:20 - recency | +0.230 | [+0.133, +0.323] | > 0 | pass | <0.0001 | yes |
| | H2 rii:20 - all-heads | +0.246 | [+0.126, +0.351] | > 0 | pass | <0.0001 | yes |
| | H2b rii:20 - ablation (amendment) | +0.314 | [+0.223, +0.403] | > 0 | pass | <0.0001 | yes |
| | C4 GSM8K harm (margin -0.03) | −0.105 |  | > −0.030 | **fail** | 1.000 | – |
| | C4 HotpotQA harm (margin -0.03) | −0.060 |  | > −0.030 | **fail** | 1.000 | – |
| | C4 MMLU harm (margin -0.03) | −0.036 |  | > −0.030 | **fail** | 1.000 | – |
| **R** | *First version on official FactConsolidation* | | | | | | |
| | R1 FC sh conflict rii:20 - base | +0.051 | [−0.025, +0.127] | > 0 | **fail** | 0.094 | – |
| **F** | *First gated version* | | | | | | |
| | F1 FC-fresh conflict | +0.167 | [+0.147, +0.185] | > 0 | pass | <0.0001 | yes |
| | F2 PI U=24 | +0.513 | [+0.370, +0.648] | > 0 | pass | <0.0001 | yes |
| **G** | *Second gated version* | | | | | | |
| | G1 FC-fresh v2 conflict | +0.243 | [+0.206, +0.275] | > 0 | pass | <0.0001 | yes |
| | G2 HotpotQA | −0.004 | [−0.020, +0.012] | > −0.050 | pass | <0.0001 | yes |
| | G3 FC-fresh v2 static | −0.007 | [−0.031, +0.014] | > −0.050 | pass | <0.0001 | yes |
| **H** | *Second gated version on more models* | | | | | | |
| | H1 FC v2 conflict Mistral | +0.332 | [+0.308, +0.356] | > 0 | pass | <0.0001 | yes |
| | H1 FC v2 conflict Qwen14B | +0.167 | [+0.141, +0.196] | > 0 | pass | <0.0001 | yes |
| | H2 HotpotQA Llama | +0.009 | [+0.001, +0.017] | > −0.050 | pass | <0.0001 | yes |
| | H2 HotpotQA Mistral | −0.005 | [−0.016, +0.006] | > −0.050 | pass | <0.0001 | yes |
| | H2 HotpotQA Qwen14B | +0.014 | [+0.002, +0.027] | > −0.050 | pass | <0.0001 | yes |
| | H3 FC v2 static Mistral | −0.014 | [−0.031, +0.000] | > −0.050 | pass | <0.0001 | yes |
| | H3 FC v2 static Qwen14B | −0.007 | [−0.017, +0.000] | > −0.050 | pass | <0.0001 | yes |
| | H4 official MAB conflict pooled | +0.110 | [+0.064, +0.156] | > 0 | pass | <0.0001 | yes |
| **I** | ***RII as in the paper**, Qwen2.5-7B* | | | | | | |
| | I1 PI seeds 400-419 | +0.715 | [+0.655, +0.771] | > 0 | pass | <0.0001 | yes |
| | I2 FC v3 conflict | +0.238 | [+0.195, +0.277] | > 0 | pass | <0.0001 | yes |
| | I3 HotpotQA | −0.016 | [−0.034, +0.002] | > −0.050 | pass | 0.0001 | yes |
| | I4 FC v3 static | −0.011 | [−0.032, +0.000] | > −0.050 | pass | <0.0001 | yes |
| **J** | *RII on official MemoryAgentBench* | | | | | | |
| | J1 official MAB conflict 5 strata | +0.181 | [+0.125, +0.236] | > 0 | pass | <0.0001 | yes |
| | J2 official MAB multi-hop | +0.003 | [−0.018, +0.025] | > 0 | **fail** | 0.392 | – |
| **K** | *Variant with a lower cost (W, not adopted)* | | | | | | |
| | K1 static+rm W - U | +0.019 | [+0.005, +0.033] | > 0 | pass | 0.0039 | **no** |
| | K2 PI W - base | +0.393 | [+0.299, +0.488] | > 0 | pass | <0.0001 | yes |
| | K3 FC-synth conflict W - base | +0.073 | [+0.048, +0.098] | > 0 | pass | <0.0001 | yes |
| | K4 HotpotQA W | −0.003 | [−0.020, +0.014] | > −0.050 | pass | <0.0001 | yes |
| **L** | *Prompting and random-head controls, Qwen3-8B* | | | | | | |
| | L1 MAB U - newest-first | +0.174 | [+0.073, +0.275] | > 0 | pass | 0.0004 | yes |
| | L2 MAB U - CoT | +0.128 | [+0.018, +0.229] | > 0 | pass | 0.0087 | **no** |
| | L3 MAB U+CoT - CoT | −0.037 | [−0.156, +0.083] | > 0 | **fail** | 0.728 | – |
| | L4 FC v3 U - random heads | +0.369 | [+0.331, +0.403] | > 0 | pass | <0.0001 | yes |
| | L5a Qwen3-8B FC v3 conflict | +0.165 | [+0.142, +0.186] | > 0 | pass | <0.0001 | yes |
| | L5b Qwen3-8B HotpotQA | −0.029 | [−0.045, −0.013] | > −0.050 | pass | 0.0050 | **no** |
| **M** | *Gemma-3-12B* | | | | | | |
| | M1 Gemma12B FC v3 conflict | +0.027 | [−0.003, +0.060] | > 0 | **fail** | 0.046 | – |
| | M2 Gemma12B HotpotQA | −0.005 | [−0.019, +0.009] | > −0.050 | pass | <0.0001 | yes |
| **N** | *Qwen3-30B-A3B* | | | | | | |
| | N1 Qwen3-30B FC v3 conflict | +0.142 | [+0.100, +0.188] | > 0 | pass | <0.0001 | yes |
| | N2 Qwen3-30B PI | +0.322 | [+0.143, +0.480] | > 0 | pass | <0.0001 | yes |
| | N3 Qwen3-30B HotpotQA | +0.001 | [−0.011, +0.013] | > −0.050 | pass | <0.0001 | yes |
| **O** | *Number of updates per key* | | | | | | |
| | O1 PI dose mean | +0.573 | [+0.502, +0.651] | > 0 | pass | <0.0001 | yes |
| | O2 PI dose slope | +0.008 | [−0.032, +0.050] | > 0 | **fail** | 0.351 | – |
| | O3 PI at 64 updates | +0.557 | [+0.415, +0.665] | > 0 | pass | <0.0001 | yes |
| **Q** | *Mechanism, six models* | | | | | | |
| | Q1 attention share pooled | +0.603 | [+0.586, +0.621] | > 0 | pass | <0.0001 | yes |
| | Q2 share Qwen7B | +0.574 | [+0.528, +0.617] | > 0 | pass | <0.0001 | yes |
| | Q2 share Mistral | +0.606 | [+0.560, +0.648] | > 0 | pass | <0.0001 | yes |
| | Q2 share Llama | +0.542 | [+0.513, +0.576] | > 0 | pass | <0.0001 | yes |
| | Q2 share Qwen3-8B | +0.656 | [+0.615, +0.696] | > 0 | pass | <0.0001 | yes |
| | Q2 share Gemma12B | +0.602 | [+0.545, +0.655] | > 0 | pass | <0.0001 | yes |
| | Q2 share Qwen14B | +0.639 | [+0.603, +0.678] | > 0 | pass | <0.0001 | yes |
| | Q3 oracle trace causal | +0.188 | [+0.169, +0.206] | > 0 | pass | <0.0001 | yes |
| **V** | *Random positions, instructions, BABILong* | | | | | | |
| | V-B1 FC conflict U - random targets (Q7+M7) | +0.148 | [+0.113, +0.177] | > 0 | pass | <0.0001 | yes |
| | V-B2 PI U - random targets (Q7+Q14) | +0.442 | [+0.345, +0.534] | > 0 | pass | <0.0001 | yes |
| | V-C1 PI U - base with instr (4 models) | +0.353 | [+0.273, +0.433] | > 0 | pass | <0.0001 | yes |
| | V-C2 PI U with instr - base with instr (4 models) | +0.546 | [+0.465, +0.616] | > 0 | pass | <0.0001 | yes |
| | V-A1 BABILong qa1 conflict (5 strata) | +0.037 | [+0.019, +0.057] | > 0 | pass | <0.0001 | yes |
| | V-A2 BABILong qa1 static (5 strata) | −0.030 | [−0.049, −0.013] | > −0.050 | pass | 0.015 | **no** |
| | V-A3 BABILong qa3 4k (4 models) | +0.001 | [−0.018, +0.020] | > −0.050 | pass | <0.0001 | yes |
| **P29C** | *Trace applied in all heads, Llama-3.1-8B (not adopted)* | | | | | | |
| | C1 PI 1000-1019 X - U' (Llama) | +0.333 | [+0.153, +0.511] | > 0 | pass | 0.0001 | yes |
| | C2 FC v3 conflict X - base (Llama) | +0.398 | [+0.329, +0.470] | > 0 | pass | <0.0001 | yes |
| | C3 FC v3 static X - base (Llama) | −0.058 | [−0.095, −0.021] | > −0.050 | **fail** | 0.664 | – |
| | C4 HotpotQA X - base (Llama) | −0.024 | [−0.041, −0.008] | > −0.050 | pass | 0.0010 | yes |
| **X** | *Llama-3.3-70B* | | | | | | |
| | X1 FC v3 conflict Llama-3.3-70B AWQ | +0.138 | [+0.107, +0.170] | > 0 | pass | <0.0001 | yes |
| | X2 HotpotQA Llama-3.3-70B AWQ | +0.005 | [−0.002, +0.012] | > −0.050 | pass | <0.0001 | yes |
| **B** | *Published baselines H2O and DoLa* | | | | | | |
| | B1 FC v3 conflict U - H2O* (3 models) | +0.390 | [+0.361, +0.418] | > 0 | pass | <0.0001 | yes |
| | B2 FC v3 conflict U - DoLa* (3 models) | +0.338 | [+0.314, +0.360] | > 0 | pass | <0.0001 | yes |
| | B3 PI 1200-1219 U - H2O* (3 models) | +0.257 | [+0.206, +0.309] | > 0 | pass | <0.0001 | yes |
| | B4 PI 1200-1219 U - DoLa* (3 models) | +0.258 | [+0.206, +0.310] | > 0 | pass | <0.0001 | yes |
| **Y** | *Qwen2.5-72B* | | | | | | |
| | Y1 FC v3 conflict Qwen2.5-72B AWQ | +0.069 | [+0.051, +0.097] | > 0 | pass | <0.0001 | yes |
| | Y2 PI 1300-1319 Qwen2.5-72B AWQ | +0.208 | [+0.168, +0.247] | > 0 | pass | <0.0001 | yes |
| | Y3 HotpotQA Qwen2.5-72B AWQ | +0.000 | [−0.009, +0.009] | > −0.050 | pass | <0.0001 | yes |
| **SB** | *StateBench* | | | | | | |
| | SB1 StateBench aperiodic pooled 6 models | +0.033 | [+0.023, +0.044] | > 0 | pass | <0.0001 | yes |
| | SB2 StateBench r-trivial pooled 6 models | −0.002 | [−0.004, +0.000] | > −0.050 | pass | <0.0001 | yes |
| **FP** | *Paraphrased updates (FC-Para)* | | | | | | |
| | FP1 FC-para (paraphrased updates) conflict pooled 5 models | +0.188 | [+0.174, +0.203] | > 0 | pass | <0.0001 | yes |
| | FP2 FC-para static pooled 5 models | −0.010 | [−0.019, +0.000] | > −0.050 | pass | <0.0001 | yes |
| **OK** | *OAKS-Novel* | | | | | | |
| | OK1 OAKS-Novel updated items pooled 5 models | +0.003 | [−0.008, +0.015] | > 0 | **fail** | 0.305 | – |
| | OK2 OAKS-Novel non-updated items pooled 5 models | −0.005 | [−0.009, −0.000] | > −0.050 | pass | <0.0001 | yes |
| **T1** | *Gemma-3-27B on PI-LLM; HotpotQA with the final method* | | | | | | |
| | T1-1 PI 500-509 Gemma-3-27B | +0.574 | [+0.489, +0.659] | > 0 | pass | <0.0001 | yes |
| | T1-2 HotpotQA Gemma-3-27B | +0.000 | [−0.010, +0.010] | > −0.050 | pass | <0.0001 | yes |
| | T1-3 HotpotQA Qwen2.5-14B | −0.002 | [−0.015, +0.011] | > −0.050 | pass | <0.0001 | yes |
| | T1-4 HotpotQA Mistral-7B | −0.010 | [−0.025, +0.005] | > −0.050 | pass | <0.0001 | yes |
| | T1-5 HotpotQA Llama-3.1-8B | +0.000 | [−0.011, +0.010] | > −0.050 | pass | <0.0001 | yes |
| **RV** | *Simple rules in the same heads (counting, recency); kinds of updates (FC-Sel)* | | | | | | |
| | RV1 PI, RII - counting in the same heads, Qwen2.5-7B | +0.385 | [+0.233, +0.539] | > 0 | pass | <0.0001 | yes |
| | RV1 PI, RII - counting in the same heads, Llama-3.1-8B | −0.130 | [−0.226, −0.028] | > 0 | **fail** | 0.995 | – |
| | RV2 updated facts, RII - counting in the same heads, Qwen2.5-7B | +0.145 | [+0.107, +0.184] | > 0 | pass | <0.0001 | yes |
| | RV2 updated facts, RII - counting in the same heads, Llama-3.1-8B | +0.090 | [+0.052, +0.124] | > 0 | pass | <0.0001 | yes |
| | RV3 PI, RII - recency in the same heads (first form), Qwen2.5-7B | +0.337 | [+0.248, +0.422] | > 0 | pass | <0.0001 | yes |
| | RV3 PI, RII - recency in the same heads (first form), Llama-3.1-8B (uninformative, control broken) | +0.091 | [+0.026, +0.167] | > 0 | pass | 0.0057 | **no** |
| | RV4 updated facts, RII - recency in the same heads (first form), Qwen2.5-7B | +0.186 | [+0.148, +0.222] | > 0 | pass | <0.0001 | yes |
| | RV4 updated facts, RII - recency in the same heads (first form), Llama-3.1-8B (uninformative, control broken) | +0.792 | [+0.762, +0.817] | > 0 | pass | <0.0001 | yes |
| | RV3s PI, RII - recency sparing the first tokens, Qwen2.5-7B | +0.559 | [+0.396, +0.707] | > 0 | pass | <0.0001 | yes |
| | RV3s PI, RII - recency sparing the first tokens, Llama-3.1-8B | −0.241 | [−0.374, −0.122] | > 0 | **fail** | 1.000 | – |
| | RV4s updated facts, RII - recency sparing the first tokens, Qwen2.5-7B | +0.101 | [+0.072, +0.128] | > 0 | pass | <0.0001 | yes |
| | RV4s updated facts, RII - recency sparing the first tokens, Llama-3.1-8B | +0.316 | [+0.278, +0.350] | > 0 | pass | <0.0001 | yes |
| | RV5 FC-Sel replaced facts pooled 4 models | +0.296 | [+0.265, +0.328] | > 0 | pass | <0.0001 | yes |
| | RV6 FC-Sel repeated facts pooled 4 models | +0.047 | [+0.021, +0.073] | > −0.050 | pass | <0.0001 | yes |
| | RV7 FC-Sel added facts pooled 4 models | −0.188 | [−0.220, −0.155] | > −0.050 | **fail** | 1.000 | – |
| | RV8 FC-Sel questions about the past, predicted loss (base - RII) | +0.075 | [+0.017, +0.138] | > 0 | pass | 0.0076 | **no** |
| **S** | *gpt-oss-20b and Muse-Glimmer-30B, direct answers* | | | | | | |
| | S1 updated facts gpt-oss-20b | +0.094 | [+0.055, +0.138] | > 0 | pass | <0.0001 | yes |
| | S2 PI gpt-oss-20b (strict scorer reads no answer in either arm) | +0.000 | [+0.000, +0.000] | > 0 | **fail** | 0.500 | – |
| | S3 HotpotQA gpt-oss-20b | −0.001 | [−0.017, +0.015] | > −0.050 | pass | <0.0001 | yes |
| **PF** | *gpt-oss-20b and Muse-Glimmer-30B on PI-LLM with the first words of the reply given* | | | | | | |
| | PF1 PI gpt-oss-20b, reply started for both arms | −0.026 | [−0.098, +0.043] | > 0 | **fail** | 0.765 | – |
| **W** | *RII only for the answer, after thinking* | | | | | | |
| | W1 updated facts after 32, 64 or 128 thinking tokens, Qwen3-8B | +0.139 | [+0.109, +0.169] | > 0 | pass | <0.0001 | yes |
| | W2 updated facts after full thinking, Qwen3-8B | +0.006 | [+0.000, +0.017] | > −0.030 | pass | <0.0001 | yes |
| | W3 unchanged facts after full thinking, Qwen3-8B | +0.000 | [+0.000, +0.000] | > −0.030 | pass | <0.0001 | yes |
| | W1 updated facts after 32, 64 or 128 thinking tokens, gpt-oss-20b | +0.013 | [−0.015, +0.039] | > 0 | **fail** | 0.173 | – |
| | W2 updated facts after full thinking, gpt-oss-20b | −0.006 | [−0.022, +0.011] | > −0.030 | pass | 0.0022 | **no** |
| | W3 unchanged facts after full thinking, gpt-oss-20b | +0.000 | [+0.000, +0.000] | > −0.030 | pass | <0.0001 | yes |
| **X2** | *Paraphrased updates, models added later* | | | | | | |
| | Paraphrased updates gpt-oss-20b | +0.093 | [+0.066, +0.120] | > 0 | pass | <0.0001 | yes |
| | Paraphrased updates Gemma-3-12B | +0.079 | [+0.034, +0.118] | > 0 | pass | 0.0001 | yes |
| **NW** | *Newer models with RII unchanged: Qwen3.8-27B, Gemma-4-31B* | | | | | | |
| | NW1 updated facts Qwen3.8-27B | −0.021 | [−0.041, +0.000] | > 0 | **fail** | 0.978 | – |
| | NW2 PI Qwen3.8-27B | −0.100 | [−0.239, +0.074] | > 0 | **fail** | 0.895 | – |
| | NW3 HotpotQA Qwen3.8-27B | −0.002 | [−0.013, +0.009] | > −0.050 | pass | <0.0001 | yes |
| | NW1 updated facts Gemma-4-31B (base answers all 711 correctly) | −0.006 | [−0.010, −0.001] | > 0 | **fail** | 0.996 | – |
| | NW2 PI Gemma-4-31B | +0.063 | [−0.015, +0.146] | > 0 | **fail** | 0.063 | – |
| | NW3 HotpotQA Gemma-4-31B | −0.002 | [−0.013, +0.009] | > −0.050 | pass | <0.0001 | yes |
| **S** | *gpt-oss-20b and Muse-Glimmer-30B, direct answers* | | | | | | |
| | S1 updated facts Muse-Glimmer-30B | +0.001 | [−0.034, +0.042] | > 0 | **fail** | 0.479 | – |
| | S2 PI Muse-Glimmer-30B | +0.115 | [−0.052, +0.246] | > 0 | **fail** | 0.065 | – |
| | S3 HotpotQA Muse-Glimmer-30B | +0.005 | [−0.005, +0.016] | > −0.050 | pass | <0.0001 | yes |
| **PF** | *gpt-oss-20b and Muse-Glimmer-30B on PI-LLM with the first words of the reply given* | | | | | | |
| | PF2 PI Muse-Glimmer-30B, reply started for both arms | +0.089 | [−0.074, +0.211] | > 0 | **fail** | 0.110 | – |
| **X2** | *Paraphrased updates, models added later* | | | | | | |
| | Paraphrased updates Muse-Glimmer-30B | −0.042 | [−0.077, −0.006] | > 0 | **fail** | 0.990 | – |
| | Paraphrased updates Qwen3.8-27B | −0.038 | [−0.066, −0.010] | > 0 | **fail** | 0.996 | – |
| | Paraphrased updates Gemma-4-31B | +0.059 | [+0.028, +0.093] | > 0 | pass | 0.0002 | yes |
<!-- LEDGER:END -->

## What did not work
These results are part of the record. None of them is used as support in the paper.
- **The first version of RII** (no gate) reduced interference but harmed ordinary tasks: GSM8K −0.105, HotpotQA −0.060, MMLU −0.036. This
  led to the gate.
- **Multi-hop conflicts** in MemoryAgentBench: no gain (+0.003), with the base model near zero.
- **Slope of the decay.** RII raises accuracy at every number of updates, but accuracy still falls at the same rate (+0.008 per doubling,
  interval includes 0).
- **Gemma-3-12B on changed facts:** +0.027, interval includes 0. The base model is already at 0.854.
- **Narrative text (OAKS-Novel):** no gain on changed items (+0.003). At 100k tokens on Llama-3.1-8B the effect is negative (−0.028), and in
  an exploratory breakdown answerable items at 60–100k tokens lose 3 to 6 points.
- **LongMemEval knowledge updates:** +0.038, interval includes 0. **MemoryAgentBench at 32k tokens** with Qwen2.5-7B: no gain.
- **STALE (implicit updates):** a small gain (+0.026) that comes from a shift toward answering "yes", not from handling updates.
- **On top of chain-of-thought:** no additional gain (−0.037, interval includes 0).
- **Removing the cost on unchanged facts.** Inhibiting only while the old continuation is still likely reduced the cost by 0.019 but halved
  the PI-LLM gain. Sparing unsurprising tokens removed the cost and the benefit.
- **Extending the large PI-LLM gain to Llama and Mistral.** Applying the trace in all heads raised Llama-3.1-8B by a further 0.333 but failed
  on unchanged facts (−0.058, limit −0.05) and lost re-mentioned values (−0.43). Weaker settings did not solve this. On Mistral no setting
  was acceptable (unchanged facts 0.994 → 0.476 with all heads). Choosing heads by how much stale content they retrieve did not help
  either.
- **A gate without a repeated cue.** Triggering on surprising tokens rescued more PI-LLM in development (+0.770 against +0.457) but cost
  re-mentioned facts 0.13 to 0.17 and collapsed generation on Llama.
- **Added facts.** When a person is mentioned again with a different kind of fact (a job, a sport), RII treats the old and still valid fact as
  outdated. On FC-Sel it loses 0.188 on such questions over four models, and 0.075 on questions about the past (Qwen2.5-14B).
  We tried to repair this by comparing the old and the new sentence inside the model before inhibiting. On development data the best of 180 settings
  still inhibited 35% of the added-fact matches (our limit was 25%), so it was not tested further (branch `compete-dev`).
- **Simple rules on Llama-3.1-8B.** On PI-LLM, counting repeats in the same heads beats RII by 0.130, and a recency rule beats it by 0.241. On
  changed facts RII is better than both, and on Qwen2.5-7B it is better than both on both tasks.
- **gpt-oss-20b on StateBench.** No gain on reassigned variables (−0.025, interval includes 0) and a clear loss on the control questions
  (0.931 → 0.825, −0.106). The six models tested earlier gain 0.033 and stay level on the control (−0.002).
- **gpt-oss-20b on PI-LLM.** The model refuses most streams or answers in tables that the planned scorer does not read (0.000 with and without RII).
  We repeated the test with the first words of the reply given to both arms, so that the model follows the requested format. It stays near zero
  (0.098 → 0.072, −0.026, interval includes 0). With RII, outdated values become rarer, but the model leaves the value empty instead.
- **Head count.** 16 heads is a safe middle, not the best value for each model: more heads often gain more and also cost more. The automatic choice
  (conformal risk control) keeps its bound on side effects, but usually gives up much of the gain. It beats 16 heads for Qwen2.5-14B (10% limit, +0.086)
  and for Muse-Glimmer-30B (both limits, +0.163); it costs Mistral-7B 0.347 and switches RII off for Llama-3.1-8B.
- **Thinking on demand.** We tried to use RII's trace to decide when a model should think. On development data the trace separates changed from
  unchanged facts in Qwen3-8B (AUROC 0.841) but not in gpt-oss-20b (0.532), so the idea was dropped before any test.
- **Reasoning models.** A model that can think for long enough resolves most changed facts by itself: 0.900 for Qwen3-8B and 0.922 for gpt-oss-20b,
  against 0.333 and 0.428 for RII without thinking. RII does not replace thinking. Used only for the answer, after the model has read and thought
  without RII, it adds 0.139 [0.109, 0.169] on changed facts for Qwen3-8B when thinking stops after 32 to 128 tokens, and changes nothing
  after full thinking. For gpt-oss-20b the gain with short thinking is not significant (+0.013 [−0.015, 0.039]), and after full thinking
  re-mentioned facts lose 0.085 [0.018, 0.182].
  RII during the whole reasoning of gpt-oss-20b does slightly worse (−0.034 on changed and −0.037 on unchanged facts), so it should be off there.
  On PI-LLM with thinking on, Qwen3-8B rarely finishes the stream within 10,240 tokens, and our check that RII's code matches standard attention
  in this mode failed (gap 0.167, limit 0.10). That run says nothing about RII with reasoning.

## Additional experiments (2026-12-21)
An external review asked for more evidence on six points. What we ran is in PREREGISTRATION RV (`docs/rii.md`); every result is listed here
whatever it is. What we did not run:
- **SleepGate** (a trained forgetting module) is not compared: it needs training, and RII is training-free.
- **The oracle by token type** (inhibiting only entity, relation or value tokens) was not run; the oracle of the paper inhibits whole stale facts.

What we ran (all reported; none of it is in the Holm audit):
- **Updates mixed with added facts (FC-Mix).** 24 people per context are named three more times; a share p of these mentions are updates, the rest add
  facts of a new kind. Over four models, RII − base on all questions is −0.101 at p = 0, +0.014, +0.035, +0.107, and +0.147 at p = 1. Break-even
  p* = 0.33 [0.28, 0.38] (Qwen2.5-7B 0.22, Qwen2.5-14B 0.34, Llama-3.1-8B 0.39, Mistral-7B 0.42). Attributes that stay valid lose 0.07 to 0.13 at
  every p. RII helps only where a repeated cue usually announces an update.
- **Which parts are needed.** Without any gate, Qwen2.5-7B loses 0.162 on changed facts and Llama-3.1-8B stops answering in the requested format
  (0 on every task). Without the surprisal filter, Qwen2.5-7B loses 0.093 on changed facts; Llama-3.1-8B is equal on changed facts and better on
  PI-LLM (+0.104 with the strict score, +0.033 and not significant when plain lists are also read, see below). The sink rule makes no difference on
  Qwen2.5-7B and breaks Llama-3.1-8B's format (as on development data): none of the 947 FC-Fresh answers contains the correct value.
- **Muse-Glimmer-30B with 8 heads** (picked by the calibration rule on K-Cal; secondary, the method stays at 16 heads). PI-LLM 0.400 → 0.772, +0.372
  [0.283, 0.483] (16 heads: 0.515). FC-Para changed facts 0.481 → 0.558, +0.077 [0.041, 0.113] (16 heads: 0.439); unchanged facts stay at 1.000,
  re-mentioned facts −0.021 (interval reaches 0). The same rule costs Mistral-7B most of its gain and switches RII off for Llama-3.1-8B.
- **Answer format in PI-LLM (post hoc, `scripts/pi_tolerant.py`).** The scorer of record reads only "The current value of X is Y". Llama-3.1-8B and
  Gemma-3-12B sometimes write "key: value" lists, which then count as wrong in both arms. Reading them too changes no conclusion: Llama +0.091 → +0.098,
  Gemma-3-12B +0.398 → +0.485, the other twelve models unchanged. On Llama, counting no longer beats RII significantly (+0.061); recency still does (+0.170).
- **Cost (three repeats, one A6000).** Reading a context takes 2.4 times as long at 4k tokens and 3.1 times at 100k; writing the answer 1.1 to 1.3 times;
  extra memory at most 4.1 GiB.
- **Cost against reasoning (Qwen3-8B, one A6000, 7.6k tokens).** RII without reasoning: 0.333 on changed facts at 4.8 s per question. Reasoning:
  0.111 at 64 tokens (4.9 s), 0.417 at 128 tokens (7.2 s), 0.861 at 256 tokens (11.7 s), 0.900 unlimited (22.4 s). RII is the cheap option, not a
  replacement for reasoning. Our first run of this analysis counted unlimited reasoning as zero tokens (a bug, fixed before use).

## Additional experiments (2026-12-22)
Plans were written before the runs (PREREGISTRATIONS MA, NS, MC and RW in `docs/rii.md`). None of these tests is in the Holm audit above.
- **Does Proposition 2 predict what RII does? (MA, 14 models, 368 questions each)** All three predictions held. The sign of the log odds computed from the attention
  *without* RII agrees with the measured one in 91.0% [90.2, 91.7] of the questions (limit 85%). It separates corrected from uncorrected errors (AUROC 0.718
  [0.692, 0.742]), but the margin alone does so better by 0.059. The predicted gain in order goes with the PI-LLM gain (Spearman 0.62, limit 0.5). Found afterwards: the three
  models that fail the check have the three lowest predicted shares; within the other eleven the correlation is only 0.22.
- **Can the sink rule be left out? (NS, 11 models)** No: the prediction failed. The loss had to stay within 0.05 on FC-Fresh and 0.10 on PI-LLM in every model; this held only in Qwen3.8-27B and
  Gemma-4-31B, where RII does not help anyway. Eight of eleven models get significantly worse on at least one task (largest: Mistral-7B, changed facts 0.692 → 0.473), none significantly better. Unchanged facts are
  not affected, and most of the gain remains without the rule. The method and the main numbers stay as they were.
- **Chats (MC, MemConflict, 6 models, 30 simulated users, 556 questions).** Changed values: +0.039 [0.022, 0.055]. Preferences that still hold: -0.075 [-0.093, -0.055]. Both stay inside the limits set before the run
  (gain above 0; loss below 0.10), but over all questions there is no net change (-0.012 [-0.029, 0.005]). RII is therefore not recommended for chats with many similar facts that stay valid. A profile written first
  does as well on changed values and loses 0.479 on preferences; 141 of 360 profiles reached the 1,500-token limit. Found afterwards: with a looser score the loss is 0.065 (`scripts/mc_lenient.py`, `scripts/mc_post.py`).
- **Rewriting the context first (RW, 5 models, FC-Fresh).** The model writes a clean list with only the newest facts and answers from it. Changed facts: 0.361 [0.314, 0.414]
  below RII and 0.093 [0.061, 0.129] below no intervention, at 223 to 469 s per context (RII adds 2 to 3 s). The models mostly copy the old facts along. 11 of 45 texts reached the length limit; the
  order of the methods is the same without them. One prompt and one pass were tried; a larger writer may do better.
