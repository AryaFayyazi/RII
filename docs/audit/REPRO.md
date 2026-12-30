# Reproducibility index for RII (generated 2026-12-09 from the job queue; one row per completed GPU task)

Each task script is copied verbatim to docs/audit/tasks/. Run one with `bash docs/audit/tasks/<name>.sh` on a 1-GPU node
(tasks that set RIF_DEVMAP or say 2 GPUs need two). Bars and analysis commands for each preregistration are in docs/rii.md; the
primary-test table with Holm correction is docs/audit/primary_tests_holm.csv (scripts/holm_audit.py). Results are in
/path/to/results/rii ($O).

| task | header | outputs |
|---|---|---|
| 28_rii_diag | EXPLORATORY dev diagnostic: sources of inhibition on latest vs previous values | /path/to/results/rii/diag_base_dev.json /path/to/results/rii/diag_rii20_dev.json  |
| 28_rii_pe_dev | EXPLORATORY dev: prediction-error-gated RII | /path/to/results/rii/p3_pe_q7.json  |
| 28_rii_sinkdiag | EXPLORATORY diagnostic (dev seed 0): trace mass on attention sinks, Qwen vs Llama |  |
| 28_rii_split_dev | EXPLORATORY dev: split online | /path/to/results/rii/p4_split_q7.json  |
| 29_rii_dev_abl | dev (descriptive) head ablation, amendment A1 | /path/to/results/rii/p3_abl_q7.json  |
| 29_rii_gate_dev | EXPLORATORY dev (seeds 0-4): prediction-gated RII (reconsolidation gate); gpe:20 = consistency check | /path/to/results/rii/p5_gate_q7.json  |
| 29_rii_gate_fcdev | EXPLORATORY dev (FC-fresh contexts 0-7): plain vs prediction-gated RII | /path/to/results/rii/ffdev_q7.json  |
| 29_rii_p6_fc | EXPLORATORY dev P6 (FC-fresh contexts 0-7, + qs_rm): cue-gated RII | /path/to/results/rii/ffdev_q7.json  |
| 29_rii_p6_pi | EXPLORATORY dev P6 (seeds 0-4): cue-gated RII | /path/to/results/rii/p6_cue_q7.json  |
| 29_rii_p7_l8 | EXPLORATORY Llama dev (seeds 0-4): does excluding attention sinks from the trace fix RII on Llama? | /path/to/results/rii/p7_l8_ns0.json /path/to/results/rii/p7_l8_ns4.json  |
| 29_rii_p8_sink | EXPLORATORY dev P8 (Qwen, PI seeds 0-4 and FC-fresh dev ctx 0-7): is the RII gain old-value inhibiti | p8_ff_ns4.json p8_ff_only4.json p8_q7_ns4.json p8_q7_only4.json  |
| 30_rii_c1a | CONFIRMATION C1 (preregistered cf641f1) seeds 100-109 | /path/to/results/rii/c1a_q7.json  |
| 30_rii_c1b | CONFIRMATION C1 (preregistered cf641f1) seeds 110-119 | /path/to/results/rii/c1b_q7.json  |
| 30_rii_c1c | CONFIRMATION C1 amendment A1: abl | /path/to/results/rii/c1c_q7.json  |
| 30_rii_p9_harm_a | EXPLORATORY dev P9 (Qwen): which RII variant avoids the C4 harm on ordinary tasks? DEV samples only  | p9_gsm_dev_a.json p9_hot_dev.json p9_hot_dev_ns4.json  |
| 30_rii_p9_harm_b | EXPLORATORY dev P9 (Qwen): which RII variant avoids the C4 harm on ordinary tasks? DEV samples only  | p9_gsm_dev_b.json p9_gsm_dev_ns4.json  |
| 30_rii_r1_fc_sh_6k | PREREG R (cdfb9a5) FactConsolidation sh_6k | /path/to/results/rii/r_fc_sh_6k_q7.json  |
| 30_rii_r2_fc_mh_6k | PREREG R (cdfb9a5) FactConsolidation mh_6k | /path/to/results/rii/r_fc_mh_6k_q7.json  |
| 30_rii_r3_fc_sh_32k | PREREG R (cdfb9a5) FactConsolidation sh_32k | /path/to/results/rii/r_fc_sh_32k_q7.json  |
| 30_rii_r4_fc_mh_32k | PREREG R (cdfb9a5) FactConsolidation mh_32k | /path/to/results/rii/r_fc_mh_32k_q7.json  |
| 30_rii_r_lme_a | PREREG R4 LongMemEval KU | /path/to/results/rii/r_lme_a_q7.json  |
| 30_rii_r_lme_b | PREREG R4 LongMemEval KU | /path/to/results/rii/r_lme_b_q7.json  |
| 30_rii_tracediag | EXPLORATORY diagnostic (PI dev seeds 0-2): which query regions / cue levels carry the stale-vs-lates |  |
| 31_rii_lheads | C5 Llama-3.1-8B-Instruct induction heads | /path/to/results/rii/l8_heads.pt  |
| 31_rii_p10_pe | EXPLORATORY dev P10: pe-gated RII with/without sink exclusion (Qwen PI dev, FC-fresh dev; Llama PI d | ffdev_q7.json p10_ff_pe_ns4.json p10_l8_pe_ns4.json p10_q7_pe_ns4.json  |
| 31_rii_p11_cw_fc | EXPLORATORY dev P11 (Qwen): cue-window gate cwMdD (j within D tokens after an earlier occurrence of  | ffdev_q7.json p11_hot_dev.json  |
| 31_rii_p11_cw_pi | EXPLORATORY dev P11 (Qwen): cue-window gate cwMdD (j within D tokens after an earlier occurrence of  | p11_cw_q7.json  |
| 32_rii_c5a | CONFIRMATION C5 Llama transfer (preregistered cf641f1) | /path/to/results/rii/c5a_l8.json  |
| 32_rii_c5b | CONFIRMATION C5 Llama transfer (preregistered cf641f1) | /path/to/results/rii/c5b_l8.json  |
| 32_rii_c5c | CONFIRMATION C5 amendment A1: abl | /path/to/results/rii/c5c_l8.json  |
| 32_rii_p12_fc | EXPLORATORY dev P12: cue-window gate, larger beta / window (dev data only; selection rule S applies) | p12_ff_dev.json  |
| 32_rii_p12_hot | EXPLORATORY dev P12: cue-window gate, larger beta / window (dev data only; selection rule S applies) | p12_hot_dev.json  |
| 32_rii_p12_pi | EXPLORATORY dev P12: cue-window gate, larger beta / window (dev data only; selection rule S applies) | p12_cw_l8.json p12_cw_q7.json  |
| 32_rii_r5_fc_sh_6k | PREREG R5 Llama FC sh_6k | /path/to/results/rii/r5_fc_sh_6k_l8.json  |
| 33_rii_c4_gsm8k | CONFIRMATION C4 harm (preregistered cf641f1) | /path/to/results/rii/c4_gsm8k_q7.json  |
| 33_rii_c4_hotpot | CONFIRMATION C4 harm (preregistered cf641f1) | /path/to/results/rii/c4_hotpot_q7.json  |
| 33_rii_c4_mmlu | CONFIRMATION C4 harm (preregistered cf641f1) | /path/to/results/rii/c4_mmlu_q7.json  |
| 33_rii_s_gsm | Selection rule S step 3: GSM8K-dev check (n=60) of the rule-S winner g:cw3d4:40:src (dev samples onl | s_gsm_dev.json  |
| 34a_rii_p13_pi_q7 | EXPLORATORY dev P13 (2026-12-06): frozen-trace cue-window RII (gate part frz: generated tokens add n | p13_pi_q7.json  |
| 34b_rii_p13_ff_a | EXPLORATORY dev P13 (2026-12-06): frozen-trace cue-window RII (gate part frz: generated tokens add n | p13_ff_a.json  |
| 34c_rii_p13_hot | EXPLORATORY dev P13 (2026-12-06): frozen-trace cue-window RII (gate part frz: generated tokens add n | p13_hot_dev.json  |
| 34d_rii_p13_ff_b | EXPLORATORY dev P13 (2026-12-06): frozen-trace cue-window RII (gate part frz: generated tokens add n | p13_ff_b.json  |
| 34e_rii_p13_pi_l8 | EXPLORATORY dev P13 (2026-12-06): frozen-trace cue-window RII (gate part frz: generated tokens add n | p13_pi_l8.json  |
| 34_rii_c2a | CONFIRMATION C2 U=48 (preregistered cf641f1) | /path/to/results/rii/c2a_q7.json  |
| 34_rii_c2b | CONFIRMATION C2 U=8,16 and C3 U=1,2 (preregistered cf641f1) | /path/to/results/rii/c2b_q7.json  |
| 35a_rii_s_gsm_frz | Rule S step 3 for the updated winner g:cw3d4+frz:40:src (frz added post hoc): GSM8K-dev (n=60). | s_gsm_dev_frz.json  |
| 35b_rii_inhdiag | EXPLORATORY diagnostic (PI dev seeds): where does the final inhibition land (key / colon / value / s |  |
| 35_rii_r_lme_judge | PREREG R4 judge |  |
| 36a_rii_p14_pi_q7 | EXPLORATORY dev P14 (2026-12-06): cue-window RII + sink co-inhibition (gate parts sk4 / csk4). Dev d | p14_pi_q7.json  |
| 36b_rii_p14_hot | EXPLORATORY dev P14 (2026-12-06): cue-window RII + sink co-inhibition (gate parts sk4 / csk4). Dev d | p14_hot_dev.json  |
| 36c_rii_p14_ff_a | EXPLORATORY dev P14 (2026-12-06): cue-window RII + sink co-inhibition (gate parts sk4 / csk4). Dev d | p14_ff_a.json  |
| 36d_rii_p14_ff_b | EXPLORATORY dev P14 (2026-12-06): cue-window RII + sink co-inhibition (gate parts sk4 / csk4). Dev d | p14_ff_b.json  |
| 36e_rii_p14_pi_l8 | EXPLORATORY dev P14 (2026-12-06): cue-window RII + sink co-inhibition (gate parts sk4 / csk4). Dev d | p14_pi_l8.json  |
| 37_rii_s_gsm_csk | Rule S step 3 for the updated pick g:cw3d4+frz+csk4:80:src (frz/csk added post hoc): GSM8K-dev (n=60 | s_gsm_dev_csk.json  |
| 38a_rii_p15_pi_q7 | EXPLORATORY dev P15 (2026-12-06): capped sink co-inhibition (gate part capX: sink bias <= X logits). | p15_pi_q7.json  |
| 38b_rii_p15_pi_l8 | EXPLORATORY dev P15 (2026-12-06): capped sink co-inhibition (gate part capX: sink bias <= X logits). | p15_pi_l8.json  |
| 38c_rii_p15_ff | EXPLORATORY dev P15 (2026-12-06): capped sink co-inhibition (gate part capX: sink bias <= X logits). | p15_ff_dev.json  |
| 38d_rii_p15_hot | EXPLORATORY dev P15 (2026-12-06): capped sink co-inhibition (gate part capX: sink bias <= X logits). | p15_hot_dev.json  |
| 39a_rii_p16_pi_l8 | EXPLORATORY dev P16 (2026-12-06, post hoc): top-16 induction heads restricted to layers >= L//3 (*_h | p16_pi_l8.json  |
| 39b_rii_p16_mix | EXPLORATORY dev P16 (2026-12-06, post hoc): top-16 induction heads restricted to layers >= L//3 (*_h | p16_pi_l8_ns4.json p16_pi_q7.json  |
| 40a_F_pi_q7_a | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_pi_q7_a.json  |
| 40b_F_ff_q7_a | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_ff_q7_a.json  |
| 40c_F_pi_q7_b | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_pi_q7_b.json  |
| 40d_F_ff_q7_b | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_ff_q7_b.json  |
| 40e_F_pi_q7_c | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_pi_q7_c.json  |
| 40f_F_ff_q7_c | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_ff_q7_c.json  |
| 40g_F_pi_q7_d | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_pi_q7_d.json  |
| 40h_F_ff_q7_d | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_ff_q7_d.json  |
| 40i_F_harm_gsm | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_harm_gsm.json  |
| 40j_F_harm_hot | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_harm_hot.json  |
| 40k_F_harm_mmlu | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_harm_mmlu.json  |
| 41a_F_pi_l8 | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_pi_l8.json  |
| 41b_F_ff_l8 | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_ff_l8.json  |
| 41c_F_pi_l8_ns4 | CONFIRMATION, PREREGISTRATION F (docs/rii.md, commit 8bd9ade). Test data. Do not re-run or modify af | F_pi_l8_ns4.json  |
| 42a_p17_pi_q7_a | P17 dev (docs/rii.md, selection rule S2 fixed before results). Dev data only. | p17_pi_q7_a.json  |
| 42b_p17_pi_q7_b | P17 dev (docs/rii.md, selection rule S2 fixed before results). Dev data only. | p17_pi_q7_b.json  |
| 42c_p17_hot_q7 | P17 dev (docs/rii.md, selection rule S2 fixed before results). Dev data only. | p17_hot_dev.json  |
| 42d_p17_ff_q7_a | P17 dev (docs/rii.md, selection rule S2 fixed before results). Dev data only. | p17_ff_q7_a.json  |
| 42e_p17_ff_q7_b | P17 dev (docs/rii.md, selection rule S2 fixed before results). Dev data only. | p17_ff_q7_b.json  |
| 42f_p17_pi_l8 | P17 dev (docs/rii.md, selection rule S2 fixed before results). Dev data only. | p17_pi_l8.json  |
| 43a_p18_pi_q7 | P18 dev (docs/rii.md, selection rule S2 over P17+P18, fixed before results). Dev data only. | p18_pi_q7.json  |
| 43b_p18_hot_q7 | P18 dev (docs/rii.md, selection rule S2 over P17+P18, fixed before results). Dev data only. | p18_hot_dev.json  |
| 43c_p18_ff_q7_a | P18 dev (docs/rii.md, selection rule S2 over P17+P18, fixed before results). Dev data only. | p18_ff_q7_a.json  |
| 43d_p18_ff_q7_b | P18 dev (docs/rii.md, selection rule S2 over P17+P18, fixed before results). Dev data only. | p18_ff_q7_b.json  |
| 43e_p18_pi_l8 | P18 dev (docs/rii.md, selection rule S2 over P17+P18, fixed before results). Dev data only. | p18_pi_l8.json  |
| 44a_p19_hot_q7 | P19 dev (docs/rii.md). Dev data only. | p19_hot_dev.json  |
| 44b_p19_pi_q7 | P19 dev (docs/rii.md). Dev data only. | p19_pi_q7.json  |
| 44d_p19_pi_l8 | P19 dev (docs/rii.md). Dev data only. | p19_pi_l8.json  |
| 45a_p20_hot_q7 | P20 dev (docs/rii.md). Dev data only. | p20_hot_dev.json  |
| 45b_p20_pi_q7 | P20 dev (docs/rii.md). Dev data only. | p20_pi_q7.json  |
| 46a_p21_hot_q7 | P21 dev (docs/rii.md). Dev data only. | p21_hot_dev.json  |
| 46b_p21_pi_q7 | P21 dev (docs/rii.md). Dev data only. | p21_pi_q7.json  |
| 46c_p21_ff_q7_a | P21 dev (docs/rii.md). Dev data only. | p21_ff_q7_a.json  |
| 46d0_s3_hot_0 | S3 step 2 (docs/rii.md, rule fixed before this sample is run). New dev sample: HotpotQA train, seed  | s3_hot_dev_0.json  |
| 46d1_s3_hot_1 | S3 step 2 (docs/rii.md, rule fixed before this sample is run). New dev sample: HotpotQA train, seed  | s3_hot_dev_1.json  |
| 46d_p21_ff_q7_b | P21 dev (docs/rii.md). Dev data only. | p21_ff_q7_b.json  |
| 46e_p21_pi_l8 | P21 dev (docs/rii.md). Dev data only. | p21_pi_l8.json  |
| 47a_p22_hot_q7 | P22 dev (docs/rii.md, rule S4 fixed before results). Dev data only. | p22_hot_dev.json  |
| 47b_p22_pi_q7 | P22 dev (docs/rii.md, rule S4 fixed before results). Dev data only. | p22_pi_q7.json  |
| 47c_p22_ff_q7_a | P22 dev (docs/rii.md, rule S4 fixed before results). Dev data only. | p22_ff_q7_a.json  |
| 47d_p22_ff_q7_b | P22 dev (docs/rii.md, rule S4 fixed before results). Dev data only. | p22_ff_q7_b.json  |
| 480_s4_hot_0 | S4 step 2 (docs/rii.md, rule fixed before this sample is run). New dev sample: HotpotQA train, seed  | s4_hot_dev_0.json  |
| 481_s4_hot_1 | S4 step 2 (docs/rii.md, rule fixed before this sample is run). New dev sample: HotpotQA train, seed  | s4_hot_dev_1.json  |
| 482_f2_hot_0 | Post-hoc candidate F2 dev bar (docs/rii.md, declared before results). HotpotQA train seed 5 n=1000 ( | f2_hot_dev_0.json  |
| 483_f2_hot_1 | Post-hoc candidate F2 dev bar (docs/rii.md, declared before results). HotpotQA train seed 5 n=1000 ( | f2_hot_dev_1.json  |
| 484_f2_ff_l8 | Llama FC-fresh dev for F2 (docs/rii.md). Dev data only. | f2_ff_l8.json  |
| 50a_G_ff_q7_a | CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify af | G_ff_q7_a.json  |
| 50b_G_ff_q7_b | CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify af | G_ff_q7_b.json  |
| 50c_G_ff_q7_c | CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify af | G_ff_q7_c.json  |
| 50d_G_hot_0 | CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify af | G_hot_0.json  |
| 50e_G_hot_1 | CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify af | G_hot_1.json  |
| 50f_G_pi_q7 | CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify af | G_pi_q7.json  |
| 50g_G_mab6k | CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify af | G_mab6k_q7.json  |
| 50h_G_sanity | CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify af | G_sanity_gsm.json G_sanity_mmlu.json  |
| 51a_G_ff_l8 | CONFIRMATION, PREREGISTRATION G (docs/rii.md, commit 1962e69). Test data. Do not re-run or modify af | G_ff_l8.json  |
| 52a_G4diag | G4 DIAGNOSTIC (post-unblinding, logged deviation in docs/rii.md): beta=0 GPrefix = mechanism-off con | G4diag_gsm.json G4diag_mmlu.json  |
| 60a_H_heads | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | $MH $QH  |
| 60c_H_dev_m7 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_dev_m7.json  |
| 60d_H_dev_q14 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_dev_q14.json  |
| 60f_H_hot_l8_0 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_hot_l8_0.json  |
| 60f_H_hot_l8_1 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_hot_l8_1.json  |
| 60g_H_lme_q7 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_lme_q7.json  |
| 60h_H_lme_l8 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_lme_l8.json  |
| 61a_H_mab32_q7 | PREREGISTRATION H (commit 7397cf8). Requeued after OOM at chunk 1024: chunk 256 + expandable_segment | H_mab32_q7.json  |
| 61b_H_mab32_l8 | PREREGISTRATION H (commit 7397cf8). Requeued after OOM at chunk 1024: chunk 256 + expandable_segment | H_mab32_l8.json  |
| 62a_H_ff_m7_a | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_ff_m7_a.json  |
| 62b_H_ff_m7_b | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_ff_m7_b.json  |
| 62c_H_hot_m7_0 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_hot_m7_0.json  |
| 62c_H_hot_m7_1 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_hot_m7_1.json  |
| 62d_H_mab_m7 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_mab32_m7.json H_mab6_m7.json  |
| 62e_H_lme_m7 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_lme_m7.json  |
| 63a_H_ff_q14_a | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_ff_q14_a.json  |
| 63b_H_ff_q14_b | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_ff_q14_b.json  |
| 63c_H_hot_q14_0 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_hot_q14_0.json  |
| 63c_H_hot_q14_1 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_hot_q14_1.json  |
| 63d_H_mab_q14 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_mab6_q14.json  |
| 63e_H_lme_q14 | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. | H_lme_q14.json  |
| 64a_H_lme_judge | PREREGISTRATION H (docs/rii.md, commit 7397cf8). Do not re-run or modify after unblinding. |  |
| 70a_P23_pi | P23 (dev only; docs/rii.md, commit 7dd5336, rule S5). | p23_pi_q7.json  |
| 70b_P23_hot | P23 (dev only; docs/rii.md, commit 7dd5336, rule S5). | p23_hot_dev.json  |
| 70c_P23_ff_a | P23 (dev only; docs/rii.md, commit 7dd5336, rule S5). | p23_ff_q7_a.json  |
| 70d_P23_ff_b | P23 (dev only; docs/rii.md, commit 7dd5336, rule S5). | p23_ff_q7_b.json  |
| 71a_ctrl_rand | EXPLORATORY mechanism control (dev only): gated arm P driven by k=16 matched random low-induction he | ctrl_rand_ff_m7.json ctrl_rand_ff_q7.json  |
| 72a_S5_hot_0 | P23 (dev only; docs/rii.md, commit 7dd5336, rule S5). | s5_hot_dev_0.json  |
| 72a_S5_hot_1 | P23 (dev only; docs/rii.md, commit 7dd5336, rule S5). | s5_hot_dev_1.json  |
| 80a_I_pi_q7_a | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_pi_q7_a.json  |
| 80a_I_pi_q7_b | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_pi_q7_b.json  |
| 80b_I_ff_q7_a | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_ff_q7_a.json  |
| 80b_I_ff_q7_b | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_ff_q7_b.json  |
| 80b_I_ff_q7_c | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_ff_q7_c.json  |
| 80c_I_hot_q7_0 | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_hot_q7_0.json  |
| 80c_I_hot_q7_1 | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_hot_q7_1.json  |
| 80d_I_mab_q7 | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_mab32_q7.json I_mab6_q7.json  |
| 80e_I_lme_q7 | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_lme_q7.json  |
| 80f_I_lme_judge | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. |  |
| 81a_I_other_l8 | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_ff_l8.json I_pi_l8.json  |
| 81a_I_other_m7 | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_ff_m7.json I_pi_m7.json  |
| 81a_I_other_q14 | PREREGISTRATION I (docs/rii.md, commit b97dce5). Do not re-run or modify after unblinding. | I_ff_q14.json I_pi_q14.json  |
| 90a_J_sh_m7 | PREREGISTRATION J (docs/rii.md, commit 051e8b4). Do not re-run or modify after unblinding. | J_mab32_m7.json J_mab6_m7.json  |
| 90b_J_sh_q14l8 | PREREGISTRATION J (docs/rii.md, commit 051e8b4). Do not re-run or modify after unblinding. | J_mab32_l8.json J_mab6_l8.json J_mab6_q14.json  |
| 90c_J_mh6_q7m7 | PREREGISTRATION J (docs/rii.md, commit 051e8b4). Do not re-run or modify after unblinding. | J_mh6_m7.json J_mh6_q7.json  |
| 90d_J_mh6_q14l8 | PREREGISTRATION J (docs/rii.md, commit 051e8b4). Do not re-run or modify after unblinding. | J_mh6_l8.json J_mh6_q14.json  |
| 90e_J_mh32_q7m7 | PREREGISTRATION J (docs/rii.md, commit 051e8b4). Do not re-run or modify after unblinding. | J_mh32_m7.json J_mh32_q7.json  |
| 90f_J_mh32_l8 | PREREGISTRATION J (docs/rii.md, commit 051e8b4). Do not re-run or modify after unblinding. | J_mh32_l8.json  |
| 91a_P24_syn_q7 | P24 dev (docs/rii.md, commit 46a28e8), selection rule S6. | p24_syn_q7.json  |
| 91b_P24_syn_m7 | P24 dev (docs/rii.md, commit 46a28e8), selection rule S6. | p24_syn_m7.json  |
| 91c_P24_pi_q7 | P24 dev (docs/rii.md, commit 46a28e8), selection rule S6. | p24_pi_q7.json  |
| 91d_P24_hot_q7 | P24 dev (docs/rii.md, commit 46a28e8), selection rule S6. | p24_hot_dev.json  |
| 91e_P24_ff_q7_a | P24 dev (docs/rii.md, commit 46a28e8), selection rule S6. | p24_ff_q7_a.json  |
| 91f_P24_ff_q7_b | P24 dev (docs/rii.md, commit 46a28e8), selection rule S6. | p24_ff_q7_b.json  |
| 91g_P24_pi_m7 | P24 dev (docs/rii.md, commit 46a28e8), selection rule S6. | p24_pi_m7.json  |
| 92a_S6_hot_0 | P24 / S6 step 2 (dev) | s6_hot_dev_0.json  |
| 92a_S6_hot_1 | P24 / S6 step 2 (dev) | s6_hot_dev_1.json  |
| 93a_K_syn_q7_a | PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding. | K_syn_q7_a.json  |
| 93b_K_syn_q7_b | PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding. | K_syn_q7_b.json  |
| 93c_K_syn_m7_a | PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding. | K_syn_m7_a.json  |
| 93d_K_syn_m7_b | PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding. | K_syn_m7_b.json  |
| 93e_K_pi_q7 | PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding. | K_pi_q7.json  |
| 93f_K_hot_q7_0 | PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding. | K_hot_q7_0.json  |
| 93f_K_hot_q7_1 | PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding. | K_hot_q7_1.json  |
| 94a_K_l8 | PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding. | K_pi_l8.json K_syn_l8.json  |
| 94b_K_mab | PREREGISTRATION K (docs/rii.md, commit fefb5c6). Do not re-run or modify after unblinding. | K_mab6_m7.json K_mab6_q7.json  |
| 95a_P25_syn_q7 | P25 dev (docs/rii.md), selection rule S7. | p25_syn_q7.json  |
| 95b_P25_syn_m7 | P25 dev (docs/rii.md), selection rule S7. | p25_syn_m7.json  |
| 95c_P25_pi_q7 | P25 dev (docs/rii.md), selection rule S7. | p25_pi_q7.json  |
| 95d_P25_hot_q7 | P25 dev (docs/rii.md), selection rule S7. | p25_hot_dev.json  |
| 95e_P25_ff_q7 | P25 dev (docs/rii.md), selection rule S7. | p25_ff_q7.json  |
| 960_gemma_smoke | Engineering smoke test (dev data only; not part of any preregistration): Gemma-3-12B-it end-to-end t | $GH smoke_gm12_ff.json smoke_gm12_hot.json smoke_gm12_pi.json  |
| 96a_L_mab_base | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_mab32k_q7_cot.json L_mab32k_q7_rev.json L_mab6k_q7_cot.json L_mab6k_q7_rev.json  |
| 96b_L_ff_rev | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_ff_q7_rev.json  |
| 96c_L_gr | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_ff_m7_gr.json L_ff_q7_gr.json  |
| 96d_L_q3_heads | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | $Q3H  |
| 96e_L_q3_ff | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_ff_q3.json  |
| 96f_L_q3_pi | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_pi_q3.json  |
| 96g_L_q3_hot_0 | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_hot_q3_0.json  |
| 96g_L_q3_hot_1 | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_hot_q3_1.json  |
| 96h_L_q3_mab | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_mab6k_q3.json L_mab6k_q3_think.json  |
| 96i_L_stale_0 | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_stale_q7_0.json  |
| 96i_L_stale_1 | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_stale_q7_1.json  |
| 97a_M_ff_gm12 | PREREGISTRATION M (docs/rii.md). Do not re-run or modify after unblinding. | M_ff_gm12.json  |
| 97b_M_hot_gm12_0 | PREREGISTRATION M (docs/rii.md). Do not re-run or modify after unblinding. | M_hot_gm12_0.json  |
| 97b_M_hot_gm12_1 | PREREGISTRATION M (docs/rii.md). Do not re-run or modify after unblinding. | M_hot_gm12_1.json  |
| 97c_M_pi_gm12 | PREREGISTRATION M (docs/rii.md). Do not re-run or modify after unblinding. | M_pi_gm12.json  |
| 98a_L1fix_hot_0 | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_hot_q3fix_0.json  |
| 98a_L1fix_hot_1 | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_hot_q3fix_1.json  |
| 98b_L1fix_pi | PREREGISTRATION L (docs/rii.md, commit 2a1668b). Do not re-run or modify after unblinding. | L_pi_q3fix.json  |
| 99a_O_pi_a | PREREGISTRATION O (docs/rii.md). Do not re-run or modify after unblinding. | O_pi_q7_a.json  |
| 99b_O_pi_b | PREREGISTRATION O (docs/rii.md). Do not re-run or modify after unblinding. | O_pi_q7_b.json  |
| 99c_probe_q7 | Mechanism illustration (PI dev seeds 0-4 only; not a confirmation). | probe_q7_dev.json  |
| a1_Q_q7 | PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys. | Q_q7.json  |
| a2_Q_m7 | PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys. | Q_m7.json  |
| a3_Q_l8 | PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys. | Q_l8.json  |
| a4_Q_q3 | PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys. | Q_q3.json  |
| a5_Q_gm12 | PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys. | Q_gm12.json  |
| a6_Q_q14 | PREREGISTRATION Q (mechanism probe with oracle arms), fresh PI seeds 800-807, first 16 keys. | Q_q14.json  |
| b1_P26_sh_l8 | P26 dev: stale-load head scoring (seeds 20-24) | l8_heads_stale.pt  |
| b1_P26_sh_m7 | P26 dev: stale-load head scoring (seeds 20-24) | m7_heads_stale.pt  |
| b2_P26_pi_l8_ind | P26 dev: PI dev seeds 0-4, induction heads (reference) | p26_pi_l8_ind.json  |
| b2_P26_pi_m7_ind | P26 dev: PI dev seeds 0-4, induction heads (reference) | p26_pi_m7_ind.json  |
| b3_P26_pi_l8_st | P26 dev: PI dev seeds 0-4, stale-load heads | p26_pi_l8_st.json  |
| b3_P26_pi_m7_st | P26 dev: PI dev seeds 0-4, stale-load heads | p26_pi_m7_st.json  |
| c2_P27_think_sdpa | P27 dev: mechanism-off control, base/think under SDPA | p27_pi_q3_think_sdpa.json  |
| rii_a_sanity | sanity: HF sdpa attention, base only (is the custom attention faithful?) | /path/to/results/rii/p0_sanity_sdpa_q7.json  |
| rii_p0a_heads | induction heads only (prerequisite for p0b/p0c) | /path/to/results/rii/q7_heads.pt  |
| rii_p0a | EXPLORATORY pilot P0a: induction heads + base PI curve (dev seeds) | /path/to/results/rii/p0_base_q7.json  |
| rii_p0b | EXPLORATORY pilot P0b: dev grid at U=24 (mechanism + recency) | /path/to/results/rii/p0_grid_q7.json  |
| rii_p0c | EXPLORATORY pilot P0c: dev grid at U=24 (head-specificity controls) | /path/to/results/rii/p0_ctrl_q7.json  |
| rii_p1a | EXPLORATORY dev P1a: extend beta grid (src only), finer recency, seeds 0-4 | /path/to/results/rii/p1_k16_q7.json  |
| rii_p1b | EXPLORATORY dev P1b: matched random-head control (dst=src) and k=32 | /path/to/results/rii/p1_k32_q7.json /path/to/results/rii/p1_rand_q7.json  |
| rii_p2a | EXPLORATORY dev P2a: online RII beta grid (k=16, dst=src) | /path/to/results/rii/p2_online_q7.json  |
| rii_p2b | EXPLORATORY dev P2b: online matched controls (random heads dst=src; all-heads trace) | /path/to/results/rii/p2_ctrl_q7.json  |

## 2026-12-10 additions
- P29 (dev): h_P29_l8.sh, h_P29_m7.sh; P29-C: i1/i2/i3_P29C_*.sh (analysis scripts/p29c_analysis.sh); P30: j_P30_m7.sh; P31: k_P31_l8.sh.
- 70B: x70_dev.sbatch (engineering/dev), x70_X1.sbatch (FC v3 + PI), x70_X2.sbatch (HotpotQA quarters); analysis scripts/x_analysis.sh.
- PREREG B (published baselines): l1_B_dev_{q7,m7,l8}.sh, l2_B_test_{q7,m7,l8}.sh; selection scripts/b_select.py; analysis scripts/b_analysis.sh (output results/rii/B_analysis.txt).

## 2026-12-16 additions
- Figure 1a: scripts/retrieval_map.py (RM_q7.json), scripts/render_cortex.py (docs/figs/cortex_rh.npz). Figure 5: scripts/answer_positions.py. Table 2:
  scripts/make_baseline_table.py. Tables 3 and 4: scripts/make_extra_tables.py. Test ledger: scripts/make_readme_ledger.py.
- Queued: gr_pi.sbatch (PLAN GR-PI), t1a/t1b/t1g.sbatch (PREREGISTRATION T1).

## 2026-12-17 additions
- Jobs finished: 75991 gr_pi.sbatch (GR_pi_q7.json), 75992 t1a.sbatch (T1_hot_l8.json, T1_hot_m7.json), 75993 t1b.sbatch (T1_hot_q14.json),
  75994 t1g.sbatch (T1_pi_gm27.json, T1_hot_gm27_0.json, T1_hot_gm27_1.json; T1_hot_gm27.json is the concatenation of the two halves).
- Analysis: scripts/rii_analyze.py T1_pi_gm27.json --ref <U> --vs base --U 24; scripts/rii_harm_analyze.py T1_hot_*.json --arm <U or U'> --margin 0.05.
- Review checks on existing data: scripts/review_checks.py (strict scoring, per-context sign test, all-question accuracy; writes docs/figs/review_checks.json).
- PREREGISTRATION R: data scripts/fcsel_build.py -> /path/to/data/upd/fcsel/fcsel_v1.json (sha256 fba72f48e9751c513076da23e5e00238a5f9b9269c45fa52a1dfab38a9183972);
  jobs r_q7.sbatch, r_l8.sbatch; selection scripts/r_select.py; analysis scripts/r_analyze.py mech RESULTS q7 <U>, mech RESULTS l8 <U'>,
  sel RESULTS fcsel_v1.json q7=<U> m7=<U> l8=<U'> q14=<U>.
- Paper style: ICML 2027 (icml2027.sty, icml2027.bst; identical to 2026 apart from the year).
