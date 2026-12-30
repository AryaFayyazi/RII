export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# StateBench DEV v2 (space joiner; nin rule for formats without an answer line; + fast arms) (engineering + timing; DEV split only, before PREREG SB). Test scope fixed before this run: all aperiodic and
# r-trivial formats, both solvable formats, strata up to 8k (16k only if base timing allows).
cd /path/to/repo
P=python; O=/path/to/results/rii
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C="cube-painting--aperiodic integer-code-modular--aperiodic people-in-rooms--aperiodic spreadsheet-cells-modular--aperiodic status-lights--aperiodic cube-painting--r-trivial integer-code-modular--r-trivial people-in-rooms--r-trivial spreadsheet-cells-modular--r-trivial status-lights--r-trivial integer-code-modular--solvable spreadsheet-cells-modular--solvable"
$P -u scripts/statebench_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads $O/q7_heads.pt --configs $C --strata tokens_under_2k tokens_4k tokens_8k tokens_16k --split dev --per 4 --arms "base,g:ci30d4+frz+csk4:80:src:q,fbase,fg:ci30d4+frz+csk4:80:src:q" --out $O/SBdev2_q7.json
