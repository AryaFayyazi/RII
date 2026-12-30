export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/fcfresh_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --split dev --arms base,rii:10:src,g:cue3:20:src,g:cue3:40:src,rii:20:src,g:cue2:20:src,g:cue4:20:src,g:cue3:80:src,win:4096 --out /path/to/results/rii/ffdev_q7.json
# EXPLORATORY dev P6 (FC-fresh contexts 0-7, + qs_rm): cue-gated RII
