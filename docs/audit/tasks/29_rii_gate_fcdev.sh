export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
cd /path/to/repo
python -u scripts/fcfresh_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --split dev --arms base,rii:20:src,gpred:100:src,gpe:20:src,gpred:50:src,gpred:200:src,gpred:400:src,rii:10:src,win:4096 --out /path/to/results/rii/ffdev_q7.json
# EXPLORATORY dev (FC-fresh contexts 0-7): plain vs prediction-gated RII
