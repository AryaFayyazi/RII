export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
python -u scripts/upd_run.py --model /models/models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 --heads /path/to/results/rii/q7_heads.pt --sub factconsolidation_sh_32k --arms base,rii:20:src,rii:10:src,abl,rand:20:src,rec:0.5,allh:1,win:1024,win:4096 --chunk 512 --out /path/to/results/rii/r_fc_sh_32k_q7.json
# PREREG R (cdfb9a5) FactConsolidation sh_32k
