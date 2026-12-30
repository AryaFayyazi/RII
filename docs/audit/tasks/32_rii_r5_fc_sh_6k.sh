export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /path/to/repo
# REQUIRES: 31_rii_lheads
python -u scripts/upd_run.py --model /models/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 --heads /path/to/results/rii/l8_heads.pt --sub factconsolidation_sh_6k --arms base,rii:20:src,rii:10:src --chunk 512 --out /path/to/results/rii/r5_fc_sh_6k_l8.json
# PREREG R5 Llama FC sh_6k
