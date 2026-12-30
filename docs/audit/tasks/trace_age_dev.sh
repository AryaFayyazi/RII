export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/path/to/hf_cache TOKENIZERS_PARALLELISM=false
# EXPLORATORY (not preregistered): Proposition 1 check, U trace on value tokens by update age. PI DEV seeds 0-2 only.
cd /path/to/repo
P=python; O=/path/to/results/rii; M=/models
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { $P -u scripts/trace_age.py --model $M/$1 --heads $O/$2 --gate $3 --U 24 --seeds 0 1 2 --out $O/TA_$4.json; }
run models--Qwen--Qwen2.5-7B-Instruct/snapshots/a09a35458c702b33eeacc393d103063234e8bc28 q7_heads.pt ci30d4+frz+csk4 q7
run models--Qwen--Qwen2.5-14B-Instruct/snapshots/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8 q14_heads.pt ci30d4+frz+csk4 q14
run models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218 q3_heads.pt ci30d4+frz+csk4 q3
run models--google--gemma-3-12b-it/snapshots/96b6f1eccf38110c56df3a15bffe176da04bfd80 gm12_heads.pt ci30d4+frz+csk4 gm12
run models--mistralai--Mistral-7B-Instruct-v0.3/snapshots/c170c708c41dac9275d15a8fff4eca08d52bab71 m7_heads.pt ci30d4+frz+csk4 m7
run models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659 l8_heads.pt ci30d4+frz l8
