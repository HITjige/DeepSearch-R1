MODEL_PATH="/data1/search-r1/verl_checkpoints/nq-hotpotqa-search-r1-gspo-qwen2.5-3b-instruct-em-20260824/actor/global_step_500"

CUDA_VISIBLE_DEVICES=0 \
VLLM_ATTENTION_BACKEND=XFORMERS \
nohup /home/eeg2img/miniconda3/envs/searchr1/bin/python \
    -m vllm.entrypoints.openai.api_server \
    --model "$MODEL_PATH" \
    --served-model-name search-r1-qwen2.5-3b-instruct \
    --host 127.0.0.1 \
    --port 8001 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.80 \
    --max-num-seqs 64 \
    > teacher_vllm.log 2>&1 &