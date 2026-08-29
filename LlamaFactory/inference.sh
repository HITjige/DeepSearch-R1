export LD_LIBRARY_PATH=/opt/miniforge3/envs/llama_factory/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0

llamafactory-cli webchat examples/inference/qwen2.5.yaml