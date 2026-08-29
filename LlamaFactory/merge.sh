export CUDA_VISIBLE_DEVICES=1
export LD_LIBRARY_PATH=/opt/miniforge3/envs/llama_factory/lib:$LD_LIBRARY_PATH
# 原始模型
export modelPath=/data1/project/models/Qwen2.5-3B-Base
# 上一步微调得到的 LoRA 权重
export adapterModelPath=/data1/search-r1/sft_checkpoints/Qwen2.5-3B/lora/train_1000qa_insert_eos_2026-08-26/checkpoint-120
# 输出路径
export exportPath=/data1/search-r1/sft_checkpoints/Qwen2.5-3B/train_1000qa_insert_eos_2026-08-26

llamafactory-cli export \
  --model_name_or_path $modelPath \
  --adapter_name_or_path $adapterModelPath \
  --template qwen \
  --finetuning_type lora \
  --export_dir $exportPath \
  --export_size 1 \
  --export_device auto \
  --export_legacy_format False

# 解决合并模型时 Transformers 版本不兼容问题
cp -a \
  /data1/search-r1/sft_checkpoints/Qwen2.5-3B/train_1000qa_insert_eos_2026-08-26/tokenizer_config.json \
  /data1/search-r1/sft_checkpoints/Qwen2.5-3B/train_1000qa_insert_eos_2026-08-26/tokenizer_config.json.v5.bak

cp -a \
  /data1/project/models/Qwen2.5-3B-Base/tokenizer_config.json \
  /data1/search-r1/sft_checkpoints/Qwen2.5-3B/train_1000qa_insert_eos_2026-08-26/tokenizer_config.json