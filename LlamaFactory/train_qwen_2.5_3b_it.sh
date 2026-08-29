#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export CUDA_VISIBLE_DEVICES=1,3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 2 GPUs * 8 samples/GPU * 2 gradient accumulation steps = 32 samples/update.
llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path /data1/project/models/Qwen2.5-3B-Base/ \
    --trust_remote_code True \
    --finetuning_type lora \
    --template qwen \
    --dataset_dir data \
    --dataset search_r1_sft_data_qwen_2.5_3b_it \
    --cutoff_len 3000 \
    --max_samples 1000 \
    --preprocessing_num_workers 8 \
    --dataloader_num_workers 4 \
    --overwrite_cache True \
    --packing False \
    --train_sampling_strategy group_by_length \
    --flash_attn sdpa \
    --disable_gradient_checkpointing True \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --num_train_epochs 4.0 \
    --lr_scheduler_type cosine \
    --warmup_steps 12 \
    --max_grad_norm 1.0 \
    --optim adamw_torch_fused \
    --bf16 True \
    --tf32 True \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --lora_target all \
    --val_size 0.05 \
    --eval_strategy steps \
    --eval_steps 25 \
    --per_device_eval_batch_size 4 \
    --save_strategy steps \
    --save_steps 25 \
    --save_total_limit 3 \
    --logging_steps 5 \
    --enable_thinking False \
    --report_to none \
    --plot_loss True \
    --include_num_input_tokens_seen True \
    --ddp_timeout 180000000 \
    --output_dir /data1/search-r1/sft_checkpoints/Qwen2.5-3B/lora/train_1000qa_insert_eos_2026-08-26
