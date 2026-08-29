export LD_LIBRARY_PATH=/opt/miniforge3/envs/llama_factory/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=1,2,3,6

# llamafactory-cli webui

llamafactory-cli train \
    --stage sft \
    --do_train True \
    --model_name_or_path /usr/storage/data/models/models--Qwen--Qwen2.5-3B/snapshots/3aab1f1954e9cc14eb9509a215f9e5ca08227a9b \
    --preprocessing_num_workers 16 \
    --finetuning_type lora \
    --template qwen \
    --flash_attn auto \
    --dataset_dir data \
    --dataset search_r1_sft_1000qa \
    --cutoff_len 3000 \
    --learning_rate 1e-04 \
    --num_train_epochs 4.0 \
    --max_samples 1000 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 2 \
    --lr_scheduler_type cosine \
    --max_grad_norm 1.0 \
    --logging_steps 5 \
    --save_steps 10 \
    --warmup_steps 15 \
    --packing False \
    --enable_thinking False \
    --report_to none \
    --output_dir saves/Qwen2.5-3B/lora/train_1000qa_insert_eos_2026-03-25-08-26 \
    --bf16 True \
    --plot_loss True \
    --trust_remote_code True \
    --ddp_timeout 180000000 \
    --include_num_input_tokens_seen True \
    --optim adamw_torch \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --lora_target all \
    --val_size 0.05 \
    --eval_strategy steps \
    --eval_steps 10 \
    --per_device_eval_batch_size 4 \
    # --use_swanlab true \
    # --swanlab_project search-r1-sft \
    # --swanlab_run_name search-r1-sft-1000qa \
    # --swanlab_api_key Cmr9e9W6Cy0JNFx3WQe3D \
    # --swanlab_mode cloud \
    # --overwrite_cache true \