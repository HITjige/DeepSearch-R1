#!/usr/bin/env bash
set -euo pipefail

# Single-node GSPO training on 2 x A100 80G.
export CUDA_VISIBLE_DEVICES=1,3
# export DATA_DIR='data/nq_search'
export DATA_DIR='data/nq_hotpotqa_train'
export WANDB_MODE=offline
export VLLM_ATTENTION_BACKEND=XFORMERS  # vllm + qwen2-7b with flash_attn has some issues

WAND_PROJECT='Search-R1'

# export BASE_MODEL='/data1/project/models/Qwen2.5-3B-Base'
# export BASE_MODEL='/data1/project/models/Qwen2.5-3B-Instruct'
# export BASE_MODEL='/data1/search-r1/sft_checkpoints/Qwen2.5-3B/train_1000qa_insert_eos_2026-08-26'
export BASE_MODEL='/data1/ljl/models/search-r1-sft'

# export EXPERIMENT_NAME=nq-hotpotqa-search-r1-gspo-qwen2.5-3b-base-em
# export EXPERIMENT_NAME=nq-hotpotqa-search-r1-gspo-qwen2.5-3b-instruct-em
# export EXPERIMENT_NAME=nq-hotpotqa-search-r1-sft-gspo-qwen2.5-3b-base-em
# export EXPERIMENT_NAME=nq-hotpotqa-search-r1-gspo-sft-f1-qwen2.5-3b-em
export EXPERIMENT_NAME=nq-hotpotqa-search-r1-dsV3.2-sft-gspo-qwen2.5-3b-base-em

RUN_DATE="$(date +%Y%m%d)"

# export BASE_MODEL='Qwen/Qwen2.5-3B-Instruct'
# export EXPERIMENT_NAME=nq-search-r1-grpo-qwen2.5-3b-it-em
# export BASE_MODEL='Qwen/Qwen2.5-7B'
# export EXPERIMENT_NAME=nq-search-r1-grpo-qwen2.5-7b-em
# export BASE_MODEL='Qwen/Qwen2.5-7B-Instruct'
# export EXPERIMENT_NAME=nq-search-r1-grpo-qwen2.5-7b-it-em

# export VLLM_USE_V1=0

# max_prompt_length = (config['training']['max_start_length'] + config['training']['max_response_length'] * (config['training']['max_turns'] - 1) + config['training']['max_obs_length'] * config['training']['max_turns'])

PYTHONUNBUFFERED=1 nohup python3 -m verl.trainer.main_ppo_format \
    data.train_files=$DATA_DIR/train.parquet \
    data.val_files=$DATA_DIR/test.parquet \
    data.train_data_num=null \
    data.val_data_num=null \
    data.train_batch_size=64 \
    data.val_batch_size=32 \
    data.max_prompt_length=2048 \
    data.max_response_length=1024 \
    data.max_start_length=2048 \
    data.max_obs_length=1600 \
    data.shuffle_train_dataloader=true \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.model.path=$BASE_MODEL \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
    actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
    actor_rollout_ref.actor.clip_ratio_low=0.0003 \
    actor_rollout_ref.actor.clip_ratio_high=0.0004 \
    actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.entropy_coeff=0.0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size=32 \
    actor_rollout_ref.actor.use_dynamic_bsz=true \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
    actor_rollout_ref.actor.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.fsdp_config.grad_offload=false \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=16 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.50 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=false \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    algorithm.no_think_rl=false \
    actor_rollout_ref.rollout.n_agent=5 \
    actor_rollout_ref.rollout.temperature=0.9 \
    actor_rollout_ref.actor.state_masking=true \
    trainer.logger=['wandb'] \
    +trainer.val_only=false \
    +trainer.val_before_train=false \
    trainer.default_hdfs_dir=null \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=100 \
    trainer.test_freq=-1 \
    trainer.project_name=$WAND_PROJECT \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.total_epochs=1 \
    trainer.total_training_steps=500 \
    trainer.default_local_dir=/data1/search-r1/verl_checkpoints/$EXPERIMENT_NAME-$RUN_DATE \
    max_turns=3 \
    retriever.url="http://127.0.0.1:8000/retrieve" \
    retriever.topk=3 \
    reward_model.adaptive_curriculum.enable=true \
    reward_model.adaptive_curriculum.alpha_max=0.2 \
    reward_model.adaptive_curriculum.ema_beta=0.9 \
    reward_model.redundancy_penalty.enable=true \
    reward_model.redundancy_penalty.duplicate_query=0.04 \
    reward_model.redundancy_penalty.no_novel_document=0.02 \
    reward_model.redundancy_penalty.max_penalty=0.1 \
    reward_model.print_prob_inverse=64 \
    algorithm.use_kl_in_reward=false \
    algorithm.kl_penalty=low_var_kl \
    > $EXPERIMENT_NAME-$RUN_DATE.log 2>&1 &

echo "GSPO Training started with PID $!. Log: $EXPERIMENT_NAME-$RUN_DATE.log"
