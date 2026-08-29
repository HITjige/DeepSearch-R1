export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # 解决碎片化，释放预留显存
export VLLM_FORCE_MAX_BATCH_SIZE=16                     # 限制vllm最大批次，减少预分配
export CUDA_VISIBLE_DEVICES=1,3
# export DATA_DIR='data/nq_search'
export DATA_DIR='/home/eeg2img/eeg2img/Search-R1-main/data/nq_hotpotqa_train'
export WANDB_MODE=offline



WAND_PROJECT='Search-R1'

# export BASE_MODEL='meta-llama/Llama-3.2-3B'
# export EXPERIMENT_NAME=nq-search-r1-ppo-llama3.2-3b-em
# export BASE_MODEL='meta-llama/Llama-3.2-3B-Instruct'
# export EXPERIMENT_NAME=nq-search-r1-ppo-llama3.2-3b-it-em
# export BASE_MODEL='meta-llama/Llama-3.1-8B'
# export EXPERIMENT_NAME=nq-search-r1-ppo-llama3.1-8b-em
# export BASE_MODEL='meta-llama/Llama-3.1-8B-Instruct'
# export EXPERIMENT_NAME=nq-search-r1-ppo-llama3.1-8b-it-em

# export BASE_MODEL='Qwen/Qwen2.5-3B'
# export BASE_MODEL='/data1/ljl/models/search-r1-sft'
export BASE_MODEL='/data1/ljl/models/search-r1-sft-1000qa-100'
# export BASE_MODEL='verl_checkpoints/nq-hotpotqa-search-r1-ppo-sft-1000qa-f1-qwen2.5-3b-20260325/actor/global_step_100'
# export BASE_CRITIC_MODEL='verl_checkpoints/nq-hotpotqa-search-r1-ppo-sft-1000qa-f1-qwen2.5-3b-20260325/critic/global_step_100'
export EXPERIMENT_NAME=nq-hotpotqa-search-r1-ppo-sft-1000qa-f1-qwen2.5-3b
# export BASE_MODEL='Qwen/Qwen2.5-3B-Instruct'
# export EXPERIMENT_NAME=nq-search-r1-ppo-qwen2.5-3b-it-em
# export BASE_MODEL='Qwen/Qwen2.5-7B'
# export EXPERIMENT_NAME=nq-search-r1-ppo-qwen2.5-7b-em
# export BASE_MODEL='Qwen/Qwen2.5-7B-Instruct'
# export EXPERIMENT_NAME=nq-search-r1-ppo-qwen2.5-7b-it-em

# set -x
export VLLM_ATTENTION_BACKEND=XFORMERS # vllm + qwen2-7b with flash_attn has some issues

# max_prompt_length = (config['training']['max_start_length'] + config['training']['max_response_length'] * (config['training']['max_turns'] - 1) + config['training']['max_obs_length'] * config['training']['max_turns'])

# trainer.critic_warmup=0 \
# trainer.logger=['wandb'] \
# +trainer.val_only=false \


# actor_rollout_ref.actor.state_masking=true \
# critic.optim.lr=1e-5 \
# critic.model.use_remove_padding=True \
# critic.optim.lr_warmup_steps_ratio=0.015 \
# critic.model.path=$BASE_MODEL \



PYTHONUNBUFFERED=1 nohup python3 -m verl.trainer.main_ppo_format \
    data.train_files=$DATA_DIR/train.parquet \
    data.val_files=$DATA_DIR/test.parquet \
    data.train_data_num=null \
    data.val_data_num=null \
    data.train_batch_size=128 \
    data.val_batch_size=64 \
    data.max_prompt_length=2048 \
    data.max_response_length=1024 \
    data.max_start_length=2048 \
    data.max_obs_length=1600 \
    data.shuffle_train_dataloader=True \
    algorithm.adv_estimator=gae \
    actor_rollout_ref.model.path=$BASE_MODEL \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.enable_gradient_checkpointing=true \
    actor_rollout_ref.model.use_remove_padding=false \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size=8 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.actor.fsdp_config.grad_offload=true \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.max_num_batched_tokens=2048 \
    actor_rollout_ref.ref.log_prob_micro_batch_size=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.rollout.n_agent=1 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.actor.state_masking=true \
    critic.optim.lr=1e-5 \
    critic.model.use_remove_padding=False \
    critic.optim.lr_warmup_steps_ratio=0.015 \
    critic.model.path=$BASE_MODEL \
    critic.model.enable_gradient_checkpointing=true \
    critic.ppo_micro_batch_size=8 \
    critic.model.fsdp_config.param_offload=true \
    critic.model.fsdp_config.grad_offload=true \
    critic.model.fsdp_config.optimizer_offload=true \
    algorithm.kl_ctrl.kl_coef=0.001 \
    algorithm.no_think_rl=false \
    trainer.critic_warmup=0 \
    +trainer.val_only=false \
    +trainer.val_before_train=false \
    trainer.default_hdfs_dir=null \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=50 \
    trainer.test_freq=1000 \
    trainer.project_name=$WAND_PROJECT \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.total_epochs=8 \
    trainer.total_training_steps=500 \
    trainer.default_hdfs_dir=null \
    trainer.default_local_dir=/data1/search-r1/$EXPERIMENT_NAME-20260326 \
    max_turns=3 \
    retriever.url="http://127.0.0.1:8000/retrieve" \
    retriever.topk=3 \
    reward_model.adaptive_curriculum.enable=false \
    reward_model.adaptive_curriculum.alpha_max=0.2 \
    reward_model.adaptive_curriculum.ema_beta=0.9 \
    reward_model.redundancy_penalty.enable=true \
    reward_model.redundancy_penalty.duplicate_query=0.02 \
    reward_model.redundancy_penalty.no_novel_document=0.01 \
    reward_model.redundancy_penalty.max_penalty=0.05 \
    algorithm.kl_penalty=low_var_kl \
    > $EXPERIMENT_NAME-20260326.log 2>&1 &

    # 2>&1 | tee $EXPERIMENT_NAME-20260322.log

    # > $EXPERIMENT_NAME-20260322.log 2>&1 &
