#!/usr/bin/env bash
set -euo pipefail

# Greedy evaluation of a GSPO actor checkpoint on the mixed NQ/HotpotQA test set.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,3}"
# export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,2}"
export DATA_DIR="${DATA_DIR:-data/nq_hotpotqa_train}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
export WANDB_MODE="${WANDB_MODE:-offline}"

# TRAIN_EXPERIMENT_NAME="${TRAIN_EXPERIMENT_NAME:-nq-hotpotqa-search-r1-sft-qwen2.5-3b-base-em}"
# TRAIN_EXPERIMENT_NAME="${TRAIN_EXPERIMENT_NAME:-nq-hotpotqa-search-r1-gspo-qwen2.5-3b-base-em}"
# TRAIN_EXPERIMENT_NAME="${TRAIN_EXPERIMENT_NAME:-nq-hotpotqa-search-r1-sft-gspo-qwen2.5-3b-base-em}"
# TRAIN_EXPERIMENT_NAME="${TRAIN_EXPERIMENT_NAME:-nq-hotpotqa-search-r1-gspo-qwen2.5-3b-instruct-em}"
TRAIN_EXPERIMENT_NAME="${TRAIN_EXPERIMENT_NAME:-nq-hotpotqa-search-r1-dsV3.2-sft-gspo-qwen2.5-3b-base-em}"
TRAIN_RUN_DATE="${TRAIN_RUN_DATE:-20260827}"
CHECKPOINT_STEP="${CHECKPOINT_STEP:-500}"
# CHECKPOINT_STEP="${CHECKPOINT_STEP:-500}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-/data1/search-r1/verl_checkpoints}"
ACTOR_BASE_MODEL="${ACTOR_BASE_MODEL:-${CHECKPOINT_ROOT}/${TRAIN_EXPERIMENT_NAME}-${TRAIN_RUN_DATE}/actor/global_step_${CHECKPOINT_STEP}}"
# ACTOR_BASE_MODEL="/data1/search-r1/sft_checkpoints/Qwen2.5-3B/train_1000qa_insert_eos_2026-08-26"  # SFT
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-64}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-${TRAIN_EXPERIMENT_NAME}-step-${CHECKPOINT_STEP}-eval}"
EVAL_DATE="$(date +%Y%m%d)"
LOG_FILE="${LOG_FILE:-${EXPERIMENT_NAME}-${EVAL_DATE}.log}"

if [[ ! -d "$ACTOR_BASE_MODEL" ]]; then
    echo "Actor checkpoint not found: $ACTOR_BASE_MODEL" >&2
    echo "Override ACTOR_BASE_MODEL or CHECKPOINT_ROOT/TRAIN_RUN_DATE/CHECKPOINT_STEP." >&2
    exit 1
fi

PYTHONUNBUFFERED=1 nohup python3 -m verl.trainer.main_ppo_format \
    data.train_files="$DATA_DIR/train.parquet" \
    data.val_files="$DATA_DIR/test.parquet" \
    data.train_data_num=null \
    data.val_data_num=null \
    data.train_batch_size=64 \
    data.val_batch_size="$VAL_BATCH_SIZE" \
    data.max_prompt_length=2048 \
    data.max_response_length=1024 \
    data.max_start_length=2048 \
    data.max_obs_length=1600 \
    data.shuffle_train_dataloader=false \
    algorithm.adv_estimator=grpo \
    algorithm.no_think_rl=false \
    algorithm.use_kl_in_reward=false \
    actor_rollout_ref.model.path="$ACTOR_BASE_MODEL" \
    actor_rollout_ref.model.enable_gradient_checkpointing=false \
    actor_rollout_ref.model.use_remove_padding=true \
    actor_rollout_ref.actor.policy_loss.loss_mode=gspo \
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
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.50 \
    actor_rollout_ref.rollout.max_num_batched_tokens=32768 \
    actor_rollout_ref.rollout.max_num_seqs=256 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size=16 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=32768 \
    actor_rollout_ref.rollout.n_agent=1 \
    actor_rollout_ref.rollout.temperature=0.9 \
    actor_rollout_ref.actor.state_masking=true \
    reward_model.adaptive_curriculum.enable=false \
    reward_model.redundancy_penalty.enable=false \
    reward_model.print_prob_inverse=64 \
    trainer.logger=[] \
    +trainer.val_only=true \
    +trainer.val_before_train=true \
    trainer.default_hdfs_dir=null \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=1 \
    trainer.project_name=Search-R1 \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    max_turns=3 \
    retriever.url="http://127.0.0.1:8000/retrieve" \
    retriever.topk=3 \
    > "$LOG_FILE" 2>&1 &

PID=$!
echo "GSPO evaluation started with PID $PID"
echo "Checkpoint: $ACTOR_BASE_MODEL"
echo "Log: $LOG_FILE"
