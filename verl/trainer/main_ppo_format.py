# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Note that we don't combine the main with ray_trainer as ray_trainer is used by other main.
"""

from verl import DataProto
import torch
from verl.utils.reward_score import qa_em, qa_em_format
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
import json
import os
import re
import numpy as np
from typing import List

def _select_rm_score_fn(data_source):
    if data_source in ['nq', 'triviaqa', 'popqa', 'web_questions', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle', 'strategyqa']:
        return qa_em_format.compute_adaptive_reward_components
    else:
        raise NotImplementedError
    
def preprocess_text(text: str) -> str:
    import string
    new_text = text.lower()
    new_text = new_text.translate(str.maketrans('', '', string.punctuation))
    
    return new_text

def compute_f1(prediction: str, ground_truth: str) -> float:
    # 预处理文本：归一化大小写并去掉标点符号
    pred_processed = preprocess_text(prediction)
    gt_processed = preprocess_text(ground_truth)
    
    pred_tokens = pred_processed.strip().split()
    gt_tokens = gt_processed.strip().split()
    common = set(pred_tokens) & set(gt_tokens)
    num_same = len(common)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_sliding_window_f1(search_results: List[str], ground_truth: str, window_size: int = None, stride: int = 1) -> float:
    """
    使用滑动窗口计算文本中与 golden_answers 的最大 F1 score
    
    Args:
        search_results: List of retrieved document contents
        ground_truth: Ground truth answer
        window_size: 每个窗口的 token 数量 (if None, use ground_truth length)
        stride: 窗口滑动步长
        
    Returns:
        Maximum F1 score across all windows
    """
    if not search_results:
        print("cant find search_results")
        return 0.0
    
    # Handle case where search_results might contain lists instead of strings
    processed_results = []
    for i, result in enumerate(search_results):
        if isinstance(result, list):
            if result:  # Only extend if list is not empty
                processed_results.extend(result)
        elif isinstance(result, str):
            processed_results.append(result)
        else:
            processed_results.append(str(result))
    
    # print(f"[DEBUG F1] Ground truth: '{ground_truth}'")
    
    if not processed_results:
        print("[DEBUG F1] No processed results, returning 0.0")
        return 0.0
    
    # Extract ground truth text from dict if needed
    if isinstance(ground_truth, dict):
        if 'target' in ground_truth:
            target = ground_truth['target']
            if hasattr(target, 'tolist'):
                target = target.tolist()
            if isinstance(target, list) and len(target) > 0:
                ground_truth_text = ", ".join(map(str, target))  # 拼接多个 target
            else:
                ground_truth_text = str(target)
        else:
            ground_truth_text = str(ground_truth)
    else:
        ground_truth_text = str(ground_truth)
    
    # print(f"[DEBUG F1] Extracted ground truth text: '{ground_truth_text}'")
    
    # Use ground truth length as window size if not specified
    if window_size is None:
        ground_truth_tokens = ground_truth_text.strip().split()
        window_size = len(ground_truth_tokens)
    
    max_f1 = 0.0
    
    # 对每个文档使用滑动窗口计算最大 F1
    for doc_idx, doc in enumerate(processed_results):
        # print(f"[DEBUG F1] Processing document {doc_idx}: '{str(doc)[:100]}...'")
        
        # 将文档按空格分割成 tokens
        tokens = doc.strip().split()
        
        if len(tokens) < window_size:
            # 如果文档长度小于窗口大小，直接计算整个文档的 F1
            f1_score = compute_f1(doc, ground_truth_text)
            max_f1 = max(max_f1, f1_score)
            # print(f"[DEBUG F1] Document {doc_idx} too short, using full document. F1: {f1_score:.4f}")
        else:
            # 滑动窗口遍历
            for i in range(0, len(tokens) - window_size + 1, stride):
                # 提取当前窗口的 tokens
                window_tokens = tokens[i:i + window_size]
                window_text = " ".join(window_tokens)
                
                # 计算当前窗口与标准答案的 F1 分数
                f1_score = compute_f1(window_text, ground_truth_text)
                max_f1 = max(max_f1, f1_score)
    
    # print(f"max_f1: {max_f1:.4f} (window_size: {window_size}, stride: {stride})")
    return max_f1


class AdaptiveCurriculumController:
    """A dataset-agnostic EMA controller for a single auxiliary weight."""

    def __init__(self, enabled=True, alpha_max=0.2, ema_beta=0.9):
        if not 0.0 <= float(alpha_max) <= 1.0:
            raise ValueError(f'alpha_max must be in [0, 1], got {alpha_max}')
        if not 0.0 <= float(ema_beta) < 1.0:
            raise ValueError(f'ema_beta must be in [0, 1), got {ema_beta}')

        self.enabled = bool(enabled)
        self.alpha_max = float(alpha_max)
        self.ema_beta = float(ema_beta)
        self.task_ema = None
        self.aux_ema = None

    @property
    def alpha(self):
        if not self.enabled:
            return 0.0
        if self.task_ema is None or self.aux_ema is None:
            return self.alpha_max
        return self.alpha_max * (1.0 - self.task_ema) * (1.0 - self.aux_ema)

    def observe(self, task_mean, aux_mean):
        task_mean = float(np.clip(task_mean, 0.0, 1.0))
        aux_mean = float(np.clip(aux_mean, 0.0, 1.0))
        if self.task_ema is None:
            self.task_ema = task_mean
            self.aux_ema = aux_mean
            return

        keep = self.ema_beta
        update = 1.0 - keep
        self.task_ema = keep * self.task_ema + update * task_mean
        self.aux_ema = keep * self.aux_ema + update * aux_mean

    def state_dict(self):
        return {
            'enabled': self.enabled,
            'alpha_max': self.alpha_max,
            'ema_beta': self.ema_beta,
            'task_ema': self.task_ema,
            'aux_ema': self.aux_ema,
        }

    def load_state_dict(self, state):
        self.task_ema = state.get('task_ema')
        self.aux_ema = state.get('aux_ema')


class RewardManager():
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, adaptive_curriculum=True,
                 alpha_max=0.2, ema_beta=0.9, compute_f1=False,
                 print_prob_inverse=32, redundancy_penalty=True,
                 duplicate_query_penalty=0.02,
                 no_novel_document_penalty=0.01,
                 max_redundancy_penalty=0.05) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.compute_f1 = compute_f1
        self.print_prob_inverse = int(print_prob_inverse)
        self.redundancy_penalty_enabled = bool(redundancy_penalty)
        self.duplicate_query_penalty = float(duplicate_query_penalty)
        self.no_novel_document_penalty = float(no_novel_document_penalty)
        self.max_redundancy_penalty = float(max_redundancy_penalty)
        penalty_values = {
            'duplicate_query_penalty': self.duplicate_query_penalty,
            'no_novel_document_penalty': self.no_novel_document_penalty,
            'max_redundancy_penalty': self.max_redundancy_penalty,
        }
        for name, value in penalty_values.items():
            if value < 0.0:
                raise ValueError(f'{name} must be non-negative, got {value}')
        self.curriculum = AdaptiveCurriculumController(
            enabled=adaptive_curriculum,
            alpha_max=alpha_max,
            ema_beta=ema_beta,
        )
        self._last_metrics = {}

    def get_metrics(self):
        return dict(self._last_metrics)

    def state_dict(self):
        return {'curriculum': self.curriculum.state_dict()}

    def load_state_dict(self, state):
        if state and 'curriculum' in state:
            self.curriculum.load_state_dict(state['curriculum'])

    def __call__(self, data: DataProto):
        """Score a batch and update the curriculum once after all samples."""
        if 'rm_scores' in data.batch.keys():
            self._last_metrics = {}
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        already_print_data_sources = {}
        task_scores = []
        aux_scores = []
        duplicate_query_counts = []
        no_novel_document_counts = []
        redundancy_penalties = []
        unique_query_ratios = []
        unique_document_ratios = []
        alpha_used = self.curriculum.alpha

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem
            prompt_ids = data_item.batch['prompts']
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length = int(data_item.batch['attention_mask'][:prompt_length].sum().item())
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = int(data_item.batch['attention_mask'][prompt_length:].sum().item())
            valid_response_ids = response_ids[:valid_response_length]

            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)
            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']
            data_source = data_item.non_tensor_batch['data_source']
            compute_score_fn = _select_rm_score_fn(data_source)

            components = compute_score_fn(
                solution_str=sequences_str,
                ground_truth=ground_truth,
                compute_f1=self.compute_f1,
                print_prob_inverse=self.print_prob_inverse,
            )
            task_score = float(components['task'])
            aux_score = float(components['aux'])
            base_score = task_score + alpha_used * (1.0 - task_score) * aux_score

            redundancy = qa_em_format.compute_search_redundancy(sequences_str)
            if self.redundancy_penalty_enabled:
                redundancy_penalty = min(
                    self.max_redundancy_penalty,
                    self.duplicate_query_penalty * redundancy['duplicate_query_count']
                    + self.no_novel_document_penalty * redundancy['no_novel_document_count'],
                )
            else:
                redundancy_penalty = 0.0
            score = max(-self.max_redundancy_penalty, base_score - redundancy_penalty)

            terminal_index = max(valid_response_length - 1, 0)
            reward_tensor[i, terminal_index] = score
            task_scores.append(task_score)
            aux_scores.append(aux_score)
            duplicate_query_counts.append(redundancy['duplicate_query_count'])
            no_novel_document_counts.append(redundancy['no_novel_document_count'])
            redundancy_penalties.append(redundancy_penalty)
            if redundancy['successful_round_count'] > 0:
                unique_query_ratios.append(redundancy['unique_query_ratio'])
                unique_document_ratios.append(redundancy['unique_document_ratio'])

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0
            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        if task_scores:
            task_mean = float(np.mean(task_scores))
            aux_mean = float(np.mean(aux_scores))
            self.curriculum.observe(task_mean, aux_mean)
            self._last_metrics = {
                'curriculum/alpha': alpha_used,
                'curriculum/task_ema': self.curriculum.task_ema,
                'curriculum/aux_ema': self.curriculum.aux_ema,
                'reward/task_mean': task_mean,
                'reward/aux_mean': aux_mean,
                'reward/duplicate_query_count': float(np.mean(duplicate_query_counts)),
                'reward/no_novel_document_count': float(np.mean(no_novel_document_counts)),
                'reward/redundancy_penalty_mean': float(np.mean(redundancy_penalties)),
                'env/unique_query_ratio': (
                    float(np.mean(unique_query_ratios)) if unique_query_ratios else 0.0
                ),
                'env/unique_document_ratio': (
                    float(np.mean(unique_document_ratios)) if unique_document_ratios else 0.0
                ),
            }
        else:
            self._last_metrics = {}

        return reward_tensor


import ray
import hydra


@hydra.main(config_path='config', config_name='ppo_trainer', version_base=None)
def main(config):
    if not ray.is_initialized():
        # this is for local ray cluster
        ray.init(runtime_env={'env_vars': {'TOKENIZERS_PARALLELISM': 'true', 'NCCL_DEBUG': 'WARN'}},
                 _temp_dir="/data1/search-r1/ray")

    ray.get(main_task.remote(config))


@ray.remote
def main_task(config):
    from verl.utils.fs import copy_local_path_from_hdfs
    from transformers import AutoTokenizer

    # print initial config
    from pprint import pprint
    from omegaconf import OmegaConf
    pprint(OmegaConf.to_container(config, resolve=True))  # resolve=True will eval symbol values
    OmegaConf.resolve(config)

    # env_class = ENV_CLASS_MAPPING[config.env.name]

    # download the checkpoint from hdfs
    local_path = copy_local_path_from_hdfs(config.actor_rollout_ref.model.path)

    # instantiate tokenizer
    from verl.utils import hf_tokenizer
    tokenizer = hf_tokenizer(local_path)
    tokenizer.padding_side = "right"

    # define worker classes
    if config.actor_rollout_ref.actor.strategy == 'fsdp':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.fsdp_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray import RayWorkerGroup
        ray_worker_group_cls = RayWorkerGroup

    elif config.actor_rollout_ref.actor.strategy == 'megatron':
        assert config.actor_rollout_ref.actor.strategy == config.critic.strategy
        from verl.workers.megatron_workers import ActorRolloutRefWorker, CriticWorker
        from verl.single_controller.ray.megatron import NVMegatronRayWorkerGroup
        ray_worker_group_cls = NVMegatronRayWorkerGroup

    else:
        raise NotImplementedError

    from verl.trainer.ppo.ray_trainer import ResourcePoolManager, Role

    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
    }

    actor_uses_kl = config.actor_rollout_ref.actor.get('use_kl_loss', False)
    reward_kl_setting = config.algorithm.get('use_kl_in_reward', None)
    uses_reward_kl = not actor_uses_kl if reward_kl_setting is None else bool(reward_kl_setting)
    if actor_uses_kl or uses_reward_kl:
        role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
        mapping[Role.RefPolicy] = global_pool_id

    # we should adopt a multi-source reward function here
    # - for rule-based rm, we directly call a reward score
    # - for model-based rm, we call a model
    # - for code related prompt, we send to a sandbox if there are test cases
    # - finally, we combine all the rewards together
    # - The reward type depends on the tag of the data
    if config.reward_model.enable:
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    curriculum_config = config.reward_model.get('adaptive_curriculum', {})
    redundancy_config = config.reward_model.get('redundancy_penalty', {})
    reward_fn = RewardManager(
        tokenizer=tokenizer,
        num_examine=0,
        adaptive_curriculum=curriculum_config.get('enable', True),
        alpha_max=curriculum_config.get('alpha_max', 0.2),
        ema_beta=curriculum_config.get('ema_beta', 0.9),
        compute_f1=config.reward_model.get('compute_f1', False),
        print_prob_inverse=config.reward_model.get('print_prob_inverse', 32),
        redundancy_penalty=redundancy_config.get('enable', True),
        duplicate_query_penalty=redundancy_config.get('duplicate_query', 0.02),
        no_novel_document_penalty=redundancy_config.get('no_novel_document', 0.01),
        max_redundancy_penalty=redundancy_config.get('max_penalty', 0.05),
    )
    curriculum_state_path = os.path.join(local_path, 'reward_manager_state.json')
    if os.path.isfile(curriculum_state_path):
        with open(curriculum_state_path, 'r', encoding='utf-8') as state_file:
            reward_fn.load_state_dict(json.load(state_file))
        print(f'Loaded adaptive curriculum state from {curriculum_state_path}')

    # Validation is always the strict terminal task score without auxiliary reward.
    val_reward_fn = RewardManager(
        tokenizer=tokenizer,
        num_examine=1,
        adaptive_curriculum=False,
        compute_f1=False,
        print_prob_inverse=config.reward_model.get('print_prob_inverse', 32),
        redundancy_penalty=False,
    )

    resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=mapping)
    trainer = RayPPOTrainer(config=config,
                            tokenizer=tokenizer,
                            role_worker_mapping=role_worker_mapping,
                            resource_pool_manager=resource_pool_manager,
                            ray_worker_group_cls=ray_worker_group_cls,
                            reward_fn=reward_fn,
                            val_reward_fn=val_reward_fn,
                            )
    trainer.init_workers()
    trainer.fit()


if __name__ == '__main__':
    main()
