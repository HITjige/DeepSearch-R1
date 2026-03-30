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
import re
import numpy as np
from typing import List

def _select_rm_score_fn(data_source):
    if data_source in ['nq', 'triviaqa', 'popqa', 'web_questions', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle', 'strategyqa']:
        return qa_em_format.compute_score_em_format_retrieval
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


class RewardManager():
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, structure_format_score=0., final_format_score=0., retrieval_score=0., format_score=0., format_penalty=0., retrieval_f1_weight=0, disable_retrieval_after=100, compute_f1=False) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.format_score = format_score
        self.structure_format_score = structure_format_score
        self.final_format_score = final_format_score
        self.format_penalty = format_penalty
        self.retrieval_score = retrieval_score
        self.retrieval_f1_weight = retrieval_f1_weight  # Weight for retrieval F1 score
        self.current_step = 0
        self.disable_retrieval_after = disable_retrieval_after
        self.compute_f1 = compute_f1
        # Setup logger for F1 score recording (following ray_trainer pattern)
        # from pytorch_lightning.loggers import TensorBoardLogger
        # self.logger = TensorBoardLogger("tb_logs", name="f1_rewards")
        # self.f1_metrics = {}  # Store F1 metrics for logging

    def set_step(self, step: int):
        self.current_step = int(step)

    def __call__(self, data: DataProto):
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        # all_scores = []

        already_print_data_sources = {}

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']

            # select rm_score
            data_source = data_item.non_tensor_batch['data_source']
            compute_score_fn = _select_rm_score_fn(data_source)

            # Gate retrieval F1 weight after a certain step
            # eff_retrieval_f1_weight = self.retrieval_f1_weight
            # format_penalty = 0.0
            format_penalty = self.format_penalty
            if self.disable_retrieval_after is not None and self.current_step >= int(self.disable_retrieval_after):
                # eff_retrieval_f1_weight = 0.0
                self.structure_format_score = 0.0
                self.retrieval_score = 0.0
                format_penalty = self.format_penalty

            score = compute_score_fn(solution_str=sequences_str, ground_truth=ground_truth,
                                     structure_format_score=self.structure_format_score,
                                     retrieval_score=self.retrieval_score,
                                     format_penalty=format_penalty,
                                     compute_f1=self.compute_f1)
            
            # # Add retrieval F1 score if search results are available
            # retrieval_f1_score = 0.0
            # f1_reward = 0.0
            # if eff_retrieval_f1_weight > 0 and 'all_search_results' in data_item.meta_info:
            #     search_results = data_item.meta_info['all_search_results']
            #     # print(f"[DEBUG] Sample {i}: search_results type: {type(search_results)}, length: {len(search_results) if search_results else 0}")
            #     if search_results and len(search_results) > 0:
            #         # print(f"[DEBUG] Sample {i}: search_results[0] type: {type(search_results[0])}, content preview: {str(search_results[0])[:100]}...")
            #         # Use ground truth length as window size for better adaptation
            #         retrieval_f1_score = compute_sliding_window_f1(search_results, ground_truth, window_size=None)
            #         f1_reward = eff_retrieval_f1_weight * retrieval_f1_score
            #         # Combine original score with retrieval F1 score
            #         original_score = score
            #         score = score + f1_reward
                    
            #         # Print F1 score information
            #         # print(f"[F1 REWARD] Sample {i}: Original={original_score:.4f}, F1={retrieval_f1_score:.4f}, F1_Reward={f1_reward:.4f}, Final={score:.4f}")
                    
            #         # Store metrics for logging
            #         self.f1_metrics[f'f1_score_sample_{i}'] = retrieval_f1_score
            #         self.f1_metrics[f'f1_reward_sample_{i}'] = f1_reward
            #         self.f1_metrics[f'original_score_sample_{i}'] = original_score
            #         self.f1_metrics[f'final_score_sample_{i}'] = score
            #     else:
            #         print(f"[F1 REWARD] Sample {i}: No search results, Original={score:.4f}")
            # elif eff_retrieval_f1_weight > 0:
            #     print(f"[F1 REWARD] Sample {i}: No meta_info, Original={score:.4f}")

            reward_tensor[i, valid_response_length - 1] = score
            # all_scores.append(score)

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)

        # # Log F1 metrics to TensorBoard (following ray_trainer pattern)
        # if self.f1_metrics:
        #     # Calculate average metrics
        #     f1_scores = [v for k, v in self.f1_metrics.items() if k.startswith('f1_score_sample_')]
        #     f1_rewards = [v for k, v in self.f1_metrics.items() if k.startswith('f1_reward_sample_')]
            
        #     if f1_scores:
        #         avg_f1_score = sum(f1_scores) / len(f1_scores)
        #         avg_f1_reward = sum(f1_rewards) / len(f1_rewards)
                
        #         # Add average metrics
        #         self.f1_metrics['avg_f1_score'] = avg_f1_score
        #         self.f1_metrics['avg_f1_reward'] = avg_f1_reward
                
        #         # Log to TensorBoard
        #         # self.logger.log_metrics(self.f1_metrics, step=0)  # step will be updated by ray_trainer
                
        #         print(f"[F1 SUMMARY] Avg F1 Score: {avg_f1_score:.4f}, Avg F1 Reward: {avg_f1_reward:.4f}")
            
        #     # Clear metrics for next batch
        #     self.f1_metrics.clear()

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
        Role.RefPolicy: ray.remote(ActorRolloutRefWorker),
    }

    global_pool_id = 'global_pool'
    resource_pool_spec = {
        global_pool_id: [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
    }
    mapping = {
        Role.ActorRollout: global_pool_id,
        Role.Critic: global_pool_id,
        Role.RefPolicy: global_pool_id,
    }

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

    reward_fn = RewardManager(tokenizer=tokenizer, num_examine=0, 
                              structure_format_score=config.reward_model.structure_format_score, 
                              retrieval_score=config.reward_model.retrieval_score,
                              format_penalty=config.reward_model.format_penalty,
                              disable_retrieval_after=getattr(config.reward_model, 'disable_retrieval_after', None),
                              compute_f1=True)

    # Note that we always use function-based RM for validation
    val_reward_fn = RewardManager(tokenizer=tokenizer, num_examine=1, structure_format_score=0, retrieval_score=0, format_penalty=0, compute_f1=False)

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
