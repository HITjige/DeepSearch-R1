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
from verl.utils.reward_score import qa_em
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
import re
import numpy as np

def _select_rm_score_fn(data_source):
    if data_source in ['nq', 'triviaqa', 'popqa', 'hotpotqa', '2wikimultihopqa', 'musique', 'bamboogle']:
        return qa_em.compute_score_em
    else:
        raise NotImplementedError


class RewardManager():
    """The reward manager.
    """

    def __init__(self, tokenizer, num_examine, format_score=0.) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.format_score = format_score

    def __call__(self, data: DataProto): # data 这个参数**“期望是 DataProto 类型”**
        """We will expand this function gradually based on the available datasets"""

        # If there is rm score, we directly return rm score. Otherwise, we compute via rm_score_fn
        if 'rm_scores' in data.batch.keys():
            return data.batch['rm_scores']

        # 给奖励准备容器
        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)

        # all_scores = []

        already_print_data_sources = {}
        # 从“带 padding 的 prompt / response token 序列”里，
        # 精确切出“真实有效的 prompt token 和 response token”。

        for i in range(len(data)):
            data_item = data[i]  # DataProtoItem

            prompt_ids = data_item.batch['prompts']

            prompt_length = prompt_ids.shape[-1]

            valid_prompt_length = data_item.batch['attention_mask'][:prompt_length].sum()
            valid_prompt_ids = prompt_ids[-valid_prompt_length:]

            response_ids = data_item.batch['responses']
            valid_response_length = data_item.batch['attention_mask'][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]
            # 以上是通过mask来去掉prompts和responses的padding。prompts是左padding，responses是右padding。
            # decode
            sequences = torch.cat((valid_prompt_ids, valid_response_ids))
            sequences_str = self.tokenizer.decode(sequences)

            """为什么要把 prompt 和 response 拼起来？
            因为 reward 不是只评价“回答本身”，
            而是评价“在这个 prompt 下，这个完整输出是不是一个正确、可接受的解答”。
            换句话说：
            reward 的语义是：
            「prompt → response 这个整体行为好不好」
            而不是：
            「response 这段文本好不好」。"""

            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']
            # “reward_model 这个字段里，存着 reward 计算用的 ground truth。”

            # select rm_score
            data_source = data_item.non_tensor_batch['data_source']
            compute_score_fn = _select_rm_score_fn(data_source)
            # 根据 data_source(是哪个数据来源?nq?还是其他的？)，返回一个“专门给这个数据集用的打分函数”。

            score = compute_score_fn(solution_str=sequences_str, ground_truth=ground_truth, format_score=self.format_score)
            # format_score 的作用是：给“输出格式正确”本身一个额外的奖励，
            # 哪怕答案内容不完全对，也鼓励模型“先学会好好说话”。

            reward_tensor[i, valid_response_length - 1] = score
            # all_scores.append(score)

            if data_source not in already_print_data_sources:
                already_print_data_sources[data_source] = 0

            if already_print_data_sources[data_source] < self.num_examine:
                already_print_data_sources[data_source] += 1
                print(sequences_str)
            """
            打印不是给模型看的，是给“你”看的。
            它的唯一目的，是：让人确认 reward 真的在按你以为的方式工作。
            对 batch 里的每一条样本：
            看它来自哪个数据集
            如果这个数据集还没有计数器：
            建一个，初始值为 0
            如果这个数据集打印的条数 < num_examine：
            打印这条样本
            计数 +1"""
        
        # print(f"[DEBUG] all_scores: {all_scores}")
        # print(f"[DEBUG] all_scores shape: {np.array(all_scores).shape}")
        # print(f"[DEBUG] all_scores mean: {np.mean(all_scores)}")
        # print(f"[DEBUG] all_scores max: {np.max(all_scores)}")
        # print(f"[DEBUG] all_scores min: {np.min(all_scores)}")
        # print(f"[DEBUG] all_scores std: {np.std(all_scores)}")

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

    # define worker classes
    """fsdp：把“模型参数”拆开并行（工程友好）
    megatron：把“模型结构”拆开并行（性能极致）"""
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

    # 定义角色到 worker 类的映射
    # Role.ActorRollout: 对应 ActorRolloutRefWorker，用于生成经验数据  
    # Role.Critic: 对应 CriticWorker，用于评估状态价值  
    # Role.RefPolicy: 对应 ActorRolloutRefWorker，作为参考策略（通常是初始模型或SFT模型）
    role_worker_mapping = {
        Role.ActorRollout: ray.remote(ActorRolloutRefWorker),
        Role.Critic: ray.remote(CriticWorker),
    }
    # 映射为rayactor类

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
    if config.reward_model.enable:  # False，使用 reward_fn 进行打分，二者互斥
        if config.reward_model.strategy == 'fsdp':
            from verl.workers.fsdp_workers import RewardModelWorker
        elif config.reward_model.strategy == 'megatron':
            from verl.workers.megatron_workers import RewardModelWorker
        else:
            raise NotImplementedError
        role_worker_mapping[Role.RewardModel] = ray.remote(RewardModelWorker)
        mapping[Role.RewardModel] = global_pool_id

    reward_fn = RewardManager(tokenizer=tokenizer, num_examine=0)

    # Note that we always use function-based RM for validation
    val_reward_fn = RewardManager(tokenizer=tokenizer, num_examine=1)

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
    """init_workers =
        “根据 config，
        决定要哪些角色，
        给它们分 GPU，
        用 Ray 启动进程，
        并把模型加载进显存”"""
    trainer.fit() 
    # “循环地：取一批 prompt → 生成 response → 评估 reward →
    #  算 advantage → 更新 critic → 更新 actor → 记录日志 / 验证 / 存模型”


if __name__ == '__main__':
    main()


# ① Python 解释器启动
# ② import 阶段（文件从上到下被加载）
# ③ Hydra 接管 → 生成 config
# ④ main(config) 被调用（主进程）
# ⑤ ray.init()
# ⑥ 提交 Ray 远程任务 main_task(config)
# ⑦ Ray worker 进程启动
# ⑧ main_task(config) 在 Ray worker 中执行
# ⑨ 构建 Trainer（但还没训练）
# ⑩ trainer.init_workers()
# ⑪ trainer.fit()
# ⑫ validate / rollout / retrieval / reward


"""# ===== 这是 PPO rollout 后生成的一条样本 =====

data_item = {
    # =========================
    # 1. batch：Tensor 部分（进 GPU / PPO / autograd）
    # =========================
    "batch": {
        # 来自 tokenizer(prompt)
        "prompts": tensor([101, 2009, 2001, 1037, 3160, 102]),

        # 来自 LLM generate()
        "responses": tensor([3001, 3002]),

        # rollout 拼接 prompt + response 时生成
        "attention_mask": tensor([1, 1, 1, 1, 1, 1, 1, 1]),# 这部分是实际的字符，后面如果有padding就会显示0
    },
        
        # 可选（如果用外部 RM）
        'rm_scores':      FloatTensor [B, response_len]

    # ==================================
    # 2. non_tensor_batch：元信息（不进模型）
    # ==================================
    "non_tensor_batch": {
        # 来自原始数据
        "data_source": "nq",

        # 给 reward 用
        "reward_model": {
            "ground_truth": "Paris"   # 来自 raw_sample["answers"]
        }
    }
}
"""
