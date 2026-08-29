import torch
import re
import random
import time
from collections import defaultdict
import os
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from .tensor_helper import TensorHelper, TensorConfig
from verl import DataProto
from verl.utils.tracking import Tracking
import shutil
import requests


class RetrievalError(RuntimeError):
    """Raised when the retriever is unavailable or returns an invalid payload."""


@dataclass
class GenerationConfig:
    max_turns: int
    max_start_length: int
    max_prompt_length: int 
    max_response_length: int
    max_obs_length: int
    num_gpus: int
    no_think_rl: bool=False
    search_url: str = None
    topk: int = 3
    search_connect_timeout: float = 3.0
    search_read_timeout: float = 20.0
    search_max_retries: int = 3
    search_retry_backoff: float = 0.5
    search_failure_mode: str = "observation"

class LLMGenerationManager:
    def __init__(
        self,
        tokenizer,
        actor_rollout_wg,
        config: GenerationConfig,
        is_validation: bool = False,
    ):
        self.tokenizer = tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.config = config
        self.is_validation = is_validation
        self.search_session = requests.Session()

        if self.config.search_failure_mode not in {"observation", "raise"}:
            raise ValueError(
                "search_failure_mode must be either 'observation' or 'raise', "
                f"got {self.config.search_failure_mode!r}"
            )

        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=tokenizer.pad_token_id,
            max_prompt_length=config.max_prompt_length,
            max_obs_length=config.max_obs_length,
            max_start_length=config.max_start_length
        ))

    def _batch_tokenize(self, responses: List[str]) -> torch.Tensor:
        """Tokenize a batch of responses."""
        return self.tokenizer(
            responses, 
            add_special_tokens=False, 
            return_tensors='pt', 
            padding="longest"
        )['input_ids']

    def _postprocess_responses(self, responses: torch.Tensor) -> torch.Tensor:
        """Process responses to stop at search operation or answer operation."""
        responses_str = self.tokenizer.batch_decode(
            responses, 
            skip_special_tokens=True
        )

        # print(f"[DEBUG] Raw responses_str: {responses_str[:5]}\n[DEBUG] Postprocessed responses_str: {[resp.split('</search>')[0] + '</search>' if '</search>' in resp else resp.split('</answer>')[0] + '</answer>' if '</answer>' in resp else resp for resp in responses_str[:5]]}")

        responses_str = [resp.split('</search>')[0] + '</search>\n'
                 if '</search>' in resp
                 else resp.split('</answer>')[0] + '</answer>'
                 if '</answer>' in resp
                 else resp
                 for resp in responses_str]

        if self.config.no_think_rl:
            raise ValueError('stop')
            # if no_think_rl is enabled, only keep action in the str
            actions, _ = self.env.postprocess_predictions(responses_str)
            responses_str=[f"<answer>{envs[idx].ACTION_LOOKUP[action]}</answer>" for idx, action in enumerate(actions)]
            print("RESPONSES:", responses_str)
        responses = self._batch_tokenize(responses_str)
        return responses, responses_str

    def _process_next_obs(self, next_obs: List[str]) -> torch.Tensor:
        """Process next observations from environment."""
        
        next_obs_ids = self.tokenizer(
            next_obs, 
            padding='longest',
            return_tensors='pt',
            add_special_tokens=False,  # Prevents adding special tokens
        )['input_ids']

        if next_obs_ids.shape[1] > self.config.max_obs_length:
            print(f"[WARNING] OBSERVATION TOO LONG, CONSIDER CHANGING YOUR CONFIG, {next_obs_ids.shape[1]} & {self.config.max_obs_length}")            
            next_obs_ids = next_obs_ids[:, :self.config.max_obs_length]

        return next_obs_ids

    def _update_rolling_state(self, rollings: DataProto, cur_responses: torch.Tensor, 
                            next_obs_ids: torch.Tensor) -> Dict:
        """Update rolling state with new responses and observations."""
        # Concatenate and handle padding        
        # 拼接 rolling + response + obs，整体左 padding
        new_input_ids = self.tensor_fn.concatenate_with_padding([
            rollings.batch['input_ids'],
            cur_responses,
            next_obs_ids
        ])
        
        # Create attention mask and position ids
        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)

        # Cut to appropriate length
        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        new_rollings = DataProto.from_dict({
            'input_ids': new_input_ids[:, -max_len:],
            'position_ids': new_position_ids[:, -max_len:],
            'attention_mask': new_attention_mask[:, -max_len:]
        })
        new_rollings.meta_info.update(rollings.meta_info)
        
        return new_rollings

    def _info_masked_concatenate_with_padding(self, 
                prompt: torch.Tensor, 
                prompt_with_mask: torch.Tensor, 
                response: torch.Tensor, 
                info: torch.Tensor = None,
                pad_to_left: bool = True
            ) -> torch.Tensor:
        """Concatenate tensors and handle padding. Additionally, create a mask (info_mask) to cover the information block if it exists."""
        pad_id = self.tokenizer.pad_token_id
        tensors = [prompt, response]
        tensors_with_mask = [prompt_with_mask, response]
        if info is not None:
            tensors.append(info)
            info_mask = torch.full(info.size(), pad_id, dtype=info.dtype, device=info.device) # information mask
            tensors_with_mask.append(info_mask)
        
        concatenated = torch.cat(tensors, dim=1)
        concatenated_with_info = torch.cat(tensors_with_mask, dim=1)
        mask = concatenated != pad_id if pad_to_left else concatenated == pad_id
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        padded_tensor = concatenated.gather(1, sorted_indices)
        padded_tensor_with_info = concatenated_with_info.gather(1, sorted_indices)

        return padded_tensor, padded_tensor_with_info

    def _update_right_side(self, right_side: Dict, 
                          cur_responses: torch.Tensor,
                          next_obs_ids: torch.Tensor = None) -> Dict:
        """Update right side state."""
        if next_obs_ids != None:
            responses, responses_with_info_mask = self._info_masked_concatenate_with_padding(
                    right_side['responses'],
                    right_side['responses_with_info_mask'],
                    cur_responses,
                    next_obs_ids, 
                    pad_to_left=False
                )
        else:
            responses, responses_with_info_mask = self._info_masked_concatenate_with_padding(
                    right_side['responses'],
                    right_side['responses_with_info_mask'],
                    cur_responses,
                    pad_to_left=False
                )
        effective_len = self.tensor_fn.create_attention_mask(responses).sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)
        
        return {'responses': responses[:, :max_len], 'responses_with_info_mask': responses_with_info_mask[:, :max_len]}

    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        """
            Wrapper for generation that handles multi-GPU padding requirements.
            if num_gpus <= 1, return self.actor_rollout_wg.generate_sequences(active_batch)
            if active_batch size is not divisible by num_gpus, pad with first sequence
            then remove padding from output
        """
        # Per-turn log-probs are discarded by the agent loop. They are computed
        # once, for the complete flattened trajectory, in RayPPOTrainer.fit().
        active_batch.meta_info = dict(active_batch.meta_info or {})
        active_batch.meta_info['recompute_log_prob'] = False

        num_gpus = self.config.num_gpus
        if num_gpus <= 1:
            return self.actor_rollout_wg.generate_sequences(active_batch)
            
        batch_size = active_batch.batch['input_ids'].shape[0]
        remainder = batch_size % num_gpus
        
        for key in active_batch.batch.keys():
            active_batch.batch[key] = active_batch.batch[key].long()
        if remainder == 0:
            return self.actor_rollout_wg.generate_sequences(active_batch)
        
        # Add padding sequences
        padding_size = num_gpus - remainder
        padded_batch = {}
        
        for k, v in active_batch.batch.items():
            # Use first sequence as padding template
            pad_sequence = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad_sequence], dim=0)

        padded_active_batch = DataProto.from_dict(padded_batch)
        padded_active_batch.meta_info.update(active_batch.meta_info)
        padded_active_batch.meta_info['recompute_log_prob'] = False
        for key in padded_active_batch.batch.keys():
            padded_active_batch.batch[key] = padded_active_batch.batch[key].long()

        # Generate with padded batch
        padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)

        # Remove padding from output
        trimmed_batch = {k: v[:-padding_size] for k, v in padded_output.batch.items()}
        
        # Handle meta_info if present
        if hasattr(padded_output, 'meta_info') and padded_output.meta_info:
            trimmed_meta = {}
            for k, v in padded_output.meta_info.items():
                if isinstance(v, torch.Tensor):
                    trimmed_meta[k] = v[:-padding_size]
                else:
                    trimmed_meta[k] = v
            padded_output.meta_info = trimmed_meta
            
        padded_output.batch = trimmed_batch
        return padded_output

    def run_llm_loop(self, gen_batch, initial_input_ids: torch.Tensor) -> Tuple[Dict, Dict]:
        """Run main LLM generation loop."""
        
        original_left_side = {'input_ids': initial_input_ids[:, -self.config.max_start_length:]}
        # 已经embedding的问答数据，最大长度切割。
        original_right_side = {'responses': initial_input_ids[:, []], 'responses_with_info_mask': initial_input_ids[:, []]}
        # 是用来记录模型回答和检索的内容，现在是空的，后面会根据回答记录进去，responses_with_info_mask 是 responses 的 info 掩码版本，用于计算 loss
        active_mask = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.bool)
        # 为了生成 长度 = batch_size 的 1D 向量
        # active_mask[i] = 第 i 条 rollout 现在还要不要继续？
        # True → 这条 trajectory 还“活着”
        # False → 这条 trajectory 已经 done，不再参与后续生成
        turns_stats = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        # turns_stats[i] = 第 i 条 rollout 已经走了多少轮（turns）
        valid_action_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        # valid_action_stats[i] = 第 i 条 rollout 中，模型输出了多少次“合法 action”
        valid_search_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        # valid_search_stats[i] = 第 i 条 rollout 中，模型触发了多少次“有效搜索” 说要搜索是“true”,不搜索就是false
        search_success_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        # search_success_stats[i] = 第 i 条 rollout 中检索服务成功返回了多少次
        search_attempt_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int)
        # search_attempt_stats[i] = 第 i 条 rollout 中实际调用检索服务多少次

        # 长度 = batch_size，一条 rollout 对应一个位置，都是 trajectory 级别（sample-level）统计
        active_num_list = [active_mask.sum().item()] # “只有一个值的 Tensor”变成普通的 Python 数字
        rollings = gen_batch
        """gen_batch因为后面还需要：
        original_left_side
        original_right_side
        reward 对齐
        PPO trajectory slicing
        Main generation loop"""

        # Store all search results for reward calculation
        # all_search_results = [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]


        # 对 still-active 的 trajectory：
        # 用 LLM 生成 action → 丢进 environment → 得到 observation → 拼回上下文 → 进入下一 turn
        for step in range(self.config.max_turns):# 最多 rollout max_turns 次
            if not active_mask.sum():
                """active_mask：哪些 trajectory 还没结束,active_mask.sum() == 0 → 全部 done,
                👉 所有 trajectory 都结束，就不需要再 rollout 了"""
                break
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )
            # print(f"rollings inputs: {self.tokenizer.batch_decode(rollings.batch['input_ids'][:5].cpu().detach(), skip_special_tokens=True)}")
            #在进入下一次 LLM 生成前，把所有还活着的 trajectory 的输入，
            # 裁剪到当前真正需要的最短有效长度，避免 padding 和历史 obs 把显存炸掉。
            
            # gen_output = self.actor_rollout_wg.generate_sequences(rollings)
            rollings_active = DataProto.from_dict({
                k: v[active_mask] for k, v in rollings.batch.items()
            }) 
            # 只拿“还没结束（active）”的样本，送进 LLM（vLLM）做一次真正的生成（rollout step）。           
            gen_output = self._generate_with_gpu_padding(rollings_active)

            meta_info = gen_output.meta_info
            # 对responses (bsz*rollout.n, response_length)做后处理
            # 先做decode，将token ids解码成字符串，提取<search></search>包裹的动作或是<answer></answer>包裹的答案
            # 并对提取出的search或是answer重新进行encode得到ids返回（右填充）            
            responses_ids, responses_str = self._postprocess_responses(gen_output.batch['responses'])
            # 根据active_mask，将不active的exmaple的ids用pad_token填充，其str为""
            # 因为active的example数量小于等于 batch的大小，为了填充batch，则需要padding not active example
            responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)

            # 调用search engine，返回所有exmaple的 【docs、是否成功、action是否合理、是否是search动作】 的列表
            # Execute in environment and process observations
            next_obs, dones, valid_action, is_search, search_attempted, search_success, _ = self.execute_predictions(
                responses_str, self.tokenizer.pad_token, active_mask
            )
            # print(f"active_mask: {active_mask.cpu().detach()[:5]}")
            # print(f"dones: {dones[:5]}")
            # print(f"valid_action: {valid_action[:5]}")
            # print(f"is_search: {is_search[:5]}")
            # print(f"next_obs: {next_obs[:5]}")

            # # Store search results for active samples
            # search_idx = 0
            # for i, active in enumerate(active_mask):
            #     if active and is_search[i] and search_idx < len(search_results):
            #         # print(f"[DEBUG GEN] Sample {i}: Adding search result: '{str(search_results[search_idx])[:100]}...'")
            #         all_search_results[i].append(search_results[search_idx])
            #         search_idx += 1
            
            # 如果done的话，那么就要mask掉，因此是0
            curr_active_mask = torch.tensor([not done for done in dones], dtype=torch.bool)
            # 上个turn是not active，那么这个轮次还是
            active_mask = active_mask * curr_active_mask
            active_num_list.append(active_mask.sum().item())
            turns_stats[curr_active_mask] += 1
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)
            search_attempt_stats += torch.tensor(search_attempted, dtype=torch.int)
            search_success_stats += torch.tensor(search_success, dtype=torch.int)

            # 处理observation，先右填充编码，再进行max_obs_length截断
            next_obs_ids = self._process_next_obs(next_obs)
            # print(f"processed next_obs w/ special tokens: {self.tokenizer.batch_decode(next_obs_ids[:5].cpu().detach(), skip_special_tokens=False)}")
            # print(f"processed next_obs: {self.tokenizer.batch_decode(next_obs_ids[:5].cpu().detach(), skip_special_tokens=True)}")
            
            # 将每traj的rolling+response_ids+next_obs_ids进行拼接
            # 注意：rolling是左填充，response obs均是右填充
            # 因此 拼接完成后，还需要将中间的padding ids移动到左侧，保持其他token的原有位置，继续维持rollings的左填充
            # Update states
            rollings = self._update_rolling_state(
                rollings,
                responses_ids,
                next_obs_ids
            )
            # print(f"next rollings: {self.tokenizer.batch_decode(rollings.batch['input_ids'][:5].cpu().detach(), skip_special_tokens=True)}")
            # 同样是拼接 original_right_side+response+obs
            # 但保持右填充
            original_right_side = self._update_right_side(
                original_right_side,
                responses_ids,
                next_obs_ids
            )

        # 可能存在一些example经过max_turns次循环后，还是没有得到answer，导致没有not active    
        # final LLM rollout
        if active_mask.sum():
            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )

            # gen_output = self.actor_rollout_wg.generate_sequences(rollings)
            rollings_active = DataProto.from_dict({
                k: v[active_mask] for k, v in rollings.batch.items()
            })            
            gen_output = self._generate_with_gpu_padding(rollings_active)

            meta_info = gen_output.meta_info            
            responses_ids, responses_str = self._postprocess_responses(gen_output.batch['responses'])
            responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)

            # # Execute in environment and process observations
            _, dones, valid_action, is_search, search_attempted, search_success, _ = self.execute_predictions(
                responses_str, self.tokenizer.pad_token, active_mask, do_search=False
            )

            curr_active_mask = torch.tensor([not done for done in dones], dtype=torch.bool)
            active_mask = active_mask * curr_active_mask
            active_num_list.append(active_mask.sum().item())
            valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            valid_search_stats += torch.tensor(is_search, dtype=torch.int)
            search_attempt_stats += torch.tensor(search_attempted, dtype=torch.int)
            search_success_stats += torch.tensor(search_success, dtype=torch.int)
            

            original_right_side = self._update_right_side(
                original_right_side,
                responses_ids,
            )
        
        meta_info['turns_stats'] = turns_stats.tolist()
        meta_info['active_mask'] = active_mask.tolist()
        meta_info['valid_action_stats'] = valid_action_stats.tolist()
        meta_info['valid_search_stats'] = valid_search_stats.tolist()
        meta_info['search_attempt_stats'] = search_attempt_stats.tolist()
        meta_info['search_success_stats'] = search_success_stats.tolist()
        # meta_info['all_search_results'] = all_search_results
        
        print("ACTIVE_TRAJ_NUM:", active_num_list)
        
        # 拼接origin_left+累积的模型输出和工具调用
        return self._compose_final_output(original_left_side, original_right_side, meta_info)

    def _compose_final_output(self, left_side: Dict,
                            right_side: Dict,
                            meta_info: Dict) -> Tuple[Dict, Dict]:
        """Compose final generation output."""
        final_output = right_side.copy()
        final_output['prompts'] = left_side['input_ids']
        
        # Combine input IDs
        final_output['input_ids'] = torch.cat([
            left_side['input_ids'],
            right_side['responses']
        ], dim=1)
        
        # Create attention mask and position ids
        final_output['attention_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses'])
        ], dim=1)
        final_output['info_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses_with_info_mask'])
        ], dim=1)
        
        final_output['position_ids'] = self.tensor_fn.create_position_ids(
            final_output['attention_mask']
        )
        
        final_output = DataProto.from_dict(final_output)
        final_output.meta_info.update(meta_info)
        
        return final_output

    def execute_predictions(
        self,
        predictions: List[str],
        pad_token: str,
        active_mask=None,
        do_search=True,
    ) -> Tuple[List[str], List[int], List[int], List[int], List[int], List[int], List[str]]:
        """
        Execute predictions across multiple environments.
        NOTE: the function is the actual `step` function in the environment
        NOTE penalty_for_invalid is not included in observation shown to the LLM
        
        Args:
            envs: List of environment instances
            predictions: List of action predictions
            pad_token: Token to use for padding
            
        Returns:
            List of observation strings
        """
        cur_actions, contents = self.postprocess_predictions(predictions)
        next_obs, dones, valid_action, is_search = [], [], [], []
        search_attempted, search_success = [], []
        
        search_queries = [content for action, content in zip(cur_actions, contents) if action == 'search']
        if do_search:
            search_results, search_status = self.batch_search(search_queries)
            assert len(search_results) == sum([1 for action in cur_actions if action == 'search'])
        else:
            search_results = [''] * sum([1 for action in cur_actions if action == 'search'])
            search_status = [False] * len(search_results)

        # Store original search results before they get consumed
        original_search_results = search_results.copy()

        for i, (action, active) in enumerate(zip(cur_actions, active_mask)):
            
            if not active:
                next_obs.append('')
                dones.append(1)
                valid_action.append(0)
                is_search.append(0)
                search_attempted.append(0)
                search_success.append(0)
            else:
                if action == 'answer':
                    next_obs.append('')
                    dones.append(1)
                    valid_action.append(1)
                    is_search.append(0)
                    search_attempted.append(0)
                    search_success.append(0)
                elif action == 'search':
                    # next_obs.append(f'\n\n<information>{search_results.pop(0).strip()}</information>\n\n')
                    result = search_results.pop(0)
                    succeeded = search_status.pop(0)
                    next_obs.append(f'<information>{result.strip()}\n</information>\n')
                    dones.append(0)
                    valid_action.append(1)
                    is_search.append(1)
                    search_attempted.append(int(do_search))
                    search_success.append(int(succeeded))
                else:
                    next_obs.append(f'\nMy previous action is invalid. \
If I want to search, I should put the query between <search> and </search>. \
If I want to give the final answer, I should put the answer between <answer> and </answer>. Let me try again.\n')
                    dones.append(0)
                    valid_action.append(0)
                    is_search.append(0)
                    search_attempted.append(0)
                    search_success.append(0)
                    # next_obs.append('')
                    # dones.append(1)
                    # valid_action.append(0)
                    # is_search.append(0)
            
        assert len(search_results) == 0
        assert len(search_status) == 0
            
        return (
            next_obs,
            dones,
            valid_action,
            is_search,
            search_attempted,
            search_success,
            original_search_results,
        )

    def postprocess_predictions(self, predictions: List[Any]) -> Tuple[List[int], List[bool]]:
        """
        Process (text-based) predictions from llm into actions and validity flags.
        
        Args:
            predictions: List of raw predictions
            
        Returns:
            Tuple of (actions list, validity flags list)
        """
        actions = []
        contents = []
                
        for prediction in predictions:
            if isinstance(prediction, str): # for llm output
                pattern = r'<(search|answer)>(.*?)</\1>'
                match = re.search(pattern, prediction, re.DOTALL)
                if match:
                    content = match.group(2).strip()  # Return only the content inside the tags
                    action = match.group(1)
                else:
                    content = ''
                    action = None
            else:
                raise ValueError(f"Invalid prediction type: {type(prediction)}")
            
            actions.append(action)
            contents.append(content)
            
        return actions, contents

    def batch_search(self, queries: List[str] = None) -> Tuple[List[str], List[bool]]:
        """
        Batchified search for queries.
        Args:
            queries: queries to call the search engine
        Returns:
            search results which is concatenated into a string
        """
        queries = queries or []
        if not queries:
            return [], []

        try:
            results = self._batch_search(queries)
            passages = [self._passages2string(result) for result in results]
            return passages, [True] * len(passages)
        except RetrievalError as exc:
            if self.config.search_failure_mode == "raise":
                raise

            print(f"[WARNING] {exc}")
            fallback = (
                "Retrieval service is temporarily unavailable. "
                "Please reason with the available information."
            )
            return [fallback] * len(queries), [False] * len(queries)

    def _batch_search(self, queries):
        payload = {
            "queries": queries,
            "topk": self.config.topk,
            "return_scores": True
        }

        max_attempts = max(1, int(self.config.search_max_retries))
        retryable_status = {408, 429, 500, 502, 503, 504}
        last_error = None

        for attempt in range(max_attempts):
            try:
                response = self.search_session.post(
                    self.config.search_url,
                    json=payload,
                    timeout=(
                        float(self.config.search_connect_timeout),
                        float(self.config.search_read_timeout),
                    ),
                )

                if response.status_code in retryable_status:
                    raise RetrievalError(
                        f"retriever returned retryable HTTP status {response.status_code}"
                    )

                response.raise_for_status()
                body = response.json()
                results = body.get('result') if isinstance(body, dict) else None

                self._validate_search_results(results, expected_count=len(queries))
                return results

            except requests.HTTPError as exc:
                # Non-transient 4xx errors generally indicate a bad request or
                # incompatible server API and should not be retried.
                raise RetrievalError(f"non-retryable retriever HTTP error: {exc}") from exc
            except (requests.RequestException, ValueError, RetrievalError) as exc:
                last_error = exc
                if attempt + 1 >= max_attempts:
                    break

                delay = (
                    max(0.0, float(self.config.search_retry_backoff)) * (2 ** attempt)
                    + random.uniform(0.0, 0.1)
                )
                time.sleep(delay)

        raise RetrievalError(
            f"retrieval failed after {max_attempts} attempt(s): {last_error}"
        )

    @staticmethod
    def _validate_search_results(results, expected_count: int) -> None:
        if not isinstance(results, list):
            raise RetrievalError("retriever response field 'result' is not a list")
        if len(results) != expected_count:
            raise RetrievalError(
                f"retriever returned {len(results)} result groups for "
                f"{expected_count} queries"
            )

        for result_index, result in enumerate(results):
            if not isinstance(result, list):
                raise RetrievalError(f"retriever result group {result_index} is not a list")
            for doc_index, doc_item in enumerate(result):
                document = doc_item.get('document') if isinstance(doc_item, dict) else None
                contents = document.get('contents') if isinstance(document, dict) else None
                if not isinstance(contents, str):
                    raise RetrievalError(
                        f"retriever document {result_index}:{doc_index} has no string contents"
                    )

    def _passages2string(self, retrieval_result):
        format_reference = ''
        for idx, doc_item in enumerate(retrieval_result):
            
            content = doc_item['document']['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"

        return format_reference
