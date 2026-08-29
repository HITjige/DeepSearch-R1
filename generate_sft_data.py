import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import requests
from tqdm import tqdm

from verl.utils.reward_score.qa_em import em_check
from verl.utils.reward_score.qa_em_format import is_valid_sequence


# SiliconFlow completion API. Keep credentials out of source control.
API_URL = os.getenv("SILICONFLOW_API_URL", "https://api.siliconflow.cn/v1/chat/completions")
API_KEY = os.getenv("SILICONFLOW_API_KEY", "").strip()
MODEL = os.getenv("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V3.2")
RETRIEVER_URL = os.getenv("RETRIEVER_URL", "http://127.0.0.1:8000/retrieve")
REQUEST_TIMEOUT = float(os.getenv("SFT_REQUEST_TIMEOUT", "120"))
MAX_RETRIES = int(os.getenv("SFT_MAX_RETRIES", "3"))
ASSISTANT_MARKER = "<|im_start|>assistant"


TEMPLATE = """Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine once by <search> query </search> in each response and it will return the top searched results between <information> and </information>. \
{hint} \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""

VANILLA_TEMPLATE = """Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine once by <search> query </search> in each response and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""


class APIRequestError(RuntimeError):
    """Raised after an HTTP API request cannot be completed safely."""


def _post_json(
    url: str,
    payload: Dict[str, Any],
    *,
    request_name: str,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """POST JSON with timeout, bounded retries, and response validation."""
    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            response_data = response.json()
            if not isinstance(response_data, dict):
                raise ValueError(f"expected a JSON object, got {type(response_data).__name__}")
            return response_data
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            print(f"{request_name}请求失败（第 {attempt}/{MAX_RETRIES} 次）：{exc}")
            if attempt < MAX_RETRIES:
                time.sleep(2 ** (attempt - 1))

    raise APIRequestError(f"{request_name}请求在 {MAX_RETRIES} 次尝试后仍失败") from last_error


def request_completion(messages: List[Dict[str, str]]) -> Tuple[str, str]:
    """Call the completion API and return validated content and finish reason."""
    if not API_KEY:
        raise APIRequestError("未设置 SILICONFLOW_API_KEY 环境变量")

    payload = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.6,
        "max_tokens": 2048,
        "stop": ["</search>", "</answer>"],
        "response_format": {"type": "text"},
    }
    response_data = _post_json(
        API_URL,
        payload,
        request_name="大模型 API",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
    )

    try:
        choice = response_data["choices"][0]
        output_text = choice["message"]["content"]
        finish_reason = choice["finish_reason"]
    except (KeyError, IndexError, TypeError) as exc:
        raise APIRequestError("大模型 API 响应缺少 choices/message/content 等必要字段") from exc

    if not isinstance(output_text, str) or not output_text.strip():
        raise APIRequestError("大模型 API 返回了空的 content")
    if not isinstance(finish_reason, str):
        raise APIRequestError("大模型 API 返回了无效的 finish_reason")

    return output_text, finish_reason


def _normalize_model_turn(output_text: str) -> Tuple[str, str, str]:
    """Normalize one model response into one canonical think + action turn."""
    output_text = output_text.strip()
    action_matches = list(re.finditer(r"<(search|answer)>", output_text))
    if len(action_matches) != 1:
        raise ValueError(f"expected exactly one action tag, found {len(action_matches)}")

    action_match = action_matches[0]
    action = action_match.group(1)
    reasoning_text = output_text[:action_match.start()].strip()
    action_text = output_text[action_match.end():]
    closing_tag = f"</{action}>"

    if closing_tag in action_text:
        content, suffix = action_text.split(closing_tag, 1)
        if suffix.strip():
            raise ValueError("unexpected content after the action closing tag")
    else:
        # The completion API omits the configured stop sequence from content.
        content = action_text

    wrapped_reasoning = re.fullmatch(r"<think>(.*?)</think>", reasoning_text, re.DOTALL)
    if wrapped_reasoning:
        reasoning_text = wrapped_reasoning.group(1).strip()
    elif "<think>" in reasoning_text or "</think>" in reasoning_text:
        raise ValueError("unbalanced or malformed think tags")

    content = content.strip()
    if not reasoning_text:
        raise ValueError("empty reasoning before action")
    if not content:
        raise ValueError(f"empty {action} content")
    if re.search(r"</?(?:think|search|information|answer)>", content):
        raise ValueError(f"nested tag found inside {action} content")

    canonical_turn = (
        f"<think>{reasoning_text}</think>\n"
        f"<{action}>{content}</{action}>"
    )
    return action, content, canonical_turn


def validate_trajectory(trajectory: str) -> Tuple[bool, str]:
    """Validate an SFT output while preserving its marker-free saved format."""
    return is_valid_sequence(f"{ASSISTANT_MARKER}\n{trajectory}")


def search(query: str) -> str:
    payload = {
        "queries": [query],
        "topk": 3,
        "return_scores": True,
    }
    response_data = _post_json(
        RETRIEVER_URL,
        payload,
        request_name="检索 API",
    )

    try:
        retrieval_result = response_data["result"][0]
    except (KeyError, IndexError, TypeError) as exc:
        raise APIRequestError("检索 API 响应缺少 result[0]") from exc

    if not isinstance(retrieval_result, list) or not retrieval_result:
        raise APIRequestError("检索 API 没有返回任何文档")

    formatted_passages = []
    for idx, doc_item in enumerate(retrieval_result):
        try:
            content = doc_item["document"]["contents"]
        except (KeyError, TypeError) as exc:
            raise APIRequestError(f"检索 API 第 {idx + 1} 个文档缺少 contents") from exc
        if not isinstance(content, str) or not content.strip():
            raise APIRequestError(f"检索 API 第 {idx + 1} 个文档 contents 为空")

        title, separator, text = content.partition("\n")
        if not separator:
            text = ""
        formatted_passages.append(f"Doc {idx + 1}(Title: {title}) {text}".rstrip())

    return "\n".join(formatted_passages)


def generate_trajectory(
    question: str,
    max_turns: int = 4,
    data_source: str = "nq",
) -> Tuple[str, str, bool]:
    """Generate one search trajectory and always return trajectory, answer, validity."""
    if max_turns < 1:
        raise ValueError("max_turns must be at least 1")

    if data_source == "nq":
        hint = "This is a simple question. One search is usually enough."
    else:
        hint = "This is a complex multi-hop question. You MUST decompose it and use <search> at least TWICE to find the bridge entity first, then the final answer."

    prompt = TEMPLATE.format(question=question, hint=hint)
    messages = [{"role": "user", "content": prompt}]
    trajectory_parts = []

    for turn in range(max_turns):
        try:
            output_text, finish_reason = request_completion(messages)
        except APIRequestError as exc:
            print(f"轨迹生成失败（turn={turn + 1}）：{exc}")
            return "\n".join(trajectory_parts), "", False

        if finish_reason != "stop":
            print(f"轨迹生成失败（turn={turn + 1}）：finish_reason={finish_reason}")
            return "\n".join(trajectory_parts), "", False

        try:
            action, content, canonical_turn = _normalize_model_turn(output_text)
        except ValueError as exc:
            print(f"轨迹格式无效（turn={turn + 1}）：{exc}")
            return "\n".join(trajectory_parts), "", False

        trajectory_parts.append(canonical_turn)

        if action == "answer":
            full_trajectory = "\n".join(trajectory_parts)
            is_valid, reason = validate_trajectory(full_trajectory)
            if not is_valid:
                print(f"完整轨迹格式无效：{reason}")
            return full_trajectory, content, is_valid

        try:
            search_results = search(content)
        except APIRequestError as exc:
            print(f"轨迹检索失败（turn={turn + 1}）：{exc}")
            return "\n".join(trajectory_parts), "", False

        info_block = f"<information>{search_results}\n</information>"
        trajectory_parts.append(info_block)
        messages.append({"role": "assistant", "content": canonical_turn})
        messages.append({"role": "user", "content": info_block})

    print(f"轨迹生成失败：在 {max_turns} 个 turn 内未生成最终答案")
    return "\n".join(trajectory_parts), "", False


def main() -> None:
    if not API_KEY:
        raise RuntimeError(
            "未设置 SILICONFLOW_API_KEY。请先执行："
            "export SILICONFLOW_API_KEY='your-api-key'"
        )

    with open("sampled_qa_dataset.json", "r", encoding="utf-8") as f:
        qa_ds = json.load(f)

    nq_cnt = 0
    hotpotqa_cnt = 0
    sft_data = []
    nq_total_nums = 300
    hotpot_total_nums = 700

    with tqdm(qa_ds, ncols=80) as pbar:
        for data in pbar:
            if nq_cnt >= nq_total_nums and hotpotqa_cnt >= hotpot_total_nums:
                break
            if nq_cnt >= nq_total_nums and data["data_source"] == "nq":
                continue
            if hotpotqa_cnt >= hotpot_total_nums and data["data_source"] == "hotpotqa":
                continue

            query = data["question"]
            full_trajectory, answer, is_valid = generate_trajectory(
                query,
                data_source=data["data_source"],
            )

            # A failed sample should not terminate generation for the remaining dataset.
            if not is_valid:
                continue

            ground_truth = data["answer"]
            if em_check(answer, ground_truth) == 1 and "<search>" in full_trajectory:
                sft_data.append({
                    "instruction": VANILLA_TEMPLATE.format(question=query),
                    "input": "",
                    "output": full_trajectory,
                })

                if data["data_source"] == "nq":
                    nq_cnt += 1
                else:
                    hotpotqa_cnt += 1

            pbar.set_postfix(nq=nq_cnt, hotpotqa=hotpotqa_cnt)

    with open("sft_data.json", "w", encoding="utf-8") as f:
        json.dump(sft_data, f, ensure_ascii=False)


if __name__ == "__main__":
    main()