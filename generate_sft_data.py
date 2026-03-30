# import openai
# import re
import json
import requests
from verl.utils.reward_score.qa_em import em_check
from verl.utils.reward_score.qa_em_format import is_valid_sequence
from tqdm import tqdm

# 硅基流动
API_URL = "https://api.siliconflow.cn/v1/chat/completions"
API_KEY = "YOUR_API_KEY"
model = "deepseek-ai/DeepSeek-V3.2"
headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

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

def get_query(text):
    import re
    pattern = re.compile(r"<search>(.*?)</search>", re.DOTALL)
    matches = pattern.findall(text)
    if matches:
        return matches[-1]
    else:
        return None
    
def get_answer(text):
    import re
    pattern = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
    matches = pattern.findall(text)
    if matches:
        return matches[-1]
    else:
        return None

def search(query: str):
    payload = {
            "queries": [query],
            "topk": 3,
            "return_scores": True
        }
    results = requests.post("http://127.0.0.1:8000/retrieve", json=payload).json()['result']
                
    def _passages2string(retrieval_result):
        format_reference = ''
        for idx, doc_item in enumerate(retrieval_result):
                        
            content = doc_item['document']['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"
        return format_reference

    return _passages2string(results[0])

def generate_trajectory(question: str, max_turns: int = 4, data_source: str = "nq"):

    full_trajectory = "" # 用于保存最终的 SFT 文本
    answer = ""
    if data_source == "nq":
        hint = "This is a simple question. One search is usually enough."
    else:
        hint = "This is a complex multi-hop question. You MUST decompose it and use <search> at least TWICE to find the bridge entity first, then the final answer."
    
    prompt = TEMPLATE.format(question=question, hint=hint)
    messages = [{"role": "user", "content": prompt}]

    for turn in range(max_turns):
    
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.6,
            "max_tokens": 2048,
            "stop": ["</search>", "</answer>"],
            "response_format": {"type": "text"}
        }
        
        try:
            response = requests.post(API_URL, json=payload, headers=headers)
            response.raise_for_status()
        except Exception as e:
            print(f"API 请求失败")

        output_text = response.json()['choices'][0]['message']['content']
        finish_reason = response.json()['choices'][0]['finish_reason']

        # 处理模型输出
        if finish_reason == "stop":
            # 检查是因为哪个 stop word 停下的
            # 注意：API 返回的文本通常不包含 stop word 本身，需要我们手动补全
            
            if "<search>" in output_text:
                # 模型发起了搜索
                output_text += "</search>\n" # 补全标签
                full_trajectory += f"<think>{output_text.rsplit('<search>', 1)[0]}</think>\n<search>{output_text.rsplit('<search>', 1)[1]}"
                
                # 提取 Query
                query = get_query(output_text)
                if query:               
                    # 执行真实搜索
                    search_results = search(query)
                    info_block = f"<information>{search_results}</information>\n"
                    full_trajectory += info_block
                    
                    # 将模型的输出和环境的返回加入历史记录，继续下一轮
                    messages.append({"role": "assistant", "content": output_text})
                    messages.append({"role": "user", "content": info_block})
                    continue # 进入下一轮循环，让模型继续 <think>
                    
            elif "<answer>" in output_text:
                # 模型给出了最终答案
                output_text += "</answer>"
                answer = get_answer(output_text)
                full_trajectory += f"<answer>{answer}</answer>"
                break # 结束循环
                
        else:
            # 达到 max_tokens 或其他异常
            full_trajectory += f"<answer>{output_text}</answer>"
            break

    return full_trajectory, answer


if __name__ == "__main__":
    with open("sampled_qa_dataset.json", "r") as f:
        qa_ds = json.load(f)

    nq_cnt = 0
    hotpotqa_cnt = 0
    sft_data = []
    nq_total_nums = 300  # 或许设为 400：600 更好些？
    hotpot_total_nums = 700

    with tqdm(qa_ds, ncols=80) as pbar:
        for data in pbar:
            if nq_cnt >= nq_total_nums and hotpotqa_cnt >= hotpot_total_nums:
                break
            elif nq_cnt >= nq_total_nums and data["data_source"] == "nq":
                continue
            elif hotpotqa_cnt >= hotpot_total_nums and data["data_source"] == "hotpotqa":
                continue

            query = data["question"]
            full_trajectory, answer, is_valid = generate_trajectory(query, data_source=data["data_source"])

            if not is_valid:
                break

            ground_truth = data["answer"]
            if em_check(answer, ground_truth) == 1 and "<search>" in full_trajectory and is_valid_sequence(full_trajectory):
                sft_sample = {
                    "instruction": VANILLA_TEMPLATE.format(question=query),
                    "input": "",
                    "output": full_trajectory
                }
                sft_data.append(sft_sample)

                # if nq_cnt % 5 == 0 or hotpotqa_cnt % 5 == 0:
                #     print(sft_sample)
                #     print("-" * 80)

                if data["data_source"] == "nq":
                    nq_cnt += 1
                else:
                    hotpotqa_cnt += 1

            pbar.set_postfix(nq=nq_cnt, hotpotqa=hotpotqa_cnt)

    with open("sft_data.json", "w") as f:
        json.dump(sft_data, f)
