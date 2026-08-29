# DeepSearch-R1

Use GSPO, Adaptive Curriculum Learning (ACL) and SFT (optional for base model) for more stable agentic RL learning.

## Installation

### Search-r1 environment
```bash
conda create -n searchr1 python=3.9
conda activate searchr1
# install torch [or you can skip this step and let vllm to install the correct version for you]
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
# install vllm
pip3 install vllm==0.6.3 # or you can install 0.5.4, 0.4.2 and 0.3.1

# verl
pip install -e .

# flash attention 2
pip3 install flash-attn --no-build-isolation
pip install wandb
```

### Retriever environment (optional)
If you would like to call a local retriever as the search engine, you can install the environment as follows. (We recommend using a seperate environment.)
```bash
conda create -n retriever python=3.10
conda activate retriever

# we recommend installing torch with conda for faiss-gpu
conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 pytorch-cuda=12.1 -c pytorch -c nvidia
pip install transformers datasets pyserini

## install the gpu version faiss to guarantee efficient RL rollout
conda install -c pytorch -c nvidia faiss-gpu=1.8.0

## API function
pip install uvicorn fastapi
```


## Quick start

Train a reasoning + search LLM on NQ dataset with e5 as the retriever and wikipedia as the corpus.

(1) Download the indexing and corpus.
```bash
save_path=/the/path/to/save
python scripts/download.py --save_path $save_path
cat $save_path/part_* > $save_path/e5_Flat.index
gzip -d $save_path/wiki-18.jsonl.gz

save_path=/home/eeg2img/eeg2img/Search-R1-main/NQ_dataset
python scripts/download.py --save_path $save_path
cat $save_path/part_* > $save_path/e5_Flat.index
gzip -d $save_path/wiki-18.jsonl.gz
```

(2) Process the NQ dataset.
```bash
python scripts/data_process/nq_search.py
```

(3.1) (Optional) If you choose to SFT before RL, run the following scripts to generate SFT data.
```bash
# If you use a local teacher model, first start the vLLM service
bash vllm_deploy.sh
# generate the cold start data
python generate_cold_start_data.py
```
You can use your prefered LLM and set the API KEY for reasoning trajectory distillation.

(3.2) (Optional) Finetune the student model with the distilled data. If you use LlamaFactory, run the following script.
```bash
conda create -n llamaFactory python=3.11
conda activate llamaFactory

cd LlamaFactory
pip install -e .
pip install -r requirements/metrics.txt
bash train_qwen_2.5_3b_it.sh
# merge the LoRA checkpoint
bash merge.sh
```
We have already masked the token loss between `<search>` and `</search>`.

(4) Launch a local retrieval server on another terminal.
```bash
conda activate retriever
bash retrieval_launch.sh
```

(5) Run RL training with Qwen2.5-3b-base/instruct.
```bash
conda activate searchr1
# There is a possibility of training collapse, so we recommend training with gspo for several tens of steps and then continue with ppo.
bash train_gspo.sh
```

## Preliminary results

The instruct model (Qwen2.5-3b-instruct) can conduct multi-turn search engine calling and reasoning after RL.

![gspo-qwen2.5-3b-instruct](public/gspo-qwen2.5-3b-instruct.png)

However, the base model (Qwen2.5-3b-base) can only conduct single-turn search engine calling. Through cold start, it can learn to conduct multi-turn searching and reasoning.

![sft-gspo-qwen2.5-3b-base](public/sft-gspo-qwen2.5-3b-base.png)

### Base model

| Method               |        NQ |  TriviaQA |     PopQA |  HotpotQA |     2wiki |   Musique | Bamboogle |      Avg. |
| -------------------- | --------: | --------: | --------: | --------: | --------: | --------: | --------: | --------: |
| PPO (baseline)       |     0.406 |     0.587 |     0.435 |     0.284 |     0.273 |     0.049 |     0.088 |     0.303 |
| GRPO (baseline)      |     0.421 |     0.583 |     0.413 |     0.297 |     0.274 |     0.066 |     0.128 |     0.312 |
| GSPO + ACL       | **0.441** | **0.610** |     0.435 |     0.316 |     0.267 |     0.077 |     0.097 |     0.320 |
| SFT                  |     0.272 |     0.378 |     0.276 |     0.189 |     0.156 |     0.053 |     0.121 |     0.206 |
| SFT + GSPO + ACL |     0.437 |     0.599 | **0.443** | **0.364** | **0.386** | **0.105** | **0.250** | **0.369** |

### Instruct model

| Method          |        NQ |  TriviaQA |     PopQA |  HotpotQA |     2wiki |   Musique | Bamboogle |      Avg. |
| --------------- | --------: | --------: | --------: | --------: | --------: | --------: | --------: | --------: |
| PPO (baseline)  |     0.341 |     0.545 |     0.378 |     0.324 |     0.319 |     0.103 |     0.264 |     0.325 |
| GRPO (baseline) |     0.397 |     0.565 |     0.391 |     0.331 |     0.310 |     0.124 |     0.232 |     0.336 |
| GSPO + ACL  | **0.454** | **0.602** | **0.440** | **0.399** | **0.396** | **0.152** | **0.331** | **0.396** |

### Compare SFT teacher model during cold start

| T Model                   | Method               |        NQ |  TriviaQA |     PopQA |  HotpotQA |     2wiki |   Musique | Bamboogle |      Avg. |
| ------------------------- | -------------------- | --------: | --------: | --------: | --------: | --------: | --------: | --------: | --------: |
| Qwen-2.5-3b-Instruct-GSPO | SFT                  |     0.272 |     0.378 |     0.276 |     0.189 |     0.156 |     0.053 |     0.121 |     0.206 |
| Qwen-2.5-3b-Instruct-GSPO | SFT + GSPO + ACL | **0.437** |     0.599 | **0.443** | **0.364** | **0.386** | **0.105** | **0.250** | **0.369** |
| Deepseek-V3.2             | SFT                  |     0.296 |     0.486 |     0.321 |     0.263 |     0.255 |     0.092 |     0.242 |     0.279 |
| Deepseek-V3.2             | SFT + GSPO + ACL | **0.437** | **0.605** |     0.434 |     0.310 |     0.304 |     0.078 |     0.153 |     0.332 |


## Inference
#### You can play with the trained DeepSearch-R1 model with your own question.
(1) Launch a local retrieval server on another terminal.
```bash
conda activate retriever
bash retrieval_launch.sh
```

(2) Run inference.
```bash
conda activate searchr1
python infer.py
```
You can modify the ```question``` on line 7 to something you're interested in.

## Evaluation
#### You can run the following script to evaluate the finetuned model.
```bash
bash scripts/nq_hotpotqa/evaluate_gspo.sh
```

## Use your own dataset

### QA data
For each question-answer sample, it should be a dictionary containing the desired content as below:

```
data = {
        "data_source": data_source,
        "prompt": [{
            "role": "user",
            "content": question,
        }],
        "ability": "fact-reasoning",
        "reward_model": {
            "style": "rule",
            "ground_truth": solution
        },
        "extra_info": {
            'split': split,
            'index': idx,
        }
    }
```

You can refer to ```scripts/data_process/nq_search.py``` for a concrete data processing example.

### Corpora

It is recommended to make your corpus a jsonl file, where each line (a dictionary with "id" key and "contents" key) corresponds to one passage. You can refer to ```example/corpus.jsonl``` for an example.

The "id" key corresponds to the passage id, while the "contents" key corresponds to the passage content ('"' + title + '"\n' + text).
For example:
```
{"id": "0", "contents": "Evan Morris Evan L. Morris (January 26, 1977 \u2013 July 9, 2015) was a lobbyist for Genentech and its parent corporation Roche in Washington."}
...
{"id": "100", "contents": "Three years later, when the United States Exploring Expedition to little-known portions of the globe was organised under Charles Wilkes, Hale was recommended, while yet an undergraduate."}
...
```

**Index your corpora (optional).**
If you would like to use a local retriever as the search engine, you can index your own corpus by:
```
bash search_r1/search/build_index.sh
```
You can change ```retriever_name``` and ```retriever_model``` to your interested off-the-shelf retriever.

## Use your own search engine

Our codebase supports local sparse retriever (e.g., BM25), local dense retriever (both flat indexing with GPUs and ANN indexing with CPUs) and online search engine (e.g., Google, Bing, etc). More details can be found [here](https://github.com/PeterGriffinJin/Search-R1/tree/main/docs/retriever.md).

The main philosophy is to launch a local or remote search engine server separately from the main RL training pipeline. 

The LLM can call the search engine by calling the search API (e.g., "http://127.0.0.1:8000/retrieve").

You can refer to ```search_r1/search/retrieval_server.py``` for an example of launching a local retriever server.

## Features
- Support local sparse retrievers (e.g., BM25). ✔️
- Support local dense retrievers (both flat indexing and ANN indexing) ✔️
- Support google search / bing search / brave search API and others. ✔️
- Support off-the-shelf neural rerankers. ✔️
- Support different RL methods (e.g., PPO, GRPO, reinforce). ✔️
- Support different LLMs (e.g., llama3, Qwen2.5, etc). ✔️

## Acknowledge

This project is entirely based on [Search-R1](https://github.com/petergriffinjin/search-r1).
We sincerely appreciate the efforts of these teams for their contributions to open-source research and development.
