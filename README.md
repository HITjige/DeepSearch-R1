# DeepSearch-R1

DeepSearch-R1 studies stable agentic reinforcement learning for language models that reason, call a search engine, consume retrieved evidence, and return short factual answers. The project combines an optional cold-start SFT stage with GSPO, adaptive curriculum learning (ACL), retrieval-state masking, and redundancy penalties for repeated searches.

This repository is built on [Search-R1](https://github.com/PeterGriffinJin/Search-R1) and [verl](https://github.com/volcengine/verl).

## Method overview

- **Cold-start SFT:** distill compact one-search and two-search trajectories from a stronger teacher. Candidates are retained only when the final answer is correct, the complete tag sequence is valid, queries do not repeat, and every later retrieval adds at least one unseen document.
- **GSPO:** optimize a sequence-level clipped policy objective with asymmetric clipping bounds while using group-relative advantages.
- **Adaptive curriculum:** gradually reduces the contribution of the auxiliary process reward as task completion and process quality improve.
- **Redundancy penalty:** penalizes normalized duplicate queries and successful later retrievals that contain no new document.
- **State masking:** retrieved observations remain visible as context but are excluded from policy-gradient updates.

The RL reward used by the current GSPO script is:

```text
R_task = EM(answer, ground_truth) * valid_format
R_aux  = valid_format * (0.5 + 0.5 * retrieval_hit)
alpha  = alpha_max * (1 - EMA(R_task)) * (1 - EMA(R_aux))
R      = R_task + alpha * (1 - R_task) * R_aux - redundancy_penalty
```

Here, `retrieval_hit` means that a retrieved observation contains a normalized golden-answer token sequence. The redundancy penalty is capped by `reward_model.redundancy_penalty.max_penalty`.

## Installation

The default training scripts target a single node with two 80 GB A100 GPUs. Change the GPU IDs, batch sizes, model paths, and checkpoint paths before running them on a different setup.

### Search-R1 environment

```bash
conda create -n searchr1 python=3.9 -y
conda activate searchr1

pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install flash-attn --no-build-isolation
pip install vllm==0.6.3
pip install -e .
```

The root package constrains Transformers to `<4.48` and vLLM to `<=0.6.3`. The current experiments use Transformers 4.47.1 and vLLM 0.6.3.

### Retriever environment

A separate environment is recommended for the local FAISS retriever.

```bash
conda create -n retriever python=3.10 -y
conda activate retriever

conda install pytorch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 \
    pytorch-cuda=12.1 -c pytorch -c nvidia
conda install faiss-gpu=1.8.0 -c pytorch -c nvidia
pip install transformers datasets pyserini uvicorn fastapi
```

### LlamaFactory environment (optional SFT)

The bundled LlamaFactory version requires a newer Python and Transformers stack, so it should not share the `searchr1` environment.

```bash
conda create -n llamafactory python=3.11 -y
conda activate llamafactory

cd LlamaFactory
pip install -e .
pip install -r requirements/metrics.txt
cd ..
```

## Quick start

The default setup uses E5 retrieval over the Wikipedia-2018 corpus, NQ and HotpotQA for RL training, and seven QA datasets for evaluation.

### 1. Download the retrieval index and corpus

```bash
RETRIEVER_DATA_DIR=/path/to/retrieval_data
mkdir -p "$RETRIEVER_DATA_DIR"

python scripts/download.py --save_path "$RETRIEVER_DATA_DIR"
cat "$RETRIEVER_DATA_DIR"/part_* > "$RETRIEVER_DATA_DIR/e5_Flat.index"
gzip -dk "$RETRIEVER_DATA_DIR/wiki-18.jsonl.gz"
```

This produces:

```text
/path/to/retrieval_data/
├── e5_Flat.index
└── wiki-18.jsonl
```

### 2. Download the preprocessed QA dataset

The default training scripts use the preprocessed [PeterJinGo/nq_hotpotqa_train](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train) dataset. Its training split contains NQ and HotpotQA. Its test split contains NQ, TriviaQA, PopQA, HotpotQA, 2WikiMultiHopQA, MuSiQue, and Bamboogle.

```bash
huggingface-cli download PeterJinGo/nq_hotpotqa_train \
    train.parquet test.parquet \
    --repo-type dataset \
    --local-dir data/nq_hotpotqa_train
```

The resulting layout should be:

```text
data/nq_hotpotqa_train/
├── train.parquet
└── test.parquet
```

The scripts under `scripts/data_process/` are not required for this default dataset. They are examples for rebuilding or adapting QA data.

### 3. Launch the local retriever

Start the retriever in the `retriever` environment. Select GPU IDs that do not conflict with the teacher, SFT, or RL jobs.

```bash
conda activate retriever

RETRIEVER_DATA_DIR=/path/to/retrieval_data
CUDA_VISIBLE_DEVICES=0 nohup python search_r1/search/retrieval_server.py \
    --index_path "$RETRIEVER_DATA_DIR/e5_Flat.index" \
    --corpus_path "$RETRIEVER_DATA_DIR/wiki-18.jsonl" \
    --topk 3 \
    --retriever_name e5 \
    --retriever_model intfloat/e5-base-v2 \
    --faiss_gpu \
    > retriever.log 2>&1 &
```

The server listens on `http://127.0.0.1:8000/retrieve`. The repository also provides `retrieval_launch.sh`, but its local paths and GPU IDs must be updated before use.

### 4. Optional cold-start SFT

Cold-start SFT is particularly useful for a base model that otherwise tends to collapse to a single search under the current RL setup.

#### 4.1 Launch a teacher model

The teacher must be served through an OpenAI-compatible chat-completions API. The example below uses a locally fine-tuned Qwen2.5-3B-Instruct checkpoint and vLLM:

```bash
conda activate searchr1

TEACHER_MODEL=/path/to/qwen2.5-3b-instruct-gspo
CUDA_VISIBLE_DEVICES=2 VLLM_ATTENTION_BACKEND=XFORMERS \
python -m vllm.entrypoints.openai.api_server \
    --model "$TEACHER_MODEL" \
    --served-model-name search-r1-qwen2.5-3b-instruct \
    --host 127.0.0.1 \
    --port 8001 \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 8192 \
    --gpu-memory-utilization 0.80 \
    --max-num-seqs 64
```

`vllm_deploy.sh` provides the same service pattern, but its model path, Python path, and GPU ID are machine-specific.

#### 4.2 Generate the cold-start dataset

Keep both the retriever on port 8000 and the teacher on port 8001 running:

```bash
conda activate searchr1
export SFT_TEACHER_MODEL=search-r1-qwen2.5-3b-instruct

python generate_cold_start_data.py \
    --input data/nq_hotpotqa_train/train.parquet \
    --output LlamaFactory/data/search_r1_sft_data_qwen_2.5_3b_it.json \
    --num-samples 1000 \
    --candidates-per-question 4
```

By default, the dataset contains 500 one-search and 500 two-search examples. HotpotQA contributes at most 40% of the one-search quota; NQ fills the remaining one-search quota. Use `--resume` to continue an interrupted generation run.

After generation completes, stop the teacher server if its GPU is needed by SFT or RL.

#### 4.3 Fine-tune and merge the student model

Before running the scripts, review the following machine-specific settings:

- `CUDA_VISIBLE_DEVICES`, `--model_name_or_path`, and `--output_dir` in `LlamaFactory/train_qwen_2.5_3b_it.sh`;
- `modelPath`, `adapterModelPath`, and `exportPath` in `LlamaFactory/merge.sh`.

Then run:

```bash
conda activate llamafactory
cd LlamaFactory

bash train_qwen_2.5_3b_it.sh
bash merge.sh

cd ..
```

During SFT, the user prompt, padding tokens, and retrieved observations enclosed by `<information>...</information>` are excluded from the language-modeling loss. Prompts and retrieved observations remain visible through attention so that later reasoning can condition on them. An EOS token is inserted after each `</search>`.

LlamaFactory currently exports the tokenizer with Transformers 5.x metadata, while Search-R1 uses Transformers 4.47. `merge.sh` restores the base-model `tokenizer_config.json` after export so that the merged checkpoint can be loaded in the `searchr1` environment.

### 5. Run RL training

Before starting, update these variables near the top of `train_gspo.sh`:

- `CUDA_VISIBLE_DEVICES`;
- `DATA_DIR`;
- `BASE_MODEL`;
- `EXPERIMENT_NAME`;
- `trainer.default_local_dir` if `/data1/search-r1/verl_checkpoints` is unavailable.

For a cold-start run, `BASE_MODEL` should point to the merged SFT checkpoint produced by `LlamaFactory/merge.sh`.

```bash
conda activate searchr1
bash train_gspo.sh
```

The script starts training with `nohup` and writes a dated log file in the repository root. The default configuration uses two A100 80 GB GPUs, five trajectories per prompt, at most three search-agent turns, top-3 retrieval, adaptive curriculum reward, and redundancy penalties.

`train_grpo.sh` and `train_ppo.sh` provide corresponding GRPO and PPO baselines.

## Inference

Keep the retriever server running, then update `questions`, `model_id`, and the GPU selection in `infer.py`:

```bash
conda activate searchr1
python infer.py
```

`infer.py` performs the search interaction locally and sends retrieval requests to `http://127.0.0.1:8000/retrieve`.

## Evaluation

Keep the retriever running and explicitly pass the actor checkpoint to avoid relying on the experiment-specific defaults in the evaluation script:

```bash
conda activate searchr1

ACTOR_BASE_MODEL=/path/to/actor/global_step_500 \
CUDA_VISIBLE_DEVICES=1,3 \
bash scripts/nq_hotpotqa/evaluate_gspo.sh
```

The evaluation script also accepts `DATA_DIR`, `VAL_BATCH_SIZE`, `CHECKPOINT_ROOT`, `TRAIN_EXPERIMENT_NAME`, `TRAIN_RUN_DATE`, and `CHECKPOINT_STEP` through environment variables.

## Preliminary results

The reported metric is Exact Match (EM) on a 0-1 scale. Evaluation uses top-3 retrieval, at most three interaction turns, and one greedily decoded trajectory per question. RL results use `global_step_500`; the SFT-only result uses `checkpoint-120`. Values are rounded to three decimal places and come from single training runs, so no standard deviations are reported.

### Search behavior on the full evaluation set

The following statistics are computed from `ACTIVE_TRAJ_NUM` over all 51,712 valid evaluation trajectories. Search counts include environment search actions during the three interaction turns, but exclude the final forced rollout, in which retrieval is disabled. `Unfinished` is the fraction that still fails to emit a terminal answer after that final rollout.

| Model | 0 searches | 1 search | 2 searches | 3 searches | Mean searches | Unfinished |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base + GSPO + ACL (no SFT) | 0.00% | 99.96% | 0.00% | 0.04% | 1.001 | 0.04% |
| Base + DeepSeek-V3.2-teacher SFT + GSPO + ACL | 0.00% | 99.99% | 0.00% | 0.01% | 1.000 | 0.01% |
| Base + Qwen-Instruct-GSPO-teacher SFT only | 0.01% | 71.17% | 19.42% | 9.40% | 1.382 | 4.89% |
| Base + Qwen-Instruct-GSPO-teacher SFT + GSPO + ACL | 0.00% | 28.48% | 68.72% | 2.79% | 1.743 | 0.47% |
| Qwen2.5-3B-Instruct + GSPO + ACL | 0.00% | 45.92% | 47.79% | 6.29% | 1.604 | 0.36% |

Without SFT, the base model almost deterministically collapses to one search. DeepSeek-V3.2 cold-start data improves EM but converges to the same one-search policy after RL. In contrast, the compact Qwen teacher trajectories establish a multi-turn prior: RL shifts the policy toward two-search trajectories while reducing its unfinished rate from 4.89% to 0.47%. Search count alone is not a quality metric—the Instruct model performs fewer searches on average than the Qwen-cold-started base model but achieves higher EM.

Under this setup, the Qwen2.5-3B-Instruct model learns both single-turn and multi-turn search behavior after RL:

![GSPO Qwen2.5-3B-Instruct](public/gspo-qwen2.5-3b-instruct.png)

Without cold-start SFT, the Qwen2.5-3B-Base model tends to collapse to a single search. Compact cold-start trajectories substantially improve its multi-turn behavior:

![SFT plus GSPO Qwen2.5-3B-Base](public/sft-gspo-qwen2.5-3b-base.png)

### Base model

| Method | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO (baseline) | 0.406 | 0.587 | 0.435 | 0.284 | 0.273 | 0.049 | 0.088 | 0.303 |
| GRPO (baseline) | 0.421 | 0.583 | 0.413 | 0.297 | 0.274 | 0.066 | 0.128 | 0.312 |
| GSPO + ACL | **0.441** | **0.610** | 0.435 | 0.316 | 0.267 | 0.077 | 0.097 | 0.320 |
| SFT | 0.272 | 0.378 | 0.276 | 0.189 | 0.156 | 0.053 | 0.121 | 0.206 |
| SFT + GSPO + ACL | 0.437 | 0.599 | **0.443** | **0.364** | **0.386** | **0.105** | **0.250** | **0.369** |

### Instruct model

| Method | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO (baseline) | 0.341 | 0.545 | 0.378 | 0.324 | 0.319 | 0.103 | 0.264 | 0.325 |
| GRPO (baseline) | 0.397 | 0.565 | 0.391 | 0.331 | 0.310 | 0.124 | 0.232 | 0.336 |
| GSPO + ACL | **0.454** | **0.602** | **0.440** | **0.399** | **0.396** | **0.152** | **0.331** | **0.396** |

### Cold-start teacher comparison

| Teacher model | Method | NQ | TriviaQA | PopQA | HotpotQA | 2Wiki | MuSiQue | Bamboogle | Avg. |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-3B-Instruct-GSPO | SFT | 0.272 | 0.378 | 0.276 | 0.189 | 0.156 | 0.053 | 0.121 | 0.206 |
| Qwen2.5-3B-Instruct-GSPO | SFT + GSPO + ACL | **0.437** | 0.599 | **0.443** | **0.364** | **0.386** | **0.105** | **0.250** | **0.369** |
| DeepSeek-V3.2 | SFT | 0.296 | 0.486 | 0.321 | 0.263 | 0.255 | 0.092 | 0.242 | 0.279 |
| DeepSeek-V3.2 | SFT + GSPO + ACL | **0.437** | **0.605** | 0.434 | 0.310 | 0.304 | 0.078 | 0.153 | 0.332 |

## Use your own dataset

### QA data

Each QA example should contain the following fields before being written to Parquet:

```python
data = {
    "data_source": data_source,
    "prompt": [
        {
            "role": "user",
            "content": question,
        }
    ],
    "ability": "fact-reasoning",
    "reward_model": {
        "style": "rule",
        "ground_truth": {
            "target": golden_answers,
        },
    },
    "extra_info": {
        "split": split,
        "index": idx,
    },
}
```

See `scripts/data_process/nq_search.py`, `scripts/data_process/qa_search_train_merge.py`, and `scripts/data_process/qa_search_test_merge.py` for concrete examples.

### Corpora

The local retriever expects a JSONL corpus. Each line contains an `id` and `contents`; `contents` normally stores a title followed by a newline and the passage text:

```json
{"id": "0", "contents": "Evan Morris\nEvan L. Morris was a lobbyist for Genentech and Roche in Washington."}
```

See `example/corpus.jsonl` for a complete example.

To index a custom corpus:

```bash
bash search_r1/search/build_index.sh
```

Before running it, update `corpus_file`, `save_dir`, `retriever_name`, `retriever_model`, and the GPU IDs. Set `retriever_name=bm25` for BM25, or change `faiss_type` for ANN indexing.

## Use your own search engine

The search engine runs separately from the RL pipeline and exposes a `/retrieve` endpoint. The repository supports:

- local BM25 retrieval;
- local dense retrieval with flat GPU or ANN CPU indexing;
- Google Custom Search and SerpAPI-compatible online engines;
- optional neural reranking.

See [docs/retriever.md](docs/retriever.md) and `search_r1/search/retrieval_server.py` for API and deployment examples.

## Features

- Local sparse and dense retrieval.
- Flat and ANN vector indexes.
- Multi-turn search-agent rollout with retrieval error handling.
- PPO, GRPO, and GSPO training scripts.
- Adaptive curriculum and search-redundancy rewards.
- Optional hard-filtered cold-start SFT.
- Qwen2.5 and other Hugging Face causal language models supported by the underlying verl stack.

## Limitations

- The reported experiments are single runs on Qwen2.5-3B; broader model-scale and multi-seed validation remains future work.
- The auxiliary retrieval reward still relies on golden-answer token occurrence in retrieved text. Token-boundary matching reduces substring hacks but does not eliminate reward hacking.
- The custom SFT observation mask currently assumes Qwen2.5 tokenization of the XML-like tags and should be revalidated before switching tokenizers.
- Several launch scripts contain machine-specific paths and GPU IDs and must be reviewed before use.

## Acknowledgements

This project is derived from [Search-R1](https://github.com/PeterGriffinJin/Search-R1) and uses [verl](https://github.com/volcengine/verl) for RL training and [LlamaFactory](https://github.com/hiyouga/LLaMA-Factory) for optional SFT. We thank their contributors for their open-source work.

## License

This repository is released under the Apache License 2.0. See [LICENSE](LICENSE).
