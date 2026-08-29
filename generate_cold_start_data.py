"""Build a compact, hard-filtered Search-R1 cold-start SFT dataset.

The teacher is accessed through an OpenAI-compatible chat-completions API
(for example, a merged Search-R1 Qwen2.5-3B-Instruct checkpoint served by
vLLM).  For every question the script samples four complete trajectories and
keeps at most one.  The retained trajectory must satisfy all of these rules:

1. the final answer has exact-match score 1;
2. the complete Search-R1 XML trajectory is valid;
3. normalized search queries do not repeat;
4. every retrieval after the first contains at least one previously unseen
   document.

The source dataset is the mixed NQ/HotpotQA training parquet. NQ is used for
one-search trajectories. HotpotQA is generated adaptively: after its first
retrieval the teacher may answer or issue one incremental follow-up search.
By default the output contains 1,000 examples (500 one-search and 500
two-search), and HotpotQA contributes at most 40% of the one-search quota.
Among valid candidates of the same search count, shorter reasoning and shorter
complete trajectories are preferred.

Example (the retriever is expected at port 8000 and vLLM at port 8001):

    export SFT_TEACHER_MODEL=search-r1-qwen2.5-3b-instruct
    python generate_cold_start_data.py \
        --api-url http://127.0.0.1:8001/v1/chat/completions \
        --retriever-url http://127.0.0.1:8000/retrieve
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pyarrow.parquet as pq
import requests
from tqdm import tqdm

from verl.utils.reward_score.qa_em import em_check, normalize_answer
from verl.utils.reward_score.qa_em_format import is_valid_sequence


ASSISTANT_MARKER = "<|im_start|>assistant"
CONTROL_TAG_PATTERN = re.compile(
    r"</?(?:think|search|information|answer)>", re.IGNORECASE
)
TOKEN_PATTERN = re.compile(r"\S+")

SFT_INSTRUCTION = """Answer the given question. \
You must conduct reasoning inside <think> and </think> first every time you get new information. \
After reasoning, if you find you lack some knowledge, you can call a search engine once by <search> query </search> in each response and it will return the top searched results between <information> and </information>. \
You can search as many times as your want. \
If you find no further external knowledge needed, you can directly provide the answer inside <answer> and </answer>, without detailed illustrations. For example, <answer> Beijing </answer>. Question: {question}\n"""

SINGLE_SEARCH_PROMPT = """Answer the question using exactly one search.

This is an interactive search task. Follow these requirements strictly:
- Each response must contain exactly one short, non-empty <think>...</think> block followed by exactly one action.
- The first action must be <search>...</search>. Do not invent an <information> block; the search system will return it.
- The next action after the search must be <answer>...</answer>, then stop.
- Keep every think block concise (prefer one or two sentences) and make the final answer only the short entity or phrase requested.
- Do not write any text outside these tags.

Question: {question}"""

HOTPOT_SEARCH_PROMPT = """Answer the multi-hop question using one or two searches.

This is an interactive search task. Follow these requirements strictly:
- Each response must contain exactly one short, non-empty <think>...</think> block followed by exactly one action.
- The first action must be <search>...</search>. Do not invent an <information> block; the search system will return it.
- After the first search result, use <answer>...</answer> only if the evidence is already sufficient. Otherwise issue one different <search>...</search> that follows the bridge evidence and seeks new information.
- After a second search, the next action must be <answer>...</answer>; never search a third time.
- Keep every think block concise (prefer one or two sentences) and make the final answer only the short entity or phrase requested.
- Search queries must not repeat.
- Do not write any text outside these tags.

Question: {question}"""


class RequestError(RuntimeError):
    """Raised when the teacher or retriever API cannot be used safely."""


@dataclass(frozen=True)
class RetrievedDocument:
    contents: str
    fingerprint: str


@dataclass
class Candidate:
    index: int
    messages: List[Dict[str, str]]
    trajectory_parts: List[str] = field(default_factory=list)
    queries: List[str] = field(default_factory=list)
    document_sets: List[Set[str]] = field(default_factory=list)
    answer: str = ""

    @property
    def trajectory(self) -> str:
        return "\n".join(self.trajectory_parts)


@dataclass(frozen=True)
class RankedCandidate:
    trajectory: str
    answer: str
    think_tokens: int
    total_tokens: int
    sample_index: int

    @property
    def rank_key(self) -> Tuple[int, int, int, int]:
        # total_tokens already includes think tokens. Adding think_tokens once
        # more gives concise reasoning extra weight without using a brittle
        # hard maximum.
        return (
            self.total_tokens + self.think_tokens,
            self.think_tokens,
            self.total_tokens,
            self.sample_index,
        )


def _post_json(
    url: str,
    payload: Dict[str, Any],
    *,
    request_name: str,
    timeout: float,
    max_retries: int,
    headers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """POST JSON with a timeout, bounded retries, and payload validation."""
    last_error: Optional[BaseException] = None
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                url,
                json=payload,
                headers=headers,
                timeout=timeout,
            )
            if not response.ok:
                detail = response.text.strip().replace("\n", " ")[:500]
                raise requests.HTTPError(
                    f"HTTP {response.status_code}: {detail}", response=response
                )
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError(
                    f"expected a JSON object, got {type(data).__name__}"
                )
            return data
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(2 ** (attempt - 1))

    raise RequestError(
        f"{request_name} failed after {max_retries} attempts: {last_error}"
    ) from last_error


class TeacherClient:
    def __init__(
        self,
        *,
        api_url: str,
        api_key: str,
        model: str,
        temperature: float,
        top_p: float,
        max_tokens: int,
        timeout: float,
        max_retries: int,
    ) -> None:
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

    def complete(
        self, messages: Sequence[Dict[str, str]], *, n: int = 1
    ) -> List[str]:
        payload = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "n": n,
            # The API omits a matched stop string. _normalize_turn restores it.
            "stop": ["</search>", "</answer>"],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data = _post_json(
            self.api_url,
            payload,
            request_name="teacher API",
            timeout=self.timeout,
            max_retries=self.max_retries,
            headers=headers,
        )
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != n:
            actual = len(choices) if isinstance(choices, list) else "invalid"
            raise RequestError(
                f"teacher API returned {actual} choices; exactly {n} required"
            )

        indexed_outputs: List[Tuple[int, str]] = []
        for fallback_index, choice in enumerate(choices):
            if not isinstance(choice, dict):
                raise RequestError("teacher API returned a non-object choice")
            finish_reason = choice.get("finish_reason")
            message = choice.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            # A length-truncated or empty choice is a sampled but invalid
            # candidate, not an infrastructure failure. Keep its slot so the
            # question still has exactly n sampled branches.
            if (
                finish_reason != "stop"
                or not isinstance(content, str)
                or not content.strip()
            ):
                content = ""
            index = choice.get("index", fallback_index)
            indexed_outputs.append((int(index), content))

        indexed_outputs.sort(key=lambda item: item[0])
        return [output for _, output in indexed_outputs]


class RetrieverClient:
    def __init__(
        self,
        *,
        url: str,
        topk: int,
        timeout: float,
        max_retries: int,
    ) -> None:
        self.url = url
        self.topk = topk
        self.timeout = timeout
        self.max_retries = max_retries

    def retrieve(self, queries: Sequence[str]) -> List[List[RetrievedDocument]]:
        if not queries:
            return []
        data = _post_json(
            self.url,
            {
                "queries": list(queries),
                "topk": self.topk,
                "return_scores": True,
            },
            request_name="retriever API",
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        raw_results = data.get("result")
        if not isinstance(raw_results, list) or len(raw_results) != len(queries):
            raise RequestError(
                "retriever API result count does not match the query count"
            )

        results: List[List[RetrievedDocument]] = []
        for query_index, raw_documents in enumerate(raw_results):
            if not isinstance(raw_documents, list) or not raw_documents:
                raise RequestError(
                    f"retriever API returned no documents for query {query_index}"
                )
            documents: List[RetrievedDocument] = []
            for document_index, item in enumerate(raw_documents):
                document = item.get("document") if isinstance(item, dict) else None
                if not isinstance(document, dict):
                    raise RequestError(
                        f"retriever result {query_index}/{document_index} has no document"
                    )
                contents = document.get("contents")
                if not isinstance(contents, str) or not contents.strip():
                    raise RequestError(
                        f"retriever result {query_index}/{document_index} has empty contents"
                    )
                contents = contents.strip()
                fingerprint_source = " ".join(contents.lower().split())
                fingerprint = hashlib.sha1(
                    fingerprint_source.encode("utf-8")
                ).hexdigest()
                documents.append(
                    RetrievedDocument(contents=contents, fingerprint=fingerprint)
                )
            results.append(documents)
        return results


def _parse_turn(output_text: str) -> Tuple[str, str, str]:
    """Return action, content, and a canonical turn for valid model text."""
    text = output_text.strip()
    action_matches = list(re.finditer(r"<(search|answer)>", text))
    if len(action_matches) != 1:
        raise ValueError("the turn must contain exactly one action opening tag")
    action_match = action_matches[0]
    action = action_match.group(1)

    think_part = text[: action_match.start()].strip()
    think_match = re.fullmatch(r"<think>(.*?)</think>", think_part, re.DOTALL)
    if think_match is None:
        raise ValueError("the turn must start with exactly one complete think block")
    reasoning = think_match.group(1).strip()

    closing_tag = f"</{action}>"
    action_part = text[action_match.end() :]
    if closing_tag in action_part:
        action_content, suffix = action_part.split(closing_tag, 1)
        if suffix.strip():
            raise ValueError("unexpected text after the action closing tag")
    else:
        # Chat APIs normally omit the configured stop string from content.
        action_content = action_part
    action_content = action_content.strip()

    if not reasoning:
        raise ValueError("empty think block")
    if not action_content:
        raise ValueError(f"empty {action} block")
    if CONTROL_TAG_PATTERN.search(reasoning) or CONTROL_TAG_PATTERN.search(
        action_content
    ):
        raise ValueError("nested or extra control tag")

    canonical = (
        f"<think>{reasoning}</think>\n"
        f"<{action}>{action_content}</{action}>"
    )
    return action, action_content, canonical


def _normalize_turn(
    output_text: str, *, expected_action: str
) -> Tuple[str, str]:
    """Return content and canonical turn when the action matches expectation."""
    if expected_action not in {"search", "answer"}:
        raise ValueError(f"unsupported action: {expected_action}")
    action, action_content, canonical = _parse_turn(output_text)
    if action != expected_action:
        raise ValueError(f"expected <{expected_action}>, got <{action}>")
    return action_content, canonical


def _format_information(documents: Sequence[RetrievedDocument]) -> str:
    passages = []
    for index, document in enumerate(documents, start=1):
        title, separator, text = document.contents.partition("\n")
        if not separator:
            text = ""
        passages.append(f"Doc {index}(Title: {title}) {text}".rstrip())
    joined_passages = "\n".join(passages)
    return f"<information>{joined_passages}\n</information>"


def _normalized_query(query: str) -> str:
    return " ".join(normalize_answer(query).split())


def _extract_document_fingerprints(information: str) -> Set[str]:
    starts = list(re.finditer(r"(?m)^Doc\s+\d+\(Title:", information))
    fingerprints: Set[str] = set()
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(information)
        document = information[match.start() : end].strip()
        document = re.sub(r"^Doc\s+\d+", "Doc", document, count=1)
        normalized = " ".join(document.lower().split())
        if normalized:
            fingerprints.add(hashlib.sha1(normalized.encode("utf-8")).hexdigest())
    return fingerprints


def _validate_and_rank(
    candidate: Candidate,
    *,
    golden_answers: Sequence[str],
    expected_search_count: int,
) -> Optional[RankedCandidate]:
    trajectory = candidate.trajectory
    is_valid, _ = is_valid_sequence(f"{ASSISTANT_MARKER}\n{trajectory}")
    if not is_valid:
        return None

    thinks = re.findall(r"<think>(.*?)</think>", trajectory, re.DOTALL)
    queries = re.findall(r"<search>(.*?)</search>", trajectory, re.DOTALL)
    information_blocks = re.findall(
        r"<information>(.*?)</information>", trajectory, re.DOTALL
    )
    answers = re.findall(r"<answer>(.*?)</answer>", trajectory, re.DOTALL)
    if not (
        len(thinks) == expected_search_count + 1
        and len(queries) == expected_search_count
        and len(information_blocks) == expected_search_count
        and len(answers) == 1
    ):
        return None
    if any(not block.strip() for block in [*thinks, *queries, *information_blocks, *answers]):
        return None
    if em_check(answers[0].strip(), list(golden_answers)) != 1:
        return None

    normalized_queries = [_normalized_query(query) for query in queries]
    if any(not query for query in normalized_queries):
        return None
    if len(set(normalized_queries)) != len(normalized_queries):
        return None

    seen_documents: Set[str] = set()
    for round_index, information in enumerate(information_blocks):
        documents = _extract_document_fingerprints(information)
        if not documents:
            return None
        if round_index > 0 and not (documents - seen_documents):
            return None
        seen_documents.update(documents)

    think_tokens = sum(len(TOKEN_PATTERN.findall(think)) for think in thinks)
    total_tokens = len(TOKEN_PATTERN.findall(trajectory))
    return RankedCandidate(
        trajectory=trajectory,
        answer=answers[0].strip(),
        think_tokens=think_tokens,
        total_tokens=total_tokens,
        sample_index=candidate.index,
    )


def _attach_retrievals(
    candidates: Sequence[Candidate], retriever: RetrieverClient
) -> List[Candidate]:
    """Batch-retrieve the latest query and discard non-incremental branches."""
    if not candidates:
        return []
    results = retriever.retrieve([candidate.queries[-1] for candidate in candidates])
    retained: List[Candidate] = []
    for candidate, documents in zip(candidates, results):
        document_set = {document.fingerprint for document in documents}
        if candidate.document_sets:
            seen_documents = set().union(*candidate.document_sets)
            if not (document_set - seen_documents):
                continue

        information = _format_information(documents)
        candidate.document_sets.append(document_set)
        candidate.trajectory_parts.append(information)
        # The latest model turn is immediately before this observation.
        candidate.messages.append(
            {"role": "assistant", "content": candidate.trajectory_parts[-2]}
        )
        candidate.messages.append({"role": "user", "content": information})
        retained.append(candidate)
    return retained


def _continue_candidates(
    candidates: Sequence[Candidate],
    *,
    teacher: TeacherClient,
    expected_action: str,
    max_workers: int,
) -> List[Candidate]:
    """Continue independent branches concurrently so vLLM can batch them."""
    if not candidates:
        return []

    def complete_one(candidate: Candidate) -> Tuple[Candidate, str, str]:
        output = teacher.complete(candidate.messages, n=1)[0]
        content, canonical = _normalize_turn(
            output, expected_action=expected_action
        )
        return candidate, content, canonical

    completed: List[Candidate] = []
    request_errors: List[BaseException] = []
    worker_count = min(max_workers, len(candidates))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_index = {
            executor.submit(complete_one, candidate): candidate.index
            for candidate in candidates
        }
        for future in as_completed(future_to_index):
            try:
                candidate, content, canonical = future.result()
            except ValueError:
                # A malformed candidate is a normal hard-filter rejection.
                continue
            except RequestError as exc:
                request_errors.append(exc)
                continue

            candidate.trajectory_parts.append(canonical)
            if expected_action == "search":
                normalized = _normalized_query(content)
                seen_queries = {_normalized_query(query) for query in candidate.queries}
                if not normalized or normalized in seen_queries:
                    continue
                candidate.queries.append(content)
            else:
                candidate.answer = content
            completed.append(candidate)

    # If the entire continuation layer failed at the HTTP/API level, stop the
    # run instead of silently exhausting the dataset while the server is down.
    if not completed and request_errors:
        raise RequestError(str(request_errors[0])) from request_errors[0]
    completed.sort(key=lambda candidate: candidate.index)
    return completed


def _continue_candidates_with_any_action(
    candidates: Sequence[Candidate],
    *,
    teacher: TeacherClient,
    max_workers: int,
) -> Dict[str, List[Candidate]]:
    """Continue branches and split valid outputs into search and answer actions."""
    split_candidates: Dict[str, List[Candidate]] = {"search": [], "answer": []}
    if not candidates:
        return split_candidates

    def complete_one(candidate: Candidate) -> Tuple[Candidate, str, str, str]:
        output = teacher.complete(candidate.messages, n=1)[0]
        action, content, canonical = _parse_turn(output)
        return candidate, action, content, canonical

    request_errors: List[BaseException] = []
    worker_count = min(max_workers, len(candidates))
    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = {
            executor.submit(complete_one, candidate): candidate.index
            for candidate in candidates
        }
        for future in as_completed(futures):
            try:
                candidate, action, content, canonical = future.result()
            except ValueError:
                continue
            except RequestError as exc:
                request_errors.append(exc)
                continue

            candidate.trajectory_parts.append(canonical)
            if action == "search":
                normalized = _normalized_query(content)
                seen_queries = {_normalized_query(query) for query in candidate.queries}
                if not normalized or normalized in seen_queries:
                    continue
                candidate.queries.append(content)
            else:
                candidate.answer = content
            split_candidates[action].append(candidate)

    completed_count = sum(len(items) for items in split_candidates.values())
    if completed_count == 0 and request_errors:
        raise RequestError(str(request_errors[0])) from request_errors[0]
    for items in split_candidates.values():
        items.sort(key=lambda candidate: candidate.index)
    return split_candidates


def _start_search_candidates(
    *,
    prompt: str,
    candidate_count: int,
    teacher: TeacherClient,
    retriever: RetrieverClient,
) -> List[Candidate]:
    """Sample the first search action and attach its retrieval observation."""
    initial_messages = [{"role": "user", "content": prompt}]
    initial_outputs = teacher.complete(initial_messages, n=candidate_count)
    candidates: List[Candidate] = []
    for index, output in enumerate(initial_outputs):
        try:
            query, canonical = _normalize_turn(output, expected_action="search")
        except ValueError:
            continue
        if not _normalized_query(query):
            continue
        candidates.append(
            Candidate(
                index=index,
                messages=list(initial_messages),
                trajectory_parts=[canonical],
                queries=[query],
            )
        )
    return _attach_retrievals(candidates, retriever)


def _rank_candidates(
    candidates: Sequence[Candidate],
    *,
    golden_answers: Sequence[str],
    search_count: int,
) -> List[RankedCandidate]:
    ranked = [
        result
        for candidate in candidates
        if (
            result := _validate_and_rank(
                candidate,
                golden_answers=golden_answers,
                expected_search_count=search_count,
            )
        )
        is not None
    ]
    ranked.sort(key=lambda candidate: candidate.rank_key)
    return ranked


def sample_nq_question(
    record: Dict[str, Any],
    *,
    candidate_count: int,
    teacher: TeacherClient,
    retriever: RetrieverClient,
    max_workers: int,
) -> List[RankedCandidate]:
    question = record["question"].strip()
    golden_answers = record["answer"]
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]

    candidates = _start_search_candidates(
        prompt=SINGLE_SEARCH_PROMPT.format(question=question),
        candidate_count=candidate_count,
        teacher=teacher,
        retriever=retriever,
    )
    candidates = _continue_candidates(
        candidates,
        teacher=teacher,
        expected_action="answer",
        max_workers=max_workers,
    )
    return _rank_candidates(
        candidates, golden_answers=golden_answers, search_count=1
    )


def sample_hotpot_question(
    record: Dict[str, Any],
    *,
    candidate_count: int,
    teacher: TeacherClient,
    retriever: RetrieverClient,
    max_workers: int,
) -> Dict[int, List[RankedCandidate]]:
    """Sample four adaptive HotpotQA branches and rank each search count alone."""
    question = record["question"].strip()
    golden_answers = record["answer"]
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]

    candidates = _start_search_candidates(
        prompt=HOTPOT_SEARCH_PROMPT.format(question=question),
        candidate_count=candidate_count,
        teacher=teacher,
        retriever=retriever,
    )
    split_candidates = _continue_candidates_with_any_action(
        candidates,
        teacher=teacher,
        max_workers=max_workers,
    )

    one_search = _rank_candidates(
        split_candidates["answer"],
        golden_answers=golden_answers,
        search_count=1,
    )

    two_search_candidates = _attach_retrievals(
        split_candidates["search"], retriever
    )
    two_search_candidates = _continue_candidates(
        two_search_candidates,
        teacher=teacher,
        expected_action="answer",
        max_workers=max_workers,
    )
    two_search = _rank_candidates(
        two_search_candidates,
        golden_answers=golden_answers,
        search_count=2,
    )
    return {1: one_search, 2: two_search}


def _question_key(record: Dict[str, Any]) -> str:
    question = " ".join(str(record.get("question", "")).lower().split())
    return hashlib.sha1(question.encode("utf-8")).hexdigest()


def _load_parquet_records(path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load and validate the minimal NQ/HotpotQA fields from the raw parquet."""
    required_columns = {"id", "question", "golden_answers", "data_source"}
    parquet_file = pq.ParquetFile(path)
    # ``schema.names`` exposes Parquet leaf names (a list column may appear as
    # ``element``); Arrow names preserve the top-level dataset columns.
    missing_columns = required_columns - set(parquet_file.schema_arrow.names)
    if missing_columns:
        raise ValueError(
            f"input parquet is missing columns: {sorted(missing_columns)}"
        )
    table = parquet_file.read(columns=sorted(required_columns))

    records_by_source: Dict[str, List[Dict[str, Any]]] = {
        "nq": [],
        "hotpotqa": [],
    }
    seen_keys: Set[str] = set()
    for index, raw_record in enumerate(table.to_pylist()):
        source = raw_record.get("data_source")
        if source not in records_by_source:
            continue
        question = raw_record.get("question")
        answers = raw_record.get("golden_answers")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"parquet row {index} has an invalid question")
        if isinstance(answers, str):
            answers = [answers]
        if (
            not isinstance(answers, list)
            or not answers
            or any(not isinstance(answer, str) or not answer.strip() for answer in answers)
        ):
            raise ValueError(f"parquet row {index} has invalid golden_answers")
        record = {
            "id": str(raw_record.get("id", index)),
            "question": question.strip(),
            "answer": answers,
            "data_source": source,
        }
        key = _question_key(record)
        if key not in seen_keys:
            records_by_source[source].append(record)
            seen_keys.add(key)
    return records_by_source


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    os.replace(temporary_path, path)


def _build_sft_item(question: str, candidate: RankedCandidate) -> Dict[str, str]:
    return {
        "instruction": SFT_INSTRUCTION.format(question=question),
        "input": "",
        "output": candidate.trajectory,
    }


def _shuffled_pool(
    records: Sequence[Dict[str, Any]], *, seed: int
) -> List[Dict[str, Any]]:
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    return shuffled


def _new_state(
    args: argparse.Namespace,
    one_target: int,
    two_target: int,
    hotpot_single_limit: int,
) -> Dict[str, Any]:
    return {
        "version": 2,
        "input": str(Path(args.input).resolve()),
        "candidate_count": args.candidates_per_question,
        "one_search_target": one_target,
        "two_search_target": two_target,
        "hotpot_single_ratio": args.hotpot_single_ratio,
        "hotpot_single_limit": hotpot_single_limit,
        "attempted": {},
        "accepted": [],
    }


def _load_or_create_state(
    args: argparse.Namespace,
    *,
    state_path: Path,
    output_path: Path,
    one_target: int,
    two_target: int,
    hotpot_single_limit: int,
) -> Dict[str, Any]:
    if args.resume:
        if not state_path.exists():
            raise FileNotFoundError(f"resume state does not exist: {state_path}")
        with state_path.open("r", encoding="utf-8") as file:
            state = json.load(file)
        if state.get("version") != 2:
            raise ValueError(f"unsupported resume state version: {state.get('version')}")
        expected_input = str(Path(args.input).resolve())
        if state.get("input") != expected_input:
            raise ValueError(
                f"resume input mismatch: expected {expected_input}, "
                f"state has {state.get('input')}"
            )
        expected = (
            one_target,
            two_target,
            args.candidates_per_question,
            float(args.hotpot_single_ratio),
            hotpot_single_limit,
        )
        actual = (
            state.get("one_search_target"),
            state.get("two_search_target"),
            state.get("candidate_count"),
            float(state.get("hotpot_single_ratio", -1.0)),
            state.get("hotpot_single_limit"),
        )
        if actual != expected:
            raise ValueError(
                f"resume configuration mismatch: expected {expected}, state has {actual}"
            )
        return state

    existing = [path for path in (output_path, state_path) if path.exists()]
    if existing and not args.overwrite:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            f"output already exists ({paths}); use --resume or --overwrite"
        )
    return _new_state(args, one_target, two_target, hotpot_single_limit)


def _save_progress(
    *, state: Dict[str, Any], state_path: Path, output_path: Path
) -> None:
    _write_json_atomic(state_path, state)
    _write_json_atomic(
        output_path, [accepted["sample"] for accepted in state["accepted"]]
    )


def build_dataset(args: argparse.Namespace) -> int:
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be positive")
    if args.candidates_per_question != 4:
        raise ValueError("this dataset recipe requires --candidates-per-question=4")
    if not 0.0 < args.one_search_ratio < 1.0:
        raise ValueError("--one-search-ratio must be between 0 and 1")
    if not 0.0 <= args.hotpot_single_ratio <= 0.4:
        raise ValueError("--hotpot-single-ratio must be between 0 and 0.4")
    if args.max_workers <= 0:
        raise ValueError("--max-workers must be positive")
    if args.save_every <= 0:
        raise ValueError("--save-every must be positive")
    if args.topk <= 0:
        raise ValueError("--topk must be positive")
    if args.request_timeout <= 0:
        raise ValueError("--request-timeout must be positive")
    if args.max_retries <= 0:
        raise ValueError("--max-retries must be positive")
    if args.max_tokens <= 0:
        raise ValueError("--max-tokens must be positive")
    if not args.api_url or not args.retriever_url or not args.model:
        raise ValueError("teacher API URL, retriever URL, and model must be non-empty")

    one_target = int(round(args.num_samples * args.one_search_ratio))
    two_target = args.num_samples - one_target
    if one_target <= 0 or two_target <= 0:
        raise ValueError("both one-search and two-search quotas must be positive")
    hotpot_single_limit = int(one_target * args.hotpot_single_ratio)
    output_path = Path(args.output)
    state_path = Path(args.state_output or f"{args.output}.state.json")

    records_by_source = _load_parquet_records(Path(args.input))
    state = _load_or_create_state(
        args,
        state_path=state_path,
        output_path=output_path,
        one_target=one_target,
        two_target=two_target,
        hotpot_single_limit=hotpot_single_limit,
    )

    teacher = TeacherClient(
        api_url=args.api_url,
        api_key=args.api_key,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        timeout=args.request_timeout,
        max_retries=args.max_retries,
    )
    retriever = RetrieverClient(
        url=args.retriever_url,
        topk=args.topk,
        timeout=args.request_timeout,
        max_retries=args.max_retries,
    )

    attempted: Dict[str, Dict[str, str]] = state["attempted"]
    accepted_counts = {1: 0, 2: 0}
    hotpot_single_count = 0
    for accepted in state["accepted"]:
        search_count = int(accepted["search_count"])
        accepted_counts[search_count] += 1
        if search_count == 1 and accepted.get("data_source") == "hotpotqa":
            hotpot_single_count += 1

    attempts_since_save = 0

    def accept_candidate(
        record: Dict[str, Any],
        key: str,
        search_count: int,
        candidate: RankedCandidate,
    ) -> None:
        nonlocal hotpot_single_count
        state["accepted"].append(
            {
                "question_key": key,
                "source_id": record["id"],
                "data_source": record["data_source"],
                "search_count": search_count,
                "sample": _build_sft_item(record["question"], candidate),
            }
        )
        accepted_counts[search_count] += 1
        if search_count == 1 and record["data_source"] == "hotpotqa":
            hotpot_single_count += 1

    try:
        # HotpotQA is processed first. A valid two-search candidate has
        # priority; a one-search fallback may occupy at most 40% of the global
        # one-search quota. Once the two-search quota is complete, no more
        # HotpotQA questions are sampled.
        hotpot_progress = tqdm(
            total=two_target,
            initial=accepted_counts[2],
            desc="HotpotQA two-search accepted",
            unit="sample",
            ncols=110,
        )
        if accepted_counts[2] < two_target:
            hotpot_pool = _shuffled_pool(
                records_by_source["hotpotqa"], seed=args.seed + 2
            )
            for record in hotpot_pool:
                if accepted_counts[2] >= two_target:
                    break
                key = _question_key(record)
                if key in attempted:
                    continue

                ranked = sample_hotpot_question(
                    record,
                    candidate_count=args.candidates_per_question,
                    teacher=teacher,
                    retriever=retriever,
                    max_workers=args.max_workers,
                )

                selected_count: Optional[int] = None
                selected: Optional[RankedCandidate] = None
                outcome = "rejected"
                if ranked[2] and accepted_counts[2] < two_target:
                    selected_count = 2
                    selected = ranked[2][0]
                    outcome = "accepted_two"
                elif (
                    ranked[1]
                    and accepted_counts[1] < one_target
                    and hotpot_single_count < hotpot_single_limit
                ):
                    selected_count = 1
                    selected = ranked[1][0]
                    outcome = "accepted_one"
                elif ranked[1] and hotpot_single_count >= hotpot_single_limit:
                    outcome = "rejected_hotpot_single_limit"

                if selected_count is not None and selected is not None:
                    accept_candidate(record, key, selected_count, selected)
                    if selected_count == 2:
                        hotpot_progress.update(1)

                attempted[key] = {
                    "source_id": record["id"],
                    "data_source": "hotpotqa",
                    "outcome": outcome,
                }
                attempts_since_save += 1
                hotpot_progress.set_postfix(
                    hotpot_one=f"{hotpot_single_count}/{hotpot_single_limit}",
                    valid_one=len(ranked[1]),
                    valid_two=len(ranked[2]),
                )

                if attempts_since_save >= args.save_every:
                    _save_progress(
                        state=state,
                        state_path=state_path,
                        output_path=output_path,
                    )
                    attempts_since_save = 0
        hotpot_progress.close()

        # NQ supplies every remaining one-search example after HotpotQA has
        # completed the two-search quota (or exhausted its source pool).
        nq_progress = tqdm(
            total=one_target,
            initial=accepted_counts[1],
            desc="One-search accepted",
            unit="sample",
            ncols=110,
        )
        if accepted_counts[1] < one_target:
            nq_pool = _shuffled_pool(records_by_source["nq"], seed=args.seed + 1)
            for record in nq_pool:
                if accepted_counts[1] >= one_target:
                    break
                key = _question_key(record)
                if key in attempted:
                    continue

                ranked = sample_nq_question(
                    record,
                    candidate_count=args.candidates_per_question,
                    teacher=teacher,
                    retriever=retriever,
                    max_workers=args.max_workers,
                )
                outcome = "rejected"
                if ranked:
                    selected = ranked[0]
                    accept_candidate(record, key, 1, selected)
                    nq_progress.update(1)
                    outcome = "accepted_one"
                    nq_progress.set_postfix(
                        valid=f"{len(ranked)}/{args.candidates_per_question}",
                        think=selected.think_tokens,
                        total=selected.total_tokens,
                    )

                attempted[key] = {
                    "source_id": record["id"],
                    "data_source": "nq",
                    "outcome": outcome,
                }
                attempts_since_save += 1
                if attempts_since_save >= args.save_every:
                    _save_progress(
                        state=state,
                        state_path=state_path,
                        output_path=output_path,
                    )
                    attempts_since_save = 0
        nq_progress.close()
    except (KeyboardInterrupt, RequestError):
        _save_progress(
            state=state, state_path=state_path, output_path=output_path
        )
        raise

    _save_progress(state=state, state_path=state_path, output_path=output_path)
    complete = (
        accepted_counts[1] == one_target
        and accepted_counts[2] == two_target
        and hotpot_single_count <= hotpot_single_limit
    )
    print(
        f"saved {len(state['accepted'])}/{args.num_samples} samples to {output_path} "
        f"(one-search={accepted_counts[1]}/{one_target}, "
        f"two-search={accepted_counts[2]}/{two_target}, "
        f"hotpot-one={hotpot_single_count}/{hotpot_single_limit})"
    )
    if not complete:
        print(
            "input questions were exhausted before both quotas were filled; "
            "add more questions and resume with --resume"
        )
        return 2
    return 0


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/nq_hotpotqa_train/train.parquet")
    parser.add_argument("--output", default="sft_data_qwen_2.5_3b_it.json")
    parser.add_argument(
        "--state-output",
        default=None,
        help="checkpoint state path (default: <output>.state.json)",
    )
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--one-search-ratio", type=float, default=0.5)
    parser.add_argument(
        "--hotpot-single-ratio",
        type=float,
        default=0.4,
        help="maximum HotpotQA share of the one-search quota (must be <= 0.4)",
    )
    parser.add_argument("--candidates-per-question", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--api-url",
        default=os.getenv(
            "SFT_TEACHER_API_URL", "http://127.0.0.1:8001/v1/chat/completions"
        ),
    )
    parser.add_argument(
        "--api-key", default=os.getenv("SFT_TEACHER_API_KEY", "").strip()
    )
    parser.add_argument(
        "--model",
        default=os.getenv(
            "SFT_TEACHER_MODEL", "search-r1-qwen2.5-3b-instruct"
        ),
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument(
        "--save-every",
        type=int,
        default=20,
        help="atomically checkpoint after this many attempted questions",
    )

    parser.add_argument(
        "--retriever-url",
        default=os.getenv("RETRIEVER_URL", "http://127.0.0.1:8000/retrieve"),
    )
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--request-timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=3)

    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main() -> None:
    raise SystemExit(build_dataset(parse_args()))


if __name__ == "__main__":
    main()
