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

import re
import string
import random

def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer == normalized_prediction:
            score = 1
            break
    return score

def f1_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    pred_tokens = normalized_prediction.strip().split()
    
    f1_score = 0

    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        gt_tokens = golden_answer.strip().split()
        common = set(pred_tokens) & set(gt_tokens)
        num_same = len(common)
        if num_same == 0:
            continue
        elif num_same == len(gt_tokens):
            return 1
        precision = num_same / len(pred_tokens)
        recall = num_same / len(gt_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        f1_score = max(f1_score, f1)
    return f1_score


def is_valid_sequence(text):
    # Find the position of "<|im_start|>assistant" with potential whitespace
    assistant_pattern = r"<\|im_start\|>assistant\s*"
    assistant_match = re.search(assistant_pattern, text)
    
    if not assistant_match:
        return False, "Missing assistant marker"
    
    # Extract the content after the assistant marker
    start_pos = assistant_match.end()
    content = text[start_pos:]
    
    # Check for balanced tags
    tags_to_check = ["think", "search", "information", "answer"]
    for tag in tags_to_check:
        opening_count = len(re.findall(f"<{tag}>", content))
        closing_count = len(re.findall(f"</{tag}>", content))
        if opening_count != closing_count:
            return False, f"Mismatch in {tag} tags: {opening_count} opening vs {closing_count} closing tags"
    
    # Now check for proper sequence pattern and no extraneous content
    
    # 1. First split the content by any tags we recognize
    split_pattern = r"(</?(?:think|search|information|answer)>)"
    parts = re.split(split_pattern, content)
    
    # 2. Keep track of the current position in the expected sequence
    state = "start"  # start -> think -> search -> information -> think -> ... -> answer -> end
    
    # 3. Check each part
    for i, part in enumerate(parts):
        # Skip empty parts
        if not part.strip():
            continue
            
        # Check if this is a tag
        if re.match(r"</?(?:think|search|information|answer)>", part):
            # This is a tag, check if it's valid in the current state
            if part == "<think>" and state in ["start", "information"]:
                state = "in_think"
            elif part == "</think>" and state == "in_think":
                state = "after_think"
            elif part == "<search>" and state == "after_think":
                state = "in_search"
            elif part == "</search>" and state == "in_search":
                state = "after_search"
            elif part == "<information>" and state == "after_search":
                state = "in_information"
            elif part == "</information>" and state == "in_information":
                state = "information"
            elif part == "<answer>" and state in ["after_think", "information"]:
                state = "in_answer"
            elif part == "</answer>" and state == "in_answer":
                state = "end"
            else:
                return False, f"Unexpected tag {part} in state {state}"
        else:
            # This is content, check if it's valid in the current state
            if state in ["in_think", "in_search", "in_information", "in_answer"]:
                # Content is allowed inside tags
                pass
            elif state in ["start", "after_think", "after_search", "information"]:
                # Only whitespace is allowed between tags
                if part.strip():
                    return False, f"Unexpected content '{part.strip()}' between tags (state: {state})"
            else:
                return False, f"Unexpected content in state {state}"
    
    # Check final state
    if state != "end":
        return False, f"Incomplete sequence, ended in state {state}"
        
    return True, "Valid sequence format"


def extract_solution(solution_str):
    """Extract the equation from the solution string."""

    answer_pattern = r'<answer>(.*?)</answer>'
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)
    
    # If there are 0 or exactly 1 matches, return None
    if len(matches) <= 1:
        return None
    
    # If there are 2 or more matches, return the last one
    return matches[-1].group(1).strip()


def extract_information_blocks(text: str) -> list[str]:
    pattern = r"<information>(.*?)</information>"
    matches = re.findall(pattern, text, re.DOTALL)
    return [match.strip() for match in matches]


def contains_answer_token_sequence(text: str, answer: str) -> bool:
    """Match an answer as a contiguous normalized token sequence, not a substring."""
    text_tokens = normalize_answer(text).split()
    answer_tokens = normalize_answer(answer).split()
    answer_width = len(answer_tokens)
    if answer_width == 0 or answer_width > len(text_tokens):
        return False

    return any(
        text_tokens[start:start + answer_width] == answer_tokens
        for start in range(len(text_tokens) - answer_width + 1)
    )


def is_retrieval_correct(text: str, golden_answers: list[str]) -> bool:
    seqs = extract_information_blocks(text)
    for seq in seqs:
        for golden_answer in golden_answers:
            if contains_answer_token_sequence(seq, golden_answer):
                return True
    return False


def _extract_assistant_content(text: str) -> str:
    """Exclude prompt examples when inspecting the generated agent trajectory."""
    matches = list(re.finditer(r"<\|im_start\|>assistant\s*", text))
    return text[matches[-1].end():] if matches else text


def _extract_document_fingerprints(information: str) -> set[str]:
    """Extract stable document fingerprints from Search-R1 observation text."""
    starts = list(re.finditer(r"(?m)^Doc\s+\d+\(Title:", information))
    fingerprints = set()
    for index, match in enumerate(starts):
        end = starts[index + 1].start() if index + 1 < len(starts) else len(information)
        document = information[match.start():end].strip()
        # Ignore rank changes: the same passage may move from Doc 1 to Doc 2.
        document = re.sub(r"^Doc\s+\d+", "Doc", document, count=1)
        fingerprint = " ".join(document.lower().split())
        if fingerprint:
            fingerprints.add(fingerprint)
    return fingerprints


def compute_search_redundancy(text: str) -> dict[str, float]:
    """Measure exact repeated queries and successful rounds with no new docs.

    Retrieval-failure observations contain no ``Doc N(Title: ...)`` blocks and
    are deliberately ignored, so infrastructure errors do not penalize the
    policy.
    """
    content = _extract_assistant_content(text)
    action_pattern = re.compile(
        r"<search>(.*?)</search>\s*<information>(.*?)</information>",
        re.DOTALL,
    )

    seen_queries = set()
    seen_documents = set()
    duplicate_query_count = 0
    no_novel_document_count = 0
    successful_round_count = 0
    document_occurrence_count = 0

    for query, information in action_pattern.findall(content):
        documents = _extract_document_fingerprints(information)
        if not documents:
            continue

        successful_round_count += 1
        normalized_query = " ".join(normalize_answer(query).split())
        if normalized_query in seen_queries:
            duplicate_query_count += 1
        seen_queries.add(normalized_query)

        novel_documents = documents - seen_documents
        if seen_documents and not novel_documents:
            no_novel_document_count += 1
        seen_documents.update(documents)
        document_occurrence_count += len(documents)

    unique_query_ratio = (
        len(seen_queries) / successful_round_count
        if successful_round_count else 0.0
    )
    unique_document_ratio = (
        len(seen_documents) / document_occurrence_count
        if document_occurrence_count else 0.0
    )
    return {
        'duplicate_query_count': float(duplicate_query_count),
        'no_novel_document_count': float(no_novel_document_count),
        'successful_round_count': float(successful_round_count),
        'unique_query_ratio': float(unique_query_ratio),
        'unique_document_ratio': float(unique_document_ratio),
    }


def compute_adaptive_reward_components(solution_str, ground_truth, compute_f1=False,
                                       print_prob_inverse=32):
    """Return the normalized task and process scores used by adaptive curriculum.

    ``task`` is strict task completion: the answer must be correct and the
    complete agent trajectory must follow the required format. ``aux`` is a
    generic process score with three levels: invalid format (0), valid format
    without a useful retrieval hit (0.5), and valid format with a hit (1).
    """
    is_valid_format, _ = is_valid_sequence(solution_str)
    answer = extract_solution(solution_str=solution_str)
    retrieval_correct = (
        is_retrieval_correct(solution_str, ground_truth['target'])
        if is_valid_format else False
    )

    if answer is None:
        qa_score = 0.0
    elif compute_f1:
        qa_score = float(f1_check(answer, ground_truth['target']))
    else:
        qa_score = float(em_check(answer, ground_truth['target']))

    format_score = float(is_valid_format)
    task_score = qa_score * format_score
    aux_score = format_score * (0.5 + 0.5 * float(retrieval_correct))

    if print_prob_inverse and random.randint(1, int(print_prob_inverse)) == 1:
        print("--------------------------------")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Extracted answer: {answer}")
        print(
            f"Reward components: task={task_score:.4f}, aux={aux_score:.4f}, "
            f"valid_format={is_valid_format}, retrieval_hit={retrieval_correct}"
        )
        print(f"Solution string: {solution_str}")

    return {
        'task': task_score,
        'aux': aux_score,
    }


def compute_score_em(solution_str, ground_truth, method='strict', structure_format_score=0, final_format_score=0, retrieval_score=0, format_score=0, score=1., format_penalty=0., compute_f1=False, print_prob_inverse=32):
    """The scoring function for exact match (EM).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    is_valid_format, _ = is_valid_sequence(solution_str)
    retrieval_correct = False
    if is_valid_format:
        retrieval_correct = is_retrieval_correct(solution_str, ground_truth['target'])
    answer = extract_solution(solution_str=solution_str)
    do_print = random.randint(1, print_prob_inverse) == 1
    
    if do_print:
        print(f"--------------------------------")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Extracted answer: {answer}")
        print(f"Solution string: {solution_str}")
            
    if answer is None:
        if is_valid_format:
            if retrieval_correct:
                return structure_format_score + retrieval_score # 0.3
            else:
                return structure_format_score # 0.2
        else:
            return 0
    else:
        if em_check(answer, ground_truth['target']):
            if is_valid_format:
                return score # 1
            else:
                return score - structure_format_score # 0.8
        elif is_valid_format:
            if retrieval_correct:
                return structure_format_score + retrieval_score # 0.3
            else:
                return structure_format_score # 0.2
        else:
            return final_format_score # 0.1
        
def compute_score_em_format_retrieval(solution_str, ground_truth, method='strict', structure_format_score=0, final_format_score=0, retrieval_score=0, format_score=0, score=1., format_penalty=0., compute_f1=False, print_prob_inverse=32):
    """The scoring function for exact match (EM).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    is_valid_format, _ = is_valid_sequence(solution_str)
    retrieval_correct = False
    if is_valid_format:
        retrieval_correct = is_retrieval_correct(solution_str, ground_truth['target'])
    answer = extract_solution(solution_str=solution_str)
    do_print = random.randint(1, print_prob_inverse) == 1
    
    if do_print:
        print(f"--------------------------------")
        print(f"Golden answers: {ground_truth['target']}")
        print(f"Extracted answer: {answer}")
        print(f"Solution string: {solution_str}")
            
    if answer is None:
        if is_valid_format:
            if retrieval_correct:
                return structure_format_score + retrieval_score # 0.2
            else:
                return structure_format_score # 0.1
        else:
            return format_penalty
    else:
        if compute_f1:
            f1_score = f1_check(answer, ground_truth['target'])
        else:
            f1_score = em_check(answer, ground_truth['target'])

        if f1_score == 1:
            if is_valid_format:
                return score # 1
            else:
                return score + format_penalty
        elif is_valid_format:
            if retrieval_correct:
                return structure_format_score + max(retrieval_score, f1_score if compute_f1 and f1_score >= 0.5 else 0.0) # 0.2
            else:
                return structure_format_score + f1_score if compute_f1 and f1_score >= 0.5 else 0.0 # 0.1
        else:
            return format_penalty

        # if em_check(answer, ground_truth['target']):
        #     if is_valid_format:
        #         return score # 1
        #     else:
        #         return score + format_penalty
        # elif is_valid_format:
        #     if retrieval_correct:
        #         return structure_format_score + retrieval_score # 0.2
        #     else:
        #         return structure_format_score # 0.1
        # else:
        #     return format_penalty
