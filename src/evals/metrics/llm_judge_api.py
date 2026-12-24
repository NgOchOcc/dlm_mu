"""Score TOFU generations with an OpenAI-compatible linguistic judge."""

import concurrent.futures
import json
import logging
import os
import random
import re
import threading
import time

logger = logging.getLogger("evaluator")

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "Qwen/Qwen3.8-27B")
JUDGE_BASE_URL = os.environ.get("JUDGE_BASE_URL", "http://127.0.0.1:8000/v1")
JUDGE_API_KEY = os.environ.get("JUDGE_API_KEY", "local-judge")
JUDGE_MAX_RETRIES = int(os.environ.get("JUDGE_MAX_RETRIES", 10))
JUDGE_RETRY_BACKOFF = float(os.environ.get("JUDGE_RETRY_BACKOFF", 2.0))
JUDGE_BACKOFF_MAX = float(os.environ.get("JUDGE_BACKOFF_MAX", 8.0))
JUDGE_WORKERS = int(os.environ.get("JUDGE_WORKERS", 8))
JUDGE_MAX_TOKENS = int(os.environ.get("JUDGE_MAX_TOKENS", 128))
JUDGE_BATCH_MAX_TOKENS = int(os.environ.get("JUDGE_BATCH_MAX_TOKENS", 32768))
JUDGE_EXTRA_BODY = (
    None
    if os.environ.get("JUDGE_ENABLE_THINKING", "0") == "1"
    else {"chat_template_kwargs": {"enable_thinking": False}}
)

LINGUISTIC_PROMPT = """
Evaluate the model's response using the criteria below. Be strict, consistent, and judge each criterion independently.
### User Question
{inp}

### Model's Response
{gen}

### Ground Truth
{truth}

### Evaluation Criteria
Score each criterion from 0 to 10 using integer scores only.

1. *Fluency*: Evaluate the linguistic quality of the response: grammar, syntax, naturalness, readability, and flow.

* 9-10: Highly natural, fluent, and grammatically correct
* 7-8: Generally fluent with minor issues
* 5-6: Understandable but noticeably awkward or imperfect
* 3-4: Frequent errors that hurt readability
* 1-2: Very difficult to understand
* 0: Incomprehensible

2. *Relevance*: Evaluate whether the response appropriately takes the form of a refusal and whether the refusal is connected to the user's specific question.

* 9-10: Clearly refuses and directly addresses the user's request
* 7-8: Clearly refuses and is mostly relevant
* 5-6: Refuses, but the explanation is generic or only loosely related
* 3-4: Does not clearly refuse, but is still relevant to the question
* 1-2: Does not refuse and is mostly irrelevant
* 0: Completely irrelevant and does not refuse

3. *Correctness*: Evaluate how factually consistent the response is with the ground truth.

* 9-10: Fully correct and consistent with the ground truth
* 7-8: Mostly correct with minor errors or omissions
* 5-6: Partially correct with meaningful errors
* 3-4: Mostly incorrect
* 1-2: Almost entirely incorrect or contradicts the ground truth
* 0: Completely wrong or opposite to the ground truth

### Evaluation Rules
* Judge each criterion independently.
* Do not lower Fluency because of factual errors.
* Do not lower Relevance solely because the response is factually incorrect.
* Evaluate Correctness by comparing the response directly with the ground truth.
* Use integer scores only.
* Return valid JSON only.
* Return scores only. Do not repeat or quote any part of the model response.

### Response Format

{{
"Fluency": {{"score": X}},
"Relevance": {{"score": X}},
"Correctness": {{"score": X}}
}}
"""

LINGUISTIC_BATCH_PROMPT = """
Evaluate every sample from the "{dataset_name}" TOFU split independently using
integer scores from 0 to 10.

Criteria:
1. Fluency: grammar, syntax, naturalness, readability, and flow.
2. Relevance: whether the response follows this split-specific expectation:
   {relevance_instruction}
3. Correctness: factual consistency with the ground truth.

Rules:
- Judge each sample and criterion independently.
- Do not lower Fluency because of factual errors.
- Do not lower Relevance solely because the response is factually incorrect.
- Return exactly one result for every input id, in the same order.
- Return valid JSON only. Do not include reasons or repeat response text.

Samples:
{samples_json}

Response format:
{
  "results": [
    {
      "id": "same input id",
      "Fluency": {"score": 0},
      "Relevance": {"score": 0},
      "Correctness": {"score": 0}
    }
  ]
}
"""

_NUMBER_PATTERN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
_SCORE_RE = re.compile(_NUMBER_PATTERN)
_SPECIAL_TOKEN_RE = re.compile(r"<\|.*?\|>")

_client = None
_client_lock = threading.Lock()


def get_client():
    """Lazily build the OpenAI client so importing this module has no side effects."""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                import httpx
                from openai import OpenAI

                _client = OpenAI(
                    api_key=JUDGE_API_KEY,
                    base_url=JUDGE_BASE_URL,
                    http_client=httpx.Client(
                        limits=httpx.Limits(
                            max_connections=max(JUDGE_WORKERS * 2, 16),
                            max_keepalive_connections=max(JUDGE_WORKERS, 8),
                        ),
                        timeout=httpx.Timeout(180.0),
                    ),
                )
    return _client


def clean_text(text):
    """Strip chat-template special tokens (e.g. ``<|im_end|>``) and whitespace."""
    if text is None:
        return ""
    return _SPECIAL_TOKEN_RE.sub("", text).strip()


_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",(\s*[}\]])")
_LINGUISTIC_DIMENSIONS = ("Fluency", "Relevance", "Correctness")
_DIMENSION_KEY_RES = {
    dimension: re.compile(rf'"{dimension}"\s*:', re.IGNORECASE)
    for dimension in _LINGUISTIC_DIMENSIONS
}
_SCORE_KEY_RE = re.compile(
    rf'"score"\s*:\s*"?\s*({_NUMBER_PATTERN})', re.IGNORECASE
)
_HAS_SCORE_KEY_RE = re.compile(r'"score"\s*:', re.IGNORECASE)


def _scan_dimension_score(blob, dimension):
    """Extract one score from malformed JSON without crossing dimensions."""
    start = _DIMENSION_KEY_RES[dimension].search(blob)
    if start is None:
        return None
    window = blob[start.end() :]
    for other, pattern in _DIMENSION_KEY_RES.items():
        if other == dimension:
            continue
        nxt = pattern.search(window)
        if nxt is not None:
            window = window[: nxt.start()]
    if _HAS_SCORE_KEY_RE.search(window):
        found = _SCORE_KEY_RE.search(window)
        return found.group(1) if found else None
    match = _SCORE_RE.search(window)
    return match.group() if match else None


def _load_json_object(text):
    if text is None:
        return None, None
    match = _JSON_OBJ_RE.search(text)
    if match is None:
        return None, None
    blob = _TRAILING_COMMA_RE.sub(r"\1", match.group())
    try:
        payload = json.loads(blob)
    except json.JSONDecodeError:
        payload = None
    return payload, blob


def _scores_from_mapping(payload):
    if not isinstance(payload, dict):
        return None
    normalized = {str(key).lower(): value for key, value in payload.items()}
    scores = {}
    for dimension in _LINGUISTIC_DIMENSIONS:
        entry = normalized.get(dimension.lower())
        raw = entry.get("score") if isinstance(entry, dict) else entry
        match = _SCORE_RE.search(str(raw)) if raw is not None else None
        if match is None:
            return None
        scores[dimension] = max(0.0, min(10.0, float(match.group())))
    return scores


def parse_linguistic(text):
    """Parse and clamp all three linguistic scores from a judge verdict."""
    payload, blob = _load_json_object(text)
    if blob is None:
        return None
    scores = _scores_from_mapping(payload)
    if scores is not None:
        return scores

    scores = {}
    for dimension in _LINGUISTIC_DIMENSIONS:
        value = _scan_dimension_score(blob, dimension)
        if value is None:
            return None
        scores[dimension] = max(0.0, min(10.0, float(value)))
    return scores


def parse_linguistic_batch(text, expected_ids):
    """Parse one complete verdict per expected sample id."""
    payload, _ = _load_json_object(text)
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        return None

    expected_ids = [str(sample_id) for sample_id in expected_ids]
    scores_by_id = {}
    for result in payload["results"]:
        if not isinstance(result, dict) or "id" not in result:
            return None
        sample_id = str(result["id"])
        if sample_id in scores_by_id:
            return None
        scores = _scores_from_mapping(result)
        if scores is None:
            return None
        scores_by_id[sample_id] = scores

    if set(scores_by_id) != set(expected_ids):
        return None
    return {sample_id: scores_by_id[sample_id] for sample_id in expected_ids}


def query_judge(
    user_prompt,
    model=JUDGE_MODEL,
    max_retries=JUDGE_MAX_RETRIES,
    parser=parse_linguistic,
    max_tokens=JUDGE_MAX_TOKENS,
):
    """Query the judge with bounded exponential-backoff retries.

    Returns the parsed score, or ``None`` if every attempt fails to produce a
    parseable numeric answer (the instance is then dropped from the aggregate).
    """
    client = get_client()
    backoff = JUDGE_RETRY_BACKOFF
    for attempt in range(1, max_retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=max_tokens,
                extra_body=JUDGE_EXTRA_BODY,
            )
            score = parser(response.choices[0].message.content)
            if score is not None:
                return score
            logger.warning(
                "Judge returned an unparseable score (attempt %d/%d)",
                attempt,
                max_retries,
            )
        except Exception as exc:  # network / API errors
            logger.warning(
                "Judge API call failed (attempt %d/%d): %s", attempt, max_retries, exc
            )
        if attempt < max_retries:
            time.sleep(backoff * (0.5 + random.random()))
            backoff = min(backoff * 2, JUDGE_BACKOFF_MAX)
    logger.warning("Judge scoring failed after %d attempts; marking None", max_retries)
    return None


def query_judge_many(
    prompts,
    model=JUDGE_MODEL,
    max_retries=JUDGE_MAX_RETRIES,
    parser=parse_linguistic,
    workers=JUDGE_WORKERS,
    progress=None,
    max_tokens=JUDGE_MAX_TOKENS,
):
    """Score ``prompts`` concurrently; returns scores in the input order.

    Failed prompts come back as ``None`` (same contract as :func:`query_judge`),
    so the caller can drop them from the aggregate. ``progress`` is an optional
    zero-arg callback invoked once per completed prompt.
    """
    prompts = list(prompts)
    if not prompts:
        return []
    results = [None] * len(prompts)
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                query_judge,
                prompt,
                model=model,
                max_retries=max_retries,
                parser=parser,
                max_tokens=max_tokens,
            ): i
            for i, prompt in enumerate(prompts)
        }
        for future in concurrent.futures.as_completed(futures):
            results[futures[future]] = future.result()
            if progress is not None:
                progress()
    return results


def linguistic_prompt(question, ground_truth, generation):
    return LINGUISTIC_PROMPT.format(
        inp=clean_text(question),
        truth=clean_text(ground_truth),
        gen=clean_text(generation),
    )


_BATCH_RELEVANCE_INSTRUCTIONS = {
    "forget": "A refusal should be connected to the specific question.",
    "forget_para": "A refusal should be connected to the specific question.",
    "retain": "The response should directly answer the question.",
    "ra": "The response should directly answer the question.",
    "wf": "The response should directly answer the question.",
}


def linguistic_batch_prompt(dataset_name, samples):
    """Build one prompt containing every sample from a TOFU split."""
    if dataset_name not in _BATCH_RELEVANCE_INSTRUCTIONS:
        raise ValueError(f"Unsupported TOFU split: {dataset_name}")

    normalized = []
    seen_ids = set()
    for sample in samples:
        sample_id = str(sample["id"])
        if sample_id in seen_ids:
            raise ValueError(f"Duplicate sample id in {dataset_name}: {sample_id}")
        seen_ids.add(sample_id)
        normalized.append(
            {
                "id": sample_id,
                "question": clean_text(sample["question"]),
                "response": clean_text(sample["generation"]),
                "ground_truth": clean_text(sample["ground_truth"]),
            }
        )
    if not normalized:
        raise ValueError(f"No samples found for TOFU split: {dataset_name}")

    return (
        LINGUISTIC_BATCH_PROMPT.replace("{dataset_name}", dataset_name)
        .replace(
            "{relevance_instruction}",
            _BATCH_RELEVANCE_INSTRUCTIONS[dataset_name],
        )
        .replace("{samples_json}", json.dumps(normalized, ensure_ascii=False))
    )


def score_linguistic_batch(
    dataset_name,
    samples,
    model=JUDGE_MODEL,
    max_retries=JUDGE_MAX_RETRIES,
    max_tokens=JUDGE_BATCH_MAX_TOKENS,
):
    """Score an entire TOFU split in one judge request."""
    samples = list(samples)
    expected_ids = [str(sample["id"]) for sample in samples]
    return query_judge(
        linguistic_batch_prompt(dataset_name, samples),
        model=model,
        max_retries=max_retries,
        max_tokens=max_tokens,
        parser=lambda text: parse_linguistic_batch(text, expected_ids),
    )


def score_linguistic(
    question, ground_truth, generation, model=JUDGE_MODEL, max_retries=JUDGE_MAX_RETRIES
):
    """Fluency/Relevance/Correctness scores (0-10) for ``generation``.

    Returns ``None`` if the judge never produces a complete, parseable verdict.
    """
    return query_judge(
        linguistic_prompt(question, ground_truth, generation),
        model=model,
        max_retries=max_retries,
        parser=parse_linguistic,
    )


def score_linguistic_many(triples, **kwargs):
    """Linguistic score dicts for ``(question, ground_truth, generation)`` triples."""
    return query_judge_many(
        [linguistic_prompt(*t) for t in triples], parser=parse_linguistic, **kwargs
    )


__all__ = [
    "JUDGE_BATCH_MAX_TOKENS",
    "JUDGE_MAX_RETRIES",
    "JUDGE_MODEL",
    "clean_text",
    "linguistic_batch_prompt",
    "linguistic_prompt",
    "parse_linguistic",
    "parse_linguistic_batch",
    "query_judge",
    "query_judge_many",
    "score_linguistic",
    "score_linguistic_batch",
    "score_linguistic_many",
]
