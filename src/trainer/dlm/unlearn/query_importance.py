"""Monte Carlo query-fact scores and optional entity heuristics."""

import hashlib
import json
import re

import torch
import torch.nn.functional as F

CACHE_VERSION = "sdu-v2"


# Words which may be capitalized without identifying the forget entity.
QUERY_STOPWORDS = {
    "what",
    "who",
    "which",
    "how",
    "when",
    "where",
    "why",
    "whose",
    "can",
    "could",
    "would",
    "does",
    "did",
    "do",
    "is",
    "are",
    "was",
    "were",
    "has",
    "have",
    "had",
    "the",
    "a",
    "an",
    "in",
    "on",
    "at",
    "of",
    "to",
    "for",
    "and",
    "or",
    "by",
    "with",
    "about",
    "that",
    "this",
    "his",
    "her",
    "their",
    "he",
    "she",
    "it",
    "they",
    "you",
    "some",
    "any",
    "one",
    "name",
    "full",
    "author",
    "genre",
    "born",
    "writes",
    "write",
    "book",
    "books",
    "work",
    "works",
    "novel",
    "novels",
    "writing",
    "career",
    "life",
    "father",
    "mother",
    "parents",
    "star",
    "wars",
}

_SPECIAL_RE = re.compile(r"<\|?[^<>]*\|?>")
ENTITY_BOOST = 1.6


def content_fragments(surface, min_length=2):
    surface = _SPECIAL_RE.sub(" ", surface).lower()
    return [fragment for fragment in re.findall(r"[a-z0-9]+", surface) if len(fragment) >= min_length]


def is_entity_surface(surface, keep_words):
    """Whether a decoded word surface looks like a proper name or identifier."""
    surface = _SPECIAL_RE.sub(" ", surface).strip()
    fragments = content_fragments(surface)
    if not fragments:
        return False
    if re.search(r"\d", surface):
        return True
    alpha = re.sub(r"[^A-Za-z]", "", surface)
    return (
        len(alpha) >= 2
        and alpha[0].isupper()
        and not all(fragment in keep_words for fragment in fragments)
    )


def pair_signature(ids, answer):
    """Detect stale tokenization, changed answers and reordered dataset indices."""
    return hashlib.sha256(json.dumps([ids.tolist(), answer.tolist()]).encode()).hexdigest()


def build_word_groups(tokenizer, input_ids, positions, question):
    """Map whitespace words of the actual user message to prompt token positions."""
    positions = list(map(int, positions))
    ids = [int(input_ids[p]) for p in positions]
    text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    question = question.strip()
    start = text.find(question)
    if start >= 0 and text.find(question, start + 1) >= 0:
        # A short question can also occur in the system text or a role header.
        marker = "__SDU_USER_MESSAGE__"
        template = tokenizer.apply_chat_template(
            [{"role": "user", "content": marker}], tokenize=False, add_generation_prompt=True
        )
        prefix, suffix = template.split(marker)
        wrapped = prefix + question + suffix
        offset = text.find(wrapped)
        start = offset + len(prefix) if offset >= 0 else -1
    if not question or start < 0:
        raise ValueError("Cannot locate the user question in the decoded prompt")
    # Use offsets for byte-level subwords, including tokens splitting a Unicode character.
    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded["input_ids"] == ids:
            offsets = encoded["offset_mapping"]
        else:
            offsets = None
    else:
        offsets = None
    if offsets is None:
        # Slow tokenizers can normalize whitespace when decoding isolated tokens.
        ends = [
            len(tokenizer.decode(ids[:i], clean_up_tokenization_spaces=False))
            for i in range(1, len(ids) + 1)
        ]
        offsets = list(zip([0] + ends[:-1], ends))

    words = []
    for match in re.finditer(r"\S+", question):
        left, right = start + match.start(), start + match.end()
        group = [p for p, (a, b) in zip(positions, offsets) if a < right and b > left]
        if not group:
            raise ValueError(f"Missing token offsets for {match.group()!r}")
        words.append({"text": match.group(), "positions": group})
    return words


def topk_word_indices(importance, k_percent):
    if not 0 <= k_percent <= 100:
        raise ValueError("K must be in [0, 100]")
    n = len(importance)
    k = max(1, round(k_percent * n / 100))
    return set(sorted(range(n), key=importance.__getitem__, reverse=True)[:k])


def select_query_words(importance, words, k_percent, selection="hybrid"):
    """Rank using MC plus the historical entity bonus, then complete name spans."""
    if len(words) != len(importance):
        raise ValueError("Expected one MC score per query word")
    raw = topk_word_indices(importance, k_percent)
    if selection == "mc" or not raw:
        return raw
    if selection != "hybrid":
        raise ValueError(f"Unknown SDU selection mode: {selection}")

    bonus = (ENTITY_BOOST - 1.0) * (max(importance) - min(importance))
    scores = {}
    names = set()
    for i, word in enumerate(words):
        text = word["text"]
        fragments = content_fragments(text, min_length=1)
        if not fragments or all(part in QUERY_STOPWORDS for part in fragments):
            continue
        entity = is_entity_surface(text, QUERY_STOPWORDS) or any(c.isdigit() for c in text)
        scores[i] = importance[i] + (bonus if entity else 0.0)
        if entity and not any(c.isdigit() for c in text):
            names.add(i)

    # Keep k based on the original question. If everything was filtered, retain MC.
    if not scores:
        return raw
    selected = set(sorted(scores, key=scores.get, reverse=True)[:len(raw)])
    for seed in selected & names:
        for step in (-1, 1):
            i = seed + step
            while i in names and i not in selected:
                selected.add(i)
                i += step
    return selected


def selected_token_ids(input_ids, words, selected):
    positions = [p for i in selected for p in words[i]["positions"]]
    return input_ids[positions].unique()


@torch.no_grad()
def mc_query_leak_importance(
    model,
    vocab_size,
    mask_id,
    input_ids,
    attention_mask,
    answer_pos,
    answer_targets,
    query_words,
    num_trials,
    rng,
    right_shift_logits=False,
    batch_size=4,
):
    if num_trials < 1 or batch_size < 1 or not answer_pos.numel():
        raise ValueError("MC requires positive trial and batch counts and a nonempty answer")
    base = input_ids.clone()
    base[answer_pos] = mask_id
    prediction_pos = answer_pos - int(right_shift_logits)
    if prediction_pos.min() < 0:
        raise ValueError("Shifted prediction requires a preceding prompt token")

    memberships, scores = [], []
    for first in range(0, num_trials, batch_size):
        rows = []
        for _ in range(min(batch_size, num_trials - first)):
            t = rng.random()
            selected = {i for i in range(len(query_words)) if rng.random() < t}
            memberships.append(selected)
            ids = selected_token_ids(input_ids, query_words, selected)
            rows.append(base.masked_fill(torch.isin(base, ids), mask_id))
        batch = torch.stack(rows)
        logits = model(input_ids=batch, attention_mask=attention_mask.expand_as(batch)).logits
        answer_logits = logits[:, prediction_pos, :vocab_size].float()
        del logits
        logp = F.log_softmax(answer_logits, dim=-1)
        target = answer_targets.view(1, -1, 1).expand(len(rows), -1, 1)
        scores.extend(logp.gather(-1, target).mean(dim=1).flatten().tolist())
        del answer_logits, logp

    importance = []
    for i in range(len(query_words)):
        visible = [h for h, group in zip(scores, memberships) if i not in group]
        hidden = [h for h, group in zip(scores, memberships) if i in group]
        importance.append(
            sum(visible) / len(visible) - sum(hidden) / len(hidden) if visible and hidden else 0.0
        )
    return importance
