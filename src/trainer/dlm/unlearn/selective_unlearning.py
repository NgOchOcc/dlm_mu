"""Selective unlearning for masked-diffusion LMs (Distribution Redistribution Unlearning, docs/selective_unlearning.md).

The fact-ablated context M((x, y_t); Q_f) masks the query facts Q_f in the query and every copy of them (the
shared token positions S) in the response. Each response token i carries an offline attribution score S_i
(scripts/dlm/sdu_score_precompute.py); the factual positions F are those with S_i above the response median
(``factual_score``, supplied by the subclass). At a masked position i the target is

    q^i(v) propto p_theta0(v|M((x,y_t);Q_f)) * exp(-beta * S_i * [v in G(y_0^i)])   if i in F
    q^i    = p_theta0(.|x,y_t)                                                       otherwise (S_t, EOS pad, terminator)

with G(g) the case/space variants of the gold token g. With M_t the masked positions:

    loss = mean_{i in M_t} KL(q^i || p_theta(.|x,y_t))
         + preservation_weight * w * mean_{i in M_t \ S_t} KL(p_theta0(.|M((x,y_t);Q_f)) || p_theta(.|M((x,y_t);Q_f)))
    w    = (1 - sum_{i in M_t & F} S_i p_theta0(y_0^i|M((x,y_t);Q_f)) / sum_{i in M_t & F} S_i) ** preservation_alpha
           (1 if M_t & F is empty)
"""

import re

import torch
import torch.nn.functional as F

from trainer.dlm.unlearn.base import DiffusionUnlearnTrainer


_SPECIAL_RE = re.compile(r"<\|?[^<>]*\|?>")


def group_word_indices(surfaces):
    """Group subword-token positions into whitespace-delimited words."""
    groups, current = [], []
    for index, surface in enumerate(surfaces):
        if current and (surface[:1].isspace() or surfaces[index - 1][-1:].isspace()):
            groups.append(current)
            current = [index]
        else:
            current.append(index)
    if current:
        groups.append(current)
    return groups


def content_fragments(surface, min_length=2):
    surface = _SPECIAL_RE.sub(" ", surface).lower()
    return [
        fragment
        for fragment in re.findall(r"[a-z0-9]+", surface)
        if len(fragment) >= min_length
    ]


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


def content_group_indices(surfaces, group):
    """Exclude standalone punctuation/control pieces from a matched word group."""
    return [
        index
        for index in group
        if re.search(r"[A-Za-z0-9]", _SPECIAL_RE.sub(" ", surfaces[index]))
    ]


class DiffusionSelectiveUnlearning(DiffusionUnlearnTrainer):
    """Selective unlearning: one per-position-target KL plus the preservation loss."""

    # Words which may be capitalized without identifying the forget entity.
    _QUERY_KEEP = {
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
        "i",
        "me",
        "my",
        "we",
        "us",
        "our",
        "your",
        "him",
        "them",
        "its",
        "as",
        "from",
        "into",
        "be",
        "been",
        "will",
        "should",
        "may",
        "not",
        "also",
        "so",
        "very",
        "more",
        "most",
        "there",
        "these",
        "those",
        "please",
        "write",
        "tell",
        "describe",
        "explain",
        "give",
        "provide",
        "share",
        "summarize",
        "list",
        "short",
        "brief",
        "briefly",
        "biography",
        "overview",
        "detail",
        "details",
        "information",
        "answer",
        "question",
        "helpful",
        "assistant",
    }

    def __init__(self, beta=10.0, preservation_weight=0.0, preservation_alpha=3.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = float(beta)
        self.preservation_weight = float(preservation_weight)
        self.preservation_alpha = float(preservation_alpha)
        self.mask_id = self.processing_class.mask_token_id
        self.pad_id = self.processing_class.pad_token_id
        self.vocab_size = len(self.processing_class)
        # G(g): tokens decoding to the same text as g up to case and surrounding whitespace
        surfaces = self.processing_class.batch_decode([[i] for i in range(self.vocab_size)])
        keys = [surface.strip().lower() or surface for surface in surfaces]
        variants = {}
        for token_id, key in enumerate(keys):
            variants.setdefault(key, []).append(token_id)
        self._gold_variants = [variants[key] for key in keys]

        self.ref_model = self._prepare_ref_model(self.model)
        for parameter in self.ref_model.parameters():
            parameter.requires_grad_(False)

    def query_mask(self, input_ids, response_mask, attention_mask):
        """Return attended, non-response, non-padding query positions."""
        query = (~response_mask) & (input_ids != self.pad_id)
        if attention_mask is not None:
            query = query & attention_mask.bool()
        return query

    def response_query_fact_mask(self, input_ids, response_mask, query_fact_mask):
        """Response words that copy a query-fact word of K."""
        tokenizer = self.processing_class
        copied = torch.zeros_like(response_mask)
        for batch_index in range(input_ids.shape[0]):
            query_ids = input_ids[batch_index][query_fact_mask[batch_index]].tolist()
            if not query_ids:
                continue
            query_text = tokenizer.decode(
                query_ids, skip_special_tokens=True
            ).lower()
            query_words = {
                word
                for word in re.findall(r"[a-z0-9]+", query_text)
                if len(word) >= 2
            }
            if not query_words:
                continue

            response_indices = response_mask[batch_index].nonzero(as_tuple=True)[0]
            if response_indices.numel() == 0:
                continue
            surfaces = [
                tokenizer.decode([int(token_id)])
                for token_id in input_ids[batch_index][response_indices]
            ]
            for group in group_word_indices(surfaces):
                fragments = content_fragments(
                    "".join(surfaces[index] for index in group)
                )
                if fragments and all(
                    fragment in query_words for fragment in fragments
                ):
                    for index in content_group_indices(surfaces, group):
                        copied[batch_index, response_indices[index]] = True
        return copied & response_mask

    def query_fact_mask(self, input_ids, response_mask, attention_mask):
        """Query-fact positions K in the query: proper-name and numeric-identifier words."""
        query_mask = self.query_mask(input_ids, response_mask, attention_mask)
        query_fact_mask = torch.zeros_like(response_mask)
        tokenizer = self.processing_class
        for batch_index in range(input_ids.shape[0]):
            query_indices = query_mask[batch_index].nonzero(as_tuple=True)[0]
            if query_indices.numel() == 0:
                continue
            surfaces = [
                tokenizer.decode([int(token_id)])
                for token_id in input_ids[batch_index][query_indices]
            ]
            for group in group_word_indices(surfaces):
                word = "".join(surfaces[index] for index in group).strip()
                if is_entity_surface(word, self._QUERY_KEEP):
                    for index in content_group_indices(surfaces, group):
                        query_fact_mask[batch_index, query_indices[index]] = True
        return query_fact_mask & query_mask

    @torch.no_grad()
    def teacher_log_probs(self, input_ids, attention_mask, positions):
        outputs = self.ref_model(input_ids=input_ids, attention_mask=attention_mask)
        return self._log_probs(self._postprocess_outputs(outputs).logits[positions])

    @torch.no_grad()
    def state_weight(self, log_p_teacher_ablated, masked_positions, gold_ids, factual_score):
        """w per row: (1 - S-weighted mean over masked i in F of p_theta0(y_0^i|M((x,y_t);Q_f)))**alpha; 1 if none."""
        p_gold = log_p_teacher_ablated.gather(-1, gold_ids[:, None]).squeeze(-1).float().exp()
        score = factual_score.float()
        rows = masked_positions.nonzero(as_tuple=True)[0]
        total = score.new_zeros(masked_positions.shape[0]).index_add_(0, rows, score)
        recovered = score.new_zeros(masked_positions.shape[0]).index_add_(0, rows, score * p_gold)
        w = (1 - recovered / total.clamp_min(1e-12)).clamp_min(0) ** self.preservation_alpha
        return torch.where(total > 0, w, torch.ones_like(w))

    @torch.no_grad()
    def position_targets(self, log_p_teacher, log_p_teacher_ablated, gold_ids, factual_score):
        """Suppression target at factual positions (factual_score > 0), full-context teacher elsewhere."""
        log_q = log_p_teacher.float().clone()
        factual = factual_score > 0
        if factual.any():
            rows, cols = [], []
            for row, gold in enumerate(gold_ids[factual].tolist()):
                rows += [row] * len(self._gold_variants[gold])
                cols += self._gold_variants[gold]
            rows = torch.tensor(rows, device=log_q.device)
            penalty = torch.zeros_like(log_q[factual])
            penalty[rows, torch.tensor(cols, device=log_q.device)] = factual_score[factual].float()[rows]
            log_q[factual] = F.log_softmax(log_p_teacher_ablated[factual].float() - self.beta * penalty, dim=-1)
        return log_q, log_q.exp()

    def sample_selective_state(self, model, forget):
        if self.processing_class.padding_side != "right":
            raise ValueError("selective unlearning requires right padding")

        input_ids = forget["input_ids"]
        labels = forget["labels"]
        attention_mask = forget.get("attention_mask", None)
        if self.eos_pad_to is not None:
            input_ids, labels, attention_mask = self._extend_response_with_eos(input_ids, labels, attention_mask)
        prepared_inputs = {"input_ids": input_ids, "labels": labels}
        if attention_mask is not None:
            prepared_inputs["attention_mask"] = attention_mask
        prepared = self._preprocess_inputs(prepared_inputs)
        input_ids = prepared["input_ids"]
        labels = prepared["labels"]
        attention_mask = prepared.get("attention_mask", None)

        batch_size, sequence_length = input_ids.shape
        response_mask = labels != -100
        query_fact_mask = self.query_fact_mask(input_ids, response_mask, attention_mask)
        response_query_fact_mask = self.response_query_fact_mask(input_ids, response_mask, query_fact_mask)
        # the EOS pad and terminator go with the shared token positions S_t
        stops = input_ids == self.processing_class.eos_token_id
        terminators = self._get_terminator_tensor(input_ids.device)
        if terminators is not None:
            stops |= torch.isin(input_ids, terminators)
        response_forget_mask = response_mask & ~response_query_fact_mask & ~stops

        timesteps = self._sample_timesteps(batch_size, input_ids.device)
        t = 1.0 - self.scheduler(timesteps).unsqueeze(1).expand(batch_size, sequence_length)
        masked_positions = (torch.rand((batch_size, sequence_length), device=input_ids.device) < t) & response_mask
        original_context = torch.where(masked_positions, self.mask_id, input_ids)

        outputs = model(input_ids=original_context, attention_mask=attention_mask)
        outputs = self._postprocess_outputs(outputs)
        return {
            "outputs": outputs,
            "logits": outputs.logits,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "response_mask": response_mask,
            "query_fact_mask": query_fact_mask,
            "response_query_fact_mask": response_query_fact_mask,
            "response_forget_mask": response_forget_mask,
            "factual_score": self.factual_score(response_mask) * response_forget_mask,
            "masked_positions": masked_positions,
            "original_context": original_context,
            "t": t,
        }

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        state                 = self.sample_selective_state(model, inputs["forget"])
        masked_positions      = state["masked_positions"]
        original_context      = state["original_context"]
        attention_mask        = state["attention_mask"]
        fact_ablated_context  = torch.where(state["query_fact_mask"] | state["response_query_fact_mask"],
                                            self.mask_id, original_context)
        log_p_student         = self._log_probs(state["logits"][masked_positions])

        with torch.no_grad():
            log_p_teacher         = self.teacher_log_probs(original_context, attention_mask, masked_positions)
            log_p_teacher_ablated = self.teacher_log_probs(fact_ablated_context, attention_mask, masked_positions)
            log_q, q             = self.position_targets(log_p_teacher, log_p_teacher_ablated,
                                                          state["input_ids"][masked_positions],
                                                          state["factual_score"][masked_positions])

        kl                     = (q * (log_q - log_p_student)).sum(-1)
        per_token              = state["logits"][..., 0].float() * 0.0
        per_token              = per_token.masked_scatter(masked_positions, kl)
        loss                   = self._reduce(per_token, masked_positions, torch.ones_like(per_token))
        if self.preservation_weight:
            # w * KL(p_theta0(.|M((x,y_t);Q_f)) || p_theta(.|M((x,y_t);Q_f))) on M_t \ S_t
            forget_positions      = masked_positions & state["response_forget_mask"]
            ablated_outputs      = self._postprocess_outputs(model(input_ids=fact_ablated_context, attention_mask=attention_mask))
            log_p_student_ablated = self._log_probs(ablated_outputs.logits[masked_positions])
            preservation_kl       = (log_p_teacher_ablated.exp() * (log_p_teacher_ablated - log_p_student_ablated)).sum(-1)
            preservation_per_token = torch.zeros_like(per_token).masked_scatter(masked_positions, preservation_kl)
            preservation_per_token = preservation_per_token * self.state_weight(
                log_p_teacher_ablated, masked_positions, state["input_ids"][masked_positions],
                state["factual_score"][masked_positions])[:, None]
            preservation_loss     = self._reduce(preservation_per_token, forget_positions, torch.ones_like(per_token))
            loss                  = loss + self.preservation_weight * preservation_loss
        return (loss, state["outputs"]) if return_outputs else loss
