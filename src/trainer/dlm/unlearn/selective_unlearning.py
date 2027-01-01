"""Selective unlearning for masked-diffusion LMs (Distribution Redistribution Unlearning).

The frozen teacher sees one response state y_t in two contexts: the original context (x, y_t), and the
fact-ablated context M((x, y_t); K), which also masks the query facts K in the query and every copy of them
in the response::

    s(v)  = max(0, log p_theta0(v|x,y_t) - log p_theta0(v|M((x,y_t);K)))
    q*(v) propto p_theta0(v|M((x,y_t);K)) * exp(-beta_t * s(v)),  beta_t = beta / max(t, t_min)**beta_power

with t the noise level (mask probability) of y_t.  With M_t the masked positions and C_t the masked
query-fact copies (plus the EOS pad and terminator):

    forget_loss       = KL(q* || p_theta(.|x,y_t))                                     on M_t \ C_t
    query_fact_loss   = KL(p_theta0(.|x,y_t) || p_theta(.|x,y_t))                      on C_t
    preservation_loss = KL(p_theta0(.|M((x,y_t);K)) || p_theta(.|M((x,y_t);K)))      on M_t \ C_t
    loss = forget_loss + query_fact_weight * query_fact_loss + preservation_weight * preservation_loss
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
        if surface[:1].isspace() and current:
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
    """Selective unlearning: forget, query-fact and preservation losses."""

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

    def __init__(self, beta=1.0, beta_power=3.0, beta_t_min=0.1, query_fact_weight=1.0, preservation_weight=0.2,
                 preservation_mask_prob=0.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.beta = float(beta)
        self.beta_power = float(beta_power)
        self.beta_t_min = float(beta_t_min)
        self.query_fact_weight = float(query_fact_weight)
        self.preservation_weight = float(preservation_weight)
        self.preservation_mask_prob = float(preservation_mask_prob)
        self.mask_id = self.processing_class.mask_token_id
        self.pad_id = self.processing_class.pad_token_id
        self.vocab_size = len(self.processing_class)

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
        logits = self._postprocess_outputs(outputs).logits[positions]
        return self._log_probs(logits)

    @torch.no_grad()
    def suppression_target(self, log_p_teacher, log_p_teacher_ablated, beta_t):
        """q* propto p_theta0(.|M((x,y_t);K)) * exp(-beta_t * s); beta_t is a scalar or one value per position."""
        log_p_teacher, log_p_teacher_ablated = log_p_teacher.float(), log_p_teacher_ablated.float()
        attribution_score = (log_p_teacher - log_p_teacher_ablated).clamp_min(0.0)
        beta_t = torch.as_tensor(beta_t, device=attribution_score.device).reshape(-1, 1)
        log_q = F.log_softmax(log_p_teacher_ablated - beta_t * attribution_score, dim=-1)
        return log_q.detach(), log_q.exp().detach()

    @torch.no_grad()
    def position_targets(self, log_p_teacher, log_p_teacher_ablated, is_forget_position, beta_t):
        """Suppression target q* at forget positions, full-context teacher at query-fact positions."""
        if log_p_teacher.shape != log_p_teacher_ablated.shape:
            raise ValueError("full-context and fact-ablated distributions must align")
        if is_forget_position.shape != log_p_teacher.shape[:-1]:
            raise ValueError("is_forget_position must contain one flag per position")
        log_q_suppression, q_suppression = self.suppression_target(log_p_teacher, log_p_teacher_ablated, beta_t)
        is_forget_position = is_forget_position.unsqueeze(-1)
        log_q = torch.where(is_forget_position, log_q_suppression, log_p_teacher.float())
        q = torch.where(is_forget_position, q_suppression, log_p_teacher.float().exp())
        return log_q.detach(), q.detach()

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
        # forget positions = M_t \ C_t; the EOS pad and terminator go with C_t (full-context teacher)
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
            "masked_positions": masked_positions,
            "original_context": original_context,
            "t": t,
        }

    def preservation_hide(self, state):
        """Extra response positions hidden in the preservation context: each w.p. preservation_mask_prob."""
        if not self.preservation_mask_prob:
            return None
        response_mask = state["response_mask"]
        return (torch.rand(response_mask.shape, device=response_mask.device) < self.preservation_mask_prob) & response_mask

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
            is_forget_position    = state["response_forget_mask"][masked_positions]
            beta_t                = self.beta / state["t"][masked_positions].clamp_min(self.beta_t_min) ** self.beta_power
            log_q, q              = self.position_targets(log_p_teacher, log_p_teacher_ablated, is_forget_position, beta_t)

        kl                     = (q * (log_q - log_p_student)).sum(-1)
        per_token              = state["logits"][..., 0].float() * 0.0
        per_token              = per_token.masked_scatter(masked_positions, kl)
        forget_positions       = masked_positions & state["response_forget_mask"]
        query_fact_positions   = masked_positions & ~state["response_forget_mask"]
        forget_loss            = self._reduce(per_token, forget_positions, torch.ones_like(per_token))
        query_fact_loss        = self._reduce(per_token, query_fact_positions, torch.ones_like(per_token))
        loss                   = forget_loss + self.query_fact_weight * query_fact_loss
        if self.preservation_weight:
            # KL(p_theta0(.|M((x,y_t);K)) || p_theta(.|M((x,y_t);K))) at forget positions; may hide extra positions
            hide = self.preservation_hide(state)
            log_p_preservation = log_p_teacher_ablated
            if hide is not None:
                fact_ablated_context = torch.where(hide, self.mask_id, fact_ablated_context)
                log_p_preservation = self.teacher_log_probs(fact_ablated_context, attention_mask, masked_positions)
            ablated_outputs       = self._postprocess_outputs(model(input_ids=fact_ablated_context, attention_mask=attention_mask))
            log_p_student_ablated = self._log_probs(ablated_outputs.logits[masked_positions])
            preservation_kl       = (log_p_preservation.exp() * (log_p_preservation - log_p_student_ablated)).sum(-1)
            preservation_per_token = torch.zeros_like(per_token).masked_scatter(masked_positions, preservation_kl)
            preservation_loss     = self._reduce(preservation_per_token, forget_positions, torch.ones_like(per_token))
            loss                  = loss + self.preservation_weight * preservation_loss
        return (loss, state["outputs"]) if return_outputs else loss
