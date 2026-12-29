"""Distribution redistribution objective from docs/selective_unlearning.md.

SDU supplies frozen Monte Carlo token sets. The standalone trainer retains
its heuristic query selector for experiments without an offline cache.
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


def content_group_indices(surfaces, group):
    """Exclude standalone punctuation/control pieces from a matched word group."""
    return [index for index in group if re.search(r"[A-Za-z0-9]", _SPECIAL_RE.sub(" ", surfaces[index]))]


class DiffusionSelectiveUnlearning(DiffusionUnlearnTrainer):
    """Selective unlearning with preservation of query-provided subjects."""

    # Words which may be capitalized without identifying the forget entity.
    # This mirrors the entity-token heuristic used by the ADU branch.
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

    def __init__(
        self,
        *args,
        beta=1.0,
        beta_power=3.0,
        beta_t_min=0.1,
        query_fact_weight=1.0,
        preservation_weight=0.2,
        **kwargs,
    ):
        if not (beta >= 0 and beta_power >= 0 and 0 < beta_t_min <= 1):
            raise ValueError("Require beta, beta_power >= 0 and 0 < beta_t_min <= 1")
        if not (query_fact_weight >= 0 and preservation_weight >= 0):
            raise ValueError("Loss coefficients must be nonnegative")
        super().__init__(*args, **kwargs)
        self.beta = float(beta)
        self.beta_power = float(beta_power)
        self.beta_t_min = float(beta_t_min)
        self.query_fact_weight = float(query_fact_weight)
        self.preservation_weight = float(preservation_weight)
        self.mask_id = self.processing_class.mask_token_id
        self.pad_id = self.processing_class.pad_token_id
        self.vocab_size = len(self.processing_class)

        self.ref_model = self._prepare_ref_model(self.model)
        for parameter in self.ref_model.parameters():
            parameter.requires_grad_(False)

    def prompt_mask(self, input_ids, answer_mask, attention_mask):
        """Return attended, non-answer, non-padding query positions."""
        prompt = (~answer_mask) & (input_ids != self.pad_id)
        if attention_mask is not None:
            prompt = prompt & attention_mask.bool()
        return prompt

    def query_entity_mask(self, input_ids, answer_mask, attention_mask):
        """Query proper-name and numeric-identifier positions."""
        prompt_mask = self.prompt_mask(input_ids, answer_mask, attention_mask)
        entity_mask = torch.zeros_like(answer_mask)
        tokenizer = self.processing_class
        for batch_index in range(input_ids.shape[0]):
            query_indices = prompt_mask[batch_index].nonzero(as_tuple=True)[0]
            if query_indices.numel() == 0:
                continue
            surfaces = [
                tokenizer.decode([int(token_id)]) for token_id in input_ids[batch_index][query_indices]
            ]
            for group in group_word_indices(surfaces):
                word = "".join(surfaces[index] for index in group).strip()
                if is_entity_surface(word, self._QUERY_KEEP):
                    for index in content_group_indices(surfaces, group):
                        entity_mask[batch_index, query_indices[index]] = True
        return entity_mask & prompt_mask

    @torch.no_grad()
    def teacher_log_probs(self, input_ids, attention_mask, positions):
        outputs = self.ref_model(input_ids=input_ids, attention_mask=attention_mask)
        logits = self._postprocess_outputs(outputs).logits[positions]
        return self._log_probs(logits)

    @torch.no_grad()
    def selective_target(self, log_p_cond, log_p_cf, beta):
        """Build the normalized entity-counterfactual target distribution; beta is a scalar or one value per position."""
        log_p_cond, log_p_cf = log_p_cond.float(), log_p_cf.float()
        score = (log_p_cond - log_p_cf).clamp_min(0.0)
        log_q = F.log_softmax(
            log_p_cf - torch.as_tensor(beta, device=score.device).reshape(-1, 1) * score, dim=-1
        )
        return log_q.detach(), log_q.exp().detach()

    @torch.no_grad()
    def position_targets(self, log_p_cond, log_p_cf, forget_positions, beta):
        """Route forget positions to q* and all other positions to p_cond."""
        if log_p_cond.shape != log_p_cf.shape:
            raise ValueError("conditional and counterfactual distributions must align")
        if forget_positions.shape != log_p_cond.shape[:-1]:
            raise ValueError("forget_positions must contain one flag per position")
        log_q_selective, q_selective = self.selective_target(log_p_cond, log_p_cf, beta)
        forget_positions = forget_positions.unsqueeze(-1)
        log_q = torch.where(forget_positions, log_q_selective, log_p_cond.float())
        q = torch.where(forget_positions, q_selective, log_p_cond.float().exp())
        return log_q.detach(), q.detach()

    def fact_mask(self, forget, input_ids, answer_mask, attention_mask):
        selected = self.query_entity_mask(input_ids, answer_mask, attention_mask)
        return torch.stack(
            [torch.isin(row, row[selection]) for row, selection in zip(input_ids, selected)]
        )

    def sample_selective_state(self, forget):
        """Draw one y_t per pair. Only the second context additionally hides K."""
        if self.processing_class.padding_side != "right":
            raise ValueError("selective unlearning requires right padding")
        prepared = self._preprocess_inputs(
            {key: forget[key] for key in ("input_ids", "labels", "attention_mask") if key in forget}
        )
        ids = prepared["input_ids"]
        attention = prepared.get("attention_mask")
        answer = prepared["labels"] != -100
        facts = self.fact_mask(forget, ids, answer, attention)
        if attention is not None:
            answer &= attention.bool()
            facts &= attention.bool()
        t = self._sample_timesteps(ids.size(0), ids.device)
        masked = answer & (torch.rand(ids.shape, device=ids.device) < t[:, None])
        noisy = ids.masked_fill(masked, self.mask_id)
        return {
            "attention_mask": attention,
            "noised_input_ids": noisy,
            "counterfactual": noisy.masked_fill(facts, self.mask_id),
            "masked": masked,
            "query_fact_mask": masked & facts,
            "forget_mask": masked & ~facts,
            "t": t,
        }

    def _masked_mean(self, values, mask):
        # Keep a differentiable zero when this rank has no selected positions.
        per_token = values.new_zeros(mask.shape).masked_scatter(mask, values)
        return self._reduce(per_token, mask, torch.ones_like(per_token))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        state = self.sample_selective_state(inputs["forget"])
        masked = state["masked"]
        forget = state["forget_mask"]
        query = state["query_fact_mask"]
        noisy = state["noised_input_ids"]
        ablated = state["counterfactual"]
        attention = state["attention_mask"]
        is_forget = forget[masked]

        with torch.no_grad():
            cond = self.teacher_log_probs(noisy, attention, masked)
            cf = self.teacher_log_probs(ablated, attention, masked)
            beta = self.beta / state["t"].clamp_min(self.beta_t_min).pow(self.beta_power)
            log_q, q = self.position_targets(
                cond, cf, is_forget, beta[:, None].expand_as(masked)[masked]
            )
            preserve = cf[is_forget]
            del cond, cf

        outputs = self._postprocess_outputs(model(input_ids=noisy, attention_mask=attention))
        student = self._log_probs(outputs.logits[masked])
        kl = (q * (log_q - student)).sum(-1)
        loss = self._masked_mean(kl[is_forget], forget)
        loss = loss + self.query_fact_weight * self._masked_mean(kl[~is_forget], query)

        # Keep the forward count identical across distributed workers.
        if self.preservation_weight:
            cf_outputs = self._postprocess_outputs(model(input_ids=ablated, attention_mask=attention))
            cf_student = self._log_probs(cf_outputs.logits[forget])
            preservation_kl = (preserve.exp() * (preserve - cf_student)).sum(-1)
            loss = loss + self.preservation_weight * self._masked_mean(preservation_kl, forget)
        return (loss, outputs) if return_outputs else loss
