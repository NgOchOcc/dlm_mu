"""Canonical training profiles for the supported diffusion language models."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DLMTrainingProfile:
    """Model-specific choices required by the dLLM training objective."""

    family: str
    right_shift_logits: bool
    loss_weight_type: str
    sft_collator: str


_PROFILES = {
    "dream": DLMTrainingProfile(
        family="dream",
        right_shift_logits=True,
        loss_weight_type="cart[geo_p:0.3]",
        sft_collator="dream",
    ),
    "llada": DLMTrainingProfile(
        family="llada",
        right_shift_logits=False,
        loss_weight_type="scheduler",
        sft_collator="llada",
    ),
    # LLaDA-1.5 is based on LLaDA-8B-Instruct and uses the same MDLM
    # objective/collation rules. Keep a distinct family name so checkpoints and
    # future model-specific changes cannot silently fall back to plain LLaDA.
    "llada1.5": DLMTrainingProfile(
        family="llada1.5",
        right_shift_logits=False,
        loss_weight_type="scheduler",
        sft_collator="llada",
    ),
}

_ALIASES = {
    "llada1_5": "llada1.5",
    "llada-1.5": "llada1.5",
    "llada15": "llada1.5",
}


def get_dlm_training_profile(family: str) -> DLMTrainingProfile:
    """Resolve a model family or fail rather than using unsafe defaults."""

    normalized = str(family).strip().lower()
    normalized = _ALIASES.get(normalized, normalized)
    try:
        return _PROFILES[normalized]
    except KeyError as exc:
        supported = ", ".join(sorted(_PROFILES))
        raise ValueError(
            f"unsupported DLM family {family!r}; expected one of: {supported}"
        ) from exc
