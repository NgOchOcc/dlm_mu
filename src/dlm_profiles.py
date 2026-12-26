from dataclasses import dataclass


@dataclass(frozen=True)
class DLMModelType:
    family: str
    right_shift_logits: bool
    loss_weight_type: str
    sft_collator: str
    model_type: str


PROFILES = {
    "dream": DLMModelType(
        family="dream",
        right_shift_logits=True,
        loss_weight_type="cart[geo_p:0.3]",
        sft_collator="dream",
        model_type="dream",
    ),
    "llada": DLMModelType(
        family="llada",
        right_shift_logits=False,
        loss_weight_type="scheduler",
        sft_collator="llada",
        model_type="llada",
    ),
    "llada1.5": DLMModelType(
        family="llada1.5",
        right_shift_logits=False,
        loss_weight_type="scheduler",
        sft_collator="llada",
        model_type="llada",
    ),
    "llada2.0": DLMModelType(
        family="llada2.0",
        right_shift_logits=False,
        loss_weight_type="scheduler",
        sft_collator="llada",
        model_type="llada2_moe",
    ),
}


def get_dlm_training_profile(family: str) -> DLMModelType:
    normalized = str(family).strip().lower()
    return PROFILES[normalized]
