import torch
import transformers
from typing import Dict, Sequence
from data.utils import IGNORE_INDEX
from dlm_profiles import get_dlm_training_profile


class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""

    def __init__(
        self,
        tokenizer: transformers.PreTrainedTokenizer,
        padding_side: str = "right",
        index: str = None,
    ):
        self.tokenizer = tokenizer
        self.padding_side = padding_side
        self.index = index

    def get_instances_from_key(self, instances: Sequence[Dict], key: str):
        ret_instances = [instance[key] for instance in instances]
        return ret_instances

    def _pad_tokens(self, input_ids, padding_value):
        if self.padding_side == "right":
            input_ids = torch.nn.utils.rnn.pad_sequence(
                input_ids, batch_first=True, padding_value=padding_value
            )
        else:
            input_ids = torch.nn.utils.rnn.pad_sequence(
                [torch.flip(i, dims=[0]) for i in input_ids],
                batch_first=True,
                padding_value=padding_value,
            ).flip(dims=[1])
        return input_ids

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        assert isinstance(instances[0], dict)
        return_dct = {}
        if "input_ids" not in instances[0]:
            for key in instances[0].keys():
                key_instances = self.get_instances_from_key(
                    instances=instances, key=key
                )
                return_dct[key] = self(key_instances)
        else:
            input_ids = [instance["input_ids"] for instance in instances]
            input_ids = self._pad_tokens(input_ids, self.tokenizer.pad_token_id)
            attention_mask = input_ids.ne(self.tokenizer.pad_token_id)
            return_dct.update({"input_ids": input_ids})
            return_dct.update({"attention_mask": attention_mask})
            if "labels" in instances[0]:
                labels = [instance["labels"] for instance in instances]
                labels = self._pad_tokens(labels, IGNORE_INDEX)
                return_dct.update({"labels": labels})
            if self.index:
                if self.index in instances[0]:
                    return_dct.update(
                        {
                            self.index: torch.tensor(
                                [example[self.index] for example in instances]
                            )
                        }
                    )
                else:
                    raise Warning(f"{self.index} not found in dataset")
        return return_dct


class DiffusionDataCollator:
    """Model-aware dLLM collator for SFT and nested unlearning batches.

    SFT follows the canonical dLLM recipes: LLaDA trains on EOS padding without
    an attention mask, while Dream uses ``DreamSFTCollator``. During unlearning,
    forget padding remains ignored so objectives never ascend on synthetic EOS;
    an optional retain batch still uses the canonical SFT collation.
    """

    def __init__(
        self,
        tokenizer: transformers.PreTrainedTokenizer,
        model_family: str,
        phase: str,
        index: str = None,
        dream_perbatch_cutoff: bool = True,
        dream_resp_cutoff_ratio: float = 0.0,
    ):
        if phase not in {"sft", "unlearn"}:
            raise ValueError(f"phase must be 'sft' or 'unlearn', got {phase!r}")

        from dllm.pipelines.dream.utils import DreamSFTCollator
        from dllm.utils import NoAttentionMaskWrapper

        self.tokenizer = tokenizer
        self.profile = get_dlm_training_profile(model_family)
        self.phase = phase
        self.index = index

        if self.profile.sft_collator == "dream":
            self.sft_collator = DreamSFTCollator(
                tokenizer,
                return_tensors="pt",
                padding=True,
                perbatch_cutoff=dream_perbatch_cutoff,
                resp_cutoff_ratio=dream_resp_cutoff_ratio,
                label_pad_token_id=tokenizer.pad_token_id,
            )
        else:
            self.sft_collator = NoAttentionMaskWrapper(
                transformers.DataCollatorForSeq2Seq(
                    tokenizer,
                    return_tensors="pt",
                    padding=True,
                    label_pad_token_id=tokenizer.pad_token_id,
                )
            )

        self.forget_collator = transformers.DataCollatorForSeq2Seq(
            tokenizer,
            return_tensors="pt",
            padding=True,
            label_pad_token_id=IGNORE_INDEX,
        )

    @staticmethod
    def _prompt_len(feature):
        labels = feature.get("labels")
        if labels is None:
            return len(feature["input_ids"])
        labels = torch.as_tensor(labels)
        answer = (labels != IGNORE_INDEX).nonzero(as_tuple=True)[0]
        return int(answer[0]) if answer.numel() else len(labels)

    def _collate_leaf(self, features, role=None):
        use_sft = self.phase == "sft" or role == "retain"
        clean = []
        for feature in features:
            item = {
                key: feature[key]
                for key in ("input_ids", "labels", "attention_mask")
                if key in feature
            }
            if use_sft and self.profile.sft_collator == "dream":
                item["prompt_len"] = self._prompt_len(feature)
            clean.append(item)

        collator = self.sft_collator if use_sft else self.forget_collator
        batch = collator(clean)
        if self.index:
            if self.index not in features[0]:
                raise ValueError(f"{self.index!r} not found in dataset example")
            batch[self.index] = torch.tensor(
                [feature[self.index] for feature in features]
            )
        return batch

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        if not instances or not isinstance(instances[0], dict):
            raise TypeError("DiffusionDataCollator expects dictionary examples")
        if "input_ids" in instances[0]:
            return self._collate_leaf(instances)
        return {
            role: self._collate_leaf([instance[role] for instance in instances], role)
            for role in instances[0]
        }
