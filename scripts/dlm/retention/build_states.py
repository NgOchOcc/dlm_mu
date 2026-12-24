"""Fixed evaluation set of denoising states (docs/retention.md, Part II.3).

Each probe uses the original query and its reference answer, laid out exactly as in DiRU
training: chat template, answer + terminator + EOS run to a 128-token response block, every
block position maskable. The mask sees the whole block; estimates are averaged over masked
*content* positions (answer tokens + terminator) and, separately, over masked EOS-pad positions.

States per example:
  grid: t in {.25,.5,.75} x 2 draws, t=1 x 1 draw; masks are redrawn until at least one content
        position is masked (conditional sampling at fixed example and t).
  mc:   2 tuples with t ~ U[eps,1] as in training; tuples with no masked content are rejected
        and redrawn (theorem-aligned estimate conditioned on a nonempty content mask).
"""

import argparse
import random
from types import SimpleNamespace

import torch

from common import ROOT, TEACHER  # noqa: F401  (sets sys.path)

from data.qa import QADataset
from trainer.dlm.base import DiffusionFinetuneTrainer

DOMAINS = {  # name -> (TOFU config, examples, cluster size: consecutive examples sharing an author)
    "wf": ("world_facts_perturbed", 100, 1),
    "ra": ("real_authors_perturbed", 100, 1),
    "retain": ("retain_perturbed", 64, 1),
    "forget": ("forget10", 64, 20),
}
GRID = [(0.25, 2), (0.5, 2), (0.75, 2), (1.0, 1)]
MC_DRAWS = 2
EPS = 1e-3


def load_tokenizer():
    import dllm.pipelines.llada.models  # noqa: F401  (registers LLaDA so the mask token is set)
    from dllm.utils import get_tokenizer
    from dllm.utils.configs import ModelArguments

    return get_tokenizer(model_args=ModelArguments(model_name_or_path=TEACHER))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    tokenizer = load_tokenizer()
    trainer = SimpleNamespace(processing_class=tokenizer, eos_pad_to=128)
    trainer._get_terminator_tensor = lambda device: DiffusionFinetuneTrainer._get_terminator_tensor(trainer, device)
    template = {"apply_chat_template": True, "system_prompt": None}
    eos_id, mask_id = tokenizer.eos_token_id, tokenizer.mask_token_id
    gen = torch.Generator().manual_seed(args.seed)

    states = []
    for domain, (name, count, cluster_size) in DOMAINS.items():
        data = QADataset({"path": "locuslab/TOFU", "name": name, "split": "train"}, template, tokenizer)
        picks = sorted(random.Random(args.seed).sample(range(len(data)), count))
        for example, index in enumerate(picks):
            item = data[index]
            ids, labels, attn = DiffusionFinetuneTrainer._extend_response_with_eos(
                trainer, item["input_ids"][None], item["labels"][None], item["attention_mask"][None])
            ids, labels, attn = ids[0], labels[0], attn[0]
            block = labels != -100
            content = block & (ids != eos_id)

            def draw(t):
                while True:
                    mask = (torch.rand(len(ids), generator=gen) < t) & block
                    if (mask & content).any():
                        return mask

            tuples = [("grid", t, d) for t, n in GRID for d in range(n)]
            tuples += [("mc", EPS + (1 - EPS) * float(torch.rand(1, generator=gen)), d) for d in range(MC_DRAWS)]
            for kind, t, d in tuples:
                mask = draw(t)
                states.append({
                    "domain": domain, "example": example, "index": index, "cluster": index // cluster_size,
                    "kind": kind, "t": t, "draw": d,
                    "ids": ids, "attn": attn, "mask": mask,
                    "noised": torch.where(mask, mask_id, ids),
                    "content": content[mask], "target": ids[mask],
                })
        print(domain, name, len(data), "examples ->", count, flush=True)

    torch.save({"states": states, "vocab_size": len(tokenizer), "seed": args.seed}, args.out)
    print(len(states), "states ->", args.out)


if __name__ == "__main__":
    main()
