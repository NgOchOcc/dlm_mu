"""Offline attribution score S_i of every response token of a forget set (docs/selective_unlearning.md section 4).

Same response block, query facts Q_f (the sdu_precompute mask cache) and shared token positions as DiffusionSDU
training. Whole words are masked together, punctuation tokens at a word's edges apart; a word's score is
max(0, sum log p_full - sum log p_abl) over its tokens, given to each of them. At noise level t_k = k/T, M rounds of
ceil(1/t_k) shifted-uniform masks mask every word at least M times. Writes, per dataset index, the response offsets
of the scored tokens (response minus shared tokens, EOS pad and terminator) and their S_i.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402
from trainer.dlm.unlearn.sdu import DiffusionSDU, _load_cache  # noqa: E402
from trainer.dlm.unlearn.selective_unlearning import group_word_indices  # noqa: E402


class Shim(DiffusionSDU):
    """The trainer's masking methods without the trainer."""

    def __init__(self, tok, mask_cache_path):
        self.processing_class, self.eos_pad_to, self.pad_id = tok, 128, tok.pad_token_id
        self._sdu_cache = _load_cache(mask_cache_path)


@torch.no_grad()
def score_example(model, shim, item, index, args, gen):
    tok, mask_id, V = shim.processing_class, shim.processing_class.mask_token_id, len(shim.processing_class)
    ids, labels, attn = shim._extend_response_with_eos(
        item["input_ids"][None], item["labels"][None], item["attention_mask"][None])
    block = labels != -100
    shim._current_index = [index]
    qmask = shim.query_fact_mask(ids, block, attn)
    copy = shim.response_query_fact_mask(ids, block, qmask)
    stops = (ids == tok.eos_token_id) | torch.isin(ids, shim._get_terminator_tensor(ids.device))
    ids, attn, block, qmask, copy, stops = (x[0] for x in (ids, attn, block, qmask, copy, stops))

    resp = block.nonzero()[:, 0]
    is_stop = stops[resp].tolist()
    content = [o for o in range(len(resp)) if not is_stop[o]]
    texts = [tok.decode([int(ids[resp[o]])]) for o in content]
    alnum = [any(c.isalnum() for c in text) for text in texts]
    units = [[o] for o in range(len(resp)) if is_stop[o]]
    for w in group_word_indices(texts):
        core = [j for j, i in enumerate(w) if alnum[i]] or [len(w)]
        a, b = core[0], core[-1] + 1
        units += [[content[i]] for i in w[:a] + w[b:]] + ([[content[i] for i in w[a:b]]] if a < b else [])
    unit_of = torch.empty(len(resp), dtype=torch.long)
    for u, offsets in enumerate(units):
        unit_of[offsets] = u
    scored = (block & ~copy & ~stops)[resp]

    unit_masks, level = [], []
    for k in range(1, args.T + 1):
        t = k / args.T
        for _ in range(args.M):
            u = torch.rand(len(units), generator=gen)
            for n in range(math.ceil(args.T / k)):
                unit_masks.append((u + n * t) % 1 < t)
                level.append(k - 1)
    unit_masks, level = torch.stack(unit_masks), torch.tensor(level)
    full = ids.repeat(len(unit_masks), 1)
    full[:, resp] = torch.where(unit_masks[:, unit_of], mask_id, ids[resp])
    abl = torch.where(qmask | copy, mask_id, full)

    lp = []
    for x in (full, abl):
        out = []
        for c in range(0, len(x), args.bs):
            chunk = x[c:c + args.bs].cuda()
            logits = model(input_ids=chunk, attention_mask=attn[None].expand(len(chunk), -1).cuda()).logits
            logp = F.log_softmax(logits[:, resp.cuda() - args.right_shift, :V].float(), -1)
            out.append(logp.gather(-1, ids[resp].cuda().expand(len(chunk), -1)[..., None])[..., 0].cpu())
        lp.append(torch.cat(out))

    diff = (lp[0] - lp[1]) * scored
    s = torch.zeros(len(unit_masks), len(units)).index_add_(1, unit_of, diff).clamp_min(0) * unit_masks
    s_level = torch.stack([s[level == k].sum(0) / unit_masks[level == k].sum(0) for k in range(args.T)])
    weights = args.rho ** torch.arange(args.T, dtype=torch.float)
    S = (weights[:, None] * s_level).sum(0) / weights.sum()
    offsets = scored.nonzero()[:, 0]
    return {"offsets": offsets.tolist(), "score": S[unit_of[offsets]].tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--mask-cache", required=True)
    ap.add_argument("--dataset-path", default="locuslab/TOFU")
    ap.add_argument("--dataset-name", default="forget10")
    ap.add_argument("--split", default="train")
    ap.add_argument("--data-file", default=None, help="local JSON question/answer file; replaces --dataset-path/name/split")
    ap.add_argument("--question-key", default="question")
    ap.add_argument("--answer-key", default="answer")
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--num-samples", type=int, default=None, help="default: whole split")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--enforce-max-length", action="store_true")
    ap.add_argument("--T", type=int, default=10)
    ap.add_argument("--M", type=int, default=1)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--right-shift", action="store_const", const=1, default=0, help="Dream: logits shifted right by one")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": args.model_dir, "torch_dtype": "bfloat16"}}))
    model.cuda().eval().requires_grad_(False)
    shim = Shim(tok, args.mask_cache)
    hf_args = {"name": args.dataset_name, "split": args.split, "path": args.dataset_path}
    if args.data_file:
        hf_args = {"path": "json", "data_files": args.data_file, "split": "train"}
    dataset = QADataset(hf_args=hf_args, template_args={"apply_chat_template": True, "system_prompt": None},
                        tokenizer=tok, question_key=args.question_key, answer_key=args.answer_key,
                        max_length=args.max_length, enforce_max_length=args.enforce_max_length)

    gen = torch.Generator().manual_seed(args.seed)
    end = len(dataset) if args.num_samples is None else min(args.start_index + args.num_samples, len(dataset))
    entries = {}
    for i in range(args.start_index, end):
        index = int(dataset.data[i]["index"])
        entries[str(index)] = entry = score_example(model, shim, dataset[i], index, args, gen)
        tau = median(entry["score"] or [0.0])
        print(f"[{i + 1 - args.start_index}/{end - args.start_index}] idx {index}: "
              f"{sum(s > tau for s in entry['score'])}/{len(entry['score'])} above tau {tau:.3f}", flush=True)

    meta = {k: v for k, v in vars(args).items() if k not in ("out", "bs")}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".tmp").write_text(json.dumps({"meta": meta, "entries": entries}))
    out.with_suffix(".tmp").replace(out)
    print(f"wrote {out} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
