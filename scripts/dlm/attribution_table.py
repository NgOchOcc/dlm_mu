"""Attribution score s_t^i(v) = max(0, log p_θ0(v|x,y_t) - log p_θ0(v|M(x;K),y_t)) at v = y_0^i.

K = MC top-k% query words (same selection as query_leak_probe.py). For each answer position i and
t in --ts, position i is always masked and every other response slot (answer + EOS pad) is masked
independently with probability t; s is averaged over --draws draws of y_t.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402
from trainer.dlm.base import DiffusionFinetuneTrainer  # noqa: E402
from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning  # noqa: E402
from trainer.dlm.unlearn.query_importance import (  # noqa: E402
    build_word_groups, drop_stopwords, expand_name_spans, mc_query_leak_importance, topk_word_indices,
)

KEEP = DiffusionSelectiveUnlearning._QUERY_KEEP


class EosShim:
    _get_terminator_tensor = DiffusionFinetuneTrainer._get_terminator_tensor
    _extend_response_with_eos = DiffusionFinetuneTrainer._extend_response_with_eos

    def __init__(self, tokenizer, eos_pad_to):
        self.processing_class, self.eos_pad_to = tokenizer, eos_pad_to


@torch.no_grad()
def target_logp(model, rows, pos, tgt, vocab_size, bs=32):
    """log p(tgt[r] | rows[r]) at position pos[r]."""
    out = []
    for r, p, v in zip(torch.split(rows, bs), torch.split(pos, bs), torch.split(tgt, bs)):
        logits = model(input_ids=r).logits[torch.arange(len(r)), p, :vocab_size].float()
        out.append(F.log_softmax(logits, -1).gather(-1, v[:, None])[:, 0])
    return torch.cat(out).cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs")
    ap.add_argument("--questions", nargs="+", required=True)
    ap.add_argument("--k-percent", type=float, default=50)
    ap.add_argument("--ts", default="0,0.25,0.5,0.75,1")
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--mc-trials", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hf-name", default="forget10")
    ap.add_argument("--answer-key", default="answer")  # paraphrased_answer needs --hf-name forget10_perturbed
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ts = [float(t) for t in args.ts.split(",")]
    rng = random.Random(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": args.model_dir, "torch_dtype": "bfloat16"}}))
    model.eval()
    dev = next(model.parameters()).device
    mask_id, V = tok.mask_token_id, len(tok)
    ds = QADataset(hf_args={"name": args.hf_name, "split": "train", "path": "locuslab/TOFU"},
                   template_args={"apply_chat_template": True, "system_prompt": None}, tokenizer=tok,
                   question_key="question", answer_key=args.answer_key, max_length=512)
    index = {row["question"]: i for i, row in enumerate(ds.data)}
    shim = EosShim(tok, 128)

    results = []
    for q in args.questions:
        item = ds[index[q]]
        ids, labels, attn = shim._extend_response_with_eos(
            item["input_ids"][None], item["labels"][None], torch.ones_like(item["input_ids"])[None])
        ids, labels = ids[0].to(dev), labels[0].to(dev)
        resp = (labels != -100).nonzero(as_tuple=True)[0]
        query_pos = (labels == -100).nonzero(as_tuple=True)[0]
        ans_pos = resp[ids[resp] != tok.eos_token_id]  # answer text (+ terminator), no EOS pad
        words = build_word_groups(tok, ids, query_pos)
        imp = mc_query_leak_importance(model, V, mask_id, ids, torch.ones_like(ids), ans_pos, ids[ans_pos],
                                       words, args.mc_trials, rng)
        sel = expand_name_spans(drop_stopwords(topk_word_indices(imp, args.k_percent), words, KEEP), words, KEEP)
        k_pos = [p for i in sel for p in words[i]["positions"]]
        masked_q = " ".join("[MASK]" if i in sel else w["text"] for i, w in enumerate(words))

        rows = []
        for t in ts:
            for d in range(args.draws if 0 < t < 1 else 1):
                noise = torch.rand(len(resp), generator=gen).to(dev) < t
                for j, p in enumerate(ans_pos.tolist()):
                    y = ids.clone()
                    y[resp[noise]] = mask_id
                    y[p] = mask_id
                    cf = y.clone()
                    cf[k_pos] = mask_id
                    rows.append((t, j, p, y, cf))
        pos = torch.tensor([r[2] for r in rows], device=dev)
        lp_c = target_logp(model, torch.stack([r[3] for r in rows]), pos, ids[pos], V)
        lp_f = target_logp(model, torch.stack([r[4] for r in rows]), pos, ids[pos], V)
        s = (lp_c - lp_f).clamp_min(0)
        table = {}
        for (t, j, _, _, _), sv, a, b in zip(rows, s.tolist(), lp_c.exp().tolist(), lp_f.exp().tolist()):
            e = table.setdefault(j, {}).setdefault(str(t), {"s": [], "p_cond": [], "p_cf": []})
            e["s"].append(sv), e["p_cond"].append(a), e["p_cf"].append(b)
        tokens = [tok.decode([int(ids[p])]) for p in ans_pos.tolist()]
        out = [{"j": j, "token": tokens[j], **{t: {k: sum(v) / len(v) for k, v in e.items()}
                                                  for t, e in table[j].items()}} for j in sorted(table)]
        results.append({"question": q, "masked_question": masked_q, "importance": dict(zip(
            [w["text"] for w in words], imp)), "answer": ds.data[index[q]][args.answer_key], "tokens": out})
        print(f"\n{q}\nMasked: {masked_q}")
        for r in out:
            print(f"{r['j']:3d} {r['token']!r:18}" + " ".join(f"{r[str(t)]['s']:7.3f}" for t in ts))
    Path(args.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
