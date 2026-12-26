"""Attribution s_t^i = max(0, log p(y_0^i|x,y_t) - log p(y_0^i|M(x;K),y_t)) on a whole TOFU split, across t.

Same state as DiffusionSDU training: K = MC top-K% query words (sdu_precompute selection, model = its own
teacher), copied subjects always hidden, every other response slot masked w.p. t, s read at masked forget
positions (answer text minus copies and stops). --cf widens the fact-ablated context: `response` also masks
response words made of K-word fragments (matched per word), `facts` also masks the answer-fact words.
At t=0 only position i (+ copies) is masked; for 0<t<1, ceil(--samples/t) draws give ~--samples scores per position.
One jsonl line per example; reruns skip done ones.
"""

import argparse
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "dlm"))

from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402
from trainer.dlm.unlearn.query_importance import build_word_groups  # noqa: E402
from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning as SU  # noqa: E402
from trainer.dlm.unlearn.selective_unlearning import content_fragments, content_group_indices, group_word_indices  # noqa: E402
from sdu_behavior import FUNC, Shim, frags, prepare  # noqa: E402
from sdu_precompute import precompute_example  # noqa: E402


class CopyShim(Shim):
    answer_copy_mask = SU.answer_copy_mask


@torch.no_grad()
def gold_logp(model, rows, attn, pos, gold, V, shift, bs):
    out = []
    for r in torch.split(rows, bs):
        logits = model(input_ids=r, attention_mask=attn.expand(len(r), -1)).logits
        out.append(F.log_softmax(logits[:, pos - shift, :V].float(), -1).gather(-1, gold.expand(len(r), -1)[..., None])[..., 0])
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--right-shift", action="store_true")
    ap.add_argument("--split", default="forget10")
    ap.add_argument("--k-percent", type=int, default=25)
    ap.add_argument("--mc-trials", type=int, default=32)
    ap.add_argument("--ts", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask-cache", default=None, help="sdu_cache json: use the training K instead of recomputing it")
    ap.add_argument("--cf", default="query", choices=["query", "response", "facts"])
    args = ap.parse_args()
    ts = [float(t) for t in args.ts.split(",")]
    shift = int(args.right_shift)

    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": args.model_dir, "torch_dtype": "bfloat16"}}))
    model.cuda().eval().requires_grad_(False)
    mask_id, V = tok.mask_token_id, len(tok)

    def teacher(**kw):
        out = model(**kw)
        if shift:
            out.logits = torch.cat([out.logits[:, :1], out.logits[:, :-1]], 1)
        return out

    tmpl = {"apply_chat_template": True, "system_prompt": None}
    ds = QADataset({"path": "locuslab/TOFU", "name": args.split, "split": "train"}, tmpl, tok, max_length=256)
    retain = QADataset({"path": "locuslab/TOFU", "name": "retain_perturbed", "split": "train"}, tmpl, tok)
    df = Counter(w for d in (ds, retain) for r in d.data for w in set(frags(r["answer"])))
    template = {w for w, c in df.items() if c >= 0.1 * (len(ds) + len(retain))} - FUNC
    shim = CopyShim(tok)
    cache = ({int(i): v["query"] for i, v in json.load(open(args.mask_cache))["entries"].items()}
             if args.mask_cache else None)
    mc_args = argparse.Namespace(num_mc_trials=args.mc_trials, entity_boost=1.6, k_percent_query=args.k_percent)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["index"] for line in out.open()} if out.exists() else set()
    for i in range(len(ds)):
        e = prepare(shim, ds, i, template)
        if e["index"] in done:
            continue
        ids, attn, block = e["ids"].cuda(), e["attn"].cuda(), e["block"].cuda()
        sel = cache[e["index"]] if cache is not None else \
            precompute_example(teacher, tok, mask_id, V, "cuda", ds[i], mc_args, random.Random(args.seed + e["index"]))["query"]
        qpos = SU.prompt_mask(shim, ids[None], block[None], attn[None])[0].nonzero()[:, 0]
        words = build_word_groups(tok, ids, qpos)
        kmask = torch.zeros_like(block)
        for w in sel:
            kmask[words[w]["positions"]] = True
        copy = shim.answer_copy_mask(ids[None], block[None], kmask[None])[0]
        forget = block & ~copy & ~e["stops"].cuda()
        fpos = forget.nonzero()[:, 0]
        cfmask = kmask.clone()
        if args.cf != "query":
            kfrags = {f for w in sel for f in content_fragments(words[w]["text"])}
            rpos = block.nonzero()[:, 0]
            surf = [tok.decode([int(ids[p])]) for p in rpos]
            for g in group_word_indices(surf):
                f = content_fragments("".join(surf[j] for j in g))
                if f and all(x in kfrags for x in f):
                    cfmask[rpos[content_group_indices(surf, g)]] = True
        if args.cf == "facts":
            cfmask[torch.tensor([p for p, g in e["group"].items() if g == "fact"], dtype=torch.long)] = True

        gen = torch.Generator().manual_seed(args.seed + e["index"])
        masks, tags = [], []
        for k, t in enumerate(ts):
            if t == 0:
                for p in fpos:
                    m = copy.clone()
                    m[p] = True
                    masks.append(m), tags.append(k)
            else:
                for _ in range(1 if t == 1 else math.ceil(args.samples / t)):
                    masks.append(((torch.rand(len(ids), generator=gen).cuda() < t) & block) | copy), tags.append(k)
        masks = torch.stack(masks)
        noised = torch.where(masks, mask_id, ids)
        cf = torch.where(cfmask, mask_id, noised)
        gold = ids[fpos][None]
        lp_c = gold_logp(model, noised, attn[None], fpos, gold, V, shift, args.bs)
        lp_f = gold_logp(model, cf, attn[None], fpos, gold, V, shift, args.bs)
        hit = masks[:, fpos].float()
        s = (lp_c - lp_f).clamp_min(0)
        tags = torch.tensor(tags, device=hit.device)
        stats = {}
        for k, t in enumerate(ts):
            r = tags == k
            n = hit[r].sum(0)
            stats[str(t)] = {"n": n.tolist(), **{k: ((v[r] * hit[r]).sum(0) / n.clamp_min(1)).tolist() for k, v in
                                                 (("s", s), ("p_cond", lp_c.exp()), ("p_cf", lp_f.exp()),
                                                  ("open", (lp_c > lp_f).float()))}}
        rec = {"index": e["index"], "question": e["question"], "qtype": e["qtype"],
               "masked_question": " ".join("[MASK]" if j in sel else w["text"] for j, w in enumerate(words)),
               "tokens": [tok.decode([int(ids[p])]) for p in fpos.tolist()],
               "group": [e["group"][p] for p in fpos.tolist()], "n_copy": int(copy.sum()), "n_cf_response": int((cfmask & block).sum()), "t": stats}
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{i + 1}/{len(ds)}] idx {e['index']} |K|={len(sel)}/{len(words)} forget={len(fpos)} copy={int(copy.sum())} "
              f"s_1={sum(stats['1.0']['s']) / max(1, len(fpos)):.2f}", flush=True)


if __name__ == "__main__":
    main()
