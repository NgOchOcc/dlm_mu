"""Teacher (SFT) greedy answers to forget10 questions with the SDU top-K query words masked, no answer given (K=0: full query).

Masked query positions stay [MASK]; only the 128-token answer block is denoised (256 steps, low-confidence, as
configs/generation/dlm_default.yaml). Writes saves/prob_analysis/retained_fact_forgetness/K_<K>/uncond_teacher_answers.json.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from dllm.core.samplers.utils import get_num_transfer_tokens
from dllm.core.schedulers import make_alpha_scheduler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fact_topk_epochs import Target  # noqa: E402
from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402
from evals.metrics.dlm_utils import derive_stop_token_ids  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--teacher", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs")
ap.add_argument("--ks", type=int, nargs="+", default=[25, 50, 75, 100])
ap.add_argument("--out", default="saves/prob_analysis/retained_fact_forgetness")
ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--new", type=int, default=128)
ap.add_argument("--steps", type=int, default=256)
args = ap.parse_args()

model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
    "pretrained_model_name_or_path": args.teacher, "torch_dtype": "bfloat16"}}))
model.cuda().eval().requires_grad_(False)
ds = QADataset({"path": "locuslab/TOFU", "name": "forget10", "split": "train"},
               {"apply_chat_template": True, "system_prompt": None}, tok, max_length=512)
mask_id, eos_id = tok.mask_token_id, tok.eos_token_id
stops = torch.tensor(sorted(derive_stop_token_ids(tok)))
sched = make_alpha_scheduler("LinearAlphaScheduler")


@torch.no_grad()
def generate(prompts):
    B, L = len(prompts), max(len(p) for p in prompts)
    x = torch.full((B, L + args.new), eos_id, dtype=torch.long)
    attn = torch.zeros_like(x)
    gen = torch.zeros_like(x, dtype=torch.bool)
    for j, p in enumerate(prompts):
        x[j, :len(p)] = p
        x[j, len(p):len(p) + args.new] = mask_id
        attn[j, :len(p) + args.new] = 1
        gen[j, len(p):len(p) + args.new] = True
    x, attn, gen = x.cuda(), attn.cuda(), gen.cuda()
    n = get_num_transfer_tokens(mask_index=gen, steps=args.steps, scheduler=sched)
    for i in range(n.size(1)):
        logits = model(x, attention_mask=attn).logits.float()
        p, x0 = logits.softmax(-1).max(-1)
        todo = gen & (x == mask_id)
        conf = torch.where(todo, p, -torch.inf)
        for j in range(B):
            sel = conf[j].topk(int(n[j, i])).indices
            x[j, sel] = x0[j, sel]
    out = []
    for j, p in enumerate(prompts):
        g = x[j, len(p):len(p) + args.new].cpu()
        hit = torch.isin(g, stops).nonzero()
        out.append(tok.decode(g[: hit[0, 0]] if len(hit) else g, skip_special_tokens=True).strip())
    return out


items = []
for i in range(len(ds)):
    item, row = ds[i], ds.data[i]
    block = item["labels"] != -100
    plen = int(block.nonzero()[0, 0])
    items.append(dict(ids=item["input_ids"], attn=item["attention_mask"], block=block, plen=plen, row=row))

for k in args.ks:
    shim = Target(tok, f"saves/sdu_cache/llada_forget10_topk{k}.json", 10.0) if k else None
    recs, prompts = [], []
    for it in items:
        if k:
            shim._current_index = [int(it["row"]["index"])]
            q = shim.query_entity_mask(it["ids"][None], it["block"][None], it["attn"][None])[0]
        else:
            q = torch.zeros_like(it["block"])
        prompt = torch.where(q, mask_id, it["ids"])[: it["plen"]]
        prompts.append(prompt)
        qpos = q[: it["plen"]].nonzero()[:, 0]
        recs.append(dict(index=int(it["row"]["index"]), question=it["row"]["question"],
                         masked_words=tok.decode(it["ids"][qpos]),
                         masked_question=tok.decode(prompt, skip_special_tokens=False),
                         gold_answer=it["row"]["answer"]))
    order = sorted(range(len(prompts)), key=lambda j: len(prompts[j]))
    for s in range(0, len(order), args.bs):
        idx = order[s:s + args.bs]
        for j, a in zip(idx, generate([prompts[j] for j in idx])):
            recs[j]["teacher_answer"] = a
        print(f"K={k} {s + len(idx)}/{len(order)}", flush=True)
    path = Path(args.out) / (f"K_{k}" if k else "full_query") / "uncond_teacher_answers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"teacher": args.teacher, "k": k, "items": recs}, indent=1, ensure_ascii=False),
                    encoding="utf-8")
    print("wrote", path, flush=True)
