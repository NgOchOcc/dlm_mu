"""Decompose the SDU target q* at the forget pairs' fact tokens into p_cond, p_cf and the entity score.

Same state as fact_topk_epochs.target (all fact tokens hidden; query mask from the cache + copied subject words
hidden for p_cf). Runs on CPU. Writes target_decomp.json next to pairs.json.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
import dllm.pipelines.llada.models.modeling_llada as llada

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fact_topk_epochs import SETS, Target, show  # noqa: E402
from sdu_behavior import prepare  # noqa: E402
from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="saves/prob_analysis/retained_fact_forgetness")
ap.add_argument("--teacher", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs")
ap.add_argument("--cache", default="saves/sdu_cache/llada_forget10_topk50.json")
ap.add_argument("--beta", type=float, default=10.0)
ap.add_argument("--query", default=None, help='JSON {index: [query word ids]} overriding the cache')
ap.add_argument("--name", default="target_decomp")
args = ap.parse_args()


class CPULLaDA(llada.LLaDAModel):  # LLaDAModelLM hardcodes init_device="cuda"
    def __init__(self, config, init_params=False):
        config.init_device = "meta"
        super().__init__(config, init_params)


llada.LLaDAModel = CPULLaDA
model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
    "pretrained_model_name_or_path": args.teacher, "torch_dtype": "bfloat16"}}))
model.eval().requires_grad_(False)
shim = Target(tok, args.cache, args.beta)
if args.query:
    shim._sdu_cache = {int(k): set(v) for k, v in json.loads(args.query).items()}
ds = QADataset({"path": "locuslab/TOFU", "name": SETS["forget"], "split": "train"},
               {"apply_chat_template": True, "system_prompt": None}, tok, max_length=512)
row_of = {int(r["index"]): i for i, r in enumerate(ds.data)}
V, mask_id = len(tok), tok.mask_token_id

out = []
for p in json.loads((Path(args.dir) / "pairs.json").read_text())["pairs"]:
    if p["set"] != "forget" or p["index"] not in shim._sdu_cache:
        continue
    ex = prepare(shim, ds, row_of[p["index"]], set())
    pos = torch.tensor(p["pos"])
    ids, attn, block = ex["ids"][None], ex["attn"][None], ex["block"][None]
    shim._current_index = [p["index"]]
    query = shim.query_fact_mask(ids, block, attn)
    copied = shim.response_query_fact_mask(ids, block, query)[0]
    hide = torch.zeros_like(copied)
    hide[pos] = True
    noised = torch.where(hide, mask_id, ids[0])
    cf = torch.where(query[0] | copied, mask_id, noised)
    with torch.no_grad():
        lp_cond, lp_cf = [F.log_softmax(model(input_ids=x[None], attention_mask=attn).logits[0, pos, :V].float(), -1)
                          for x in (noised, cf)]
    score = (lp_cond - lp_cf).clamp_min(0)
    log_q = F.log_softmax(lp_cf - args.beta * score, -1)
    q, pc, pf = log_q.exp(), lp_cond.exp(), lp_cf.exp()
    gold = torch.tensor(p["gold"])
    # p_cf with the gold token deleted and renormalized
    pf_nogold = pf.scatter(-1, gold[:, None], 0.0)
    pf_nogold = pf_nogold / pf_nogold.sum(-1, keepdim=True)
    toks = []
    for i, g in enumerate(p["gold"]):
        top = q[i].topk(5).indices.tolist()
        toks.append(dict(
            gold=p["gold_str"][i], p_cond=pc[i, g].item(), p_cf=pf[i, g].item(), score=score[i, g].item(), q=q[i, g].item(),
            n_penalized=int((score[i] > 0.1).sum()), pcf_mass_penalized=pf[i][score[i] > 0.1].sum().item(),
            pcond_mass_unpenalized=pc[i][score[i] <= 0.1].sum().item(),
            tv_q_vs_pcf_nogold=0.5 * (q[i] - pf_nogold[i]).abs().sum().item(),
            top_q=[dict(tok=show(tok, t), q=q[i, t].item(), p_cond=pc[i, t].item(), p_cf=pf[i, t].item(),
                        score=score[i, t].item()) for t in top],
            top_cf=[(show(tok, t), pf[i, t].item()) for t in pf[i].topk(5).indices.tolist()]))
    out.append(dict(index=p["index"], question=p["question"], answer=p["answer"],
                    query_masked=tok.decode(ids[0][query[0]]), copied_hidden=tok.decode(ids[0][copied]), tokens=toks))
    (Path(args.dir) / f"{args.name}.json").write_text(json.dumps(out, indent=1))
    print(p["index"], flush=True)
