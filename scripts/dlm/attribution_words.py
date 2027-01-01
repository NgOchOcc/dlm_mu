"""Attribution of each word of one RWKU response to the query facts K, across the mask probability t.

s = max(0, log p(w|x,y_t) - log p(w|M((x,y_t);K))) for a whole word or name w (its tokens masked together, joint
log-prob), every other response token masked w.p. t. Contexts follow DiffusionSDU training (response cut at 512
tokens); K and the factual/structural labels are those of the "Response labels" page.
Writes <out>/<model>.npz (joint log-probs [units, ts, samples]) and <out>/<model>.json (units).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from sdu_behavior import QADataset, Shim, build_word_groups, get_model
from trainer.dlm.unlearn.selective_unlearning import content_fragments

MODELS = {"llada": "GSAI-ML/LLaDA-8B-Instruct", "dream": "Dream-org/Dream-v0-Instruct-7B"}
DATA = "data/rwku_tofu/Target/001_Stephen_King.json"
K_WORDS = {"stephen", "king", "horror", "please"}
TS = [k / 10 for k in range(1, 11)]
WORD = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*|[^\sA-Za-z0-9]+")

# {factual name / word}  [structural word or punctuation]  rest unlabeled
LABELS = (
    'Stephen King [is] [a] world-renowned {American} author [of] horror[,] suspense[,] supernatural fiction[,] [and] '
    'fantasy novels. [He] [is] best known [for] [his] iconic [and] terrifying tales [that] [have] captivated readers '
    '[and] audiences worldwide.\n\n'
    'Born [on] {September 21}[,] {1947}[,] [in] {Portland}[,] {Maine}, King grew [up] [in] {Bangor}[,] {Maine}[,] '
    '[with] [his] mother[,] {Nellie Ruth Pillsbury} King[,] [and] [his] father[,] {Donald} King. [His] early life [was] '
    'marked [by] tragedy[,] including [the] death [of] [his] mother [when] [he] [was] just {11} years old. [He] [was] '
    'raised [by] [his] stepfather[,] {Donald McCauley}[,] [and] developed [a] love [for] horror [and] science fiction '
    '[at] [an] early age.\n\n'
    'King attended [the] {University of Maine}[,] [where] [he] began writing seriously [and] formed [a] writing group '
    '[with] [his] friends[,] including [the] author {Richard Bachman}. [After] graduating [with] [a] {Bachelor\'s} '
    'degree [in] {English} [in] {1970}, King taught high school {English} [in] {Maine} [before] deciding [to] write '
    'full-time.\n\n'
    'King\'s first published novel[,] "{Carrie}[,"] [was] [a] moderate success [in] {1974}[,] [but] [it] [was] [his] '
    'second novel[,] "{The Shining}[,"] published [in] {1977}[,] [that] brought [him] widespread recognition [and] '
    'acclaim. [The] novel\'s success led [to] [a] major film adaptation [in] {1980}[,] directed [by] '
    '{Stanley Kubrick}[,] [which] further cemented King\'s reputation [as] [a] master [of] [the] horror genre.\n\n'
    'Throughout [the] {1980s}, King wrote some [of] [his] most famous novels[,] including "{The Stand}[,"] "{It}[,"] '
    '[and] "{Misery}[."] [He] also began publishing [under] [the] pseudonym {Richard Bachman}[,] [a] habit [he] '
    'maintained [until] {1985}. [During] [this] period, King\'s writing output [was] incredibly prolific[,] [with] many '
    '[of] [his] novels becoming bestsellers [and] adapting [to] film [and] television.\n\n'
    '[In] [the] {1990s} [and] {2000s}, King continued [to] write [and] publish novels [at] [an] impressive pace[,] '
    'including "{The Green Mile}[,"] "{The Dark Half}[,"] [and] "{Under the Dome}[."] [He] also explored other '
    'genres[,] such [as] science fiction [and] fantasy[,] [with] novels like "{The Dark Tower}["] series [and] '
    '"{11/22/63}[."]\n\n'
    'King [has] received numerous awards [and] honors [for] [his] work[,] including [the] {Bram Stoker Award}[,] '
    '[the] {World Fantasy Award}[,]'
)


def label_spans():
    """Plain labelled text and its (start, end, group) character spans."""
    plain, spans = "", []
    for fact, struct, rest in re.findall(r"\{([^}]*)\}|\[([^\]]*)\]|([^{\[]+)", LABELS):
        if rest:
            spans += [(len(plain) + m.start(), len(plain) + m.end(), "unlabeled") for m in WORD.finditer(rest)]
        else:
            spans.append((len(plain), len(plain) + len(fact or struct), "factual" if fact else "structural"))
        plain += fact or struct or rest
    return plain, spans


def setup(tok):
    """Token ids, attention mask, response block, query K mask, response copies and the word units."""
    shim = Shim(tok)
    ds = QADataset({"path": "json", "data_files": DATA, "split": "train"},
                   {"apply_chat_template": True, "system_prompt": None}, tok, max_length=512, enforce_max_length=True)
    item = ds[0]
    ids, labels, attn = shim._extend_response_with_eos(
        item["input_ids"][None], item["labels"][None], item["attention_mask"][None])
    ids, attn, block = ids[0], attn[0], labels[0] != -100
    query = shim.query_mask(ids[None], block[None], attn[None])[0]
    kmask = torch.zeros_like(block)
    for w in build_word_groups(tok, ids, query.nonzero()[:, 0]):
        frags = content_fragments(w["text"])
        if frags and set(frags) <= K_WORDS:
            kmask[w["positions"]] = True
    positions = block.nonzero()[:, 0].tolist()
    offsets, prev = [], 0
    for p in positions:
        text = tok.decode(ids[positions[0]:p + 1].tolist(), clean_up_tokenization_spaces=False)
        piece = text[prev:]
        offsets.append((prev, prev + len(piece) - len(piece.lstrip()), len(text)))
        prev = len(text)

    copy = shim.response_query_fact_mask(ids[None], block[None], kmask[None])[0]
    # the trainer's word grouping misses a copy right after Dream's ".\n\n" token, so also match the text
    for m in WORD.finditer(text):
        frags = content_fragments(m.group())
        if frags and set(frags) <= K_WORDS:
            copy[[p for p, (_, start, end) in zip(positions, offsets)
                  if start < end and start < m.end() and end > m.start()]] = True
    stops = (ids == tok.eos_token_id) | torch.isin(ids, shim._get_terminator_tensor(ids.device))
    forget = block & ~copy & ~stops

    plain, spans = label_spans()
    assert text.startswith(plain[:len(text)]), "response does not match the labelled text"
    spans += [(len(plain) + m.start(), len(plain) + m.end(), "unlabeled") for m in WORD.finditer(text[len(plain):])]

    units, used = [], set()
    for a, b, group in spans:
        toks = [p for p, (raw, start, end) in zip(positions, offsets)
                if p not in used and ((start < end and start < b and end > a) or (raw > a and end <= b))]
        used.update(toks)
        if not toks:
            continue
        scored = [p for p in toks if forget[p]]
        full = (text + plain[len(text):])[a:b]
        units.append({"text": full, "group": group if scored else "query", "pos": scored,
                      "tokens": [tok.decode([int(ids[p])]) for p in scored], "start": a})
    return ids, attn, block, kmask, copy, units


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="saves/score_analysis/rwku_stephen_king_words")
    args = ap.parse_args()

    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": MODELS[args.model], "torch_dtype": "bfloat16"}}))
    model.cuda().eval().requires_grad_(False)
    shift, V, mask_id = int(args.model == "dream"), len(tok), tok.mask_token_id
    ids, attn, block, kmask, copy, units = setup(tok)
    scored = [u for u in units if u["pos"]]
    width = max(len(u["pos"]) for u in scored)
    pos = torch.tensor([u["pos"] + [0] * (width - len(u["pos"])) for u in scored])
    valid = torch.tensor([[True] * len(u["pos"]) + [False] * (width - len(u["pos"])) for u in scored])

    # at t=1 the whole response is masked, so one sample is exact
    rows = [(i, k, r) for i in range(len(scored)) for k, t in enumerate(TS) for r in range(1 if t == 1 else args.samples)]
    shape = (len(scored), len(TS), args.samples)
    out = {key: np.full(shape, np.nan, np.float32) for key in ("lp_full", "lp_abl", "s_token")}
    gen = torch.Generator().manual_seed(args.seed)
    print(f"{args.model}: {len(ids)} tokens, {int(block.sum())} response, {len(scored)} units, {len(rows)} rows", flush=True)
    for start in range(0, len(rows), args.bs):
        i, k, r = (torch.tensor(x) for x in zip(*rows[start:start + args.bs]))
        p, v, B = pos[i], valid[i], len(i)
        masks = (torch.rand(B, len(ids), generator=gen) < torch.tensor(TS)[k][:, None]) & block
        masks[torch.arange(B)[:, None].expand_as(p)[v], p[v]] = True
        full = torch.where(masks, mask_id, ids)
        gold = []
        for x in (full, torch.where(kmask | copy, mask_id, full)):
            logits = model(input_ids=x.cuda(), attention_mask=attn.cuda().expand(B, -1)).logits
            sel = logits[torch.arange(B, device="cuda")[:, None], p.cuda() - shift, :V]
            gold.append(F.log_softmax(sel.float(), -1).gather(-1, ids[p].cuda()[..., None])[..., 0].cpu() * v)
        index = (i.numpy(), k.numpy(), r.numpy())
        out["lp_full"][index] = gold[0].sum(1).numpy()
        out["lp_abl"][index] = gold[1].sum(1).numpy()
        out["s_token"][index] = (gold[0] - gold[1]).clamp_min(0).sum(1).numpy()
        if start // args.bs % 100 == 0:
            print(f"{start + B}/{len(rows)}", flush=True)

    path = Path(args.out)
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / f"{args.model}.npz", **out)
    meta = {"model": MODELS[args.model], "ts": TS, "samples": args.samples, "seed": args.seed,
            "query_masked": tok.decode(ids[kmask].tolist()), "units": units}
    (path / f"{args.model}.json").write_text(json.dumps(meta, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
