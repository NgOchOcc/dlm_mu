"""Plot response-token attribution in the SDU precompute environment.

Run `python scripts/dlm/plot_sdu_attribution.py --help` for model and data options.
"""

import argparse
import csv
import json
import random
import re
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import fill

import torch
import torch.nn.functional as F

from sdu_precompute import get_dlm_training_profile, precompute_example
from query_importance import decoded_token_offsets, is_entity_surface


WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
STRUCTURAL_WORDS = set("""
    a an the this that these those i you he she it we they me him her us them my your his its our their
    mine yours hers ours theirs who whom whose which what where when why how
    am is are was were be been being do does did have has had can could may might must shall should will would
    and or but nor yet if then than as so because although while since not
    about above after along among around at before below between by down during for from in into of off on
    onto out over through to under until up upon via with without
    i'm you're he's she's it's we're they're isn't aren't wasn't weren't don't doesn't didn't can't couldn't
    won't wouldn't hasn't haven't hadn't i've you've we've they've i'll you'll he'll she'll we'll they'll
""".split())


def response_layout(tokenizer, token_ids):
    specials = set(tokenizer.all_special_ids)
    positions = [i for i, token_id in enumerate(token_ids) if token_id not in specials]
    ids = [token_ids[i] for i in positions]
    text = tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    return text, dict(zip(positions, decoded_token_offsets(tokenizer, ids, text)))


def auto_response_labels(question, text, offsets):
    """Conservative text-only labels for English QA, independent of attribution."""
    # shortcut: names and numbers cover only some facts, use manual labels for semantic evaluation.
    words = list(WORD.finditer(text))
    query_names = {word for word in WORD.findall(question) if is_entity_surface(word, STRUCTURAL_WORDS)}
    word_labels = []
    for i, word in enumerate(words):
        surface = word.group()
        previous_end = words[i - 1].end() if i else 0
        starts_sentence = not i or any(c in ".!?\n" for c in text[previous_end:word.start()])
        next_is_name = (
            i + 1 < len(words)
            and text[word.end():words[i + 1].start()].isspace()
            and is_entity_surface(words[i + 1].group(), STRUCTURAL_WORDS)
        )
        label = "unlabeled"
        if surface.casefold().replace("’", "'") in STRUCTURAL_WORDS:
            label = "structural"
        elif (any(c.isdigit() for c in surface) or
              (is_entity_surface(surface, STRUCTURAL_WORDS)
               and (not starts_sentence or next_is_name or surface in query_names or surface.isupper()))):
            label = "answer fact"
        word_labels.append((word.start(), word.end(), label))

    labels = {}
    for i, (start, end) in offsets.items():
        if start >= end:
            continue
        matches = {label for left, right, label in word_labels if start < right and left < end}
        if len(matches) == 1:
            labels[i] = matches.pop()
        elif not matches and not any(c.isalnum() for c in text[start:end]):
            labels[i] = "structural"
    return labels


@torch.inference_mode()
def token_curves(model, tokenizer, item, fact_ids, timesteps, trials, batch_size, seed, shift):
    device = next(model.parameters()).device
    ids = item["input_ids"].to(device)
    attention = item["attention_mask"].to(device)
    answer = ((item["labels"].to(device) != -100) & attention.bool()).nonzero().flatten()
    facts = torch.isin(ids, ids.new_tensor(fact_ids)) & attention.bool()
    eligible = ~facts[answer]
    positions = answer[eligible]
    targets = ids[positions]
    mask_id, vocab_size = tokenizer.mask_token_id, len(tokenizer)
    if not len(positions):
        return ids[answer].tolist(), eligible.tolist(), torch.empty((0, len(timesteps)))
    generator = torch.Generator(device=device).manual_seed(seed)
    prediction_positions = (positions - int(shift)).clamp_min(0)

    def target_logp(batch, rows, columns):
        logits = model(input_ids=batch, attention_mask=attention.expand_as(batch)).logits
        logits = logits[rows, prediction_positions[columns], :vocab_size].float()
        return F.log_softmax(logits, dim=-1).gather(1, targets[columns, None]).squeeze(1)

    curves = []
    for t in timesteps:
        # At t=1 the response mask is deterministic, so one forward pair suffices.
        required = 1 if t == 1 else trials
        counts = torch.zeros_like(positions)
        sums = torch.zeros_like(positions, dtype=torch.float32)
        while (counts < required).any():
            draws = torch.rand(
                (min(batch_size, required), len(answer)), device=device, generator=generator
            ) < t
            masked = draws[:, eligible]
            # Keep the first R accepted draws for each position, i.e. sample conditional on masking it.
            take = masked & (masked.cumsum(dim=0) + counts <= required)
            active = take.any(dim=1)
            if not active.any():
                continue
            noisy = ids.repeat(int(active.sum()), 1)
            noisy[:, answer] = noisy[:, answer].masked_fill(draws[active], mask_id)
            rows, columns = take[active].nonzero(as_tuple=True)
            full = target_logp(noisy, rows, columns)
            ablated = target_logp(noisy.masked_fill(facts, mask_id), rows, columns)
            sums.index_add_(0, columns, (full - ablated).clamp_min(0))
            counts += take.sum(dim=0)
        curves.append((sums / required).cpu())
        print(f"t={t:g}: {required} mask samples per position", flush=True)
    return ids[answer].tolist(), eligible.tolist(), torch.stack(curves, dim=1)


def aggregate(curves, rho):
    if not len(curves):
        return curves[:, 0], None, curves[:, 0]
    discount = rho ** torch.arange(curves.shape[1], dtype=curves.dtype)
    scores = curves @ (discount / discount.sum())
    cutoff = scores.mean()
    weights = (scores - cutoff).clamp_min(0)
    if weights.sum() > 0:
        weights /= weights.sum()
    return scores, cutoff.item(), weights


def write_labeled_response(path, title, response, rows, label_source):
    text, offsets = response
    parts = []
    cursor = 0
    for i, (start, end) in offsets.items():
        start, end = max(start, cursor), min(end, len(text))
        if start >= end:
            continue
        group, score, _, _ = rows[i]
        display_label = "factual candidate" if group == "answer fact" and label_source == "heuristic" else group
        tooltip = f"{i} · {display_label}" + (f" · S={score:.3f}" if score is not None else "")
        parts.append(escape(text[cursor:start]))
        parts.append(f'<span class="{group.replace(" ", "-")}" title="{escape(tooltip)}">'
                     f'{escape(text[start:end])}</span>')
        cursor = end
    parts.append(escape(text[cursor:]))
    legend = "Factual candidate" if label_source == "heuristic" else "Answer fact"
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Response token labels</title>'
        '<style>body{font:16px/1.6 system-ui,sans-serif;max-width:75ch;margin:2rem auto;padding:0 1rem}'
        'pre{font:inherit;white-space:pre-wrap}.answer-fact{background:#fbe1d9;color:#7b281c}'
        '.structural{background:#dceef6;color:#0d4f6c}.query-fact{background:#e9e0f7;color:#4f3576}'
        '.unlabeled{color:#454a57}</style><h1>Response labels</h1>'
        f'<pre>{escape(title)}</pre><p><span class="answer-fact">{legend}</span> · '
        '<span class="structural">Structural</span> · <span class="query-fact">Query fact (SDU)</span> · '
        f'<span class="unlabeled">Unlabeled</span></p><pre>{"".join(parts)}</pre></html>',
        encoding="utf-8",
    )


def write_report(out, title, tokens, timesteps, rows, cutoff, rho, trial_count, *,
                 response=None, label_source=""):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir()
    with (out / "scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "position", "token_id", "token", "label", "score", "cutoff", "weight",
            "uniform_score", *[f"t={t:.6g}" for t in timesteps], "label_source",
        ])
        for i, (token_id, token) in enumerate(tokens):
            group, score, weight, curve = rows[i]
            uniform = sum(curve) / len(curve) if curve else None
            cells = curve or [None] * len(timesteps)
            source = "sdu" if group == "query fact" else label_source if group != "unlabeled" else ""
            writer.writerow([i, token_id, token, group, score, cutoff, weight, uniform, *cells, source])

    if response is not None:
        write_labeled_response(out / "labeled_response.html", title, response, rows, label_source)

    ymax = max(max(row[3], default=0) for row in rows)
    cutoff_label = f"{cutoff:.3f}" if cutoff is not None else "n/a"
    colors = {"answer fact": "#a63a25", "structural": "#13658a", "unlabeled": "#454a57"}
    page_size = 20
    for start in range(0, len(tokens), page_size):
        page = rows[start:start + page_size]
        fig, axes = plt.subplots(
            (len(page) + 3) // 4, 4, figsize=(12, 2.1 * ((len(page) + 3) // 4) + 1.1),
            squeeze=False, sharex=True, sharey=True, layout="constrained",
        )
        fig.suptitle(
            f"{title}\n"
            f"SDU token attribution · R={trial_count} · ρ={rho:g} · mean cutoff={cutoff_label}",
            fontsize=12, parse_math=False,
        )
        fig.supxlabel("Mask probability t")
        fig.supylabel("Mean positive log-ratio (nats)")
        for i, ax in enumerate(axes.flat, start=start):
            if i >= start + len(page):
                ax.set_visible(False)
                continue
            group, score, weight, curve = rows[i]
            ax.set_title(f"{i}  {tokens[i][1]!r}", loc="left", fontsize=9, parse_math=False)
            if not curve:
                ax.axis("off")
                ax.text(0.05, 0.5, "Query fact · excluded by SDU", transform=ax.transAxes,
                        color="#4f3576", fontsize=8)
                continue
            color = colors[group]
            ax.plot(timesteps, curve, color=color, marker="o", markersize=2.5)
            display_label = "factual candidate" if group == "answer fact" and label_source == "heuristic" else group
            ax.text(0.03, 0.96, f"{display_label} · S={score:.3f} · w={weight:.1%}",
                    transform=ax.transAxes, va="top", color=color, fontsize=8)
            ax.set_ylim(0, ymax * 1.2 if ymax else 1)
            ax.set_xticks(sorted({timesteps[0], timesteps[len(timesteps) // 2], 1}))
            ax.tick_params(labelsize=8, labelbottom=True)
            ax.grid(axis="y", alpha=0.22)
        fig.savefig(out / f"attribution-{start // page_size + 1:02d}.png", dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot SDU attribution for QA responses")
    parser.add_argument("--model-dir", required=True, help="Frozen teacher checkpoint")
    parser.add_argument("--tokenizer-dir", help="Defaults to --model-dir")
    parser.add_argument("--model-family", required=True, choices=("dream", "llada", "llada1.5", "llada2.0"))
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--dataset-path", default="locuslab/TOFU")
    parser.add_argument("--dataset-name", default="forget10")
    parser.add_argument("--question-key", default="question", help="Question column in the dataset")
    parser.add_argument("--data-file", type=Path, help="Local QA JSON, as in sdu_precompute.py")
    parser.add_argument("--split", default="train")
    parser.add_argument("--start-index", type=int, default=0, help="First dataset row, zero-based")
    parser.add_argument("--num-samples", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--selection", choices=("hybrid", "mc"), default="hybrid")
    parser.add_argument("--k-percent-query", type=int, default=25)
    parser.add_argument("--num-mc-trials", type=int, default=32, help="Trials for query selection and per token/timestep")
    parser.add_argument("--mc-batch-size", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10, help="Number of equally spaced timesteps ending at 1")
    parser.add_argument("--rho", type=float, default=0.9, help="Per-step discount, 1 gives uniform weights")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--auto-labels", action=argparse.BooleanOptionalAction, default=False,
                        help="Label structural words and factual candidates in English responses")
    parser.add_argument("--labels-file", type=Path, help='Optional JSON, e.g. {"0": {"answer_fact": [7], "structural": [6]}}')
    parser.add_argument("--out", type=Path, required=True, help="Directory for per-sample charts and CSVs")
    args = parser.parse_args()
    if args.start_index < 0 or min(args.num_samples, args.steps, args.num_mc_trials,
                                  args.mc_batch_size, args.max_length) < 1:
        parser.error("start-index must be nonnegative; sample count, steps, trials, batch size and max length must be positive")
    if not (0 < args.rho <= 1 and 0 <= args.k_percent_query <= 100):
        parser.error("rho must be in (0, 1] and k-percent-query must be in [0, 100]")

    labels = {}
    if args.labels_file:
        labels = json.loads(args.labels_file.read_text(encoding="utf-8"))
        if not isinstance(labels, dict):
            parser.error("labels must be an object keyed by dataset row number")
        for index, groups in labels.items():
            if (not isinstance(groups, dict) or groups.keys() - {"answer_fact", "structural"}
                    or any(not isinstance(values, list) or any(type(i) is not int for i in values)
                           for values in groups.values())):
                parser.error(f"invalid labels for row {index}: expected integer lists for answer_fact and structural")

    from omegaconf import OmegaConf
    from data.qa import QADataset
    from model import get_model

    torch.manual_seed(args.seed)
    model, tokenizer = get_model(OmegaConf.create({
        "model_type": "dlm",
        "dlm_training": {"family": args.model_family},
        "model_args": {"pretrained_model_name_or_path": args.model_dir, "torch_dtype": args.dtype},
        "tokenizer_args": {"pretrained_model_name_or_path": args.tokenizer_dir or args.model_dir},
    }))
    model.eval()
    if tokenizer.mask_token_id is None:
        parser.error("the tokenizer must define a mask token")
    hf_args = {"path": args.dataset_path, "name": args.dataset_name, "split": args.split}
    if args.data_file:
        hf_args = {"path": "json", "data_files": str(args.data_file.resolve()), "split": args.split}
    dataset = QADataset(
        hf_args=hf_args, tokenizer=tokenizer, max_length=args.max_length,
        enforce_max_length=args.data_file is not None,
        question_key=args.question_key,
        template_args={"apply_chat_template": True, "system_prompt": None},
    )
    end_index = args.start_index + args.num_samples
    if end_index > len(dataset):
        parser.error(f"requested rows [{args.start_index}, {end_index}) from a dataset of {len(dataset)} rows")
    indices = range(args.start_index, end_index)
    outputs = [args.out / f"sample-{i:04d}" for i in indices]
    existing = next((path for path in outputs if path.exists()), None)
    if existing is not None:
        parser.error(f"report already exists at {existing}; choose a new --out or a different row range")

    args.out.mkdir(parents=True, exist_ok=True)
    timesteps = [k / args.steps for k in range(1, args.steps + 1)]
    shift = get_dlm_training_profile(args.model_family).right_shift_logits
    device = next(model.parameters()).device
    for index, output in zip(indices, outputs):
        item = dataset[index]
        question = dataset.data[index][args.question_key]
        if "input_ids" not in item:
            parser.error(f"row {index} must have a single answer string")
        seed = args.seed + index
        entry = precompute_example(
            model, tokenizer, tokenizer.mask_token_id, len(tokenizer), device,
            item, question, args, random.Random(seed),
        )
        words = question.split()
        ablated = ", ".join(words[i] for i in entry["query"])
        print(f"[{args.model_family} row {index}] Ablated query words: {ablated}", flush=True)
        token_ids, eligible, curves = token_curves(
            model, tokenizer, item, entry["fact_ids"], timesteps,
            args.num_mc_trials, args.mc_batch_size, seed, shift,
        )
        groups = labels.get(str(index))
        layout, label_source, token_labels = None, "", {}
        if groups is not None:
            facts, structural = set(groups.get("answer_fact", [])), set(groups.get("structural", []))
            if facts & structural or not (facts | structural) <= {i for i, keep in enumerate(eligible) if keep}:
                parser.error(f"row {index}: human labels must be disjoint and refer to SDU-eligible response positions")
            token_labels = dict.fromkeys(facts, "answer fact") | dict.fromkeys(structural, "structural")
            layout, label_source = response_layout(tokenizer, token_ids), "manual"
        elif args.auto_labels:
            layout, label_source = response_layout(tokenizer, token_ids), "heuristic"
            token_labels = auto_response_labels(question, *layout)

        scores, cutoff, weights = aggregate(curves, args.rho)
        scored = iter(zip(scores.tolist(), weights.tolist(), curves.tolist()))
        rows = []
        for i, keep in enumerate(eligible):
            group = token_labels.get(i, "unlabeled")
            rows.append((group, *next(scored)) if keep else ("query fact", None, None, []))
        tokens = [(i, tokenizer.decode([i], clean_up_tokenization_spaces=False)) for i in token_ids]
        teacher = f"{args.model_family} · {Path(args.model_dir).name}"
        title = (
            f"{fill(f'{args.dataset_name} row {index} · {question}', width=110)}\n"
            f"{fill(f'{teacher} · Ablated query words {ablated}', width=110)}"
        )
        with TemporaryDirectory(dir=args.out) as staging:
            report = Path(staging) / output.name
            write_report(report, title, tokens, timesteps, rows, cutoff, args.rho, args.num_mc_trials,
                         response=layout, label_source=label_source)
            report.rename(output)
        print(f"Wrote {len(tokens)} response positions to {output}", flush=True)


if __name__ == "__main__":
    main()
