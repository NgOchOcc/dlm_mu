"""CPU checks for diffusion unlearning. Run with python tests/test_sdu.py."""

import importlib.util
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
MODULES = ROOT / "src/trainer/dlm/unlearn"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Isolate the actual SDU methods and shared KL/reduction code from the
# distributed trainer, dataset downloads and model registration.
with patch.dict(
    sys.modules,
    {
        "trainer.dlm.base": SimpleNamespace(DiffusionFinetuneTrainer=type("Finetune", (), {})),
        "trainer.unlearn.base": SimpleNamespace(UnlearnTrainer=type("Unlearn", (), {})),
    },
):
    prefix = "trainer.dlm.unlearn."
    load(prefix + "base", MODULES / "base.py")
    load(prefix + "gd", MODULES / "gd.py")
    mdu = load(prefix + "mdu", MODULES / "mdu.py")
    mc = load(prefix + "query_importance", MODULES / "query_importance.py")
    load(prefix + "selective_unlearning", MODULES / "selective_unlearning.py")
    sdu = load(prefix + "sdu", MODULES / "sdu.py")
    with patch.object(sys, "path", sys.path.copy()):
        precompute = load("sdu_precompute", ROOT / "scripts/dlm/sdu_precompute.py")
        attribution = load("plot_sdu_attribution", ROOT / "scripts/dlm/plot_sdu_attribution.py")


class TinyModel(torch.nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(weight))
        self.seen = []

    def forward(self, input_ids, attention_mask):
        self.seen.append(input_ids.clone())
        # Position- and context-dependent predictions, including at masked sites.
        x = (input_ids * attention_mask).sum(1, keepdim=True) + torch.arange(input_ids.size(1))
        return SimpleNamespace(logits=x[..., None] * self.weight * torch.arange(8))


class AttributionTest(unittest.TestCase):
    def test_response_labels_follow_subwords_and_leave_unknown_content_unlabeled(self):
        pieces = ["Mi", "ra", " is", " in", " Os", "lo", ".", " She", " was", " born",
                  " in", " Sep", "tember", " 19", "47", "."]
        text = "".join(pieces)
        offsets = {}
        start = 0
        for i, piece in enumerate(pieces):
            offsets[i] = start, start + len(piece)
            start += len(piece)
        labels = attribution.auto_response_labels("Where was Mira born?", text, offsets)
        self.assertEqual([labels[i] for i in range(len(pieces))], [
            "answer fact", "answer fact", "structural", "structural", "answer fact", "answer fact",
            "structural", "structural", "structural", "unlabeled", "structural", "answer fact",
            "answer fact", "answer fact", "answer fact", "structural",
        ])

    def test_conditional_samples_and_cutoff(self):
        class Tokenizer:
            mask_token_id = 0

            def __len__(self):
                return 8

        ids = torch.tensor([2, 1, 7, 2, 7])
        item = dict(input_ids=ids, labels=ids.masked_fill(torch.arange(5) < 2, -100),
                    attention_mask=torch.ones_like(ids))
        teacher = TinyModel(0.1)
        batches = [
            torch.tensor([[0.1, 0.8, 0.2], [0.7, 0.1, 0.1]]),
            torch.tensor([[0.2, 0.1, 0.8], [0.7, 0.7, 0.1]]),
            torch.zeros((1, 3)),
        ]
        with patch("torch.rand", side_effect=batches):
            token_ids, eligible, curves = attribution.token_curves(
                teacher, Tokenizer(), item, [2], [0.5, 1], 2, 2, 0, True,
            )
        self.assertEqual(token_ids, [7, 2, 7])
        self.assertEqual(eligible, [True, False, True])
        self.assertEqual([pair.tolist() for pair in teacher.seen], [
            [[2, 1, 0, 2, 0], [2, 1, 7, 0, 0]], [[0, 1, 0, 0, 0], [0, 1, 7, 0, 0]],
            [[2, 1, 0, 0, 7]], [[0, 1, 0, 0, 7]],
            [[2, 1, 0, 0, 0]], [[0, 1, 0, 0, 0]],
        ])

        def gain(full, ablated, column):
            totals = torch.tensor([full, ablated]) + column
            logp = (0.1 * totals[:, None] * torch.arange(8)).log_softmax(1)[:, 7]
            return (logp[0] - logp[1]).clamp_min(0)

        expected = torch.stack([
            (gain(5, 1, 1) + gain(10, 8, 1)) / 2, gain(3, 1, 1),
            (gain(5, 1, 3) + gain(10, 8, 3)) / 2, gain(3, 1, 3),
        ]).reshape(2, 2)
        torch.testing.assert_close(curves, expected)
        scores, cutoff, weights = attribution.aggregate(curves, 0.5)
        torch.testing.assert_close(scores, curves @ torch.tensor([2 / 3, 1 / 3]))
        self.assertAlmostEqual(cutoff, scores.mean().item())
        torch.testing.assert_close(weights, torch.tensor([1.0, 0.0]))
        torch.testing.assert_close(attribution.aggregate(torch.zeros_like(curves), 1)[2], torch.zeros(2))
        self.assertIsNone(attribution.aggregate(curves[:0], 1)[1])


class MDUTest(unittest.TestCase):
    def test_forget_only_and_retain_batches(self):
        trainer = object.__new__(mdu.DiffusionMDU)
        trainer.tau, trainer.eta, trainer.kl_direction = 0.5, 0.0, "forward"
        trainer.alpha, trainer.gamma, trainer.vocab_size = 0.25, 1.0, 8
        trainer.processing_class = SimpleNamespace(mask_token_id=0)
        trainer._postprocess_outputs = lambda outputs: outputs
        trainer._normalize_token_nll = lambda values, mask, _: values.sum() / mask.sum()
        ids = torch.tensor([[1, 2]])
        valid = torch.ones_like(ids)
        answer = ids == 2
        trainer.ref_model = TinyModel(0.1)
        model = TinyModel(0.2)
        outputs = model(ids, valid)
        trainer._sample_and_denoise = lambda *args: {
            "input_ids": ids, "noised_input_ids": ids, "attention_mask": valid,
            "maskable_mask": answer, "masked_mask": answer, "loss_weights": valid,
            "logits": outputs.logits, "outputs": outputs,
        }
        forget = {"input_ids": ids, "labels": ids.masked_fill(~answer, -100)}
        with patch.object(trainer, "retain_nll", return_value=2.0) as retain_nll:
            forget_only = trainer.compute_loss(model, {"forget": forget})
            retain_nll.assert_not_called()
            combined = trainer.compute_loss(model, {"forget": forget, "retain": forget})
            retain_nll.assert_called_once_with(model, forget)
        torch.testing.assert_close(combined, forget_only + 0.5)
        combined.backward()
        self.assertTrue(torch.isfinite(model.weight.grad))


class SDUTest(unittest.TestCase):
    def setUp(self):
        ids = torch.tensor([[2, 3, 2, 2, 4, 5, 7], [1, 2, 3, 4, 3, 7, 7]])
        valid = ids != 7
        answer = valid & (torch.arange(7) >= 3)
        self.batch = dict(
            input_ids=ids,
            attention_mask=valid,
            labels=ids.masked_fill(~answer, -100),
            index=torch.tensor([5, 8]),
        )
        trainer = self.trainer = object.__new__(sdu.DiffusionSDU)
        trainer._sdu_cache = {
            index: {"fact_ids": [fact], "pair": mc.pair_signature(row[v], a[v])}
            for index, fact, row, v, a in zip([5, 8], [2, 3], ids, valid, answer)
        }
        trainer.mask_id = 0
        trainer.processing_class = SimpleNamespace(padding_side="right")
        trainer.vocab_size = 8
        trainer.beta, trainer.beta_power, trainer.beta_t_min = 1.0, 3.0, 0.1
        trainer.preservation_weight, trainer.query_fact_weight = 0.2, 1.0
        trainer.ref_model = TinyModel(0.015)
        trainer._preprocess_inputs = lambda inputs: inputs
        trainer._postprocess_outputs = lambda outputs: outputs
        trainer._sample_timesteps = lambda n, device: torch.tensor([0.5, 0.05])
        self.student = TinyModel(0.02)

    def test_shared_noise_and_repeated_ids(self):
        draws = torch.tensor(
            [[0.0, 0.0, 0.0, 0.9, 0.1, 0.2, 0.0], [0.0, 0.0, 0.0, 0.06, 0.01, 0.0, 0.0]]
        )
        with patch("torch.rand", return_value=draws):
            state = self.trainer.sample_selective_state(self.batch)
        self.assertEqual(
            state["noised_input_ids"].tolist(), [[2, 3, 2, 2, 0, 0, 7], [1, 2, 3, 4, 0, 7, 7]]
        )
        self.assertEqual(
            state["counterfactual"].tolist(), [[0, 3, 0, 0, 0, 0, 7], [1, 2, 0, 4, 0, 7, 7]]
        )
        self.assertEqual(state["query_fact_mask"].nonzero().tolist(), [[1, 4]])
        self.assertEqual(state["forget_mask"].nonzero().tolist(), [[0, 4], [0, 5]])

    def test_objective_and_gradient_against_scalar_formula(self):
        with patch("torch.rand", return_value=torch.zeros(2, 7)):
            loss = self.trainer.compute_loss(self.student, {"forget": self.batch})
        teacher = self.trainer.ref_model
        self.assertEqual(len(teacher.seen), 2)
        for a, b in zip(teacher.seen, self.student.seen):
            torch.testing.assert_close(a, b)

        # Independently enumerate each nonempty loss domain.
        def logp(context_sum, pos, w):
            return ((context_sum + pos) * w * torch.arange(8, dtype=torch.float64)).log_softmax(0)

        def kl(target, prediction):
            return (target.exp() * (target - prediction)).sum()

        w = torch.tensor(0.02, dtype=torch.float64, requires_grad=True)
        expected = 0.0
        for full, cf, beta, forget, query in [(7, 3, 8, [4, 5], 3), (6, 3, 1000, [3], 4)]:
            expected += kl(logp(full, query, 0.015), logp(full, query, w)) / 2
            for pos in forget:
                a, b = logp(full, pos, 0.015), logp(cf, pos, 0.015)
                q = (b - beta * (a - b).relu()).log_softmax(0)
                expected += (kl(q, logp(full, pos, w)) + 0.2 * kl(b, logp(cf, pos, w))) / (
                    2 * len(forget)
                )
        loss.backward()
        expected.backward()
        self.assertAlmostEqual(loss.item(), expected.item(), places=5)
        self.assertAlmostEqual(self.student.weight.grad.item(), w.grad.item(), places=4)
        self.assertIsNone(teacher.weight.grad)

    def test_empty_loss_is_differentiable(self):
        with patch("torch.rand", return_value=torch.ones(2, 7)):
            loss = self.trainer.compute_loss(self.student, {"forget": self.batch})
        loss.backward()
        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(self.student.weight.grad.item(), 0.0)

    def test_precompute_to_student_update(self):
        tok = SimpleNamespace(decode=lambda ids, **kw: "".join({2: " Ada", 3: " was"}[i] for i in ids))
        args = SimpleNamespace(
            model_family="llada", selection="hybrid", k_percent_query=25, num_mc_trials=32, mc_batch_size=3
        )
        item = {key: value[0, :6] for key, value in self.batch.items() if key != "index"}
        teacher = self.trainer.ref_model
        entry = precompute.precompute_example(
            teacher, tok, 0, 8, "cpu", item, "Ada was Ada", args, random.Random(0)
        )
        self.assertEqual(len(entry["query"]), 1)
        self.assertEqual(entry["fact_ids"], [int(item["input_ids"][entry["query"][0]])])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mc.json"
            meta = dict(version=mc.CACHE_VERSION, model_family="llada", model_dir="teacher", selection="hybrid")
            path.write_text(json.dumps(dict(meta=meta, entries={"5": entry})))
            with self.assertRaisesRegex(ValueError, "different teacher"):
                sdu._load_cache(path, "other", "llada")
            self.trainer._sdu_cache = sdu._load_cache(path, "teacher", "llada")
        self.student.load_state_dict(teacher.state_dict())
        batch = {key: value[:1] for key, value in self.batch.items()}
        self.trainer._sample_timesteps = lambda n, device: torch.ones(n)
        loss = self.trainer.compute_loss(self.student, {"forget": batch})
        loss.backward()
        with torch.no_grad():
            self.student.weight.sub_(0.001 * self.student.weight.grad)
        self.assertTrue(torch.isfinite(loss))
        self.assertNotEqual(self.student.weight.item(), teacher.weight.item())
        self.assertIsNone(teacher.weight.grad)

    def test_cache_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cache.json"
            path.write_text(json.dumps({"entries": {}}))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                sdu._load_cache(path, "teacher", "dream")
        self.batch["input_ids"][0, 1] = 6
        with self.assertRaisesRegex(ValueError, "mismatch"):
            self.trainer.sample_selective_state(self.batch)

    def test_hybrid_entity_bonus_and_name_completion(self):
        words = [{"text": w} for w in "describe Ada Byron Lovelace please".split()]
        scores = [1., 0., .6, .1, .2]
        self.assertEqual(mc.select_query_words(scores, words, 20, "mc"), {0})
        self.assertEqual(mc.select_query_words(scores, words, 20), {1, 2, 3})
        self.assertEqual(mc.select_query_words([1., 0., .1, .1, .2], words, 20), {0})

    def test_hybrid_numeric_bonus_stopwords_and_fallback(self):
        words = [{"text": w} for w in "What happened in 1998?".split()]
        self.assertEqual(mc.select_query_words([1., .8, 0., .4], words, 25), {3})
        self.assertEqual(mc.select_query_words([1., .8, 0., .1], words, 25), {1})
        self.assertEqual(mc.select_query_words([.2, .8], [words[0], words[2]], 25), {1})

    def test_cache_modes_are_distinct(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mc.json"
            meta = dict(version=mc.CACHE_VERSION, model_family="dream", model_dir="teacher")
            path.write_text(json.dumps(dict(meta=meta, entries={})))
            self.assertEqual(sdu._load_cache(path, "teacher", "dream", "mc"), {})
            with self.assertRaisesRegex(ValueError, "selection mode"):
                sdu._load_cache(path, "teacher", "dream")
            meta["selection"] = "hybrid"
            path.write_text(json.dumps(dict(meta=meta, entries={})))
            with self.assertRaisesRegex(ValueError, "selection mode"):
                sdu._load_cache(path, "teacher", "dream", "mc")

    def test_word_boundaries_and_raw_topk(self):
        parts = ["<user>\n", "A", "na", "?", " is", " user", "\n<assistant>"]
        tok = SimpleNamespace(decode=lambda ids, **kw: "".join(parts[i] for i in ids))
        words = mc.build_word_groups(tok, range(7), range(7), "Ana? is user")
        self.assertEqual([w["positions"] for w in words], [[1, 2, 3], [4], [5]])
        self.assertEqual(mc.topk_word_indices([0, 3, 1], 25), {1})
        self.assertEqual(mc.topk_word_indices([0, 3, 1], 0), {1})
        self.assertEqual(mc.topk_word_indices([0, 3, 1], 100), {0, 1, 2})

    def test_role_name_as_question(self):
        parts = ["<user>", "assistant", "<assistant>"]
        tok = SimpleNamespace(
            decode=lambda ids, **kw: "".join(parts[i] for i in ids),
            apply_chat_template=lambda chat, **kw: "<user>" + chat[0]["content"] + "<assistant>",
        )
        words = mc.build_word_groups(tok, range(3), range(3), "assistant")
        self.assertEqual(words[0]["positions"], [1])

    def test_monte_carlo_and_shift(self):
        ids = torch.tensor([2, 2, 3, 4])
        for shift in (False, True):
            model = TinyModel(0.03)
            args = (
                model,
                8,
                0,
                ids,
                torch.ones_like(ids),
                torch.tensor([2, 3]),
                ids[2:],
                [{"positions": [0]}],
            )
            result = mc.mc_query_leak_importance(*args, 32, random.Random(42), shift)
            rows = torch.cat(model.seen).tolist()
            self.assertEqual(set(map(tuple, rows)), {(2, 2, 0, 0), (0, 0, 0, 0)})

            def score(total):
                return (
                    sum(
                        ((total + pos - int(shift)) * 0.03 * torch.arange(8))
                        .log_softmax(0)[ids[pos]]
                        .item()
                        for pos in (2, 3)
                    )
                    / 2
                )

            self.assertAlmostEqual(result[0], score(4) - score(0), places=6)
            self.assertEqual(mc.mc_query_leak_importance(*args, 1, random.Random(1)), [0.0])


if __name__ == "__main__":
    unittest.main()
