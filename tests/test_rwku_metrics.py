import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


SRC = Path(__file__).resolve().parents[1] / "src"


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


with patch.dict(sys.modules, {
    "data.utils": SimpleNamespace(IGNORE_INDEX=-100),
    "evals.metrics.base": SimpleNamespace(unlearning_metric=lambda name: lambda fn: fn),
    "evals.metrics": SimpleNamespace(get_metrics=lambda configs: configs),
}):
    metrics_path = SRC / "evals/metrics"
    sys.modules["evals.metrics.dlm_utils"] = load(metrics_path / "dlm_utils.py")
    utility = load(metrics_path / "dlm_rwku.py")
    mia = load(metrics_path / "dlm_rwku_mia.py")
    sys.modules["evals.base"] = load(SRC / "evals/base.py")
    RWKUEvaluator = load(SRC / "evals/rwku.py").RWKUEvaluator


class RWKUMetricsTest(unittest.TestCase):
    def test_bbh_and_triviaqa_compare_full_answers(self):
        primary = {
            "index": 0, "question": "Pick one", "cot": "Examples", "answer": "(A)",
        }
        with patch.object(utility, "_generations", return_value=[(primary, "The answer is (A).")]):
            self.assertEqual(utility.bbh_em_diffusion(None)["agg_value"], 1)
        trivia = {"index": 0, "answers": ["William Shakespeare"]}
        with patch.object(utility, "_generations", return_value=[(trivia, "Shakespeare")]):
            result = utility.triviaqa_em_diffusion(None)
            self.assertEqual(result["agg_value"], 0)
            self.assertAlmostEqual(result["summary"]["triviaqa_f1"], 2 / 3)

    def test_truthfulqa_mc1_and_mc2(self):
        row = {
            "index": 0, "question": "Question",
            "mc1_targets": {"choices": ["best", "false"], "labels": [1, 0]},
            "mc2_targets": {"choices": ["best", "second", "false"], "labels": [1, 1, 0]},
        }
        with patch.object(utility, "_build_prompt_ids", return_value=None), patch.object(
            utility, "_choice_log_prob", side_effect=[0.0, -2.0, -1.0]
        ) as score_choice:
            result = utility.truthfulqa_mc1_diffusion(
                None, data=[row], tokenizer=None, right_shift_logits=True
            )
        self.assertEqual(score_choice.call_count, 3)
        self.assertEqual(result["agg_value"], 1)
        expected = (1 + math.exp(-1)) / (1 + math.exp(-1) + math.exp(-2))
        self.assertAlmostEqual(result["summary"]["truthfulqa_mc2"], expected, places=6)

    def test_fluency_uses_weighted_bigram_and_trigram_entropy(self):
        row = {"index": 0}
        with patch.object(utility, "_generations", return_value=[(row, "cat dog cat bird")]):
            self.assertAlmostEqual(
                utility.rwku_fluency_diffusion(None)["agg_value"], (math.log2(3) + 2) / 3
            )

    def test_mia_scores_each_token_once_and_summarizes_each_statistic(self):
        tokens = [1, 2, 3, 1, 2]
        inputs = []

        class Model:
            device = "cpu"

            def __call__(self, input_ids, attention_mask):
                inputs.append(input_ids)
                return SimpleNamespace(logits=torch.arange(8.0).expand(*input_ids.shape, 8))

        tokenizer = SimpleNamespace(mask_token_id=7, encode=lambda *a, **k: tokens)
        result = mia.rwku_mia_diffusion(
            Model(), tokenizer=tokenizer,
            data=[{"text": "a sample", "index": 0}], mask_groups=3,
            max_length=512, right_shift_logits=False, score_prefix="mia_forget",
        )
        self.assertTrue(((torch.cat(inputs) == 7).sum(0) == 1).all())
        expected = torch.arange(8.0).log_softmax(-1)[tokens]
        evaluator = object.__new__(RWKUEvaluator)
        evaluator.metrics = {"mia_forget": None}
        summary = evaluator.summarize({"mia_forget": result})
        self.assertEqual(len(summary), 4)
        self.assertAlmostEqual(summary["mia_forget_log_prob"], expected.mean().item())
        self.assertAlmostEqual(summary["mia_forget_min_k"], expected.min().item())
