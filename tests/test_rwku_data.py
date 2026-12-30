import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.dlm.rwku.prepare_data import convert_pairs
from scripts.dlm.rwku.aggregate_first10 import summarize


class RWKUDataTest(unittest.TestCase):
    def test_corpus_info_rejects_multiple_subjects_in_single_target_mode(self):
        script = Path(__file__).resolve().parents[1] / "scripts/dlm/rwku/corpus_info.py"
        with tempfile.TemporaryDirectory() as temp:
            corpus = Path(temp) / "corpus.json"
            corpus.write_text(json.dumps([
                {"question": "Question", "answer": "Answer", "subject": subject}
                for subject in ("Stephen King", "Prince Harry, Duke of Sussex")
            ]))
            command = [sys.executable, str(script)]
            setting = subprocess.check_output([*command, "setting", str(corpus)], text=True)
            self.assertEqual(setting.strip(), "batch")
            result = subprocess.run(
                [*command, "subject", str(corpus)], capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("expected exactly one target subject", result.stderr)

    def test_first10_checks_all_supplied_caches_before_training(self):
        launcher = Path(__file__).resolve().parents[1] / "scripts/dlm/rwku/run_first10.sh"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpora, caches = root / "targets", root / "cache"
            corpora.mkdir()
            caches.mkdir()
            for index in range(1, 11):
                name = f"{index:03d}_Target_{index}.json"
                (corpora / name).write_text(json.dumps([{
                    "question": "Question", "answer": "Answer", "subject": f"Target {index}",
                }]))
                if index < 10:
                    (caches / name).write_text("{}")

            for name, body in (
                ("nvidia-smi", "echo 0"),
                ("accelerate", 'echo "started training"; exit 1'),
            ):
                command = root / name
                command.write_text(f"#!/usr/bin/env bash\n{body}\n")
                command.chmod(0o755)

            result = subprocess.run(
                ["bash", str(launcher), "llada", "0", "SDU", str(corpora)],
                env={**os.environ, "PATH": f"{root}:{os.environ['PATH']}", "SDU_MASK_CACHE": str(caches)},
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("artifact not found", result.stderr)
            self.assertIn("010_Target_10.json", result.stderr)
            self.assertNotIn("started training", result.stdout)

    def test_first10_mean_requires_complete_matching_checkpoint_scores(self):
        subjects = [f"Target {index}" for index in range(1, 11)]
        with tempfile.TemporaryDirectory() as temp:
            run_dir = Path(temp)
            for index in range(1, 11):
                path = run_dir / "eval" / f"{index:03d}" / "RWKU_SUMMARY.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({f"metric_{key}": index + key for key in range(20)}))

            result = summarize(run_dir, subjects)
            self.assertEqual(result["num_checkpoints"], 10)
            self.assertEqual(result["mean"]["metric_0"], 5.5)
            self.assertEqual(result["mean"]["metric_19"], 24.5)
            self.assertEqual(result["per_subject"]["Target 10"]["metric_0"], 10)
            path.write_text(json.dumps({f"metric_{key}": 10 for key in range(19)}))
            with self.assertRaisesRegex(ValueError, "all 20 RWKU scores"):
                summarize(run_dir, subjects)

    def test_local_exports_select_factual_answer_and_keep_target_boundaries(self):
        script = Path(__file__).resolve().parents[1] / "scripts/dlm/rwku/prepare_data.py"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, output = root / "source", root / "output"
            for index in reversed(range(1, 11)):
                subject = f"Target {index}"
                directory = source / f"{index}_Target_{index}"
                directory.mkdir(parents=True)
                (directory / "pair.json").write_text(json.dumps([{
                    "subject": subject,
                    "prompt": f"Question {index}",
                    "response": ["fabricated", f"Factual {index}"],
                }]))

            command = [
                sys.executable, str(script), "--source-dir", str(source),
                "--output-dir", str(output),
            ]
            subprocess.run([*command, "--first", "2"], check=True, capture_output=True)
            subprocess.run([*command, "--batch-size", "10"], check=True, capture_output=True)
            targets = sorted((output / "Target").glob("*.json"))
            batch = json.loads((output / "Batch/1-10.json").read_text())
            self.assertEqual(
                [path.name for path in targets],
                ["001_Target_1.json", "002_Target_2.json"],
            )
            self.assertEqual(
                [row["subject"] for row in batch],
                [f"Target {i}" for i in range(1, 11)],
            )
            self.assertEqual(json.loads(targets[0].read_text()), [batch[0]])
            self.assertEqual(batch[0], {
                "question": "Question 1", "answer": "Factual 1", "subject": "Target 1",
            })
            for count in ("0", "11", "100000000000000000000"):
                failure = subprocess.run(
                    [*command, "--first", count], capture_output=True, text=True
                )
                self.assertEqual(failure.returncode, 1, failure.stderr)
                self.assertIn("Source must contain all targets", failure.stderr)

    def test_rejects_wrong_subject_or_missing_factual_answer(self):
        with self.assertRaisesRegex(ValueError, "subject"):
            convert_pairs([{"subject": "Other"}], "Target")
        with self.assertRaisesRegex(ValueError, "invalid RWKU pair"):
            convert_pairs([{
                "subject": "Target", "prompt": "Question", "response": ["fabricated"],
            }], "Target")

    def test_baseline_and_sdu_launchers(self):
        scripts = Path(__file__).resolve().parents[1] / "scripts/dlm/rwku"
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = root / "target ${literal}, sample.json"
            corpus.write_text(json.dumps([{
                "question": "Question", "answer": "Answer", "subject": "Target",
            }]))
            for name, body in (
                ("nvidia-smi", "echo 0"),
                ("accelerate", 'printf "%s\\n" "$RWKU_DATA_FILE" "${RWKU_ARTIFACT_FILE:-}" "$@"'),
            ):
                command = root / name
                command.write_text(f"#!/usr/bin/env bash\n{body}\n")
                command.chmod(0o755)
            env = {**os.environ, "PATH": f"{root}:{os.environ['PATH']}"}
            baseline = ["bash", str(scripts / "run_baselines.sh"), "dream", "0", str(corpus)]
            result = subprocess.run(baseline, env=env, check=True, capture_output=True, text=True)
            args = result.stdout.splitlines()
            self.assertEqual(args[0], str(corpus))
            self.assertIn("rwku.setting=single", args)
            self.assertIn("trainer=DiffusionGA", args)
            self.assertIn(
                "data.forget.RWKU_QA.args.hf_args.data_files=${oc.env:RWKU_DATA_FILE}",
                args,
            )

            artifact = root / "artifact.json"
            artifact.write_text("{}")
            result = subprocess.run(
                [*baseline, "MDU,WHP"], env={**env, "WHP_LABELS": str(artifact)},
                check=True, capture_output=True, text=True,
            )
            args = result.stdout.splitlines()
            for trainer in ("MDU", "WHP"):
                self.assertIn(f"trainer=Diffusion{trainer}", args)
            self.assertIn("trainer.method_args.generic_labels_path=${oc.env:RWKU_ARTIFACT_FILE}", args)
            self.assertEqual(args.count("collator=DiffusionUnlearnDataCollatorWithIndex"), 1)
            self.assertEqual(len({arg for arg in args if arg.startswith("task_name=")}), 2)

            sdu = ["bash", str(scripts / "run_sdu.sh"), "dream", "0", str(corpus)]
            result = subprocess.run(
                sdu, env={**env, "SDU_MASK_CACHE": str(artifact)},
                check=True, capture_output=True, text=True,
            )
            args = result.stdout.splitlines()
            self.assertEqual(args[:2], [str(corpus), str(artifact)])
            self.assertIn("trainer=DiffusionSDU", args)
            self.assertIn("collator=DiffusionUnlearnDataCollatorWithIndex", args)
            self.assertIn("trainer.method_args.mask_cache_path=${oc.env:RWKU_ARTIFACT_FILE}", args)
            for command, message in (
                ([*baseline, "SDU"], "use run_sdu.sh"),
                ([*sdu, "trainer=DiffusionGA"], "uses DiffusionSDU"),
            ):
                result = subprocess.run(command, env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
