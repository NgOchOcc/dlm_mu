"""Run with: PYTHONPATH=src python -m unittest tests.test_dlm_profiles."""

import unittest

from dlm_profiles import get_dlm_training_profile


class DLMTrainingProfileTest(unittest.TestCase):
    def test_dream_uses_cart_and_right_shift(self):
        profile = get_dlm_training_profile("dream")
        self.assertTrue(profile.right_shift_logits)
        self.assertEqual(profile.loss_weight_type, "cart[geo_p:0.3]")
        self.assertEqual(profile.sft_collator, "dream")

    def test_llada_variants_share_mdlm_semantics(self):
        for family in (
            "llada",
            "llada1.5",
            "llada-1.5",
            "llada2.0",
            "llada2",
            "llada-2.0",
        ):
            with self.subTest(family=family):
                profile = get_dlm_training_profile(family)
                self.assertFalse(profile.right_shift_logits)
                self.assertEqual(profile.loss_weight_type, "scheduler")
                self.assertEqual(profile.sft_collator, "llada")

    def test_model_types_are_architecture_specific(self):
        self.assertEqual(get_dlm_training_profile("dream").model_type, "dream")
        self.assertEqual(get_dlm_training_profile("llada").model_type, "llada")
        self.assertEqual(
            get_dlm_training_profile("llada2.0").model_type, "llada2_moe"
        )

    def test_unknown_family_fails_loudly(self):
        with self.assertRaisesRegex(ValueError, "unsupported DLM family"):
            get_dlm_training_profile("unknown")


if __name__ == "__main__":
    unittest.main()
