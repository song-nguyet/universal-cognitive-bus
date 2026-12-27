import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class TestClaimScopeArtifacts(unittest.TestCase):
    def test_mera_telemetry_declares_retained_detail_scalars(self):
        data = json.loads((ROOT / "artifacts" / "ucb_telemetry.json").read_text())
        bank = data["holographic_topos_memory_bank"]
        self.assertEqual(bank["mera_bulk_ir_ratio_x"], 16.0)
        self.assertEqual(bank["mera_detail_scalars_stored"], 60)
        self.assertEqual(bank["mera_total_coefficients_stored"], 64)
        self.assertEqual(bank["mera_storage_compression_x"], 1.0)
        self.assertNotIn("mera_bulk_compression_x", bank)

    def test_split_privacy_telemetry_declares_fixture_scope(self):
        data = json.loads((ROOT / "artifacts" / "ucb_telemetry.json").read_text())
        scope = data["edge_to_cloud_split_privacy"]["fixture_scope"]
        self.assertEqual(scope, "synthetic_64token_64d_fixed_test_key_algebraic_fixture")

    def test_neuralesebench_artifacts_declare_static_embedding_provenance(self):
        names = [
            "neuralesebench_v2_telemetry.json",
            "neuralesebench_v2_telemetry_rerun_20261224_a.json",
            "neuralesebench_v2_telemetry_rerun_20261224_b.json",
        ]
        for name in names:
            data = json.loads((ROOT / "artifacts" / name).read_text())
            scope = data["claim_scope"]
            self.assertEqual(
                scope["sender_representation"],
                "pretrained_token_embedding_rows_not_transformer_hidden_states_or_logits",
            )
            self.assertIn("not a general privacy guarantee", scope["split_privacy_scope"])

    def test_runner_uses_portable_optional_dependency_path(self):
        source = (
            ROOT / "python" / "run_neuralesebench_v2_and_split_privacy.py"
        ).read_text()
        self.assertNotIn("/data/user/", source)
        self.assertIn("JKO_NEURALESE_PYTHON", source)
        self.assertIn("pretrained_token_embedding_rows_not_transformer_hidden_states_or_logits", source)


if __name__ == "__main__":
    unittest.main()
