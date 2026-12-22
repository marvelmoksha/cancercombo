"""Run with python -m unittest discover -s tests in the inference environment."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from smiles_inference import load_smiles_biology, resolve_biology, resolve_drug
from data import _resolve_doses, run_cancercombo_inference
from precompute_molecular_features import InvalidSMILESError


class StubPredictor:
    config = SimpleNamespace(dti_in_dim=2048, pathway_in_dim=16)
    nsc_to_smiles_map = {"1": ("CCO", "CCO"), "2": ("CCN", "CCN")}
    dti_store = {"1": np.ones(2048, dtype=np.float32)}
    pathway_store = {"NSC-1": np.ones(16, dtype=np.float32)}
    cell_gex_dict = {"MCF7": np.zeros(976, dtype=np.float32)}

    def resolve_drug_name(self, nsc, name, label):
        return {"1": "Known A", "2": "Known B"}[nsc]

    def predict(self, **kwargs):
        self.last_kwargs = kwargs
        return {"predicted_viability_matrix": np.ones((4, 4), dtype=np.float32) * 100}


class SMILESInferenceTests(unittest.TestCase):
    def setUp(self):
        self.predictor = StubPredictor()

    def test_known_structure_matches_legacy_identifier(self):
        known = resolve_drug(self.predictor, "OCC", None, "Drug A")
        legacy = resolve_drug(self.predictor, None, "1", "Drug A")
        self.assertEqual(known, legacy)
        features, metadata = resolve_biology(self.predictor, known, {}, "a")
        self.assertTrue(metadata["dti"]["available"])
        self.assertEqual(metadata["pathway"]["source"], "nsc_store")
        np.testing.assert_array_equal(features["drug_a_dti"], np.ones(2048))

    def test_external_structure_independent_modality_masks(self):
        drug = resolve_drug(self.predictor, "CCCl", None, "Drug B")
        self.assertIsNone(drug.nsc)
        features, metadata = resolve_biology(
            self.predictor, drug, {drug.smiles: {"dti": [1] * 2048}}, "b"
        )
        self.assertEqual(features["drug_b_m_dti"], 1)
        self.assertEqual(features["drug_b_m_pathway"], 0)
        self.assertEqual(metadata["dti"]["source"], "smiles_store")
        self.assertEqual(metadata["pathway"]["source"], "missing")
        np.testing.assert_array_equal(features["drug_b_pathway"], np.zeros(16))

    def test_missing_known_modality_can_use_smiles_store(self):
        drug = resolve_drug(self.predictor, "CCN", None, "Drug A")
        _, metadata = resolve_biology(self.predictor, drug, {"CCN": {"pathway": [1] * 16}}, "a")
        self.assertFalse(metadata["dti"]["available"])
        self.assertEqual(metadata["pathway"]["source"], "smiles_store")

    def test_known_biology_takes_precedence(self):
        drug = resolve_drug(self.predictor, "CCO", None, "Drug A")
        features, metadata = resolve_biology(self.predictor, drug, {"CCO": {"dti": [2] * 2048}}, "a")
        np.testing.assert_array_equal(features["drug_a_dti"], np.ones(2048))
        self.assertEqual(metadata["dti"]["source"], "nsc_store")

    def test_rejects_malformed_embedding(self):
        drug = resolve_drug(self.predictor, "CCCl", None, "Drug A")
        for vector in ([1], [float("nan")] * 16):
            with self.assertRaises(ValueError):
                resolve_biology(self.predictor, drug, {"CCCl": {"pathway": vector}}, "a")

    def test_invalid_smiles_or_conflicting_nsc(self):
        with self.assertRaises(InvalidSMILESError):
            resolve_drug(self.predictor, "not-a-molecule", None, "Drug A")
        with self.assertRaises(ValueError):
            resolve_drug(self.predictor, "CCN", "1", "Drug A")

    def test_external_dose_arrays_required(self):
        with self.assertRaises(ValueError):
            _resolve_doses({}, None, "1")
        a, b, unit = _resolve_doses(
            {"doses_a": [0, 1], "doses_b": [0, 2], "doses_unit": "uM"}, None, "1"
        )
        self.assertEqual(unit, "uM")
        np.testing.assert_array_equal(a, [0, 1])
        np.testing.assert_array_equal(b, [0, 2])

    def test_external_store_canonicalization_and_duplicates(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "features.json"
            path.write_text(json.dumps({"OCC": {"pathway": [1] * 16}}))
            self.assertIn("CCO", load_smiles_biology(str(path)))
            load_smiles_biology.cache_clear()
            path.write_text(json.dumps({"OCC": {}, "CCO": {}}))
            with self.assertRaises(RuntimeError):
                load_smiles_biology(str(path))

    def test_runner_smiles_only_with_two_novel_drugs(self):
        payload = {
            "reqId": "test", "smiles_a": "CCCl", "smiles_b": "CCBr",
            "cell_line": "MCF7", "doses_a": [0, 0.1, 1, 10],
            "doses_b": [0, 0.1, 1, 10], "doses_unit": "uM",
        }
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "test-input.json").write_text(json.dumps(payload))
            with patch("data.get_predictor", return_value=self.predictor), patch.dict(os.environ, {"CANCERCOMBO_SMILES_BIOLOGY_PATH": ""}):
                result = run_cancercombo_inference("test", folder)
        self.assertIsNone(result["nsc_a"])
        self.assertIsNone(result["nsc_b"])
        self.assertEqual(np.asarray(result["predicted_dose_response_matrix"]).shape, (4, 4))
        for side in ("a", "b"):
            for modality in ("dti", "pathway"):
                self.assertEqual(self.predictor.last_kwargs[f"drug_{side}_m_{modality}"], 0)
                self.assertFalse(result["biological_features"][f"drug_{side}"][modality]["available"])


@unittest.skipUnless(os.environ.get("CANCERCOMBO_TEST_CHECKPOINT") == "1", "Opt-in real checkpoint test")
class CheckpointRegressionTests(unittest.TestCase):
    def test_known_pair_matches_original_predictor(self):
        import data
        from predictor import EXPRESSION_CONVENTION, known_cell_expression
        from gene_schema import get_authoritative_gene_names

        predictor = data.get_predictor("cpu")
        nsc_a, nsc_b = "118218", "673596"
        smiles_a = predictor.nsc_to_smiles_map[nsc_a][1]
        smiles_b = predictor.nsc_to_smiles_map[nsc_b][1]
        doses_a = np.array([0, 0.1, 1, 10], dtype=np.float32)
        doses_b = np.array([0, 0.2, 2, 20], dtype=np.float32)
        expected = predictor.predict(
            smiles_a, smiles_b, known_cell_expression("MCF7", predictor.cell_gex_dict),
            doses_a, doses_b, doses_unit="uM", nsc_a=nsc_a, nsc_b=nsc_b,
            cell_line_gene_names=get_authoritative_gene_names(),
            cell_line_expression_convention=EXPRESSION_CONVENTION,
        )["predicted_viability_matrix"]
        payload = {
            "reqId": "test", "smiles_a": smiles_a, "smiles_b": smiles_b,
            "cell_line": "MCF7", "doses_a": doses_a.tolist(), "doses_b": doses_b.tolist(),
            "doses_unit": "uM", "device": "cpu",
        }
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "test-input.json").write_text(json.dumps(payload))
            with patch.dict(os.environ, {"CANCERCOMBO_SMILES_BIOLOGY_PATH": ""}):
                result = run_cancercombo_inference("test", folder)
        actual = np.asarray(result["predicted_dose_response_matrix"], dtype=np.float64)
        expected = np.asarray(expected, dtype=np.float64)
        diff = actual - expected
        print("\nOriginal NSC prediction:\n", expected)
        print("SMILES prediction:\n", actual)
        print("Maximum absolute difference:", float(np.max(np.abs(diff))))
        print("Mean absolute difference:", float(np.mean(np.abs(diff))))
        print("RMSE between predictions:", float(np.sqrt(np.mean(diff ** 2))))
        print("Biology availability:", result["biological_features"])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
        self.assertEqual((result["nsc_a"], result["nsc_b"]), (nsc_a, nsc_b))
        from smiles_inference import resolve_biology, resolve_drug
        for side, smiles in (("a", smiles_a), ("b", smiles_b)):
            drug = resolve_drug(predictor, smiles, None, f"Drug {side}")
            _, expected_metadata = resolve_biology(predictor, drug, {}, side)
            self.assertEqual(result["biological_features"][f"drug_{side}"], expected_metadata)


    def test_novel_pair_checkpoint_smoke(self):
        payload = {
            "reqId": "novel", "smiles_a": "CCCl", "smiles_b": "CCBr",
            "cell_line": "MCF7", "doses_a": [0, 0.1, 1, 10],
            "doses_b": [0, 0.1, 1, 10], "doses_unit": "uM", "device": "cpu",
        }
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "novel-input.json").write_text(json.dumps(payload))
            with patch.dict(os.environ, {"CANCERCOMBO_SMILES_BIOLOGY_PATH": ""}):
                result = run_cancercombo_inference("novel", folder)
        self.assertIsNone(result["nsc_a"])
        self.assertIsNone(result["nsc_b"])
        matrix = np.asarray(result["predicted_dose_response_matrix"])
        self.assertEqual(matrix.shape, (4, 4))
        self.assertTrue(np.isfinite(matrix).all())
        self.assertAlmostEqual(float(matrix[0, 0]), 100.0, places=4)
        for drug in ("drug_a", "drug_b"):
            for modality in ("dti", "pathway"):
                self.assertFalse(result["biological_features"][drug][modality]["available"])
        print("\nNovel pair prediction:\n", matrix)
        print("Biology availability:", result["biological_features"])


if __name__ == "__main__":
    unittest.main()
