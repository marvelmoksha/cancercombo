"""Validation branch tests for exact dependency compatibility and the real API."""
from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np
import rdkit
import pandas
import scipy
from rdkit.ML.InfoTheory import entropy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nsc_mapping import AUTHORITATIVE_NSC_TO_SMILES
from preprocessor import generate_molecular_features, get_ordered_descriptor_names


class DependencyParityTests(unittest.TestCase):
    def test_verified_versions_and_entropy(self):
        print("Runtime versions:", sys.version, "numpy", np.__version__, "rdkit", rdkit.__version__,
              "pandas", pandas.__version__, "scipy", scipy.__version__)
        self.assertEqual(np.__version__, "1.26.4")
        self.assertEqual(rdkit.__version__, "2025.09.4")
        self.assertEqual(pandas.__version__, "2.2.3")
        self.assertEqual(scipy.__version__, "1.14.1")
        value = entropy.InfoEntropy(np.array([1, 1, 2], dtype=np.int64))
        print("InfoEntropy(int64):", value)
        self.assertAlmostEqual(value, 1.5, places=12)

    def test_nsc750_bertzct_against_training_store_reference(self):
        raw, canonical = AUTHORITATIVE_NSC_TO_SMILES["750"]
        names = get_ordered_descriptor_names()
        fp, desc = generate_molecular_features(canonical)
        raw_fp, raw_desc = generate_molecular_features(raw)
        self.assertEqual(fp.shape, (1024,))
        self.assertEqual(desc.shape, (200,))
        self.assertTrue(np.isin(fp, [0, 1]).all())
        np.testing.assert_array_equal(fp, raw_fp)
        np.testing.assert_array_equal(desc, raw_desc)
        idx = names.index("BertzCT")
        target = np.float32(304.51800537109375)
        actual = desc[idx]
        print("NSC 750 BertzCT:", actual, "stored reference:", target, "difference:", float(actual - target))
        self.assertEqual(actual, target)


@unittest.skipUnless(os.environ.get("CANCERCOMBO_TEST_CHECKPOINT") == "1", "Opt-in real checkpoint test")
class RealAPIRegressionTests(unittest.TestCase):
    def test_smiles_and_nsc_api_equivalence_and_external_pair(self):
        from api import app
        common = {"cell_line": "MCF7", "device": "cpu"}
        nsc_a, nsc_b = "118218", "673596"
        smiles_a = AUTHORITATIVE_NSC_TO_SMILES[nsc_a][1]
        smiles_b = AUTHORITATIVE_NSC_TO_SMILES[nsc_b][1]
        with patch.dict(os.environ, {"CANCERCOMBO_SMILES_BIOLOGY_PATH": ""}), app.test_client() as client:
            nsc = client.post("/score", json=dict(common, reqId="numpy-nsc", nsc_a=nsc_a, nsc_b=nsc_b))
            smiles = client.post("/score", json=dict(common, reqId="numpy-smiles", smiles_a=smiles_a, smiles_b=smiles_b))
            external = client.post("/score", json=dict(common, reqId="numpy-external", smiles_a="CCCl", smiles_b="CCBr"))
            mixed_a = client.post("/score", json=dict(common, reqId="mixed-a", smiles_a=smiles_a, smiles_b="CCBr"))
            mixed_b = client.post("/score", json=dict(common, reqId="mixed-b", smiles_a="CCBr", smiles_b=smiles_b))
            baseline = nsc.get_json()
            manual = client.post("/score", json=dict(common, reqId="manual-both", smiles_a=smiles_a, smiles_b=smiles_b,
                doses_a=baseline["doses_a"], doses_b=baseline["doses_b"], doses_unit="uM"))
            manual_mixed = client.post("/score", json=dict(common, reqId="manual-mixed", smiles_a=smiles_a, smiles_b="CCBr",
                doses_a=baseline["doses_a"], doses_unit="uM"))
            manual_molar = client.post("/score", json=dict(common, reqId="manual-molar", smiles_a=smiles_a, smiles_b="CCBr",
                doses_a=[x/1e6 for x in baseline["doses_a"]], doses_unit="M"))
            different = client.post("/score", json=dict(common, reqId="manual-different", smiles_a=smiles_a, smiles_b=smiles_b,
                doses_a=[0, .01, .1, 1], doses_b=[0, .02, .2, 2], doses_unit="uM"))
            for extra in ({"doses_a": [0, 1, 2, 3]}, {"doses_b": [], "doses_unit": "uM"},
                          {"doses_a": [0, 1, 2, -3], "doses_unit": "uM"}, {"doses_unit": "mg"}):
                invalid = client.post("/score", json=dict(common, reqId="invalid-dose", smiles_a=smiles_a, smiles_b=smiles_b, **extra))
                self.assertEqual(invalid.status_code, 400)
        for response in (manual, manual_mixed, manual_molar, different):
            self.assertEqual(response.status_code, 200, response.get_json())
        for response, sources in ((manual, ("manual", "manual")), (manual_mixed, ("manual", "default")), (manual_molar, ("manual", "default")), (different, ("manual", "manual"))):
            out = response.get_json()
            self.assertEqual((out["dose_source_a"], out["dose_source_b"]), sources)
            self.assertTrue(np.isfinite(out["predicted_dose_response_matrix"]).all())
        np.testing.assert_array_equal(manual.get_json()["predicted_dose_response_matrix"], baseline["predicted_dose_response_matrix"])
        np.testing.assert_array_equal(manual_mixed.get_json()["predicted_dose_response_matrix"], mixed_a.get_json()["predicted_dose_response_matrix"])
        np.testing.assert_allclose(manual_molar.get_json()["predicted_dose_response_matrix"], mixed_a.get_json()["predicted_dose_response_matrix"], atol=1e-4, rtol=0)
        self.assertEqual(manual_molar.get_json()["doses_unit"], "M")
        self.assertGreater(np.max(np.abs(np.asarray(different.get_json()["predicted_dose_response_matrix"]) - np.asarray(baseline["predicted_dose_response_matrix"]))), 0)
        print("Manual grid equivalence and mixed M/uM fallback: PASS")
        for res in (nsc, smiles, external, mixed_a, mixed_b):
            self.assertEqual(res.status_code, 200, res.get_json())
        nsc_result, smiles_result, external_result = (r.get_json() for r in (nsc, smiles, external))
        expected = np.asarray(nsc_result["predicted_dose_response_matrix"])
        actual = np.asarray(smiles_result["predicted_dose_response_matrix"])
        self.assertEqual(expected.shape, (4, 4))
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(nsc_result["biological_features"], smiles_result["biological_features"])
        self.assertEqual((nsc_result["dose_source_a"], nsc_result["dose_source_b"]), ("stored", "stored"))
        self.assertEqual((smiles_result["dose_source_a"], smiles_result["dose_source_b"]), ("stored", "stored"))
        from data import DEFAULT_DOSES_A, DEFAULT_DOSES_B
        for response, expected_sources, expected_a, expected_b in (
            (external, ("default", "default"), DEFAULT_DOSES_A, DEFAULT_DOSES_B),
            (mixed_a, ("stored", "default"), nsc_result["doses_a"], DEFAULT_DOSES_B),
            (mixed_b, ("default", "stored"), DEFAULT_DOSES_A, nsc_result["doses_b"]),
        ):
            result = response.get_json()
            self.assertEqual((result["dose_source_a"], result["dose_source_b"]), expected_sources)
            self.assertEqual(result["doses_unit"], "uM")
            np.testing.assert_array_equal(np.array(result["doses_a"], dtype=np.float32), np.array(expected_a, dtype=np.float32))
            np.testing.assert_array_equal(np.array(result["doses_b"], dtype=np.float32), np.array(expected_b, dtype=np.float32))
            self.assertTrue(np.isfinite(np.asarray(result["predicted_dose_response_matrix"])).all())
            self.assertEqual(np.asarray(result["predicted_dose_response_matrix"]).shape, (4, 4))
        print("Actual /score API SMILES vs NSC maximum difference:", float(np.max(np.abs(actual - expected))))
        ext_matrix = np.asarray(external_result["predicted_dose_response_matrix"])
        self.assertEqual(ext_matrix.shape, (4, 4))
        self.assertTrue(np.isfinite(ext_matrix).all())
        self.assertIsNone(external_result["nsc_a"])
        self.assertIsNone(external_result["nsc_b"])
        for drug in ("drug_a", "drug_b"):
            for modality in ("dti", "pathway"):
                self.assertFalse(external_result["biological_features"][drug][modality]["available"])
        print("External /score API output: finite 4x4, no NSC IDs, DTI and pathway masked.")
