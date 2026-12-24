"""CancerCombo Scenario 1 inference runner (sample-project src/data.py entrypoint)."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from flask import has_request_context, request

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from gene_schema import get_authoritative_gene_names
from predictor import EXPRESSION_CONVENTION, SynergyPredictor, known_cell_expression
from smiles_inference import load_smiles_biology, resolve_biology, resolve_drug

UPLOAD_FOLDER = os.path.join(SRC_DIR, "data", "input")
CHECKPOINT_DIR = os.path.join(SRC_DIR, "checkpoints", "scenario1")
CHECKPOINT_PATH = os.path.join(CHECKPOINT_DIR, "cancercombo_best.ckpt")
SCALER_PATH = os.path.join(CHECKPOINT_DIR, "descriptor_scaler_s1.npz")
DTI_PATH = os.path.join(SRC_DIR, "assets", "drug_target_embeddings_2048.xlsx")
PATHWAY_PATH = os.path.join(SRC_DIR, "assets", "drug_pathway_embeddings.xlsx")
GEX_PATH = os.path.join(SRC_DIR, "assets", "features", "NCI-60_landmark_gex.csv")
NSC_DOSES_PATH = os.path.join(SRC_DIR, "assets", "nsc_doses.json")

DEFAULT_DOSES_A = np.array([0.0, 0.1, 1.0, 10.0], dtype=np.float32)
DEFAULT_DOSES_B = np.array([0.0, 0.2, 2.0, 20.0], dtype=np.float32)
DEFAULT_DOSES_UNIT = "uM"

_CACHE_LOCK = threading.Lock()
_PREDICT_LOCK = threading.Lock()
_PREDICTOR_CACHE: Dict[str, SynergyPredictor] = {}
_NSC_DOSES_CACHE: Optional[Dict[str, np.ndarray]] = None


def validate_req_id(req_id: Optional[str]) -> str:
    """Validate request ID is non-empty and safe for staged filenames."""
    if req_id is None or not isinstance(req_id, str) or not req_id.strip():
        raise ValueError("Missing required field 'reqId' in form data.")
    cleaned = req_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", cleaned) or ".." in cleaned:
        raise ValueError(
            "Invalid 'reqId': only alphanumeric characters, '.', '_', and '-' are allowed."
        )
    return cleaned


def resolve_device(device: Optional[str] = None) -> str:
    """Resolve execution device ('cpu' or 'cuda')."""
    if device is None or not str(device).strip() or str(device).strip().lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    dev = str(device).strip().lower()
    if dev not in ("cpu", "cuda"):
        raise ValueError(f"Invalid 'device' value {device!r}: expected 'cpu', 'cuda', or 'auto'.")
    if dev == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested device='cuda', but CUDA is not available on this host.")
    return dev


def get_predictor(device: Optional[str] = None) -> SynergyPredictor:
    """Return a cached Scenario 1 SynergyPredictor instance."""
    resolved_device = resolve_device(device)
    with _CACHE_LOCK:
        predictor = _PREDICTOR_CACHE.get(resolved_device)
        if predictor is not None:
            return predictor

        if not os.path.isfile(CHECKPOINT_PATH):
            raise FileNotFoundError(f"Scenario 1 checkpoint not found at '{CHECKPOINT_PATH}'.")
        if not os.path.isfile(SCALER_PATH):
            raise FileNotFoundError(f"Scenario 1 descriptor scaler not found at '{SCALER_PATH}'.")

        predictor = SynergyPredictor(
            checkpoint_path=CHECKPOINT_PATH,
            config=None,
            device=resolved_device,
            scaler_path=SCALER_PATH,
            dti_path=DTI_PATH,
            pathway_path=PATHWAY_PATH,
            cell_gex_path=GEX_PATH,
        )
        _PREDICTOR_CACHE[resolved_device] = predictor
        return predictor


def _load_nsc_doses() -> Dict[str, np.ndarray]:
    """Load per-NSC modal experimental dose schedules (in uM) from src/assets/nsc_doses.json."""
    global _NSC_DOSES_CACHE
    with _CACHE_LOCK:
        if _NSC_DOSES_CACHE is not None:
            return _NSC_DOSES_CACHE
        if not os.path.isfile(NSC_DOSES_PATH):
            _NSC_DOSES_CACHE = {}
            return _NSC_DOSES_CACHE
        with open(NSC_DOSES_PATH, "r", encoding="utf-8") as f:
            raw = json.load(f)
        _NSC_DOSES_CACHE = {
            str(k): np.asarray(v, dtype=np.float32) for k, v in raw.items()
        }
        return _NSC_DOSES_CACHE


def _manual_value(raw: Any) -> bool:
    return raw is not None and not (isinstance(raw, str) and not raw.strip())


def _parse_manual_doses(raw: Any, field: str, unit: str) -> np.ndarray:
    """Validate an explicitly supplied four-concentration grid."""
    if isinstance(raw, str):
        raw = raw.strip()
        if raw.startswith("["):
            try:
                raw = json.loads(raw)
            except ValueError as exc:
                raise ValueError(f"{field} must be a JSON array or comma-separated values.") from exc
        else:
            raw = [part.strip() for part in raw.split(",")]
    if not isinstance(raw, (list, tuple, np.ndarray)) or len(raw) != 4:
        raise ValueError(f"{field} must contain exactly four concentrations.")
    if any(isinstance(v, (bool, np.bool_, list, tuple, dict, np.ndarray)) or v is None for v in raw):
        raise ValueError(f"{field} must contain four numeric concentrations.")
    try:
        values = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field} must contain four numeric concentrations.") from exc
    if values.shape != (4,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"{field} must contain four finite, nonnegative concentrations.")
    with np.errstate(over="ignore", invalid="ignore"):
        values = values.astype(np.float32)
        internal = values * np.float32(1e6) if unit == "M" else values
    if not np.isfinite(internal).all():
        raise ValueError(f"{field} contains concentrations outside the supported numeric range.")
    return values


def _resolve_doses(
    nsc_a: Optional[str], nsc_b: Optional[str], *,
    doses_a: Any = None, doses_b: Any = None, doses_unit: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, str, str, str]:
    """Per drug: manual grid, then stored schedule, then position-specific default."""
    manual_a, manual_b = _manual_value(doses_a), _manual_value(doses_b)
    unit = doses_unit.strip() if isinstance(doses_unit, str) else doses_unit
    if unit is None or unit == "":
        if manual_a or manual_b:
            raise ValueError("doses_unit must be 'uM' or 'M' when manual concentrations are supplied.")
        unit = "uM"
    if unit not in ("uM", "M"):
        raise ValueError("doses_unit must be 'uM' or 'M'.")
    parsed_a = _parse_manual_doses(doses_a, "doses_a", unit) if manual_a else None
    parsed_b = _parse_manual_doses(doses_b, "doses_b", unit) if manual_b else None
    schedules = _load_nsc_doses() if not (manual_a and manual_b) else {}

    def select(nsc: Optional[str], default: np.ndarray, manual: Optional[np.ndarray]) -> Tuple[np.ndarray, str]:
        if manual is not None:
            return manual, "manual"
        stored = schedules.get(nsc) if nsc is not None else None
        if stored is None:
            values, source = default.copy(), "default"
        else:
            if stored.shape != (4,) or not np.isfinite(stored).all() or np.any(stored < 0):
                raise RuntimeError(f"Invalid stored dose schedule for NSC {nsc}.")
            values, source = stored.copy(), "stored"
        if unit == "M":
            values = (values.astype(np.float64) / 1e6).astype(np.float32)
        return values, source

    da, source_a = select(nsc_a, DEFAULT_DOSES_A, parsed_a)
    db, source_b = select(nsc_b, DEFAULT_DOSES_B, parsed_b)
    return da, db, unit, source_a, source_b


def run_cancercombo_inference(
    req_id: Optional[str] = None,
    input_dir: str = UPLOAD_FOLDER,
) -> Dict[str, Any]:
    """Load staged {reqId}-input.json, run Scenario 1 CancerCombo inference, and return flat output."""
    if req_id is None:
        if not has_request_context():
            raise ValueError("reqId must be provided when calling inference outside a Flask request context.")
        req_id = request.form.get("reqId")

    clean_req_id = validate_req_id(req_id)
    input_json_path = os.path.join(input_dir, f"{clean_req_id}-input.json")
    if not os.path.isfile(input_json_path):
        raise FileNotFoundError(f"Staged input payload not found at '{input_json_path}'.")

    with open(input_json_path, "r", encoding="utf-8") as f:
        payload: Dict[str, Any] = json.load(f)

    cell_line_raw = payload.get("cell_line")
    if not isinstance(cell_line_raw, str) or not cell_line_raw.strip():
        raise ValueError("Missing required field 'cell_line' in form data (e.g. 'A549', 'MCF7', '786-0').")
    cell_line = cell_line_raw.strip()

    predictor = get_predictor(device=payload.get("device"))
    drug_a = resolve_drug(predictor, payload.get("smiles_a"), payload.get("nsc_a"), "Drug A")
    drug_b = resolve_drug(predictor, payload.get("smiles_b"), payload.get("nsc_b"), "Drug B")
    nsc_a, smiles_a = drug_a.nsc, drug_a.smiles
    nsc_b, smiles_b = drug_b.nsc, drug_b.smiles
    if smiles_a == smiles_b:
        raise ValueError("Provide two distinct drug structures.")

    external_path = os.environ.get("CANCERCOMBO_SMILES_BIOLOGY_PATH")
    external = load_smiles_biology(os.path.abspath(external_path)) if external_path else {}
    bio_a, metadata_a = resolve_biology(predictor, drug_a, external, "a")
    bio_b, metadata_b = resolve_biology(predictor, drug_b, external, "b")

    if predictor.cell_gex_dict is None:
        raise FileNotFoundError(f"NCI-60 cell-line expression table not found at '{GEX_PATH}'.")
    cell_expr = known_cell_expression(cell_line, predictor.cell_gex_dict)
    doses_a, doses_b, doses_unit, dose_source_a, dose_source_b = _resolve_doses(
        nsc_a, nsc_b, doses_a=payload.get("doses_a"), doses_b=payload.get("doses_b"),
        doses_unit=payload.get("doses_unit"),
    )

    with _PREDICT_LOCK:
        res = predictor.predict(
            smiles_a=smiles_a,
            smiles_b=smiles_b,
            cell_line_gene_expr=cell_expr,
            doses_a=doses_a,
            doses_b=doses_b,
            doses_unit=doses_unit,
            nsc_a=nsc_a,
            nsc_b=nsc_b,
            drug_name_a=drug_a.name,
            drug_name_b=drug_b.name,
            **bio_a,
            **bio_b,
            cell_line_gene_names=get_authoritative_gene_names(),
            cell_line_expression_convention=EXPRESSION_CONVENTION,
        )

    mat = np.asarray(res["predicted_viability_matrix"], dtype=np.float32)

    return {
        "reqId": clean_req_id,
        "nsc_a": nsc_a,
        "nsc_b": nsc_b,
        "drug_a_name": drug_a.name,
        "drug_b_name": drug_b.name,
        "biological_features": {"drug_a": metadata_a, "drug_b": metadata_b},
        "drug_a_smiles": smiles_a,
        "drug_b_smiles": smiles_b,
        "cell_line": cell_line,
        "doses_unit": doses_unit,
        "dose_source_a": dose_source_a,
        "dose_source_b": dose_source_b,
        "doses_a": [float(x) for x in doses_a.tolist()],
        "doses_b": [float(x) for x in doses_b.tolist()],
        "predicted_dose_response_matrix": [[float(v) for v in row] for row in mat.tolist()],
    }


main = run_cancercombo_inference
