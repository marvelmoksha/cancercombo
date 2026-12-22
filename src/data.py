"""CancerCombo Scenario 1 inference runner (sample-project src/data.py entrypoint)."""

from __future__ import annotations

import ast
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


def _parse_numeric_vector(raw_val: Any, field_name: str) -> np.ndarray:
    """Parse a JSON list, Python literal list, or comma-separated floats into a 1D float32 array."""
    if isinstance(raw_val, (list, tuple, np.ndarray)):
        parsed = list(raw_val)
    elif isinstance(raw_val, str):
        text = raw_val.strip()
        if not text:
            raise ValueError(f"Field '{field_name}' cannot be empty.")
        parsed = None
        for parser in (json.loads, ast.literal_eval):
            try:
                candidate = parser(text)
                if isinstance(candidate, (list, tuple)):
                    parsed = list(candidate)
                    break
            except Exception:
                pass
        if parsed is None:
            parts = [p.strip() for p in text.strip("[]() ").split(",") if p.strip()]
            if not parts:
                raise ValueError(
                    f"Could not parse '{field_name}' as a numeric list (e.g. '[0.0, 0.1, 1.0, 10.0]')."
                )
            parsed = parts
    else:
        raise ValueError(f"Unsupported type for '{field_name}': {type(raw_val).__name__}.")

    if any(isinstance(v, bool) for v in parsed):
        raise ValueError(f"Field '{field_name}' cannot contain boolean values.")

    try:
        arr = np.asarray([float(x) for x in parsed], dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Field '{field_name}' must contain finite numeric values: {exc}") from exc

    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"Field '{field_name}' must be a non-empty 1D numeric array, got shape {arr.shape}.")
    return arr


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


def _resolve_doses(
    payload: Dict[str, Any], nsc_a: Optional[str], nsc_b: Optional[str]
) -> Tuple[np.ndarray, np.ndarray, str]:
    raw_da = payload.get("doses_a")
    raw_db = payload.get("doses_b")
    raw_unit = payload.get("doses_unit")

    has_da = raw_da is not None and (not isinstance(raw_da, str) or bool(raw_da.strip()))
    has_db = raw_db is not None and (not isinstance(raw_db, str) or bool(raw_db.strip()))

    if not has_da and not has_db:
        if nsc_a is None or nsc_b is None:
            raise ValueError(
                "For drugs without a known NSC dose schedule, supply both 'doses_a' "
                "and 'doses_b' with 'doses_unit' ('uM' or 'M')."
            )
        nsc_doses = _load_nsc_doses()
        da = nsc_doses.get(nsc_a, DEFAULT_DOSES_A).copy()
        db = nsc_doses.get(nsc_b, DEFAULT_DOSES_B).copy()
        if raw_unit is not None and isinstance(raw_unit, str) and raw_unit.strip():
            unit = raw_unit.strip()
            if unit not in ("uM", "M"):
                raise ValueError(f"Invalid 'doses_unit' {unit!r}: expected 'uM' or 'M'.")
            if unit == "M":
                return da * np.float32(1e-6), db * np.float32(1e-6), "M"
        return da, db, DEFAULT_DOSES_UNIT

    if has_da != has_db:
        raise ValueError("Provide both 'doses_a' and 'doses_b', or omit both to use per-NSC experimental uM doses.")

    if not isinstance(raw_unit, str) or raw_unit.strip() not in ("uM", "M"):
        raise ValueError("Specify 'doses_unit' as 'uM' or 'M' when supplying custom 'doses_a' and 'doses_b'.")

    return _parse_numeric_vector(raw_da, "doses_a"), _parse_numeric_vector(raw_db, "doses_b"), raw_unit.strip()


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
    doses_a, doses_b, doses_unit = _resolve_doses(payload, nsc_a, nsc_b)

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
        "doses_a": [float(x) for x in doses_a.tolist()],
        "doses_b": [float(x) for x in doses_b.tolist()],
        "predicted_dose_response_matrix": [[float(v) for v in row] for row in mat.tolist()],
    }


main = run_cancercombo_inference
