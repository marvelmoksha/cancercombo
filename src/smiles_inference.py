"""Structure-first drug resolution and biological feature retrieval.

Canonicalization preserves stereochemistry and salts for identity matching.
The existing checkpoint's molecular preprocessor handles feature standardization.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import os
from typing import Any, Dict, Optional

import numpy as np

from dataset import normalize_clean_nsc
from precompute_molecular_features import canonicalize_smiles


def supplied(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


@dataclass(frozen=True)
class DrugIdentity:
    smiles: str
    nsc: Optional[str]
    name: str


def resolve_drug(predictor, raw_smiles: Any, raw_nsc: Any, label: str) -> DrugIdentity:
    """Resolve optional legacy identifiers; a SMILES alone is sufficient.

    Never assign a biological identity by fingerprint similarity or salt stripping.
    Ambiguous identity matches must be disambiguated rather than chosen arbitrarily.
    """
    mapping = predictor.nsc_to_smiles_map
    if supplied(raw_nsc):
        nsc = normalize_clean_nsc(str(raw_nsc))
        if not nsc or nsc not in mapping:
            raise ValueError(f"Unknown {label} NSC ID: {raw_nsc!r}.")
        reference = mapping[nsc][1]
        smiles = canonicalize_smiles(raw_smiles, source=label) if supplied(raw_smiles) else reference
        if smiles != reference:
            raise ValueError(f"{label}: supplied SMILES does not match NSC {nsc}.")
        return DrugIdentity(smiles, nsc, predictor.resolve_drug_name(nsc, None, label))

    if not supplied(raw_smiles):
        raise ValueError(f"Provide {label} SMILES (or a legacy NSC ID).")
    smiles = canonicalize_smiles(raw_smiles, source=label)
    candidates = [nsc for nsc, (_, canonical) in mapping.items() if canonical == smiles]
    if len(candidates) > 1:
        raise ValueError(
            f"{label}: SMILES matches multiple NSC IDs ({', '.join(candidates)}); "
            "supply a matching NSC ID to disambiguate the stored biological features."
        )
    if candidates:
        nsc = candidates[0]
        return DrugIdentity(smiles, nsc, predictor.resolve_drug_name(nsc, None, label))
    # A deterministic name preserves predictor ordering without needing an NSC ID.
    return DrugIdentity(smiles, None, "SMILES:" + smiles)


@lru_cache(maxsize=4)
def load_smiles_biology(path: str) -> Dict[str, Dict[str, Any]]:
    """Read a server-configured JSON mapping of SMILES to raw checkpoint-compatible embeddings.

    Missing fields represent unavailable modalities; malformed entries fail loudly.
    Restart the inference process after updating a feature file.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"SMILES biology feature store does not exist: {path}")
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError("Expected an object mapping SMILES keys to feature objects.")
        result = {}
        for smiles, fields in raw.items():
            canonical = canonicalize_smiles(smiles, source="SMILES biology store")
            if canonical in result:
                raise ValueError(f"Duplicate canonical SMILES in biology store: {canonical}")
            if not isinstance(fields, dict) or not set(fields).issubset({"dti", "pathway"}):
                raise ValueError(f"Invalid feature object for {smiles!r}. Expected dti/pathway fields.")
            result[canonical] = fields
        return result
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid SMILES biology store: {path}: {exc}") from exc


def _lookup_nsc(store, nsc: Optional[str]):
    if store is None or nsc is None:
        return None
    for key in (nsc, f"NSC-{nsc}"):
        if key in store and store[key] is not None:
            return store[key]
    return None


def _vector(value, dim: int, label: str) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    try:
        array = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a numeric vector of length {dim}.") from exc
    if array.shape != (dim,) or not np.isfinite(array).all():
        raise ValueError(f"{label} must contain exactly {dim} finite values.")
    return array


def resolve_biology(predictor, drug: DrugIdentity, external: Dict[str, Any], side: str):
    """Return raw biology inputs and provenance; absent values use mask 0.

    Source precedence is the bundled checkpoint-era NSC store, then exact
    SMILES-keyed external features. Do not substitute similar molecules.
    Scaling of pathway features remains the predictor's responsibility.
    """
    config = predictor.config
    fields = external.get(drug.smiles, {})
    kwargs = {}
    metadata = {}
    for modality, store, dim in (
        ("dti", predictor.dti_store, int(getattr(config, "dti_in_dim", 2048))),
        ("pathway", predictor.pathway_store, int(getattr(config, "pathway_in_dim", 16))),
    ):
        value = _lookup_nsc(store, drug.nsc)
        source = "nsc_store"
        if value is None:
            value = fields.get(modality)
            source = "smiles_store"
        if value is None:
            val = np.zeros(dim, dtype=np.float32)
            mask = 0.0
            source = "missing"
        else:
            val = _vector(value, dim, f"Drug {side.upper()} {modality}")
            mask = 1.0
        kwargs[f"drug_{side}_{modality}"] = val
        kwargs[f"drug_{side}_m_{modality}"] = mask
        metadata[modality] = {"available": bool(mask), "source": source}
    return kwargs, metadata
