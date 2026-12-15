"""
descriptor_schema.py — Central Descriptor-Order Reproducibility Guard for CancerCombo Candidate C1

This module provides the single authoritative source for:
  - The expected descriptor count (200).
  - The expected RDKit version (2025.09.4).
  - The expected SHA256 of the newline-joined ordered descriptor names.
  - validate_descriptor_schema(): a function that FAILS LOUDLY on any mismatch.

All molecular feature generation, feature-store loading, scaler saving/loading,
and model inference must call validate_descriptor_schema() before operating on
descriptor data.

AUTHORITATIVE VALUES (do not change without regenerating features and scalers):
  EXPECTED_DESCRIPTOR_COUNT : 200
  EXPECTED_RDKIT_VERSION    : 2025.09.4
  EXPECTED_DESCRIPTOR_SHA256: 572e205ba9e631d5f11a4a5ef70cc07198643de065989e1708278e37b977c107
"""

import hashlib
import threading
from typing import List, Optional

import rdkit
from rdkit.Chem import Descriptors

# ---------------------------------------------------------------------------
# Authoritative constants
# ---------------------------------------------------------------------------
EXPECTED_DESCRIPTOR_COUNT: int = 200
EXPECTED_RDKIT_VERSION: str = "2025.09.4"
EXPECTED_DESCRIPTOR_SHA256: str = (
    "572e205ba9e631d5f11a4a5ef70cc07198643de065989e1708278e37b977c107"
)

# ---------------------------------------------------------------------------
# Internal cache — validation is done once per process
# ---------------------------------------------------------------------------
_lock = threading.Lock()
_validation_done: bool = False
_validated_names: Optional[List[str]] = None


def _compute_descriptor_sha256(names: List[str]) -> str:
    """Compute SHA256 of newline-joined ordered descriptor names."""
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def get_authoritative_descriptor_names() -> List[str]:
    """Return the authoritative ordered list of exactly 200 descriptor names.

    Calls validate_descriptor_schema() internally to guarantee correctness.
    """
    validate_descriptor_schema()
    return list(_validated_names)  # type: ignore[arg-type]


def validate_descriptor_schema() -> List[str]:
    """Require the feature-store RDKit release and ordered descriptor definitions."""
    global _validation_done, _validated_names
    if rdkit.__version__ != EXPECTED_RDKIT_VERSION:
        raise RuntimeError(
            f"RDKit version mismatch: expected {EXPECTED_RDKIT_VERSION}, found {rdkit.__version__}. "
            "Install the pinned requirements before generating or consuming molecular features."
        )
    with _lock:
        if _validation_done and _validated_names is not None:
            return list(_validated_names)
        actual_version = str(rdkit.__version__)
        errors: List[str] = []

        # --- Check 2: Descriptor count ---
        all_desc = Descriptors._descList  # type: ignore[attr-defined]
        available = len(all_desc)
        if available < EXPECTED_DESCRIPTOR_COUNT:
            errors.append(
                f"Insufficient descriptors: RDKit {actual_version} provides only "
                f"{available} descriptors, but {EXPECTED_DESCRIPTOR_COUNT} are required."
            )

        # --- Check 3: Descriptor names and SHA256 ---
        names = [d[0] for d in all_desc[:EXPECTED_DESCRIPTOR_COUNT]]
        actual_sha256 = _compute_descriptor_sha256(names)
        if actual_sha256 != EXPECTED_DESCRIPTOR_SHA256:
            errors.append(
                f"Descriptor-order SHA256 mismatch!\n"
                f"  Expected : {EXPECTED_DESCRIPTOR_SHA256}\n"
                f"  Computed : {actual_sha256}\n"
                f"  First 10 : {names[:10]}\n"
                f"This means the descriptor ordering has changed. "
                f"You must regenerate all feature stores and scalers with "
                f"RDKit=={EXPECTED_RDKIT_VERSION} before training."
            )

        # Fail loudly on errors
        if errors:
            full_msg = (
                "\n\n[DESCRIPTOR SCHEMA VALIDATION FAILED]\n"
                + "\n".join(f"  ERROR {i+1}: {e}" for i, e in enumerate(errors))
                + "\n\nFix: Ensure rdkit==2025.09.4 is installed and that "
                  "feature stores / scalers were generated with the same environment."
            )
            raise RuntimeError(full_msg)

        _validated_names = names
        _validation_done = True
        return list(names)


def compute_descriptor_sha256(names: List[str]) -> str:
    """Compute SHA256 of a newline-joined list of descriptor names (public utility)."""
    return _compute_descriptor_sha256(names)


def get_feature_schema_version(
    morgan_in_dim: int = 1024,
    morgan_radius: int = 2,
    descriptor_in_dim: int = EXPECTED_DESCRIPTOR_COUNT,
    descriptor_sha256: str = EXPECTED_DESCRIPTOR_SHA256,
) -> str:
    """Return canonical molecular feature schema version string."""
    return (
        f"morgan{int(morgan_in_dim)}_r{int(morgan_radius)}_"
        f"desc{int(descriptor_in_dim)}_{str(descriptor_sha256)[:12]}"
    )


def validate_feature_store_schema(metadata: dict) -> None:
    """Validate descriptor schema metadata stored inside a feature store (.pt/.pkl).

    Args:
        metadata: The 'metadata' or '__metadata__' dict loaded from the feature store.

    Raises:
        RuntimeError: If the stored descriptor SHA256 or count mismatches the authoritative schema.
        ValueError: If required metadata keys are missing.
    """
    required_keys = ["descriptor_sha256", "descriptor_count", "n_descriptors", "rdkit_version"]
    missing = [k for k in required_keys if k not in metadata]
    if missing:
        raise ValueError(
            f"Feature store metadata is missing required descriptor schema keys: {missing}. "
            f"This feature store was generated without descriptor-order protection. "
            f"Regenerate it with the current codebase under RDKit=={EXPECTED_RDKIT_VERSION}."
        )

    stored_sha = metadata["descriptor_sha256"]
    stored_count = int(metadata.get("descriptor_count") or metadata.get("n_descriptors", 0))
    stored_rdkit = str(metadata.get("rdkit_version", "unknown"))
    validate_descriptor_schema()
    if stored_rdkit != EXPECTED_RDKIT_VERSION:
        raise RuntimeError(f"Feature-store RDKit version {stored_rdkit} differs from {EXPECTED_RDKIT_VERSION}.")

    if stored_sha != EXPECTED_DESCRIPTOR_SHA256:
        raise RuntimeError(
            f"Feature store descriptor-order SHA256 mismatch!\n"
            f"  Expected : {EXPECTED_DESCRIPTOR_SHA256}\n"
            f"  Stored   : {stored_sha}\n"
            f"  Stored RDKit : {stored_rdkit}\n"
            f"This feature store is incompatible with the current descriptor schema. "
            f"Regenerate under RDKit=={EXPECTED_RDKIT_VERSION}."
        )

    if stored_count != EXPECTED_DESCRIPTOR_COUNT:
        raise RuntimeError(
            f"Feature store descriptor count mismatch: "
            f"expected {EXPECTED_DESCRIPTOR_COUNT}, stored {stored_count}. "
            f"Regenerate the feature store under RDKit=={EXPECTED_RDKIT_VERSION}."
        )


def validate_scaler_schema(npz_data: dict) -> None:
    """Validate descriptor schema metadata stored inside a DescriptorScaler .npz file.

    Args:
        npz_data: Loaded NPZ data dictionary (numpy.lib.npyio.NpzFile or plain dict).

    Raises:
        RuntimeError: If the stored descriptor SHA256 or count mismatches the authoritative schema.
        ValueError: If the descriptor_sha256 key is missing.
    """
    if "descriptor_sha256" not in npz_data:
        raise ValueError(
            "DescriptorScaler .npz is missing 'descriptor_sha256'. "
            "This scaler was generated without descriptor-order protection. "
            f"Refit the scaler with the current codebase under RDKit=={EXPECTED_RDKIT_VERSION}."
        )

    stored_sha = str(npz_data["descriptor_sha256"].item() if hasattr(npz_data["descriptor_sha256"], "item") else npz_data["descriptor_sha256"][0])

    if stored_sha != EXPECTED_DESCRIPTOR_SHA256:
        raise RuntimeError(
            f"DescriptorScaler descriptor-order SHA256 mismatch!\n"
            f"  Expected : {EXPECTED_DESCRIPTOR_SHA256}\n"
            f"  Stored   : {stored_sha}\n"
            f"This scaler is incompatible with the current descriptor schema. "
            f"Refit under RDKit=={EXPECTED_RDKIT_VERSION}."
        )

    if "descriptor_count" in npz_data:
        stored_count = int(
            npz_data["descriptor_count"].item()
            if hasattr(npz_data["descriptor_count"], "item")
            else npz_data["descriptor_count"][0]
        )
        if stored_count != EXPECTED_DESCRIPTOR_COUNT:
            raise RuntimeError(
                f"DescriptorScaler descriptor count mismatch: "
                f"expected {EXPECTED_DESCRIPTOR_COUNT}, stored {stored_count}."
            )
