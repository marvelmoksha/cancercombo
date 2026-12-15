"""
gene_schema.py — Authoritative Ordered 976-Gene Manifest & Verification Guard

Provides the single authoritative manifest and validation routines for the
976 NCI-60 landmark gene identifiers used during training, evaluation, and inference:
  - EXPECTED_GENE_COUNT       : 976
  - EXPECTED_GENE_ORDER_SHA256: 86760020d1524a91f6f896b248539179018a37407e7079dc497860af342ac33a
  - Manifest file             : data/features/nci60_landmark_genes_976.txt
"""

import hashlib
import os
import threading
from typing import List, Optional, Sequence

EXPECTED_GENE_COUNT: int = 976
EXPECTED_GENE_ORDER_SHA256: str = (
    "86760020d1524a91f6f896b248539179018a37407e7079dc497860af342ac33a"
)

_PACKAGE_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_GENE_MANIFEST_PATH = os.path.join(
    _PACKAGE_ROOT, "assets", "features", "nci60_landmark_genes_976.txt"
)

_lock = threading.Lock()
_cached_manifest_path: Optional[str] = None
_cached_gene_names: Optional[List[str]] = None


def compute_gene_order_sha256(gene_names: Sequence[str]) -> str:
    """Compute SHA256 of newline-joined ordered gene identifiers."""
    clean = [str(g).strip() for g in gene_names]
    return hashlib.sha256("\n".join(clean).encode("utf-8")).hexdigest()


def get_authoritative_gene_names(manifest_path: Optional[str] = None) -> List[str]:
    """Load and validate the authoritative ordered 976-gene manifest."""
    global _cached_manifest_path, _cached_gene_names
    resolved = os.path.abspath(manifest_path or DEFAULT_GENE_MANIFEST_PATH)

    with _lock:
        if _cached_gene_names is not None and _cached_manifest_path == resolved:
            return list(_cached_gene_names)

        if not os.path.exists(resolved):
            raise FileNotFoundError(
                f"Authoritative 976-gene manifest not found at '{resolved}'."
            )

        with open(resolved, "r", encoding="utf-8") as f:
            names = [line.strip() for line in f if line.strip()]

        if len(names) != EXPECTED_GENE_COUNT:
            raise ValueError(
                f"Gene manifest '{resolved}' count mismatch: expected {EXPECTED_GENE_COUNT}, got {len(names)}."
            )
        if len(set(names)) != EXPECTED_GENE_COUNT:
            raise ValueError(
                f"Gene manifest '{resolved}' contains duplicate gene identifiers."
            )

        actual_sha = compute_gene_order_sha256(names)
        if actual_sha != EXPECTED_GENE_ORDER_SHA256:
            raise ValueError(
                f"Gene manifest '{resolved}' SHA256 mismatch: expected {EXPECTED_GENE_ORDER_SHA256}, got {actual_sha}."
            )

        _cached_manifest_path = resolved
        _cached_gene_names = list(names)
        return list(names)


def validate_gene_expression_order(
    gene_names: Sequence[str],
    *,
    expected_names: Optional[Sequence[str]] = None,
    expected_sha256: Optional[str] = EXPECTED_GENE_ORDER_SHA256,
    context: str = "",
) -> List[str]:
    """Validate that supplied gene identifiers match the exact 976-gene training ordering.

    Raises:
        ValueError: If gene count, identifiers, uniqueness, or ordering mismatch.
    """
    prefix = f"[{context}] " if context else ""
    if gene_names is None or isinstance(gene_names, (str, bytes)):
        raise ValueError(f"{prefix}gene_names must be an ordered sequence of {EXPECTED_GENE_COUNT} gene identifiers.")

    clean_names = [str(g).strip() for g in gene_names]
    ref_names = (
        [str(g).strip() for g in expected_names]
        if expected_names is not None
        else get_authoritative_gene_names()
    )

    if len(clean_names) != len(ref_names) or len(clean_names) != EXPECTED_GENE_COUNT:
        raise ValueError(
            f"{prefix}Gene identifier count mismatch: expected {EXPECTED_GENE_COUNT}, got {len(clean_names)}."
        )

    if any(not g or g.lower() in ("nan", "none") for g in clean_names):
        raise ValueError(f"{prefix}Gene identifier list contains empty or invalid entries.")

    if len(set(clean_names)) != EXPECTED_GENE_COUNT:
        raise ValueError(f"{prefix}Gene identifier list contains duplicate gene entries.")

    if clean_names != ref_names:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(clean_names, ref_names)) if a != b),
            0,
        )
        raise ValueError(
            f"{prefix}Incompatible gene-expression ordering detected at index {first_diff}: "
            f"expected '{ref_names[first_diff]}', got '{clean_names[first_diff]}'."
        )

    if expected_sha256 is not None:
        actual_sha = compute_gene_order_sha256(clean_names)
        if actual_sha != str(expected_sha256):
            raise ValueError(
                f"{prefix}Gene-order SHA256 mismatch: expected {expected_sha256}, got {actual_sha}."
            )

    return clean_names
