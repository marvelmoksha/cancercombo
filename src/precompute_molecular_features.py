#!/usr/bin/env python3
"""
precompute_molecular_features.py - DGX-Reproducible Generic Molecular Preprocessing & Scaler Fitting Pipeline

Decoupled Architecture:
  Stage 1 (Generic Feature Extraction):
    Extracts all unique drugs from the root combination dataset (e.g. data/DrugCombination_with_NSC_ID.zip).
    Computes 1024-bit ECFP4 Morgan fingerprints (radius 2) and 200 continuous RDKit descriptors (implicit hydrogens).
    Saves a reusable, unscaled molecular feature store (.pt and .pkl).
    Completely scenario-independent (no reliance on or automatic loading of any scenario split).

  Stage 2 (Scenario-Specific Scaler Fitting):
    Loads a specific scenario split (e.g. Scenario 1, 2, or 3).
    Extracts ONLY unique training drugs (split == 1).
    Fits DescriptorScaler strictly on training descriptors (and optional training pathway embeddings) to prevent leakage.
    Saves fitted scaler with SHA256 training NSC hash to .npz.

Usage:
  # Stage 1: Generic all-drug feature store extraction
  python precompute_molecular_features.py \
      --input_csv data/DrugCombination_with_NSC_ID.zip \
      --output_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt

  # Stage 2: Scenario-specific scaler fitting (e.g. for Scenario 3 benchmark)
  python fit_descriptor_scaler.py --scenario 3
  # or via precompute_molecular_features.py:
  python precompute_molecular_features.py \
      --mode fit_scaler \
      --split_csv data/splits/scenario3_drug_60_20_20.csv \
      --feature_file data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt \
      --scaler_output checkpoints/drugcell_crossattention/descriptor_scaler_s3.npz
"""

import os
for _k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_k] = "1"

from helpers import enforce_single_thread
enforce_single_thread()

import sys
import re
import argparse
import logging
import zipfile
import pickle
import torch
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Union, Optional

import rdkit
from rdkit import Chem
from config import RAW_FEATURE_STORE_PATH
from preprocessor import (
    MolecularPreprocessor,
    PROTECTED_METALS,
    generate_molecular_features,
    get_preprocessing_metadata,
    get_shared_preprocessor,
    standardize_smiles_string,
)
from dataset import (
    DescriptorScaler,
    save_descriptor_scaler,
    compute_nsc_hash,
    load_precomputed_drug_features,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("FeaturePrecomputer")


def normalize_clean_nsc(nsc: Any) -> str:
    """Normalize raw NSC ID (int, float, or NSC-prefixed string) to clean identifier string."""
    if nsc is None:
        return ""
    if isinstance(nsc, float) and np.isnan(nsc):
        return ""
    raw = str(nsc).strip()
    if not raw or raw.lower() in ("nan", "none"):
        return ""
    cleaned = re.sub(r'^(NSC[-_]?)', '', raw, flags=re.IGNORECASE).strip()
    if re.fullmatch(r'\d+\.0+', cleaned):
        cleaned = cleaned.split('.', 1)[0]
    return cleaned


class ConflictingNSCSMILESError(ValueError):
    """Raised when an NSC identifier is associated with conflicting chemical structures."""

    def __init__(
        self,
        nsc_id: str,
        smiles_first: str,
        smiles_conflict: str,
        canonical_first: str,
        canonical_conflict: str,
        source_first: Optional[str] = None,
        source_conflict: Optional[str] = None,
    ):
        self.nsc_id = nsc_id
        self.smiles_first = smiles_first
        self.smiles_conflict = smiles_conflict
        self.canonical_first = canonical_first
        self.canonical_conflict = canonical_conflict
        self.source_first = source_first
        self.source_conflict = source_conflict

        src_first_str = f" at {source_first}" if source_first else ""
        src_conf_str = f" at {source_conflict}" if source_conflict else ""
        msg = (
            f"Conflicting SMILES representations detected for NSC ID '{nsc_id}':\n"
            f"  First encountered:  {smiles_first!r} (canonical: {canonical_first!r}){src_first_str}\n"
            f"  Conflicting record: {smiles_conflict!r} (canonical: {canonical_conflict!r}){src_conf_str}\n"
            f"Chemical structures differ. Preprocessing halted to avoid silent feature corruption."
        )
        super().__init__(msg)


class InvalidSMILESError(ValueError):
    """Raised when a SMILES string cannot be parsed by RDKit."""

    def __init__(self, smiles: str, nsc_id: Optional[str] = None, source: Optional[str] = None):
        self.smiles = smiles
        self.nsc_id = nsc_id
        self.source = source
        nsc_part = f" for NSC '{nsc_id}'" if nsc_id else ""
        src_part = f" at {source}" if source else ""
        msg = f"Invalid or unparseable SMILES string{nsc_part}{src_part}: {smiles!r}"
        super().__init__(msg)


def validate_nsc_id(nsc: Any, source: Optional[str] = None) -> str:
    """Validate and normalize NSC identifier.

    Enforces that NSC identifiers are strictly numeric digits after normalization.

    Raises:
        ValueError: If nsc is None, empty, NaN, or non-numeric.
    """
    if nsc is None or (isinstance(nsc, float) and np.isnan(nsc)):
        src_info = f" at {source}" if source else ""
        raise ValueError(f"Missing or NaN NSC identifier{src_info}.")
    clean = normalize_clean_nsc(nsc)
    if not clean:
        src_info = f" at {source}" if source else ""
        raise ValueError(f"Empty or missing NSC identifier after normalization{src_info}: raw={nsc!r}")
    if not clean.isdigit():
        src_info = f" at {source}" if source else ""
        raise ValueError(f"Malformed non-numeric NSC identifier{src_info}: raw={nsc!r}, clean={clean!r}")
    return clean


def canonicalize_smiles(
    smiles: str,
    nsc_id: Optional[str] = None,
    source: Optional[str] = None,
    cache: Optional[Dict[str, str]] = None,
) -> str:
    """Parse SMILES with RDKit and return standard canonical SMILES preserving stereochemistry and salts.

    Args:
        smiles: Raw input SMILES string.
        nsc_id: Optional NSC ID for error reporting.
        source: Optional source identifier for error reporting.
        cache: Optional dictionary cache of raw -> canonical SMILES.

    Returns:
        str: Standard RDKit canonical SMILES string.

    Raises:
        InvalidSMILESError: If smiles is empty or cannot be parsed by RDKit.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise InvalidSMILESError(smiles=str(smiles), nsc_id=nsc_id, source=source)
    smiles_clean = smiles.strip()
    if cache is not None and smiles_clean in cache:
        return cache[smiles_clean]

    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles_clean)
    if mol is None:
        raise InvalidSMILESError(smiles=smiles_clean, nsc_id=nsc_id, source=source)

    canonical = Chem.MolToSmiles(mol, canonical=True)
    if cache is not None:
        cache[smiles_clean] = canonical
    return canonical


class NSCMoleculeRecord:
    """Stores the authoritative molecular record for an NSC identifier."""

    def __init__(
        self,
        nsc_id: str,
        raw_smiles: str,
        canonical_smiles: str,
        source: Optional[str] = None,
    ):
        self.nsc_id = nsc_id
        self.raw_smiles = raw_smiles
        self.canonical_smiles = canonical_smiles
        self.source = source
        self.observation_count: int = 1
        self.alternate_raw_smiles: List[str] = []


class NSCSMILESValidator:
    """Manages consistent NSC-to-SMILES registration with chemical identity verification."""

    def __init__(self, use_canonical_for_output: bool = False):
        self.use_canonical_for_output = use_canonical_for_output
        self._records: Dict[str, NSCMoleculeRecord] = {}
        self._canonical_cache: Dict[str, str] = {}
        self.total_records_inspected: int = 0
        self.duplicate_records_validated: int = 0
        self.alternate_syntax_count: int = 0

    def register(
        self,
        raw_nsc: Any,
        raw_smiles: Any,
        count: int = 1,
        source: Optional[str] = None,
    ) -> None:
        """Register and validate an NSC-to-SMILES observation.

        Args:
            raw_nsc: Raw NSC identifier (int, float, string).
            raw_smiles: Raw SMILES string.
            count: Number of duplicate occurrences of this exact pair.
            source: Diagnostic location info (e.g. file and row index).
        """
        if count <= 0:
            return

        self.total_records_inspected += count

        # 1. Validate and clean NSC ID
        clean_nsc = validate_nsc_id(raw_nsc, source=source)

        # 2. Validate and canonicalize SMILES
        if raw_smiles is None or (isinstance(raw_smiles, float) and np.isnan(raw_smiles)):
            raise InvalidSMILESError(smiles=str(raw_smiles), nsc_id=clean_nsc, source=source)

        smi_str = str(raw_smiles).strip()
        canonical_smi = canonicalize_smiles(
            smi_str, nsc_id=clean_nsc, source=source, cache=self._canonical_cache
        )

        # 3. Check for existing registration
        if clean_nsc not in self._records:
            self._records[clean_nsc] = NSCMoleculeRecord(
                nsc_id=clean_nsc,
                raw_smiles=smi_str,
                canonical_smiles=canonical_smi,
                source=source,
            )
            if count > 1:
                self._records[clean_nsc].observation_count = count
                self.duplicate_records_validated += (count - 1)
            return

        # NSC already registered -> duplicate observation across records/batches
        existing = self._records[clean_nsc]
        existing.observation_count += count
        self.duplicate_records_validated += count

        # Verify canonical structure equality
        if existing.canonical_smiles != canonical_smi:
            raise ConflictingNSCSMILESError(
                nsc_id=clean_nsc,
                smiles_first=existing.raw_smiles,
                smiles_conflict=smi_str,
                canonical_first=existing.canonical_smiles,
                canonical_conflict=canonical_smi,
                source_first=existing.source,
                source_conflict=source,
            )

        # If canonical structures match but raw strings differ
        if existing.raw_smiles != smi_str and smi_str not in existing.alternate_raw_smiles:
            existing.alternate_raw_smiles.append(smi_str)
            self.alternate_syntax_count += count
            logger.debug(
                f"NSC '{clean_nsc}': duplicate observation with alternative SMILES syntax "
                f"(raw: {smi_str!r}, primary: {existing.raw_smiles!r}, canonical: {canonical_smi!r})"
            )

    def get_nsc_map(self) -> Dict[str, str]:
        """Return clean NSC ID -> SMILES dictionary."""
        if self.use_canonical_for_output:
            return {nsc: rec.canonical_smiles for nsc, rec in self._records.items()}
        else:
            return {nsc: rec.raw_smiles for nsc, rec in self._records.items()}

    def get_summary(self) -> Dict[str, Any]:
        return {
            "total_records_inspected": self.total_records_inspected,
            "unique_drugs_mapped": len(self._records),
            "duplicate_records_validated": self.duplicate_records_validated,
            "alternate_syntax_count": self.alternate_syntax_count,
        }


def extract_unique_drugs(input_path: str, use_canonical: bool = False) -> Dict[str, str]:
    """Extract validated mapping of NSC ID -> SMILES string for all unique drugs in the dataset.

    Operates strictly on the provided input dataset (CSV or ZIP).
    Validates chemical structure consistency across duplicate NSC observations.
    Fails loudly if unparseable SMILES, malformed non-numeric NSCs, conflicting structures,
    or NSCs without any valid SMILES are encountered.

    Args:
        input_path: Path to CSV or ZIP archive.
        use_canonical: Whether to return canonical SMILES (True) or primary raw SMILES (False).

    Returns:
        Dict[str, str]: Dictionary mapping clean numeric NSC ID to SMILES string.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: '{input_path}'")

    validator = NSCSMILESValidator(use_canonical_for_output=use_canonical)

    named_dfs: List[Tuple[str, pd.DataFrame]] = []
    if input_path.endswith(".zip"):
        with zipfile.ZipFile(input_path, "r") as z:
            csv_files = [f for f in z.namelist() if f.endswith(".csv")]
            if not csv_files:
                raise ValueError("No CSV found in ZIP archive.")
            for csv_file in csv_files:
                with z.open(csv_file) as f:
                    named_dfs.append((csv_file, pd.read_csv(f)))
    else:
        named_dfs.append((os.path.basename(input_path), pd.read_csv(input_path)))

    schema_pairs = [
        # 1. Authoritative schema: nsc_a, smiles_a, nsc_b, smiles_b
        ("nsc_a", "smiles_a"),
        ("nsc_b", "smiles_b"),
        # 2. Raw dataset schema: Drug1_NSC_ID, Drug1_SMILES, Drug2_NSC_ID, Drug2_SMILES
        ("Drug1_NSC_ID", "Drug1_SMILES"),
        ("Drug2_NSC_ID", "Drug2_SMILES"),
        # 3. Generic pair schema: drug1, smiles1, drug2, smiles2
        ("drug1", "smiles1"),
        ("drug2", "smiles2"),
    ]

    all_observed_nscs: Dict[str, str] = {}
    nscs_with_missing_smiles: Dict[str, str] = {}

    for source_name, df in named_dfs:
        for col_nsc, col_smi in schema_pairs:
            if col_nsc in df.columns and col_smi in df.columns:
                # Check for malformed rows where SMILES is present but NSC is missing
                invalid_nsc_mask = df[col_nsc].isna() & df[col_smi].notna() & (df[col_smi].astype(str).str.strip() != "")
                if invalid_nsc_mask.any():
                    first_bad_idx = int(invalid_nsc_mask.idxmax())
                    raise ValueError(
                        f"Missing NSC identifier in {source_name}:{col_nsc} at row {first_bad_idx} "
                        f"where SMILES is present ({df.loc[first_bad_idx, col_smi]!r})."
                    )

                # Track all observed NSCs in this column
                nsc_series = df[col_nsc].dropna()
                if not nsc_series.empty:
                    first_nsc_df = df[[col_nsc]].reset_index().dropna(subset=[col_nsc]).drop_duplicates(subset=[col_nsc])
                    for _, row in first_nsc_df.iterrows():
                        clean_nsc = normalize_clean_nsc(row[col_nsc])
                        if clean_nsc and clean_nsc not in all_observed_nscs:
                            all_observed_nscs[clean_nsc] = f"{source_name}:{col_nsc}:row_{row['index']}"

                # Track rows where NSC is present but SMILES is missing/empty
                missing_smi_mask = df[col_nsc].notna() & (df[col_smi].isna() | (df[col_smi].astype(str).str.strip() == ""))
                if missing_smi_mask.any():
                    missing_df = df.loc[missing_smi_mask, [col_nsc]].reset_index().drop_duplicates(subset=[col_nsc])
                    for _, row in missing_df.iterrows():
                        clean_nsc = normalize_clean_nsc(row[col_nsc])
                        if clean_nsc and clean_nsc not in nscs_with_missing_smiles:
                            nscs_with_missing_smiles[clean_nsc] = f"{source_name}:{col_nsc}:row_{row['index']}"

                # Filter down to rows where both NSC and SMILES are valid and non-empty
                valid_mask = df[col_nsc].notna() & df[col_smi].notna() & (df[col_smi].astype(str).str.strip() != "")
                sub = df.loc[valid_mask, [col_nsc, col_smi]]
                if sub.empty:
                    continue

                # Calculate each NSC-SMILES pair's count and first source-row index together
                sub_with_idx = sub.reset_index()
                aggregated = (
                    sub_with_idx.groupby([col_nsc, col_smi], observed=False, as_index=False)
                    .agg(count=(col_nsc, "size"), first_idx=("index", "first"))
                )

                for _, row in aggregated.iterrows():
                    raw_nsc = row[col_nsc]
                    raw_smi = row[col_smi]
                    count = int(row["count"])
                    first_idx = int(row["first_idx"])
                    source_label = f"{source_name}:{col_nsc}:row_{first_idx}"
                    validator.register(
                        raw_nsc=raw_nsc,
                        raw_smiles=raw_smi,
                        count=count,
                        source=source_label,
                    )

    nsc_map = validator.get_nsc_map()

    # Verify that every observed NSC has at least one valid SMILES
    unmapped_nscs = set(all_observed_nscs.keys()) - set(nsc_map.keys())
    if unmapped_nscs:
        details = [f"NSC '{nsc}' (first observed at {all_observed_nscs[nsc]})" for nsc in sorted(unmapped_nscs)]
        raise ValueError(
            f"Dataset contains {len(unmapped_nscs)} NSC identifier(s) with no valid SMILES representation:\n  "
            + "\n  ".join(details)
        )

    # Log summary of partially missing observations that were successfully resolved
    partially_missing = set(nscs_with_missing_smiles.keys()) & set(nsc_map.keys())
    if partially_missing:
        logger.info(
            f"Verified that {len(partially_missing)} NSC(s) with partially missing SMILES observations "
            f"possess valid SMILES in other rows (e.g. {sorted(list(partially_missing))[:5]})."
        )

    summary = validator.get_summary()
    logger.info(
        f"Extracted {summary['unique_drugs_mapped']} unique drugs from '{input_path}' "
        f"(inspected: {summary['total_records_inspected']}, "
        f"validated duplicates: {summary['duplicate_records_validated']}, "
        f"alternate syntax: {summary['alternate_syntax_count']})."
    )
    return nsc_map


def extract_drugs_and_train_nscs(input_path: str, split_csv: Optional[str] = None) -> Tuple[Dict[str, str], List[str]]:
    """Legacy compatibility helper extracting drugs and optional training NSCs if an explicit split_csv is provided.
    
    NOTE: NEVER silently falls back to any scenario split file if split_csv is not provided.
    """
    nsc_map = extract_unique_drugs(input_path)
    train_nsc_set = set()

    split_df = None
    if split_csv and os.path.exists(split_csv):
        split_df = pd.read_csv(split_csv)
    else:
        # Check if the input file itself contains a split column
        try:
            if input_path.endswith(".zip"):
                with zipfile.ZipFile(input_path, "r") as z:
                    dfs = [pd.read_csv(z.open(f)) for f in z.namelist() if f.endswith(".csv")]
                    if dfs and "split" in dfs[0].columns:
                        split_df = pd.concat(dfs, ignore_index=True)
            else:
                raw_head = pd.read_csv(input_path, nrows=5)
                if "split" in raw_head.columns:
                    split_df = pd.read_csv(input_path)
        except Exception:
            pass

    if split_df is not None and "split" in split_df.columns:
        train_rows = split_df[split_df["split"] == 1]
        for col in ["nsc_a", "nsc_b", "Drug1_NSC_ID", "Drug2_NSC_ID", "drug1", "drug2"]:
            if col in train_rows.columns:
                for val in train_rows[col].dropna():
                    clean_k = normalize_clean_nsc(val)
                    if clean_k and clean_k in nsc_map:
                        train_nsc_set.add(clean_k)

    train_nsc_list = sorted(list(train_nsc_set))
    return nsc_map, train_nsc_list


def generate_standardization_audit_csv(
    input_csv: str,
    audit_csv_path: str = "molecular_standardization_audit.csv",
) -> pd.DataFrame:
    """Audit molecular standardization across all unique drugs and save CSV of Raw vs Standardized SMILES."""
    nsc_map = extract_unique_drugs(input_csv)
    rows = []
    for nsc_id in sorted(nsc_map.keys(), key=lambda x: (int(x) if x.isdigit() else 0, x)):
        raw_smi = nsc_map[nsc_id]
        raw_mol = Chem.MolFromSmiles(raw_smi)
        raw_can = Chem.MolToSmiles(raw_mol, canonical=True) if raw_mol is not None else raw_smi
        protected = bool(raw_mol is not None and any(a.GetSymbol() in PROTECTED_METALS for a in raw_mol.GetAtoms()))
        std_smi, _ = standardize_smiles_string(raw_smi)
        std_mol = Chem.MolFromSmiles(std_smi)
        std_can = Chem.MolToSmiles(std_mol, canonical=True) if std_mol is not None else std_smi
        changed = bool((not protected) and (std_can != raw_can))
        rows.append(
            {
                "NSC": nsc_id,
                "Raw_SMILES": raw_smi,
                "Canonical_Raw_SMILES": raw_can,
                "Standardized_SMILES": std_smi,
                "Protected_Metal": protected,
                "Changed": changed,
            }
        )
    df_audit = pd.DataFrame(rows)
    parent_dir = os.path.dirname(os.path.abspath(audit_csv_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    df_audit.to_csv(audit_csv_path, index=False)
    changed_df = df_audit[df_audit["Changed"]]
    logger.info(
        f"Molecular standardization audit saved to '{audit_csv_path}' "
        f"({len(changed_df)}/{len(df_audit)} drugs changed after LargestFragmentChooser+Uncharger)."
    )
    return df_audit


def precompute_molecular_features(
    input_csv: str,
    output_file: str,
    morgan_bits: int = 1024,
    morgan_radius: int = 2,
    n_descriptors: int = 200,
) -> Dict[str, Dict[str, Any]]:
    """Stage 1: Precompute scenario-independent raw molecular feature store for all unique drugs.
    
    Extracts all unique drugs from input_csv, generates 1024-bit ECFP4 Morgan fingerprints (r=2) and
    200 continuous RDKit descriptors with sanitization (+/-Inf -> NaN, finite values clipped to [-1e6, 1e6]).
    Fails loudly if distinct NSC IDs collapse to identical (Morgan + 200-D descriptor) representations.
    
    Contains NO scenario-dependent imputation (no median over drugs, no 0.0 filling of undefined descriptors).
    Undefined descriptor values remain NaN, to be imputed strictly with TRAIN-only statistics by DescriptorScaler.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    nsc_map = extract_unique_drugs(input_csv)
    if not nsc_map:
        raise ValueError(f"No valid drug mappings found in '{input_csv}'.")

    preprocessor = get_shared_preprocessor(
        morgan_nbits=morgan_bits,
        morgan_radius=morgan_radius,
        n_descriptors=n_descriptors,
    )
    logger.info(f"Precomputing raw Morgan ({morgan_bits}-bit, r={morgan_radius}) and RDKit descriptors for {len(nsc_map)} drugs...")

    # Build finalized raw feature store using shared molecular feature generator
    feature_store: Dict[str, Dict[str, Any]] = {}
    seen_combined_vectors: Dict[Tuple[Any, ...], str] = {}
    duplicate_pairs: List[Tuple[str, str]] = []
    for idx, (nsc_id, smiles) in enumerate(nsc_map.items()):
        morgan, clean_desc = generate_molecular_features(
            smiles,
            morgan_nbits=morgan_bits,
            morgan_radius=morgan_radius,
            n_descriptors=n_descriptors,
            raise_on_invalid=True,
            preprocessor=preprocessor,
        )

        # Verify no distinct NSCs produce identical combined (Morgan + 200-D descriptor) feature vectors
        desc_sig = tuple(None if np.isnan(x) else float(x) for x in clean_desc.astype(np.float32))
        morgan_sig = tuple(int(x) for x in morgan.astype(np.int8))
        combined_sig = (morgan_sig, desc_sig)
        if combined_sig in seen_combined_vectors:
            duplicate_pairs.append((seen_combined_vectors[combined_sig], nsc_id))
        else:
            seen_combined_vectors[combined_sig] = nsc_id

        morgan_t = torch.from_numpy(morgan.astype(np.float32))
        desc_t = torch.from_numpy(clean_desc.astype(np.float32))

        feat_entry = {
            "morgan": morgan_t,
            "descriptors": desc_t
        }

        # Key by clean NSC ID, prefixed NSC-ID, raw SMILES, and canonical SMILES
        feature_store[nsc_id] = feat_entry
        feature_store[f"NSC-{nsc_id}"] = feat_entry
        feature_store[smiles] = feat_entry
        mol_temp = Chem.MolFromSmiles(smiles)
        if mol_temp is not None:
            can_temp = Chem.MolToSmiles(mol_temp, canonical=True)
            if can_temp != smiles:
                feature_store[can_temp] = feat_entry

    if duplicate_pairs:
        logger.error(f"Duplicate molecular representations detected across distinct NSCs: {duplicate_pairs}")
        raise ValueError(
            f"Duplicate (Morgan + 200-D descriptor) molecular representations found across distinct NSC IDs: {duplicate_pairs}"
        )

    metadata = get_preprocessing_metadata(
        morgan_nbits=morgan_bits,
        morgan_radius=morgan_radius,
        n_descriptors=n_descriptors,
        preprocessor=preprocessor,
    )
    feature_store["metadata"] = metadata
    feature_store["__metadata__"] = metadata

    # Save to PyTorch .pt
    torch.save(feature_store, output_file)
    logger.info(f"Successfully saved generic feature store to '{output_file}' ({len(feature_store)} unique keys).")

    # Save to Pickle .pkl
    pkl_file = output_file.replace(".pt", ".pkl")
    with open(pkl_file, "wb") as f:
        pickle.dump(feature_store, f)
    logger.info(f"Successfully saved Pickle feature store to '{pkl_file}'.")

    return feature_store


def fit_scenario_scaler(
    split_csv: Union[str, pd.DataFrame],
    feature_store_or_path: Union[str, Dict[str, Dict[str, Any]]],
    scaler_output: str,
    pathway_store: Optional[Dict[str, Any]] = None,
) -> DescriptorScaler:
    """Stage 2: Fit DescriptorScaler (and optional Pathway z-score scaler) strictly on training drugs (split == 1)."""
    os.makedirs(os.path.dirname(os.path.abspath(scaler_output)), exist_ok=True)

    # 1. Load feature store if path provided
    if isinstance(feature_store_or_path, str):
        feature_store = load_precomputed_drug_features(feature_store_or_path)
    else:
        feature_store = feature_store_or_path

    # 2. Load split CSV and identify unique Train NSCs (split == 1) ONLY
    if isinstance(split_csv, pd.DataFrame):
        split_df = split_csv
    elif not os.path.exists(split_csv):
        raise FileNotFoundError(f"Scenario split CSV missing at: '{split_csv}'")
    else:
        split_df = pd.read_csv(split_csv)

    if "split" not in split_df.columns:
        raise ValueError("Split table does not contain required 'split' column!")

    from dataset import extract_scenario_nscs
    train_nsc_list, val_nsc_list, test_nsc_list = extract_scenario_nscs(split_df)
    if len(train_nsc_list) == 0:
        raise ValueError("No training rows (split == 1) found in split table!")

    logger.info(f"Identified {len(train_nsc_list)} unique TRAIN drugs (split == 1) (VAL: {len(val_nsc_list)}, TEST: {len(test_nsc_list)}).")

    # 3. Fit DescriptorScaler strictly on training drugs using explicit NSC mapping
    scaler = DescriptorScaler()
    scaler.fit_from_feature_store(feature_store, train_nsc_list)
    if pathway_store is not None:
        scaler.fit_pathway_from_store(pathway_store, train_nsc_list)

    # 4. Persist with SHA256 training NSC hash
    save_descriptor_scaler(scaler, scaler_output, train_nsc_ids=train_nsc_list)
    logger.info(f"Successfully saved scenario-specific DescriptorScaler to '{scaler_output}' (Hash: {compute_nsc_hash(train_nsc_list)[:12]}...).")
    return scaler


def precompute_and_save_pipeline(
    input_csv: str,
    output_file: str,
    scaler_output: Optional[str] = None,
    split_csv: Optional[str] = None,
    morgan_bits: int = 1024,
    morgan_radius: int = 2,
    n_descriptors: int = 200,
    pathway_store: Optional[Dict[str, Any]] = None,
):
    """Complete pipeline: generates generic feature store, and optionally fits scenario scaler if split_csv provided."""
    feature_store = precompute_molecular_features(
        input_csv=input_csv,
        output_file=output_file,
        morgan_bits=morgan_bits,
        morgan_radius=morgan_radius,
        n_descriptors=n_descriptors
    )

    if scaler_output is not None and split_csv is not None:
        fit_scenario_scaler(
            split_csv=split_csv,
            feature_store_or_path=feature_store,
            scaler_output=scaler_output,
            pathway_store=pathway_store,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Generic Molecular Feature Extraction & Scenario Scaler Fitting for CancerCombo"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="features",
        choices=["features", "fit_scaler", "all"],
        help="Execution mode: 'features' (generic all-drug feature extraction), 'fit_scaler' (scenario-specific scaler fitting), or 'all'."
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default="data/DrugCombination_with_NSC_ID.zip",
        help="Path to input raw dataset CSV or ZIP."
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default=RAW_FEATURE_STORE_PATH,
        help="Path to output .pt feature store."
    )
    parser.add_argument(
        "--split_csv",
        type=str,
        default=None,
        help="Path to scenario split CSV (required for 'fit_scaler' mode)."
    )
    parser.add_argument(
        "--feature_file",
        type=str,
        default=None,
        help="Path to existing feature store for 'fit_scaler' mode (defaults to --output_file)."
    )
    parser.add_argument(
        "--scaler_output",
        type=str,
        default="checkpoints/drugcell_crossattention/descriptor_scaler_s3.npz",
        help="Path to output .npz scaler file."
    )
    parser.add_argument("--morgan_bits", type=int, default=1024, help="Morgan fingerprint bits.")
    parser.add_argument("--morgan_radius", type=int, default=2, help="Morgan radius (ECFP4=2).")
    parser.add_argument("--n_descriptors", type=int, default=200, help="Number of continuous RDKit descriptors.")
    parser.add_argument("--audit_csv", type=str, default=None, help="Optional path to save standardization audit CSV.")
    args = parser.parse_args()

    if args.audit_csv:
        generate_standardization_audit_csv(args.input_csv, args.audit_csv)

    if args.mode == "features":
        precompute_molecular_features(
            input_csv=args.input_csv,
            output_file=args.output_file,
            morgan_bits=args.morgan_bits,
            morgan_radius=args.morgan_radius,
            n_descriptors=args.n_descriptors,
        )
        if args.split_csv and args.scaler_output:
            fit_scenario_scaler(
                split_csv=args.split_csv,
                feature_store_or_path=args.output_file,
                scaler_output=args.scaler_output
            )

    elif args.mode == "fit_scaler":
        if not args.split_csv:
            raise ValueError("--split_csv is required when running in 'fit_scaler' mode.")
        feat_path = args.feature_file if args.feature_file else args.output_file
        fit_scenario_scaler(
            split_csv=args.split_csv,
            feature_store_or_path=feat_path,
            scaler_output=args.scaler_output
        )

    elif args.mode == "all":
        feat_store = precompute_molecular_features(
            input_csv=args.input_csv,
            output_file=args.output_file,
            morgan_bits=args.morgan_bits,
            morgan_radius=args.morgan_radius,
            n_descriptors=args.n_descriptors,
        )
        if args.split_csv and args.scaler_output:
            fit_scenario_scaler(
                split_csv=args.split_csv,
                feature_store_or_path=feat_store,
                scaler_output=args.scaler_output
            )
        else:
            logger.info("Mode 'all' completed feature extraction. Scaler fitting skipped (no --split_csv provided).")


if __name__ == "__main__":
    main()
