import os
import re
import json
import ast
import pickle
import logging
import warnings
import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from preprocessor import MolecularPreprocessor
from config import RAW_FEATURE_STORE_PATH
from typing import List, Dict, Tuple, Any, Optional, Sequence
from descriptor_schema import (
    validate_descriptor_schema as _validate_descriptor_schema,
    validate_feature_store_schema as _validate_feature_store_schema,
    validate_scaler_schema as _validate_scaler_schema,
    get_feature_schema_version,
    EXPECTED_DESCRIPTOR_SHA256,
    EXPECTED_DESCRIPTOR_COUNT,
)
from gene_schema import (
    EXPECTED_GENE_COUNT,
    EXPECTED_GENE_ORDER_SHA256,
    get_authoritative_gene_names,
    validate_gene_expression_order,
)

def _parse_list_or_json(val: Any) -> Any:
    """Parse a value into a list or numpy array, handling JSON strings, ast literal strings, and delimiter splits."""
    if val is None:
        return None
    if isinstance(val, (list, tuple, np.ndarray)):
        return list(val)
    if isinstance(val, (int, float, np.number)):
        return [float(val)]
    if isinstance(val, str):
        val_str = val.strip()
        if not val_str:
            return None
        # 1. Try json.loads
        try:
            res = json.loads(val_str)
            if isinstance(res, (list, tuple)):
                return list(res)
            if isinstance(res, (int, float)):
                return [float(res)]
        except Exception:
            pass
        # 2. Try ast.literal_eval
        try:
            res = ast.literal_eval(val_str)
            if isinstance(res, (list, tuple)):
                return list(res)
            if isinstance(res, (int, float)):
                return [float(res)]
        except Exception:
            pass
        # 3. Try splitting by comma
        cleaned = val_str.strip("[]() ")
        if cleaned:
            try:
                items = [float(x.strip()) for x in cleaned.split(",") if x.strip()]
                if items:
                    return items
            except Exception:
                pass
    return val


def _to_tensor(x: Any, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype) if x.dtype != dtype else x
    return torch.tensor(x, dtype=dtype)


def _normalize_alnum(name: Any) -> str:
    """Return uppercase alphanumeric representation of a cell-line identifier."""
    return re.sub(r'[^A-Z0-9]', '', str(name).upper())


def convert_cell_name(cell: str) -> str:
    """Normalize a cell-line name using DeepSynBa's NCI-ALMANAC -> NCI-60 GEX rules.

    Reproduces DeepSynBa's ``NciAlmanacDataset.convert_cell_name()`` in exact order:
      1. ``'-' -> '_'``
      2. ``'/ATCC' -> ''``
      3. ``' ' -> ''``
      4. ``'(TB)' -> ''``
      5. ``'MDA_MB_468' -> 'MDA_N'``
      6. ``'NCI/' -> 'NCI_'``
      7. ``'RXF393' -> 'RXF_393'``
      8. ``'T_47D' -> 'T47D'``

    Also normalizes separator/case variants of ``MDA-MB-468`` (e.g. ``MDAMB468``,
    ``mda-mb-468``, ``MDA MB 468``) and ``MDA_N`` to ``MDA_N``.
    """
    if cell is None:
        return ""
    s = str(cell).strip()
    if not s:
        return ""
    s = s.replace('-', '_').replace('/ATCC', '')
    s = s.replace(' ', '').replace('(TB)', '').replace('MDA_MB_468', 'MDA_N').replace('NCI/', 'NCI_')
    s = s.replace('RXF393', 'RXF_393').replace('T_47D', 'T47D')
    if _normalize_alnum(s) in ('MDAMB468', 'MDAN'):
        return 'MDA_N'
    return s


def build_known_cells_map(known_gex_dict: Optional[Dict[str, np.ndarray]]) -> Dict[str, str]:
    """Build normalized-key -> canonical-name lookup preserving existing 59 cell names and mapping MDA-MB-468 -> MDA_N."""
    known_cells_map: Dict[str, str] = {}
    if not known_gex_dict:
        return known_cells_map
    for k in known_gex_dict.keys():
        norm_k = _normalize_alnum(k)
        if not norm_k or norm_k in ('MDAMB468', 'MDAN'):
            continue
        known_cells_map[norm_k] = k
    if 'MDA_N' in known_gex_dict:
        known_cells_map['MDAN'] = 'MDA_N'
        known_cells_map['MDAMB468'] = 'MDA_N'
    elif 'MDAN' in known_gex_dict:
        known_cells_map['MDAN'] = 'MDAN'
        known_cells_map['MDAMB468'] = 'MDAN'
    return known_cells_map


def load_nci60_gex(
    csv_path: str = "data/features/NCI-60_landmark_gex.csv",
    target_dim: int = 976,
    expected_gene_names: Optional[Sequence[str]] = None,
    validate_gene_order: bool = True,
) -> Dict[str, np.ndarray]:
    """Load cell line gene expression matrix from NCI-60 CSV file.

    Args:
        csv_path: Path to NCI-60 gene expression CSV file.
        target_dim: Expected dimension size (for validation only).
        expected_gene_names: Optional explicit ordered gene identifier sequence.
        validate_gene_order: If True and target_dim == 976 (or expected_gene_names provided),
            validates exact ordered gene identifiers against the training manifest.

    Returns:
        Dict[str, np.ndarray]: Dict mapping cell line names to float32 expression vectors.

    Raises:
        FileNotFoundError: If csv_path does not exist.
        ValueError: If loading fails, gene identifiers/order mismatch, dimensions mismatch,
            or no cell lines are loaded.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Required NCI-60 gene expression file not found at '{csv_path}'.")
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        raise ValueError(f"Failed to read NCI-60 gene expression CSV at '{csv_path}': {exc}") from exc

    if df.shape[1] < 2 or df.empty:
        raise ValueError(f"NCI-60 gene expression CSV at '{csv_path}' is empty or missing cell line columns.")

    # First column is ordered gene identifiers; validate exact order against training manifest
    if validate_gene_order and (target_dim == EXPECTED_GENE_COUNT or expected_gene_names is not None):
        raw_gene_col = df.iloc[:, 0].tolist()
        if any(pd.isna(g) for g in raw_gene_col):
            raise ValueError(f"NCI-60 gene expression CSV at '{csv_path}' contains missing gene identifiers.")
        csv_gene_names = [str(g).strip() for g in raw_gene_col]
        validate_gene_expression_order(
            csv_gene_names,
            expected_names=expected_gene_names,
            expected_sha256=(
                EXPECTED_GENE_ORDER_SHA256 if expected_gene_names is None else None
            ),
            context=f"NCI-60 GEX '{csv_path}'",
        )

    # Remaining columns are canonical cell line names
    cell_lines = df.columns[1:]
    # Replace missing gene-expression values with constant 0.0 (matching DeepSynBa torch.nan_to_num)
    df[cell_lines] = df[cell_lines].fillna(0.0)

    gex_dict = {}
    for cell in cell_lines:
        if not pd.api.types.is_numeric_dtype(df[cell]) or pd.api.types.is_bool_dtype(df[cell]):
            raise ValueError(f"Expression column {cell!r} must contain numeric, non-boolean measurements.")
        vec = df[cell].values.astype(np.float32)
        if target_dim and len(vec) != target_dim:
            raise ValueError(f"Gene expression vector for {cell} has dimension {len(vec)}, expected {target_dim}")
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Gene expression vector for {cell} contains non-finite values after imputation.")

        # Map canonical name and normalized name
        gex_dict[cell] = vec
        norm_key = _normalize_alnum(cell)
        gex_dict[norm_key] = vec

    # Alias MDA-MB-468 and its normalized variants directly to the existing MDA_N 976-D profile
    if 'MDA_N' in gex_dict:
        mda_n_vec = gex_dict['MDA_N']
        for alias in ('MDA-MB-468', 'MDA_MB_468', 'MDAMB468'):
            gex_dict[alias] = mda_n_vec

    if not gex_dict:
        raise ValueError(f"No cell line gene expression profiles loaded from '{csv_path}'.")
    return gex_dict


def resolve_cell_line(sample_str: str, known_cells_map: Dict[str, str]) -> Optional[str]:
    """Robustly extract biological cell line name from a complex Sample string and return canonical name.
    
    Args:
        sample_str: The full sample string (e.g., 'DrugA_DrugB_786-0', 'DrugA_DrugB_A549/ATCC', 'DrugA_DrugB_HL-60(TB)', 'DrugA_DrugB_MDA-MB-468')
        known_cells_map: Mapping from normalized cell line string to canonical cell line name.
        
    Returns:
        Optional[str]: The canonical cell line name if matched, else None.
    """
    if not isinstance(sample_str, str) or not sample_str.strip() or not known_cells_map:
        return None
    s_clean = re.sub(r'\(.*?\)', '', str(sample_str)).strip()
    s_clean = re.sub(r'/ATCC\b', '', s_clean, flags=re.IGNORECASE).strip()

    # Protect NCI/ADR-RES while handling provider slash suffixes on the cell token
    if '/' in s_clean and 'NCI/ADR' not in s_clean.upper():
        if '_' in s_clean:
            prefix, tail = s_clean.rsplit('_', 1)
            if '/' in tail:
                tail = tail.split('/', 1)[0].strip()
                s_clean = f"{prefix}_{tail}"
        else:
            s_clean = s_clean.split('/')[0].strip()

    norm_sample = _normalize_alnum(s_clean)
    norm_dsb = _normalize_alnum(convert_cell_name(sample_str))

    effective_map: Dict[str, str] = {}
    for k, v in known_cells_map.items():
        nk = _normalize_alnum(k)
        if nk:
            effective_map[nk] = v
    if 'MDAN' in effective_map and 'MDAMB468' not in effective_map:
        effective_map['MDAMB468'] = effective_map['MDAN']

    # Sort normalized keys by length descending to match longest cell line name first (preventing prefix collision)
    sorted_keys = sorted(effective_map.keys(), key=len, reverse=True)
    for norm_k in sorted_keys:
        if norm_sample.endswith(norm_k) or norm_dsb == norm_k:
            return effective_map[norm_k]

    return None


def match_cell_line(sample_str: str, known_cells_map: Dict[str, str]) -> Optional[str]:
    """Alias to resolve_cell_line for backward compatibility."""
    return resolve_cell_line(sample_str, known_cells_map)


def lookup_cell_line_gex(
    cell_name: str,
    cell_line_features: Dict[str, np.ndarray],
    target_dim: int = 976,
) -> np.ndarray:
    """Look up a cell line's 976-D gene expression vector using consistent DeepSynBa/DoseWeave normalization.

    Raises KeyError if unmatched (never zero-pads) and ValueError on dimension/finiteness mismatch.
    """
    if not isinstance(cell_name, str) or not cell_name.strip():
        raise KeyError(f"Cell line features for '{cell_name}' not found. Do not zero-pad.")

    dsb_name = convert_cell_name(cell_name)
    candidates = [
        cell_name,
        cell_name.strip(),
        dsb_name,
        _normalize_alnum(dsb_name),
        _normalize_alnum(cell_name),
    ]
    cell_vec = None
    for key in candidates:
        if key and key in cell_line_features:
            cell_vec = cell_line_features[key]
            break

    if cell_vec is None:
        resolved = resolve_cell_line(cell_name, build_known_cells_map(cell_line_features))
        if resolved is not None and resolved in cell_line_features:
            cell_vec = cell_line_features[resolved]

    if cell_vec is None:
        raise KeyError(f"Cell line features for '{cell_name}' not found. Do not zero-pad.")

    vec = np.asarray(cell_vec, dtype=np.float32)
    if target_dim and vec.shape[-1] != target_dim:
        raise ValueError(f"Expected {target_dim}-dim gene expression vector, got {vec.shape[-1]}")
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"Gene expression vector for '{cell_name}' contains non-finite values.")
    return vec


import hashlib
from typing import Union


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


def extract_scenario_nscs(
    split_df_or_path: Union[pd.DataFrame, str]
) -> Tuple[List[str], List[str], List[str]]:
    """Extract strictly partitioned unique NSC IDs for TRAIN (split 1), VAL (split 2), and TEST (split 3).
    
    Reads existing scenario split data and extracts clean canonical NSC IDs across all known NSC columns:
    ['nsc_a', 'nsc_b', 'Drug1_NSC_ID', 'Drug2_NSC_ID', 'drug1', 'drug2'].
    
    Returns:
        Tuple[List[str], List[str], List[str]]: (scenario_train_nscs, scenario_val_nscs, scenario_test_nscs)
    """
    if isinstance(split_df_or_path, str):
        if not os.path.exists(split_df_or_path):
            raise FileNotFoundError(f"Scenario split CSV missing at: '{split_df_or_path}'")
        split_df = pd.read_csv(split_df_or_path)
    else:
        split_df = split_df_or_path

    if "split" not in split_df.columns:
        raise ValueError("Split DataFrame does not contain required 'split' column!")

    nsc_cols = [c for c in ["nsc_a", "nsc_b", "Drug1_NSC_ID", "Drug2_NSC_ID", "drug1", "drug2"] if c in split_df.columns]
    if not nsc_cols:
        raise ValueError(f"No recognizable NSC ID column found in split data! Available columns: {list(split_df.columns)}")

    def _get_nscs_for_split(val_code: int) -> List[str]:
        sub = split_df[split_df["split"] == val_code]
        nsc_set = set()
        for c in nsc_cols:
            for v in sub[c].dropna():
                clean_k = normalize_clean_nsc(v)
                if clean_k:
                    nsc_set.add(clean_k)
        return sorted(list(nsc_set))

    train_nscs = _get_nscs_for_split(1)
    val_nscs = _get_nscs_for_split(2)
    test_nscs = _get_nscs_for_split(3)

    return train_nscs, val_nscs, test_nscs


class DescriptorScaler:
    """Scaler for 200 continuous RDKit physical descriptors fitted on TRAIN drugs only.
    
    Pipeline:
      detect NaN/+Inf/-Inf -> TRAIN median imputation -> TRAIN mean/std standardization -> clip [-10, 10] -> assert finite
    """
    def __init__(self):
        self.median_vec = None
        self.mean_vec = None
        self.std_vec = None
        self.is_fitted = False
        self.diagnostics = None
        self.pathway_mean_vec = None
        self.pathway_std_vec = None
        self.pathway_pc1_variance_ratio = None
        self.pathway_num_train_drugs = 0
        self.pathway_fitted = False

    def fit(self, raw_descriptors_list: List[Any]):
        """Fit median, mean, and std statistics using TRAIN-drug descriptors only, with comprehensive diagnostics."""
        if not raw_descriptors_list:
            return
        clean_list = []
        for x in raw_descriptors_list:
            if isinstance(x, torch.Tensor):
                clean_list.append(x.detach().cpu().numpy())
            else:
                clean_list.append(np.asarray(x))
        arr = np.array(clean_list, dtype=np.float64)
        arr[np.isinf(arr)] = np.nan
        arr = np.clip(arr, -1e6, 1e6)

        total_drugs = arr.shape[0]
        n_descriptors = arr.shape[1]

        # Resolve authoritative descriptor names from schema
        try:
            from descriptor_schema import get_authoritative_descriptor_names
            schema_names = get_authoritative_descriptor_names()
        except Exception:
            schema_names = []

        if len(schema_names) == n_descriptors:
            desc_names = schema_names
        else:
            desc_names = [f"descriptor_{i}" for i in range(n_descriptors)]

        # --- Diagnostic Analysis: Observations & Missingness before Imputation ---
        valid_counts = np.sum(np.isfinite(arr), axis=0)
        all_missing_indices = np.where(valid_counts == 0)[0]
        partial_missing_indices = np.where((valid_counts > 0) & (valid_counts < total_drugs))[0]

        # Existing median calculation with zero fallback
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            median_vec64 = np.nanmedian(arr, axis=0)
        median_vec64 = np.nan_to_num(median_vec64, nan=0.0)
        
        imputed_arr = arr.copy()
        inds = np.where(np.isnan(imputed_arr))
        imputed_arr[inds] = np.take(median_vec64, inds[1])
        
        mean_vec64 = np.mean(imputed_arr, axis=0)
        std_vec64 = np.std(imputed_arr, axis=0)

        # --- Diagnostic Analysis: Variance before Safeguard ---
        zero_var_indices = np.where(std_vec64 == 0.0)[0]
        near_zero_var_indices = np.where((std_vec64 > 0.0) & (std_vec64 < 1e-8))[0]

        # Existing standard deviation safeguard
        std_vec64[std_vec64 < 1e-8] = 1.0

        self.median_vec = median_vec64.astype(np.float32)
        self.mean_vec = mean_vec64.astype(np.float32)
        self.std_vec = std_vec64.astype(np.float32)
        self.is_fitted = True

        # Store structured diagnostic report for testability and inspection
        self.diagnostics = {
            "total_drugs": int(total_drugs),
            "n_descriptors": int(n_descriptors),
            "valid_counts": valid_counts.tolist(),
            "all_missing_indices": all_missing_indices.tolist(),
            "all_missing_names": [desc_names[i] for i in all_missing_indices],
            "partial_missing_indices": partial_missing_indices.tolist(),
            "partial_missing_names": [desc_names[i] for i in partial_missing_indices],
            "zero_variance_indices": zero_var_indices.tolist(),
            "zero_variance_names": [desc_names[i] for i in zero_var_indices],
            "near_zero_variance_indices": near_zero_var_indices.tolist(),
            "near_zero_variance_names": [desc_names[i] for i in near_zero_var_indices],
        }

        # Emit clear, reproducible diagnostics to logger
        logger = logging.getLogger("CancerCombo")
        if len(all_missing_indices) > 0:
            lines = [
                f"[DescriptorScaler] WARNING: {len(all_missing_indices)}/{n_descriptors} RDKit descriptors have ZERO valid observations across all {total_drugs} training drugs (median defaulted to 0.0):"
            ]
            for idx in all_missing_indices:
                lines.append(
                    f"  - Index {idx:3d}: '{desc_names[idx]}' (valid: 0/{total_drugs}, total: {total_drugs})"
                )
            logger.warning("\n".join(lines))

        if len(partial_missing_indices) > 0:
            lines = [
                f"[DescriptorScaler] INFO: {len(partial_missing_indices)}/{n_descriptors} RDKit descriptors have partial missing observations across {total_drugs} training drugs (imputed with TRAIN median):"
            ]
            for idx in partial_missing_indices:
                missing_cnt = total_drugs - int(valid_counts[idx])
                lines.append(
                    f"  - Index {idx:3d}: '{desc_names[idx]}' (valid: {valid_counts[idx]}/{total_drugs}, missing: {missing_cnt}/{total_drugs})"
                )
            logger.info("\n".join(lines))

        if len(zero_var_indices) > 0:
            lines = [
                f"[DescriptorScaler] INFO: {len(zero_var_indices)}/{n_descriptors} RDKit descriptors have ZERO variance across {total_drugs} training drugs (std set to 1.0 by safeguard):"
            ]
            for idx in zero_var_indices:
                lines.append(
                    f"  - Index {idx:3d}: '{desc_names[idx]}' (std=0.0, constant value={mean_vec64[idx]:.4f})"
                )
            logger.info("\n".join(lines))

        if len(near_zero_var_indices) > 0:
            lines = [
                f"[DescriptorScaler] WARNING: {len(near_zero_var_indices)}/{n_descriptors} RDKit descriptors have NEAR-ZERO variance (< 1e-8) across {total_drugs} training drugs (std set to 1.0 by safeguard):"
            ]
            for idx in near_zero_var_indices:
                lines.append(
                    f"  - Index {idx:3d}: '{desc_names[idx]}' (std={std_vec64[idx]:.4e})"
                )
            logger.warning("\n".join(lines))

    def fit_from_feature_store(
        self,
        feature_store: Dict[str, Any],
        train_nsc_ids: List[str]
    ):
        """Fit median, mean, and std statistics strictly on TRAIN drugs using explicit NSC mapping.
        
        No positional correspondence, ordering, or row-position assumptions allowed.
        Fails loudly if any Train NSC ID is missing from the feature store.
        """
        if not train_nsc_ids:
            raise ValueError("Cannot fit DescriptorScaler on empty training NSC list!")
        train_raw_descs = []
        for nsc in train_nsc_ids:
            clean_nsc = normalize_clean_nsc(nsc)
            feat = (
                feature_store.get(nsc) or
                feature_store.get(f"NSC-{nsc}") or
                feature_store.get(clean_nsc) or
                feature_store.get(f"NSC-{clean_nsc}")
            )
            if feat is not None:
                desc = feat.get("descriptors", feat.get("desc")) if isinstance(feat, dict) else feat[1]
                if isinstance(desc, torch.Tensor):
                    desc = desc.detach().cpu().numpy()
                train_raw_descs.append(np.array(desc, dtype=np.float32))
            else:
                raise KeyError(
                    f"Train NSC '{nsc}' (normalized '{clean_nsc}') not found in molecular feature store! "
                    f"Explicit NSC mapping failed. Positional or silent substitution is strictly prohibited."
                )
        self.fit(train_raw_descs)

    def transform(self, raw_desc: Any) -> np.ndarray:
        """Transform single (D,) or batch (B, D) raw descriptor vectors using fitted TRAIN-drug statistics."""
        if not self.is_fitted or self.median_vec is None:
            raise RuntimeError("Cannot transform using an unfitted DescriptorScaler!")
        if isinstance(raw_desc, torch.Tensor):
            raw_desc = raw_desc.detach().cpu().numpy()
        vec = np.asarray(raw_desc, dtype=np.float32).copy()
        expected_dim = len(self.median_vec)
        if vec.ndim not in (1, 2) or vec.shape[-1] != expected_dim:
            raise ValueError(
                f"Expected raw descriptor shape ({expected_dim},) or (B, {expected_dim}), got {vec.shape}"
            )

        vec[np.isinf(vec)] = np.nan
        vec = np.clip(vec, -1e6, 1e6)

        nans = np.isnan(vec)
        if vec.ndim == 1:
            vec[nans] = self.median_vec[nans]
            vec = (vec - self.mean_vec) / self.std_vec
        else:
            vec = np.where(nans, self.median_vec[None, :], vec)
            vec = (vec - self.mean_vec[None, :]) / self.std_vec

        vec = np.clip(vec, -10.0, 10.0)
        assert np.all(np.isfinite(vec)), "Non-finite descriptor value detected after scaling!"
        return vec.astype(np.float32)

    def fit_pathway(self, raw_pathway_list: List[Any]):
        """Fit train-only z-score statistics on 16-D pathway vectors and log PCA PC1 check."""
        if not raw_pathway_list:
            return
        clean_list = []
        for x in raw_pathway_list:
            if isinstance(x, torch.Tensor):
                arr_x = x.detach().cpu().numpy()
            else:
                arr_x = np.asarray(x)
            clean_list.append(arr_x.astype(np.float64))
        arr = np.vstack(clean_list) if clean_list[0].ndim == 1 else np.asarray(clean_list, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 16:
            raise ValueError(f"Expected pathway vectors of shape (N, 16), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Non-finite values found in training pathway vectors.")

        pw_mean = np.mean(arr, axis=0)
        pw_std = np.std(arr, axis=0)
        pw_std[pw_std < 1e-8] = 1.0

        pc1_ratio = 0.0
        if arr.shape[0] >= 2:
            centered = arr - pw_mean[None, :]
            _, s, _ = np.linalg.svd(centered, full_matrices=False)
            eigvals = s ** 2
            total_var = float(np.sum(eigvals))
            if total_var > 0.0:
                pc1_ratio = float(eigvals[0] / total_var)

        self.pathway_mean_vec = pw_mean.astype(np.float32)
        self.pathway_std_vec = pw_std.astype(np.float32)
        self.pathway_pc1_variance_ratio = float(pc1_ratio)
        self.pathway_num_train_drugs = int(arr.shape[0])
        self.pathway_fitted = True

        logger = logging.getLogger("CancerCombo")
        if pc1_ratio > 0.95:
            logger.warning(
                f"[DescriptorScaler] WARNING: Raw training pathway features ({arr.shape[0]} drugs) "
                f"have PC1 variance ratio = {pc1_ratio:.4f} (> 0.95). Applying train-only z-score standardization + [-5, 5] clipping."
            )
        else:
            logger.info(
                f"[DescriptorScaler] Fitted pathway z-score scaler on {arr.shape[0]} training drugs "
                f"(raw PC1 variance ratio = {pc1_ratio:.4f})."
            )

    def fit_pathway_from_store(self, pathway_store: Dict[str, Any], train_nsc_ids: List[str]):
        """Fit train-only pathway scaler using explicit NSC lookup on available (mask=1) training drugs."""
        if not pathway_store or not train_nsc_ids:
            return
        train_pw_vecs = []
        seen_nscs = set()
        for nsc in train_nsc_ids:
            clean_nsc = normalize_clean_nsc(nsc)
            if not clean_nsc or clean_nsc in seen_nscs:
                continue
            seen_nscs.add(clean_nsc)
            keys = [k for k in (str(nsc).strip(), clean_nsc, f"NSC-{clean_nsc}") if k]
            found = next((pathway_store[k] for k in keys if k in pathway_store), None)
            if found is not None:
                arr = found.detach().cpu().numpy() if isinstance(found, torch.Tensor) else np.asarray(found)
                arr = np.asarray(arr, dtype=np.float32)
                if arr.shape == (16,) and np.all(np.isfinite(arr)):
                    train_pw_vecs.append(arr)
        if train_pw_vecs:
            self.fit_pathway(train_pw_vecs)

    def validate_pathway_scaler(self, context: str = "transform_pathway") -> None:
        """Fail loudly if pathway scaler statistics are missing, wrong-dimension, non-finite, or non-positive."""
        if not getattr(self, "pathway_fitted", False):
            raise ValueError(
                f"[{context}] Pathway scaler is not fitted (pathway_fitted=False). "
                "Silent fallback to raw unscaled 16-D pathway vectors is prohibited. "
                "Fit DescriptorScaler with pathway_store via fit_scenario_scaler / fit_pathway_from_store before use."
            )
        if self.pathway_mean_vec is None or self.pathway_std_vec is None:
            missing = []
            if self.pathway_mean_vec is None:
                missing.append("pathway_mean_vec")
            if self.pathway_std_vec is None:
                missing.append("pathway_std_vec")
            raise ValueError(
                f"[{context}] Missing pathway scaler statistics ({', '.join(missing)}); expected shape (16,). "
                "Silent fallback to raw pathway vectors is prohibited. Refit or load a complete pathway scaler."
            )
        mean_arr = np.asarray(self.pathway_mean_vec)
        std_arr = np.asarray(self.pathway_std_vec)
        if mean_arr.shape != (16,) or std_arr.shape != (16,):
            raise ValueError(
                f"[{context}] Pathway scaler dimension mismatch: expected (16,) for mean and std, "
                f"got mean={mean_arr.shape}, std={std_arr.shape}."
            )
        if not np.all(np.isfinite(mean_arr)) or not np.all(np.isfinite(std_arr)):
            raise ValueError(
                f"[{context}] Non-finite (NaN/Inf) values in pathway scaler statistics (mean/std)."
            )
        if np.any(std_arr <= 0.0):
            raise ValueError(
                f"[{context}] Invalid non-positive standard deviation in pathway_std_vec (min={float(std_arr.min()):.6g})."
            )

    def transform_pathway(self, raw_pathway: Any, mask: float = 1.0) -> np.ndarray:
        """Transform single (16,) or batch (B, 16) pathway vector; returns zeros when mask == 0."""
        if isinstance(raw_pathway, torch.Tensor):
            raw_pathway = raw_pathway.detach().cpu().numpy()
        vec = np.asarray(raw_pathway, dtype=np.float32).copy()
        if float(mask) == 0.0:
            return np.zeros_like(vec, dtype=np.float32)
        self.validate_pathway_scaler(context="DescriptorScaler.transform_pathway")
        if vec.ndim not in (1, 2) or vec.shape[-1] != 16:
            raise ValueError(f"Expected pathway vector shape (16,) or (B, 16), got {vec.shape}")
        if not np.all(np.isfinite(vec)):
            raise ValueError("Non-finite (NaN/Inf) input pathway vector passed to transform_pathway().")
        if vec.ndim == 1:
            vec = (vec - self.pathway_mean_vec) / self.pathway_std_vec
        else:
            vec = (vec - self.pathway_mean_vec[None, :]) / self.pathway_std_vec[None, :]
        vec = np.clip(vec, -5.0, 5.0)
        if not np.all(np.isfinite(vec)):
            raise ValueError("Non-finite pathway value detected after scaling!")
        return vec.astype(np.float32)


def compute_nsc_hash(train_nsc_ids: List[str]) -> str:
    """Compute deterministic SHA256 hash of sorted unique Train NSC IDs."""
    sorted_unique = sorted(list(set(normalize_clean_nsc(x) for x in train_nsc_ids if str(x).strip())))
    return hashlib.sha256(",".join(sorted_unique).encode("utf-8")).hexdigest()


def save_descriptor_scaler(scaler: "DescriptorScaler", path: str, train_nsc_ids: List[str]):
    """Persist DescriptorScaler parameters and Train NSC hash as plain NPZ arrays.

    New fields added for descriptor-order protection:
      - descriptor_sha256: SHA256 of the newline-joined ordered descriptor names
      - descriptor_count: number of descriptors the scaler was fitted for (200)
    """
    if not scaler.is_fitted or scaler.median_vec is None:
        raise ValueError("Cannot save an unfitted DescriptorScaler!")

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    train_hash = compute_nsc_hash(train_nsc_ids)
    save_kwargs = dict(
        median_vec=scaler.median_vec,
        mean_vec=scaler.mean_vec,
        std_vec=scaler.std_vec,
        train_nsc_hash=np.array([train_hash]),
        num_train_nscs=np.array([len(set(train_nsc_ids))]),
        descriptor_sha256=np.array([EXPECTED_DESCRIPTOR_SHA256]),
        descriptor_count=np.array([EXPECTED_DESCRIPTOR_COUNT]),
    )
    if getattr(scaler, "pathway_fitted", False) and scaler.pathway_mean_vec is not None:
        save_kwargs.update({
            "pathway_mean_vec": scaler.pathway_mean_vec,
            "pathway_std_vec": scaler.pathway_std_vec,
            "pathway_pc1_variance_ratio": np.array([float(scaler.pathway_pc1_variance_ratio or 0.0)], dtype=np.float32),
            "pathway_num_train_drugs": np.array([int(scaler.pathway_num_train_drugs)], dtype=np.int64),
            "pathway_fitted": np.array([True]),
        })
    np.savez(path, **save_kwargs)


def load_descriptor_scaler(path: str, train_nsc_ids: Optional[List[str]] = None) -> "DescriptorScaler":
    """Load persisted DescriptorScaler parameters and validate finite values, Train NSC hash,
    and descriptor-order SHA256.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required DescriptorScaler artifact missing at '{path}'. Fail loudly.")

    if train_nsc_ids is None:
        raise ValueError("train_nsc_ids must be provided to load_descriptor_scaler to verify scenario correspondence.")

    data = np.load(path, allow_pickle=True)
    if "median_vec" not in data or "mean_vec" not in data or "std_vec" not in data:
        raise ValueError(f"Corrupted DescriptorScaler file at '{path}': missing required arrays.")

    median_vec = data["median_vec"].astype(np.float32)
    mean_vec = data["mean_vec"].astype(np.float32)
    std_vec = data["std_vec"].astype(np.float32)

    if len(median_vec) != 200 or len(mean_vec) != 200 or len(std_vec) != 200:
        raise ValueError(f"DescriptorScaler array dimension mismatch: expected 200, got {len(median_vec)}")

    if not (np.all(np.isfinite(median_vec)) and np.all(np.isfinite(mean_vec)) and np.all(np.isfinite(std_vec))):
        raise ValueError(f"DescriptorScaler at '{path}' contains non-finite values.")

    if "train_nsc_hash" not in data:
        raise ValueError(f"Corrupted or legacy DescriptorScaler file at '{path}': missing required 'train_nsc_hash'.")

    expected_hash = compute_nsc_hash(train_nsc_ids)
    saved_hash = str(data["train_nsc_hash"][0])
    if expected_hash != saved_hash:
        raise ValueError(
            f"DescriptorScaler Train NSC hash mismatch!\n"
            f"  Saved Scaler Hash : {saved_hash}\n"
            f"  Expected Hash     : {expected_hash}"
        )

    # Validate descriptor-order SHA256 (new protection layer)
    _validate_scaler_schema(data)

    scaler = DescriptorScaler()
    scaler.median_vec = median_vec
    scaler.mean_vec = mean_vec
    scaler.std_vec = std_vec
    scaler.is_fitted = True

    if "pathway_mean_vec" in data and "pathway_std_vec" in data:
        pw_mean = data["pathway_mean_vec"].astype(np.float32)
        pw_std = data["pathway_std_vec"].astype(np.float32)
        if len(pw_mean) != 16 or len(pw_std) != 16:
            raise ValueError(f"Pathway scaler dimension mismatch in '{path}': expected 16, got {len(pw_mean)}")
        if not (np.all(np.isfinite(pw_mean)) and np.all(np.isfinite(pw_std))):
            raise ValueError(f"Pathway scaler in '{path}' contains non-finite values.")
        scaler.pathway_mean_vec = pw_mean
        scaler.pathway_std_vec = pw_std
        scaler.pathway_pc1_variance_ratio = (
            float(data["pathway_pc1_variance_ratio"][0]) if "pathway_pc1_variance_ratio" in data else None
        )
        scaler.pathway_num_train_drugs = (
            int(data["pathway_num_train_drugs"][0]) if "pathway_num_train_drugs" in data else 0
        )
        scaler.pathway_fitted = bool(data["pathway_fitted"][0]) if "pathway_fitted" in data else True

    return scaler


def save_descriptor_scaler_pkl(
    scaler: DescriptorScaler,
    path: str,
    train_nsc_ids: List[str],
    preprocessing_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Persist DescriptorScaler and metadata as a pickle bundle alongside checkpoints."""
    if not scaler.is_fitted or scaler.median_vec is None:
        raise ValueError("Cannot save an unfitted DescriptorScaler!")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    sorted_nscs = sorted(list(set(normalize_clean_nsc(x) for x in train_nsc_ids if str(x).strip())))
    bundle = {
        "scaler_type": "DescriptorScaler",
        "median_vec": scaler.median_vec.astype(np.float32),
        "mean_vec": scaler.mean_vec.astype(np.float32),
        "std_vec": scaler.std_vec.astype(np.float32),
        "train_nsc_ids": sorted_nscs,
        "train_nsc_hash": compute_nsc_hash(sorted_nscs),
        "num_train_nscs": len(sorted_nscs),
        "pathway_fitted": bool(getattr(scaler, "pathway_fitted", False)),
        "pathway_mean_vec": scaler.pathway_mean_vec.astype(np.float32) if getattr(scaler, "pathway_fitted", False) and scaler.pathway_mean_vec is not None else None,
        "pathway_std_vec": scaler.pathway_std_vec.astype(np.float32) if getattr(scaler, "pathway_fitted", False) and scaler.pathway_std_vec is not None else None,
        "pathway_pc1_variance_ratio": getattr(scaler, "pathway_pc1_variance_ratio", None),
        "pathway_num_train_drugs": int(getattr(scaler, "pathway_num_train_drugs", 0)),
        "preprocessing_metadata": preprocessing_metadata or {},
    }
    with open(path, "wb") as f:
        pickle.dump(bundle, f)


def load_descriptor_scaler_pkl(
    path: str,
    train_nsc_ids: Optional[List[str]] = None,
) -> DescriptorScaler:
    """Load DescriptorScaler from pickle bundle, validating finite values and optional NSC hash."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"DescriptorScaler pickle missing at '{path}'.")
    with open(path, "rb") as f:
        obj = pickle.load(f)

    if isinstance(obj, DescriptorScaler):
        scaler = obj
        if not scaler.is_fitted:
            raise ValueError(f"Pickled DescriptorScaler at '{path}' is not fitted.")
        return scaler

    if not isinstance(obj, dict):
        raise ValueError(f"Unsupported DescriptorScaler pickle payload at '{path}': {type(obj)}")

    median_vec = np.asarray(obj["median_vec"], dtype=np.float32)
    mean_vec = np.asarray(obj["mean_vec"], dtype=np.float32)
    std_vec = np.asarray(obj["std_vec"], dtype=np.float32)
    if len(median_vec) != 200 or len(mean_vec) != 200 or len(std_vec) != 200:
        raise ValueError(f"DescriptorScaler array dimension mismatch: expected 200, got {len(median_vec)}")
    if not (np.all(np.isfinite(median_vec)) and np.all(np.isfinite(mean_vec)) and np.all(np.isfinite(std_vec))):
        raise ValueError(f"DescriptorScaler at '{path}' contains non-finite values.")

    if train_nsc_ids is not None and "train_nsc_hash" in obj:
        expected_hash = compute_nsc_hash(train_nsc_ids)
        if str(obj["train_nsc_hash"]) != expected_hash:
            raise ValueError(
                f"DescriptorScaler pickle Train NSC hash mismatch! Saved={obj['train_nsc_hash']}, Expected={expected_hash}"
            )

    scaler = DescriptorScaler()
    scaler.median_vec = median_vec
    scaler.mean_vec = mean_vec
    scaler.std_vec = std_vec
    scaler.is_fitted = True

    if obj.get("pathway_fitted") and obj.get("pathway_mean_vec") is not None and obj.get("pathway_std_vec") is not None:
        pw_mean = np.asarray(obj["pathway_mean_vec"], dtype=np.float32)
        pw_std = np.asarray(obj["pathway_std_vec"], dtype=np.float32)
        if len(pw_mean) != 16 or len(pw_std) != 16:
            raise ValueError(f"Pathway scaler dimension mismatch in '{path}': expected 16, got {len(pw_mean)}")
        if not (np.all(np.isfinite(pw_mean)) and np.all(np.isfinite(pw_std))):
            raise ValueError(f"Pathway scaler in '{path}' contains non-finite values.")
        scaler.pathway_mean_vec = pw_mean
        scaler.pathway_std_vec = pw_std
        scaler.pathway_pc1_variance_ratio = obj.get("pathway_pc1_variance_ratio")
        scaler.pathway_num_train_drugs = int(obj.get("pathway_num_train_drugs", 0))
        scaler.pathway_fitted = True

    return scaler


def build_preprocessing_config(
    scaler: DescriptorScaler,
    train_nsc_ids: List[str],
    model_config: Optional[Any] = None,
    scenario: Optional[int] = None,
    scaler_npz_file: Optional[str] = None,
    scaler_pkl_file: Optional[str] = None,
    checkpoint_file: Optional[str] = None,
) -> Dict[str, Any]:
    """Construct complete JSON-serializable preprocessing metadata for checkpoint persistence."""
    if not scaler.is_fitted or scaler.median_vec is None:
        raise ValueError("Cannot build preprocessing_config from an unfitted DescriptorScaler.")
    from preprocessor import get_preprocessing_metadata

    morgan_nbits = int(getattr(model_config, "morgan_in_dim", 1024)) if model_config else 1024
    morgan_radius = int(getattr(model_config, "morgan_radius", 2)) if model_config else 2
    n_descriptors = int(getattr(model_config, "descriptor_in_dim", 200)) if model_config else 200

    base_meta = get_preprocessing_metadata(
        morgan_nbits=morgan_nbits,
        morgan_radius=morgan_radius,
        n_descriptors=n_descriptors,
    )
    sorted_nscs = sorted(list(set(normalize_clean_nsc(x) for x in train_nsc_ids if str(x).strip())))
    train_hash = compute_nsc_hash(sorted_nscs)

    auth_gene_names = get_authoritative_gene_names()
    base_meta.update({
        "scenario": int(scenario) if scenario is not None else None,
        "e_min": float(model_config.e_min) if model_config is not None and hasattr(model_config, "e_min") else None,
        "e_max": float(model_config.e_max) if model_config is not None and hasattr(model_config, "e_max") else None,
        "preprocessing_policy_version": base_meta["standardisation"]["policy_version"],
        "feature_schema_version": get_feature_schema_version(
            morgan_in_dim=morgan_nbits,
            morgan_radius=morgan_radius,
            descriptor_in_dim=n_descriptors,
            descriptor_sha256=base_meta["descriptor_sha256"],
        ),
        "gene_count": EXPECTED_GENE_COUNT,
        "gene_order_sha256": EXPECTED_GENE_ORDER_SHA256,
        "gene_names": auth_gene_names,
        "scaler_type": "DescriptorScaler",
        "scaler_params": {
            "imputation": "train_median",
            "normalization": "z_score",
            "raw_clip_bounds": [-1e6, 1e6],
            "scaled_clip_bounds": [-10.0, 10.0],
            "std_eps": 1e-8,
            "median_vec": [float(x) for x in scaler.median_vec],
            "mean_vec": [float(x) for x in scaler.mean_vec],
            "std_vec": [float(x) for x in scaler.std_vec],
        },
        "pathway_scaler_params": (
            {
                "normalization": "z_score",
                "clip_bounds": [-5.0, 5.0],
                "std_eps": 1e-8,
                "num_train_drugs": int(scaler.pathway_num_train_drugs),
                "raw_pc1_variance_ratio": float(scaler.pathway_pc1_variance_ratio or 0.0),
                "mean_vec": [float(x) for x in scaler.pathway_mean_vec],
                "std_vec": [float(x) for x in scaler.pathway_std_vec],
            }
            if getattr(scaler, "pathway_fitted", False) and scaler.pathway_mean_vec is not None
            else None
        ),
        "train_nsc_ids": sorted_nscs,
        "train_nsc_hash": train_hash,
        "num_train_nscs": len(sorted_nscs),
        "scaler_npz_file": os.path.basename(scaler_npz_file) if scaler_npz_file else None,
        "scaler_pkl_file": os.path.basename(scaler_pkl_file) if scaler_pkl_file else None,
        "checkpoint_file": os.path.basename(checkpoint_file) if checkpoint_file else None,
    })
    return base_meta


def save_preprocessing_artifacts(
    checkpoint_dir: str,
    scaler: DescriptorScaler,
    train_nsc_ids: List[str],
    model_config: Optional[Any] = None,
    scenario: Optional[int] = None,
    scaler_npz_path: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist descriptor_scaler_s{scenario}.npz, descriptor_scaler.pkl, and preprocessing_config.json."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    if scaler_npz_path is None:
        fname = f"descriptor_scaler_s{scenario}.npz" if scenario is not None else "descriptor_scaler.npz"
        scaler_npz_path = os.path.join(checkpoint_dir, fname)
    if not os.path.exists(scaler_npz_path):
        save_descriptor_scaler(scaler, scaler_npz_path, train_nsc_ids=train_nsc_ids)

    scaler_pkl_path = os.path.join(checkpoint_dir, "descriptor_scaler.pkl")
    config_json_path = os.path.join(checkpoint_dir, "preprocessing_config.json")

    prep_cfg = build_preprocessing_config(
        scaler=scaler,
        train_nsc_ids=train_nsc_ids,
        model_config=model_config,
        scenario=scenario,
        scaler_npz_file=scaler_npz_path,
        scaler_pkl_file=scaler_pkl_path,
        checkpoint_file=checkpoint_path,
    )
    save_descriptor_scaler_pkl(scaler, scaler_pkl_path, train_nsc_ids=train_nsc_ids, preprocessing_metadata=prep_cfg)
    with open(config_json_path, "w", encoding="utf-8") as f:
        json.dump(prep_cfg, f, indent=2)
    return prep_cfg


def load_preprocessing_and_scaler_for_checkpoint(
    checkpoint_path: str,
    model_config: Optional[Any] = None,
    scaler_path: Optional[str] = None,
    preprocessing_config_path: Optional[str] = None,
) -> Tuple[DescriptorScaler, Dict[str, Any]]:
    """Load and validate the DescriptorScaler and preprocessing_config associated with a checkpoint."""
    ckpt_dir = os.path.dirname(os.path.abspath(checkpoint_path))
    prep_cfg: Dict[str, Any] = {}

    cfg_candidate = preprocessing_config_path or os.path.join(ckpt_dir, "preprocessing_config.json")
    if os.path.exists(cfg_candidate):
        with open(cfg_candidate, "r", encoding="utf-8") as f:
            prep_cfg = json.load(f)
    elif os.path.exists(checkpoint_path):
        try:
            ckpt_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if isinstance(ckpt_obj, dict) and isinstance(ckpt_obj.get("preprocessing_config"), dict):
                prep_cfg = ckpt_obj["preprocessing_config"]
        except Exception:
            pass

    if model_config is not None and prep_cfg:
        exp_morgan_dim = int(getattr(model_config, "morgan_in_dim", 1024))
        exp_morgan_rad = int(getattr(model_config, "morgan_radius", 2))
        exp_desc_dim = int(getattr(model_config, "descriptor_in_dim", 200))
        if prep_cfg.get("morgan_in_dim") is not None and int(prep_cfg["morgan_in_dim"]) != exp_morgan_dim:
            raise ValueError(
                f"Preprocessing config morgan_in_dim={prep_cfg['morgan_in_dim']} != model config {exp_morgan_dim}"
            )
        if prep_cfg.get("morgan_radius") is not None and int(prep_cfg["morgan_radius"]) != exp_morgan_rad:
            raise ValueError(
                f"Preprocessing config morgan_radius={prep_cfg['morgan_radius']} != model config {exp_morgan_rad}"
            )
        if prep_cfg.get("descriptor_in_dim") is not None and int(prep_cfg["descriptor_in_dim"]) != exp_desc_dim:
            raise ValueError(
                f"Preprocessing config descriptor_in_dim={prep_cfg['descriptor_in_dim']} != model config {exp_desc_dim}"
            )
        saved_names = prep_cfg.get("descriptor_names")
        if saved_names:
            from preprocessor import get_ordered_descriptor_names
            active_names = get_ordered_descriptor_names(exp_desc_dim)
            if list(saved_names) != list(active_names):
                raise ValueError(
                    "Preprocessing config descriptor_names/ordering mismatch with active RDKit installation."
                )

        saved_gene_names = prep_cfg.get("gene_names")
        saved_gene_sha = prep_cfg.get("gene_order_sha256")
        if saved_gene_names is not None:
            validate_gene_expression_order(
                saved_gene_names,
                expected_sha256=EXPECTED_GENE_ORDER_SHA256,
                context="preprocessing_config.json",
            )
        elif saved_gene_sha is not None and str(saved_gene_sha) != EXPECTED_GENE_ORDER_SHA256:
            raise ValueError(
                f"Preprocessing config gene_order_sha256 mismatch: "
                f"expected {EXPECTED_GENE_ORDER_SHA256}, got {saved_gene_sha!r}."
            )

    train_nscs = prep_cfg.get("train_nsc_ids") if prep_cfg else None

    resolved_scaler_path = scaler_path
    if resolved_scaler_path is None and prep_cfg:
        for key in ("scaler_npz_file", "scaler_pkl_file"):
            rel = prep_cfg.get(key)
            if rel:
                cand = rel if os.path.isabs(rel) else os.path.join(ckpt_dir, rel)
                if os.path.dirname(os.path.realpath(cand)) != os.path.realpath(ckpt_dir):
                    raise ValueError(f"Automatic scaler resolution outside the checkpoint directory: {cand}")
                resolved_scaler_path = cand
                break

    if resolved_scaler_path is None:
        pkl_cand = os.path.join(ckpt_dir, "descriptor_scaler.pkl")
        if os.path.exists(pkl_cand):
            resolved_scaler_path = pkl_cand
        else:
            npz_cands = sorted(
                f for f in os.listdir(ckpt_dir)
                if f.startswith("descriptor_scaler") and f.endswith(".npz")
            ) if os.path.isdir(ckpt_dir) else []
            if len(npz_cands) == 1:
                resolved_scaler_path = os.path.join(ckpt_dir, npz_cands[0])
            elif len(npz_cands) > 1:
                raise ValueError(
                    f"Ambiguous scalers in '{ckpt_dir}': {npz_cands}. "
                    "Provide explicit scaler_path or preprocessing_config.json to avoid loading the wrong experiment's scaler."
                )

    if resolved_scaler_path is None or not os.path.exists(resolved_scaler_path):
        raise FileNotFoundError(
            f"No DescriptorScaler artifact found alongside checkpoint '{checkpoint_path}'. "
            "Provide scaler_path or save preprocessing_config.json and descriptor_scaler during training."
        )

    if resolved_scaler_path.endswith(".pkl"):
        scaler = load_descriptor_scaler_pkl(resolved_scaler_path, train_nsc_ids=train_nscs)
    else:
        if train_nscs is None:
            raise ValueError(
                f"Cannot verify .npz scaler '{resolved_scaler_path}' without train_nsc_ids in preprocessing_config.json."
            )
        scaler = load_descriptor_scaler(resolved_scaler_path, train_nsc_ids=train_nscs)

    return scaler, prep_cfg


def parse_dataframe_to_records(df: pd.DataFrame, known_gex_dict: Dict[str, np.ndarray] = None) -> List[Dict[str, Any]]:
    """Parse pandas DataFrame into a list of 2D dose-response matrix records grouped by Sample.
    
    Args:
        df: Input dataframe containing drug and dose-response data.
        known_gex_dict: Dictionary mapping cell lines to gene expression vectors.
        
    Returns:
        List[Dict]: List of parsed sample records containing 4x4 viability matrices.
    """
    if df.empty:
        return []
        
    # Build normalized lookup for cell matching
    known_cells_map = build_known_cells_map(known_gex_dict)

    # First check if the dataframe is already pre-grouped records (e.g., has doses_a/dose_a as list or matrix)
    if any(col in df.columns for col in ['viability_matrix', 'viability', 'doses_a', 'dose_a', 'doses_b', 'dose_b']):
        records = df.to_dict('records')
        data_list = []
        for row in records:
            s_a = row.get('smiles_a', row.get('Drug1_SMILES', row.get('drug_a', '')))
            s_b = row.get('smiles_b', row.get('Drug2_SMILES', row.get('drug_b', '')))
            raw_nsc_a = row.get('nsc_a', row.get('Drug1_NSC_ID', ''))
            raw_nsc_b = row.get('nsc_b', row.get('Drug2_NSC_ID', ''))
            nsc_a = '' if pd.isna(raw_nsc_a) else str(raw_nsc_a).strip()
            nsc_b = '' if pd.isna(raw_nsc_b) else str(raw_nsc_b).strip()
            cell_raw = str(row.get('cell_line_name', row.get('Sample', row.get('cell_line', ''))))
            
            if pd.isna(s_a) or pd.isna(s_b) or not str(s_a).strip() or not str(s_b).strip():
                continue
                
            cell = match_cell_line(cell_raw, known_cells_map) if known_cells_map else cell_raw
            if known_cells_map and (cell is None or cell not in known_gex_dict):
                continue
                
            d_a = row.get('doses_a', row.get('dose_a'))
            d_b = row.get('doses_b', row.get('dose_b'))
            viab = row.get('viability_matrix', row.get('viability'))
            
            d_a_parsed = _parse_list_or_json(d_a)
            d_b_parsed = _parse_list_or_json(d_b)
            viab_parsed = _parse_list_or_json(viab)

            if d_a_parsed is None or d_b_parsed is None or viab_parsed is None:
                continue
                
            data_list.append({
                "smiles_a": str(s_a),
                "smiles_b": str(s_b),
                "nsc_a": nsc_a,
                "nsc_b": nsc_b,
                "cell_line_name": str(cell),
                "doses_a": d_a_parsed,
                "doses_b": d_b_parsed,
                "viability_matrix": viab_parsed
            })
        return data_list

    # Vectorized fast grouping for raw 16-row per Sample dataframe
    df_clean = df.dropna(subset=['Response']).copy()
    df_sorted = df_clean.sort_values(['Sample', 'Drug1_Dose', 'Drug2_Dose']).reset_index(drop=True)
    
    first_rows = df_sorted.drop_duplicates(subset=['Sample'], keep='first').copy()
    
    matched_count = 0
    unmatched_count = 0
    unique_cells = set()
    unmatched_names = set()
    
    sample_to_cell = {}
    for sample_name in first_rows['Sample'].values:
        if known_cells_map:
            cell = match_cell_line(sample_name, known_cells_map)
            if cell is None or cell not in known_gex_dict:
                unmatched_count += 1
                unmatched_names.add(sample_name)
                continue
            matched_count += 1
            unique_cells.add(cell)
            sample_to_cell[sample_name] = cell
        else:
            sample_to_cell[sample_name] = str(sample_name)

    valid_samples = [s for s in first_rows['Sample'].values if s in sample_to_cell]
    valid_set = set(valid_samples)
    
    df_valid = df_sorted[df_sorted['Sample'].isin(valid_set)].copy()
    
    sample_counts = df_valid['Sample'].value_counts()
    valid_16_samples = set(sample_counts[sample_counts == 16].index)
    df_valid = df_valid[df_valid['Sample'].isin(valid_16_samples)].copy()
    
    first_rows_valid = first_rows[first_rows['Sample'].isin(valid_16_samples)].copy()
    
    s_a_col = 'Drug1_SMILES' if 'Drug1_SMILES' in first_rows_valid.columns else 'Drug1'
    s_b_col = 'Drug2_SMILES' if 'Drug2_SMILES' in first_rows_valid.columns else 'Drug2'
    
    grouped = df_valid.groupby('Sample', sort=False)
    data_list = []
    
    for sample_name, sample_df in grouped:
        if sample_name not in sample_to_cell:
            continue
        cell = sample_to_cell[sample_name]
        
        row_first = sample_df.iloc[0]
        s_a = str(row_first[s_a_col])
        s_b = str(row_first[s_b_col])
        raw_nsc_a = row_first['Drug1_NSC_ID'] if 'Drug1_NSC_ID' in row_first else ''
        raw_nsc_b = row_first['Drug2_NSC_ID'] if 'Drug2_NSC_ID' in row_first else ''
        nsc_a = '' if pd.isna(raw_nsc_a) else str(raw_nsc_a).strip()
        nsc_b = '' if pd.isna(raw_nsc_b) else str(raw_nsc_b).strip()

        if pd.isna(s_a) or pd.isna(s_b) or not s_a.strip() or not s_b.strip():
            continue
            
        d1_doses = np.sort(sample_df['Drug1_Dose'].unique())
        d2_doses = np.sort(sample_df['Drug2_Dose'].unique())
        
        if len(d1_doses) != 4 or len(d2_doses) != 4:
            continue
            
        coord_map = {}
        valid_grid = True
        for da_val, db_val, resp_val in zip(sample_df['Drug1_Dose'].values, sample_df['Drug2_Dose'].values, sample_df['Response'].values):
            da_f, db_f, resp_f = float(da_val), float(db_val), float(resp_val)
            if np.isnan(resp_f) or np.isinf(resp_f):
                valid_grid = False
                break
            coord_map[(da_f, db_f)] = resp_f
            
        if not valid_grid or len(coord_map) != 16:
            continue
            
        matrix = np.zeros((4, 4), dtype=np.float32)
        complete = True
        for i, da in enumerate(d1_doses):
            for j, db in enumerate(d2_doses):
                coord_key = (float(da), float(db))
                if coord_key not in coord_map:
                    complete = False
                    break
                matrix[i, j] = coord_map[coord_key]
            if not complete:
                break
                
        if not complete:
            continue
            
        data_list.append({
            "smiles_a": s_a,
            "smiles_b": s_b,
            "nsc_a": nsc_a,
            "nsc_b": nsc_b,
            "cell_line_name": cell,
            "doses_a": d1_doses.tolist(),
            "doses_b": d2_doses.tolist(),
            "viability_matrix": matrix.tolist()
        })

    return data_list


def load_dti_embeddings(excel_path: str = "data/drug_target_embeddings_2048.xlsx") -> Dict[str, np.ndarray]:
    """Load pre-pooled 2048-D DTI embeddings keyed by canonical NSC ID with strict validation."""
    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Required DTI embedding file missing at '{excel_path}'. Fail loudly.")
    try:
        df = pd.read_excel(excel_path)
    except Exception as e:
        raise ValueError(f"Failed to read DTI Excel file at '{excel_path}': {e}")

    if "NSC_ID" not in df.columns:
        raise ValueError(f"DTI embedding table at '{excel_path}' missing required 'NSC_ID' column. Fail loudly.")

    feat_cols = [c for c in df.columns if str(c).startswith("dti_emb_")]
    if len(feat_cols) != 2048:
        raise ValueError(f"DTI embedding table at '{excel_path}' column count mismatch: expected exactly 2048 'dti_emb_*' columns, got {len(feat_cols)}.")
    if all(re.fullmatch(r"dti_emb_\d+", str(c)) for c in feat_cols):
        feat_cols = sorted(feat_cols, key=lambda c: int(str(c).split("_")[-1]))

    dti_dict = {}
    seen_clean_nscs = set()

    for idx, row in df.iterrows():
        raw_val = row["NSC_ID"]
        if pd.isna(raw_val):
            raise ValueError(f"Invalid/empty NSC_ID at row {idx} in '{excel_path}'. Fail loudly.")
        raw_nsc = str(raw_val).strip()
        clean_nsc = normalize_clean_nsc(raw_val)
        if not clean_nsc:
            raise ValueError(f"Invalid/empty NSC_ID at row {idx} in '{excel_path}'. Fail loudly.")

        if clean_nsc in seen_clean_nscs:
            raise ValueError(f"Duplicate NSC detected in DTI table: '{raw_nsc}' (normalized '{clean_nsc}') at row {idx}. Fail loudly.")
        seen_clean_nscs.add(clean_nsc)

        vec = row[feat_cols].values.astype(np.float32)
        if len(vec) != 2048:
            raise ValueError(f"Inconsistent DTI vector length for NSC '{raw_nsc}': expected 2048, got {len(vec)}.")
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Non-finite values (NaN/Inf) detected in DTI vector for NSC '{raw_nsc}'. Fail loudly.")

        dti_dict[raw_nsc] = vec
        dti_dict[clean_nsc] = vec
        dti_dict[f"NSC-{clean_nsc}"] = vec

    return dti_dict


def load_pathway_embeddings(
    path: str = "data/drug_pathway_embeddings.xlsx",
    expected_dim: int = 16
) -> Dict[str, np.ndarray]:
    """Load precomputed 16-D pathway embeddings keyed by canonical NSC ID with strict validation.
    
    Supports:
      - CSV files (.csv) or Excel files (.xlsx / .xls)
      - Dictionary/Pickle/PyTorch artifacts (.pkl / .pt) containing {'drug_ids': ..., 'embeddings': ...}
      - Columns: 'emb_0'...'emb_15', 'embedding_0'...'embedding_15', or generic 16 numeric columns
      - Unaggregated CSVs: automatically mean-pools across multiple pathways per NSC ID if present.
    """
    if not os.path.exists(path):
        resolved_path = None
        dir_name, file_name = os.path.split(path)
        base, ext = os.path.splitext(file_name)

        # 1. Check alternate tabular extensions for exact same basename (.xlsx, .csv, .xls)
        ext_cands = [".xlsx", ".csv", ".xls"]
        for cand_ext in ext_cands:
            if cand_ext.lower() != ext.lower():
                candidate = os.path.join(dir_name, base + cand_ext) if dir_name else base + cand_ext
                if os.path.exists(candidate):
                    resolved_path = candidate
                    break

        # 2. Check legacy basename compatibility (_16 suffix variation)
        if resolved_path is None:
            if base.endswith("_16"):
                stripped_base = base[:-3]
                for cand_ext in [ext] + [e for e in ext_cands if e.lower() != ext.lower()]:
                    candidate = os.path.join(dir_name, stripped_base + cand_ext) if dir_name else stripped_base + cand_ext
                    if os.path.exists(candidate):
                        resolved_path = candidate
                        break
            else:
                suffixed_base = base + "_16"
                for cand_ext in [ext] + [e for e in ext_cands if e.lower() != ext.lower()]:
                    candidate = os.path.join(dir_name, suffixed_base + cand_ext) if dir_name else suffixed_base + cand_ext
                    if os.path.exists(candidate):
                        resolved_path = candidate
                        break

        if resolved_path is not None:
            path = resolved_path
        else:
            raise FileNotFoundError(f"Required Pathway embedding file missing at '{path}'. Fail loudly.")

    pw_dict = {}

    # 1. Handle PyTorch / Pickle dict format
    if path.endswith((".pt", ".pkl", ".pickle")):
        if path.endswith(".pt"):
            data = torch.load(path, map_location="cpu", weights_only=False)
        else:
            with open(path, "rb") as f:
                data = pickle.load(f)
        if isinstance(data, dict):
            if "drug_ids" in data and "embeddings" in data:
                drug_ids = data["drug_ids"]
                embs = data["embeddings"]
                if isinstance(embs, torch.Tensor):
                    embs = embs.detach().cpu().numpy()
                for drug_id, vec in zip(drug_ids, embs):
                    raw_nsc = str(drug_id).strip()
                    clean_nsc = normalize_clean_nsc(raw_nsc)
                    vec_f32 = np.array(vec, dtype=np.float32)
                    if len(vec_f32) != expected_dim:
                        raise ValueError(f"Inconsistent Pathway vector length for NSC '{raw_nsc}': expected {expected_dim}, got {len(vec_f32)}.")
                    if not np.all(np.isfinite(vec_f32)):
                        raise ValueError(f"Non-finite values (NaN/Inf) detected in Pathway vector for NSC '{raw_nsc}'. Fail loudly.")
                    pw_dict[raw_nsc] = vec_f32
                    pw_dict[clean_nsc] = vec_f32
                    pw_dict[f"NSC-{clean_nsc}"] = vec_f32
                return pw_dict
            else:
                for k, v in data.items():
                    raw_nsc = str(k).strip()
                    clean_nsc = normalize_clean_nsc(raw_nsc)
                    vec_f32 = np.array(v, dtype=np.float32)
                    if len(vec_f32) != expected_dim:
                        raise ValueError(f"Inconsistent Pathway vector length for NSC '{raw_nsc}': expected {expected_dim}, got {len(vec_f32)}.")
                    pw_dict[raw_nsc] = vec_f32
                    pw_dict[clean_nsc] = vec_f32
                    pw_dict[f"NSC-{clean_nsc}"] = vec_f32
                return pw_dict

    # 2. Handle CSV / Excel tabular format
    try:
        if path.endswith(".csv"):
            df = pd.read_csv(path)
        else:
            df = pd.read_excel(path)
    except Exception as e:
        raise ValueError(f"Failed to read Pathway file at '{path}': {e}")

    # Identify NSC ID column
    nsc_col = None
    for cand in ["NSC_ID", "nsc id", "nsc_id", "NSC", "nsc", "drug_id", "drug_ids", "Drug_ID", "Drug_IDs"]:
        for col in df.columns:
            if str(col).strip().lower() == cand.lower():
                nsc_col = col
                break
        if nsc_col is not None:
            break

    if nsc_col is None:
        raise ValueError(f"Pathway embedding table at '{path}' missing required NSC ID column. Available columns: {list(df.columns)}")

    # Identify 16-D embedding columns
    feat_cols = []
    for prefix in ["emb_", "emb", "embedding_", "embedding", "pathway_emb_"]:
        cands = [c for c in df.columns if re.match(rf"^{prefix}\d+$", str(c), re.IGNORECASE)]
        if len(cands) == expected_dim:
            cands = sorted(cands, key=lambda c: int(re.search(r"\d+", str(c)).group()))
            feat_cols = cands
            break

    if not feat_cols:
        cands = [c for c in df.columns if re.match(r"^(?:emb|dim|feat)_?\d+$", str(c), re.IGNORECASE)]
        if len(cands) == expected_dim:
            cands = sorted(cands, key=lambda c: int(re.search(r"\d+", str(c)).group()))
            feat_cols = cands

    if not feat_cols:
        exclude_cols = {
            str(nsc_col).lower(), "drug name", "drug_name", "reactome_pathway", "gene_symbol",
            "uniprot_id", "amino_acid_sequence", "sequence_length", "sequence_status"
        }
        numeric_cols = [c for c in df.columns if str(c).lower() not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
        if len(numeric_cols) == expected_dim:
            feat_cols = numeric_cols

    if len(feat_cols) != expected_dim:
        raise ValueError(
            f"Pathway embedding table at '{path}' column count mismatch: "
            f"expected exactly {expected_dim} embedding columns (e.g., emb_0..emb_{expected_dim-1}), got {len(feat_cols)} found: {feat_cols}."
        )

    clean_nsc_series = df[nsc_col].apply(lambda x: normalize_clean_nsc(x))
    df = df.copy()
    df["__clean_nsc__"] = clean_nsc_series

    if df["__clean_nsc__"].eq("").any() or df[nsc_col].isna().any():
        raise ValueError(f"Invalid/empty NSC ID detected in '{path}'. Fail loudly.")

    # Group by NSC ID and mean pool (handles both pre-aggregated and unaggregated tables)
    grouped = df.groupby("__clean_nsc__")[feat_cols].mean()

    for clean_nsc, row in grouped.iterrows():
        clean_nsc_str = str(clean_nsc).strip()
        if not clean_nsc_str:
            continue
        vec = row.values.astype(np.float32)
        if len(vec) != expected_dim:
            raise ValueError(f"Inconsistent Pathway vector length for NSC '{clean_nsc_str}': expected {expected_dim}, got {len(vec)}.")
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Non-finite values (NaN/Inf) detected in Pathway vector for NSC '{clean_nsc_str}'. Fail loudly.")
        if np.all(vec == 0.0):
            raise ValueError(f"Unexpected all-zero Pathway vector for NSC '{clean_nsc_str}' in '{path}'.")

        pw_dict[clean_nsc_str] = vec
        pw_dict[f"NSC-{clean_nsc_str}"] = vec
        matching_raws = df[df["__clean_nsc__"] == clean_nsc][nsc_col].unique()
        for raw in matching_raws:
            pw_dict[str(raw).strip()] = vec

    return pw_dict


class DrugComboDataset(Dataset):
    """PyTorch Dataset class representing cell line and drug combination inputs."""
    
    def __init__(
        self,
        data_list: List[Dict[str, Any]],
        cell_line_features: Dict[str, np.ndarray],
        drug_feature_store: Dict[str, Dict[str, Any]] | None = None,
        descriptor_scaler: DescriptorScaler | None = None,
        feature_store_path: str = RAW_FEATURE_STORE_PATH,
        dti_store: Dict[str, np.ndarray] | None = None,
        pathway_store: Dict[str, np.ndarray] | None = None,
    ):
        self.data = data_list
        self.cell_line_features = cell_line_features
        self.drug_feature_store = drug_feature_store
        self.dti_store = dti_store if dti_store is not None else {}
        self.pathway_store = pathway_store if pathway_store is not None else {}
        if descriptor_scaler is None:
            raise ValueError("DrugComboDataset requires a fitted DescriptorScaler; descriptor_scaler cannot be None.")
        if not getattr(descriptor_scaler, "is_fitted", False):
            raise ValueError("DrugComboDataset requires a fitted DescriptorScaler; provided scaler is not fitted.")
        self.descriptor_scaler = descriptor_scaler
        if len(self.pathway_store) > 0:
            self.descriptor_scaler.validate_pathway_scaler(context="DrugComboDataset.__init__")
        self.feature_store_path = feature_store_path
        
    def _get_drug_features(self, nsc_id: str, smiles: str) -> Tuple[Any, Any]:
        """Fetch drug features using NSC ID primary key with strict validation.
        
        No on-the-fly dynamic generation or zero-vector fallbacks allowed for the active pipeline.
        """
        if self.drug_feature_store is None or len(self.drug_feature_store) == 0:
            raise ValueError(f"Required Morgan 1024 feature store at '{self.feature_store_path}' is empty or missing.")

        feat = None
        if nsc_id:
            clean_nsc = normalize_clean_nsc(nsc_id)
            feat = (
                self.drug_feature_store.get(nsc_id)
                or self.drug_feature_store.get(f"NSC-{nsc_id}")
                or self.drug_feature_store.get(clean_nsc)
                or self.drug_feature_store.get(f"NSC-{clean_nsc}")
            )

        if feat is None and smiles:
            feat = self.drug_feature_store.get(smiles)

        if feat is None:
            missing_id = nsc_id if nsc_id else smiles
            raise KeyError(
                f"Missing molecular feature for NSC {missing_id} in {self.feature_store_path}. "
                f"On-the-fly feature generation is disabled for the active pipeline."
            )

        morgan, desc = None, None
        if isinstance(feat, dict):
            morgan = feat.get("morgan", feat.get("morgan_fp", feat.get("fingerprint")))
            desc = feat.get("descriptors", feat.get("desc"))
        elif isinstance(feat, (tuple, list)) and len(feat) >= 2:
            morgan, desc = feat[0], feat[1]

        if morgan is None or desc is None:
            raise KeyError(
                f"Corrupted molecular feature vector for NSC {nsc_id} in {self.feature_store_path}."
            )

        if len(morgan) != 1024:
            raise ValueError(
                f"Morgan feature store dimension mismatch: expected 1024, got {len(morgan)} in {self.feature_store_path}."
            )

        morgan_arr = morgan.detach().cpu().numpy() if isinstance(morgan, torch.Tensor) else np.asarray(morgan)
        if not np.all(np.isfinite(morgan_arr)):
            raise ValueError(f"Non-finite Morgan fingerprint for NSC {nsc_id} in {self.feature_store_path}.")

        scaled_desc = self.descriptor_scaler.transform(desc)
        return morgan, scaled_desc

    def _get_bio_features(self, nsc_id: str, smiles: str) -> Tuple[np.ndarray, float, np.ndarray, float]:
        """Fetch biological embeddings (DTI and Pathway) with availability mask."""
        clean_nsc = normalize_clean_nsc(nsc_id)
        raw_key = "" if nsc_id is None else str(nsc_id).strip()
        keys_to_try = [k for k in (raw_key, clean_nsc, f"NSC-{clean_nsc}" if clean_nsc else "") if k]

        # DTI
        dti_vec = None
        for k in keys_to_try:
            if k in self.dti_store:
                dti_vec = self.dti_store[k]
                break
        if dti_vec is not None and len(dti_vec) == 2048:
            dti_arr = np.array(dti_vec, dtype=np.float32)
            m_dti = 1.0
        else:
            dti_arr = np.zeros(2048, dtype=np.float32)
            m_dti = 0.0

        # Pathway
        pathway_vec = None
        for k in keys_to_try:
            if k in self.pathway_store:
                pathway_vec = self.pathway_store[k]
                break
        if pathway_vec is not None and len(pathway_vec) == 16:
            pathway_arr = np.array(pathway_vec, dtype=np.float32)
            m_pathway = 1.0
            pathway_arr = self.descriptor_scaler.transform_pathway(pathway_arr, mask=1.0)
        else:
            pathway_arr = np.zeros(16, dtype=np.float32)
            m_pathway = 0.0

        return dti_arr, m_dti, pathway_arr, m_pathway

    def __len__(self) -> int:
        return len(self.data)
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        smiles_a = item['smiles_a']
        smiles_b = item['smiles_b']
        nsc_a = item.get('nsc_a', '')
        nsc_b = item.get('nsc_b', '')
        cell_name = item['cell_line_name']
        doses_a = np.array(item['doses_a'], dtype=np.float32) * 1e6
        doses_b = np.array(item['doses_b'], dtype=np.float32) * 1e6
        viability = np.array(item['viability_matrix'], dtype=np.float32)
        if viability.ndim == 1 and viability.size == 16:
            viability = viability.reshape(4, 4)
        
        morgan_a, desc_a = self._get_drug_features(nsc_a, smiles_a)
        morgan_b, desc_b = self._get_drug_features(nsc_b, smiles_b)

        dti_a, m_dti_a, pw_a, m_pw_a = self._get_bio_features(nsc_a, smiles_a)
        dti_b, m_dti_b, pw_b, m_pw_b = self._get_bio_features(nsc_b, smiles_b)

        cell_vec = lookup_cell_line_gex(cell_name, self.cell_line_features, target_dim=976)

        res_dict = {
            "drug_a_morgan": _to_tensor(morgan_a, dtype=torch.float32),
            "drug_a_desc": _to_tensor(desc_a, dtype=torch.float32),
            "drug_a_dti": _to_tensor(dti_a, dtype=torch.float32),
            "drug_a_pathway": _to_tensor(pw_a, dtype=torch.float32),
            "drug_a_m_dti": torch.tensor(m_dti_a, dtype=torch.float32),
            "drug_a_m_pathway": torch.tensor(m_pw_a, dtype=torch.float32),

            "drug_b_morgan": _to_tensor(morgan_b, dtype=torch.float32),
            "drug_b_desc": _to_tensor(desc_b, dtype=torch.float32),
            "drug_b_dti": _to_tensor(dti_b, dtype=torch.float32),
            "drug_b_pathway": _to_tensor(pw_b, dtype=torch.float32),
            "drug_b_m_dti": torch.tensor(m_dti_b, dtype=torch.float32),
            "drug_b_m_pathway": torch.tensor(m_pw_b, dtype=torch.float32),

            "cell_line": _to_tensor(cell_vec, dtype=torch.float32),
            "doses_a": _to_tensor(doses_a, dtype=torch.float32),
            "doses_b": _to_tensor(doses_b, dtype=torch.float32),
            "viability": _to_tensor(viability, dtype=torch.float32)
        }

        return res_dict


def load_precomputed_drug_features(feature_path: str, config: Optional[Any] = None) -> Dict[str, Dict[str, Any]]:
    """Load a saved drug feature store from .pt or .pkl with strict metadata and dimension validation."""
    if not os.path.exists(feature_path):
        raise FileNotFoundError(f"Required Morgan feature store artifact missing at '{feature_path}'")

    store = {}
    try:
        if feature_path.endswith(".pt"):
            store = torch.load(feature_path, map_location="cpu", weights_only=False)
        elif feature_path.endswith(".pkl"):
            with open(feature_path, "rb") as f:
                store = pickle.load(f)
        else:
            raise ValueError(f"Unsupported feature store extension: {feature_path}")
    except Exception as e:
        if isinstance(e, (FileNotFoundError, ValueError)):
            raise e
        raise ValueError(f"Failed to load feature store from '{feature_path}': {e}")

    if not store or not isinstance(store, dict):
        raise ValueError(f"Feature store at '{feature_path}' is empty or invalid!")

    # 1. Require metadata header
    metadata = store.get("metadata") or store.get("__metadata__")
    if not metadata or not isinstance(metadata, dict):
        raise ValueError(f"Feature store at '{feature_path}' is missing required metadata header! Fail loudly.")

    # Determine expected dimensions from config (or default to active config 1024 / r=2)
    expected_nbits = getattr(config, "morgan_in_dim", 1024) if config else 1024
    expected_radius = getattr(config, "morgan_radius", 2) if config else 2

    meta_nbits = metadata.get("morgan_nbits")
    meta_radius = metadata.get("morgan_radius")
    key_type = metadata.get("key_type")

    # 2. Validate metadata fields against active configuration
    if meta_nbits is None or meta_nbits != expected_nbits:
        raise ValueError(
            f"Morgan feature store dimension mismatch: artifact has {meta_nbits}-bit, "
            f"active configuration requires {expected_nbits}-bit in '{feature_path}'."
        )

    if meta_radius is None or meta_radius != expected_radius:
        raise ValueError(
            f"Morgan feature store radius mismatch: artifact has radius {meta_radius}, "
            f"active configuration requires radius {expected_radius} in '{feature_path}'."
        )

    if key_type != "NSC":
        raise ValueError(
            f"Feature store key_type mismatch: expected 'NSC', got '{key_type}' in '{feature_path}'."
        )

    # 3. Require descriptor_names and rdkit_version in metadata
    meta_desc_names = metadata.get("descriptor_names")
    if meta_desc_names is None or not isinstance(meta_desc_names, (list, tuple)):
        raise ValueError(
            f"Feature store at '{feature_path}' is missing required 'descriptor_names' in metadata header! Fail loudly."
        )

    meta_rdkit_ver = metadata.get("rdkit_version")
    if meta_rdkit_ver is None or not str(meta_rdkit_ver).strip():
        raise ValueError(
            f"Feature store at '{feature_path}' is missing required 'rdkit_version' in metadata header! Fail loudly."
        )

    expected_desc_dim = metadata.get("n_descriptors", 200)
    preprocessor = MolecularPreprocessor(morgan_nbits=expected_nbits, morgan_radius=expected_radius)
    expected_desc_names = preprocessor.descriptor_names[:expected_desc_dim]
    if list(meta_desc_names[:expected_desc_dim]) != list(expected_desc_names):
        raise ValueError(
            f"Feature store descriptor_names mismatch with active preprocessor in '{feature_path}'."
        )

    # 3b. Validate descriptor-order SHA256 (new protection layer)
    _validate_feature_store_schema(metadata)

    # 3c. Validate molecular standardization policy/version and fingerprint settings (prevents stale cache reuse)
    from preprocessor import validate_standardisation_metadata
    validate_standardisation_metadata(metadata, context=feature_path)

    fp_settings = metadata.get("fingerprint_settings")
    if isinstance(fp_settings, dict):
        if bool(fp_settings.get("include_chirality", False)) is not False:
            raise ValueError(
                f"Feature store fingerprint chirality mismatch in '{feature_path}': "
                f"expected include_chirality=False, got {fp_settings.get('include_chirality')!r}."
            )
        if bool(fp_settings.get("use_bond_types", True)) is not True:
            raise ValueError(
                f"Feature store fingerprint bond-type mismatch in '{feature_path}': "
                f"expected use_bond_types=True, got {fp_settings.get('use_bond_types')!r}."
            )
        if bool(fp_settings.get("use_features", False)) is not False:
            raise ValueError(
                f"Feature store fingerprint FCFP feature flag mismatch in '{feature_path}': "
                f"expected use_features=False, got {fp_settings.get('use_features')!r}."
            )

    # Extract feature entries (excluding metadata keys)
    features = {k: v for k, v in store.items() if k not in ("metadata", "__metadata__")}

    if not features:
        raise ValueError(f"Feature store at '{feature_path}' contains no feature entries!")

    # 4. Validate EVERY feature-store entry's Morgan & descriptor vector length, finite values, and bounds
    for k, feat in features.items():
        if not isinstance(feat, dict):
            raise ValueError(f"Malformed feature entry for key '{k}' in '{feature_path}'")
        m_fp = feat.get("morgan", feat.get("morgan_fp", feat.get("fingerprint")))
        d_fp = feat.get("descriptors", feat.get("desc"))
        
        if m_fp is None or len(m_fp) != expected_nbits:
            m_len = len(m_fp) if m_fp is not None else "None"
            raise ValueError(
                f"Inconsistent Morgan vector dimension for key '{k}': expected {expected_nbits}, got {m_len} in '{feature_path}'."
            )
            
        if d_fp is None or len(d_fp) != expected_desc_dim:
            d_len = len(d_fp) if d_fp is not None else "None"
            raise ValueError(
                f"Inconsistent descriptor vector dimension for key '{k}': expected {expected_desc_dim}, got {d_len} in '{feature_path}'."
            )

        m_arr = m_fp.detach().cpu().numpy() if isinstance(m_fp, torch.Tensor) else np.asarray(m_fp)
        if not np.all(np.isfinite(m_arr)):
            raise ValueError(f"Non-finite Morgan vector for key '{k}' in '{feature_path}'!")
        if not np.all((m_arr == 0.0) | (m_arr == 1.0)):
            raise ValueError(f"Non-binary Morgan vector for key '{k}' in '{feature_path}'!")

        d_arr = d_fp.detach().cpu().numpy() if isinstance(d_fp, torch.Tensor) else np.asarray(d_fp)
        if np.any(np.isinf(d_arr)):
            raise ValueError(f"Inf value detected in descriptors for key '{k}' in '{feature_path}'!")
        finite_d = d_arr[np.isfinite(d_arr)]
        if len(finite_d) > 0 and np.any(np.abs(finite_d) > 1e6):
            raise ValueError(f"Descriptor value exceeding 1e6 for key '{k}' in '{feature_path}'!")

    return features


