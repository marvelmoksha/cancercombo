import numpy as np
from typing import Any, Dict, List, Optional, Sequence, Tuple

def _rankdata_average(a: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with exact tie averaging."""
    arr = np.asarray(a, dtype=np.float64)
    n = len(arr)
    sorter = np.argsort(arr, kind="mergesort")
    sorted_arr = arr[sorter]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_arr[j] == sorted_arr[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[sorter[i:j]] = avg_rank
        i = j
    return ranks


try:
    from scipy.stats import pearsonr, spearmanr
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

    def pearsonr(x, y):
        corr = float(np.corrcoef(x, y)[0, 1])
        return corr, 0.0

    def spearmanr(x, y):
        rx = _rankdata_average(x)
        ry = _rankdata_average(y)
        return pearsonr(rx, ry)


def _spearman_fallback(x: np.ndarray, y: np.ndarray) -> float:
    """Mathematically exact average-rank Spearman fallback without SciPy."""
    rx = _rankdata_average(x)
    ry = _rankdata_average(y)
    if np.std(rx) < 1e-12 or np.std(ry) < 1e-12:
        return 0.0
    corr = float(np.corrcoef(rx, ry)[0, 1])
    return 0.0 if np.isnan(corr) else corr


def _validate_metric_arrays(y_pred: Any, y_true: Any) -> Tuple[np.ndarray, np.ndarray]:
    """Validate prediction and target arrays before computing any metric.

    Fail-loudly policy:
      - Raises ValueError on shape mismatch, empty arrays, NaN, or +/-Inf.
      - Does NOT silently drop invalid elements or mask NaN errors behind valid-looking ranks.
    """
    pred_arr = np.asarray(y_pred, dtype=np.float64)
    true_arr = np.asarray(y_true, dtype=np.float64)

    if pred_arr.shape != true_arr.shape:
        raise ValueError(
            f"Prediction and target shape mismatch: y_pred {pred_arr.shape} vs y_true {true_arr.shape}."
        )
    if pred_arr.size == 0:
        raise ValueError("Cannot calculate metrics on empty prediction/target arrays.")
    if not np.all(np.isfinite(pred_arr)):
        n_bad = int(np.size(pred_arr) - np.sum(np.isfinite(pred_arr)))
        raise ValueError(f"y_pred contains {n_bad} non-finite (NaN or Inf) values.")
    if not np.all(np.isfinite(true_arr)):
        n_bad = int(np.size(true_arr) - np.sum(np.isfinite(true_arr)))
        raise ValueError(f"y_true contains {n_bad} non-finite (NaN or Inf) values.")

    return pred_arr, true_arr


def _safe_correlations(pred_vec: np.ndarray, true_vec: np.ndarray) -> Tuple[float, float, bool]:
    """Compute (pearson, spearman, is_valid) with guards for n < 2, constants, and NaNs."""
    if len(pred_vec) < 2 or np.std(pred_vec) < 1e-9 or np.std(true_vec) < 1e-9:
        return 0.0, 0.0, False

    try:
        pearson_val, _ = pearsonr(pred_vec, true_vec)
        pearson_val = float(pearson_val)
        if not np.isfinite(pearson_val):
            pearson_val = 0.0
    except Exception:
        pearson_val = 0.0

    try:
        spearman_val, _ = spearmanr(pred_vec, true_vec)
        spearman_val = float(spearman_val)
        if not np.isfinite(spearman_val):
            spearman_val = 0.0
    except Exception:
        spearman_val = _spearman_fallback(pred_vec, true_vec)

    is_valid = bool(np.isfinite(pearson_val) and np.isfinite(spearman_val))
    return pearson_val, spearman_val, is_valid


def _resolve_surface_arrays(pred_arr: np.ndarray, true_arr: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Reshape multi-dimensional viability grids into (N_surfaces, n_points), or None for flat 1D vectors."""
    if pred_arr.ndim >= 3:
        return pred_arr.reshape(pred_arr.shape[0], -1), true_arr.reshape(true_arr.shape[0], -1)
    if pred_arr.ndim == 2:
        if pred_arr.shape == (4, 4):
            return pred_arr.reshape(1, 16), true_arr.reshape(1, 16)
        return pred_arr, true_arr
    return None


def calculate_per_surface_metrics(y_pred_surfaces: np.ndarray, y_true_surfaces: np.ndarray) -> Dict[str, float]:
    """Calculate per-surface RMSE, MAE, R2, and correlation distribution summaries."""
    pred_arr, true_arr = _validate_metric_arrays(y_pred_surfaces, y_true_surfaces)
    surf_pair = _resolve_surface_arrays(pred_arr, true_arr)
    if surf_pair is None:
        raise ValueError("Per-surface metrics require at least 2D surface arrays (e.g., shape (N, 4, 4)).")
    pred_s, true_s = surf_pair

    surf_mse = np.mean((pred_s - true_s) ** 2, axis=1)
    surf_rmse = np.sqrt(surf_mse)
    surf_mae = np.mean(np.abs(pred_s - true_s), axis=1)

    surf_r2_vals: List[float] = []
    surf_pearson_vals: List[float] = []
    surf_spearman_vals: List[float] = []

    for p_row, t_row in zip(pred_s, true_s):
        ss_tot = float(np.sum((t_row - np.mean(t_row)) ** 2))
        if ss_tot > 1e-12:
            ss_res = float(np.sum((t_row - p_row) ** 2))
            surf_r2_vals.append(1.0 - (ss_res / ss_tot))

        p_val, s_val, is_valid = _safe_correlations(p_row, t_row)
        if is_valid:
            surf_pearson_vals.append(p_val)
            surf_spearman_vals.append(s_val)

    return {
        "surface_count": float(len(pred_s)),
        "surface_rmse_mean": float(np.mean(surf_rmse)),
        "surface_rmse_median": float(np.median(surf_rmse)),
        "surface_rmse_p25": float(np.percentile(surf_rmse, 25)),
        "surface_rmse_p75": float(np.percentile(surf_rmse, 75)),
        "surface_mae_mean": float(np.mean(surf_mae)),
        "surface_mae_median": float(np.median(surf_mae)),
        "surface_mae_p25": float(np.percentile(surf_mae, 25)),
        "surface_mae_p75": float(np.percentile(surf_mae, 75)),
        "surface_r2_mean": float(np.mean(surf_r2_vals)) if surf_r2_vals else 0.0,
        "surface_r2_median": float(np.median(surf_r2_vals)) if surf_r2_vals else 0.0,
        "surface_r2_valid_count": float(len(surf_r2_vals)),
        "surface_pearson_mean": float(np.mean(surf_pearson_vals)) if surf_pearson_vals else 0.0,
        "surface_pearson_median": float(np.median(surf_pearson_vals)) if surf_pearson_vals else 0.0,
        "surface_pearson_valid_count": float(len(surf_pearson_vals)),
        "surface_spearman_mean": float(np.mean(surf_spearman_vals)) if surf_spearman_vals else 0.0,
        "surface_spearman_median": float(np.median(surf_spearman_vals)) if surf_spearman_vals else 0.0,
        "surface_spearman_valid_count": float(len(surf_spearman_vals)),
    }


def _select_lowest_k_tie_inclusive(values: np.ndarray, k: int) -> np.ndarray:
    """Select lowest-k coordinates deterministically via tie-inclusive threshold (values <= kth smallest).

    Tie-handling policy:
      - Selects all indices whose finite viability value is <= the k-th smallest value.
      - Guarantees permutation invariance when paired coordinate identities are preserved,
        perfect precision/recall (1.0) on identical predictions and targets (including ties),
        and zero dependence on sorting tie-break order.
    """
    flat = np.asarray(values, dtype=np.float64).ravel()
    k_eff = max(1, min(int(k), len(flat)))
    kth_val = np.partition(flat, k_eff - 1)[k_eff - 1]
    return flat <= kth_val


def _compute_topk_overlap(pred_vec: np.ndarray, true_vec: np.ndarray, k: int) -> Tuple[float, float, float]:
    """Compute (precision, recall, hit_rate) for lowest-k coordinates using tie-inclusive selection."""
    true_mask = _select_lowest_k_tie_inclusive(true_vec, k)
    pred_mask = _select_lowest_k_tie_inclusive(pred_vec, k)
    hits = int(np.sum(true_mask & pred_mask))
    n_pred = int(np.sum(pred_mask))
    n_true = int(np.sum(true_mask))
    precision = float(hits / n_pred) if n_pred > 0 else 0.0
    recall = float(hits / n_true) if n_true > 0 else 0.0
    hit_rate = 1.0 if hits > 0 else 0.0
    return precision, recall, hit_rate


def calculate_per_surface_topk_metrics(y_pred_surfaces: np.ndarray, y_true_surfaces: np.ndarray) -> Dict[str, float]:
    """Compute per-surface Top-1 and Top-2 lowest-viability coordinate localization metrics."""
    pred_arr, true_arr = _validate_metric_arrays(y_pred_surfaces, y_true_surfaces)
    surf_pair = _resolve_surface_arrays(pred_arr, true_arr)
    if surf_pair is None:
        raise ValueError("Per-surface Top-K metrics require at least 2D surface arrays (e.g., shape (N, 4, 4)).")
    pred_s, true_s = surf_pair

    top_k_results: Dict[str, float] = {}
    for k_val in (1, 2):
        precs, recs, hit_rates = [], [], []
        for p_row, t_row in zip(pred_s, true_s):
            p, r, hr = _compute_topk_overlap(p_row, t_row, k_val)
            precs.append(p)
            recs.append(r)
            hit_rates.append(hr)
        top_k_results[f"per_surface_top{k_val}_precision"] = float(np.mean(precs))
        top_k_results[f"per_surface_top{k_val}_recall"] = float(np.mean(recs))
        top_k_results[f"per_surface_top{k_val}_hit_rate"] = float(np.mean(hit_rates))
    return top_k_results


def calculate_metrics(y_pred: np.ndarray, y_true: np.ndarray, top_k_ratio: float = 0.1) -> Dict[str, float]:
    """Calculate statistical validation, per-surface summary, and ranking metrics over viability matrices.

    Raises:
        ValueError: If arrays differ in shape, are empty, contain NaN/Inf, or if top_k_ratio is out of (0, 1].
    """
    if not (0.0 < float(top_k_ratio) <= 1.0):
        raise ValueError(f"top_k_ratio must be in (0, 1], got {top_k_ratio}.")

    pred_arr, true_arr = _validate_metric_arrays(y_pred, y_true)
    pred_flat = pred_arr.flatten()
    true_flat = true_arr.flatten()

    # Regression metrics (pooled across all evaluated dose points)
    mse_val = float(np.mean((pred_flat - true_flat) ** 2))
    rmse_val = float(np.sqrt(mse_val))
    mae_val = float(np.mean(np.abs(pred_flat - true_flat)))

    # R-squared (Coefficient of Determination over pooled targets)
    ss_tot = float(np.sum((true_flat - np.mean(true_flat)) ** 2))
    ss_res = float(np.sum((true_flat - pred_flat) ** 2))
    r2_val = 1.0 - (ss_res / (ss_tot + 1e-12)) if ss_tot > 1e-12 else 0.0

    # Correlation metrics (exact average-rank Spearman via scipy.stats.spearmanr)
    pearson_val, spearman_val, _ = _safe_correlations(pred_flat, true_flat)

    # Global Top-K cytotoxicity ranking (lowest viability across pooled grid)
    k = max(1, int(len(true_flat) * top_k_ratio))
    top_k_precision, top_k_recall, top_k_hit_rate = _compute_topk_overlap(pred_flat, true_flat, k)

    results: Dict[str, float] = {
        "mse": mse_val,
        "rmse": rmse_val,
        "mae": mae_val,
        "r2": r2_val,
        "pearson": float(pearson_val),
        "spearman": float(spearman_val),
        "top_k_precision": float(top_k_precision),
        "top_k_recall": float(top_k_recall),
        "top_k_hit_rate": float(top_k_hit_rate),
    }

    surf_pair = _resolve_surface_arrays(pred_arr, true_arr)
    if surf_pair is not None:
        pred_s, true_s = surf_pair
        results.update(calculate_per_surface_metrics(pred_s, true_s))
        results.update(calculate_per_surface_topk_metrics(pred_s, true_s))

    return results


def verify_records_alignment(y_true: np.ndarray, records: Sequence[Dict[str, Any]], atol: float = 1e-4) -> None:
    """Verify exact 1-to-1 ordering alignment between tensor ground truth and metadata records."""
    true_arr = np.asarray(y_true, dtype=np.float64)
    if len(records) != len(true_arr):
        raise ValueError(
            f"Metadata alignment length mismatch: {len(records)} records vs {len(true_arr)} surfaces."
        )
    if len(records) == 0:
        raise ValueError("Cannot align empty records list.")

    true_flat_rows = true_arr.reshape(len(true_arr), -1)
    for idx, rec in enumerate(records):
        if "viability_matrix" in rec or "viability" in rec:
            rec_mat = np.asarray(rec.get("viability_matrix", rec.get("viability")), dtype=np.float64).reshape(-1)
            if rec_mat.shape != true_flat_rows[idx].shape:
                raise ValueError(
                    f"Record {idx} viability shape mismatch: {rec_mat.shape} vs {true_flat_rows[idx].shape}."
                )
            if not np.allclose(rec_mat, true_flat_rows[idx], atol=atol, rtol=1e-5):
                raise ValueError(
                    f"Metadata alignment mismatch at surface index {idx}: "
                    f"record viability_matrix does not match y_true tensor ordering."
                )


def _drug_pair_key(rec: Dict[str, Any]) -> str:
    """Build deterministic ordered drug-pair identifier from NSC IDs or fallback SMILES."""
    id_a = str(rec.get("nsc_a", "")).strip() or str(rec.get("smiles_a", "")).strip()
    id_b = str(rec.get("nsc_b", "")).strip() or str(rec.get("smiles_b", "")).strip()
    if not id_a or not id_b:
        raise ValueError(f"Record missing drug identifiers for grouped evaluation: {rec}")
    return f"{id_a} + {id_b}"


def _cell_line_key(rec: Dict[str, Any]) -> str:
    """Build canonical cell-line identifier from record metadata."""
    cell = str(rec.get("cell_line_name", rec.get("Sample", ""))).strip()
    if not cell:
        raise ValueError(f"Record missing cell_line_name for grouped evaluation: {rec}")
    return cell


def _summarize_group_indices(
    surf_mse: np.ndarray,
    surf_mae: np.ndarray,
    surf_rmse: np.ndarray,
    group_indices: Dict[str, List[int]],
) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, Dict[str, float]] = {}
    for key in sorted(group_indices.keys()):
        idxs = group_indices[key]
        grouped[key] = {
            "n_surfaces": int(len(idxs)),
            "pooled_rmse": float(np.sqrt(np.mean(surf_mse[idxs]))),
            "pooled_mae": float(np.mean(surf_mae[idxs])),
            "surface_rmse_mean": float(np.mean(surf_rmse[idxs])),
            "surface_rmse_median": float(np.median(surf_rmse[idxs])),
        }
    return grouped


def calculate_grouped_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    records: Sequence[Dict[str, Any]],
    verify_alignment: bool = True,
) -> Dict[str, Any]:
    """Compute additive grouped error metrics stratified by drug pair and cell line."""
    pred_arr, true_arr = _validate_metric_arrays(y_pred, y_true)
    surf_pair = _resolve_surface_arrays(pred_arr, true_arr)
    if surf_pair is None:
        raise ValueError("Grouped metrics require surface arrays with first dimension matching records.")
    pred_s, true_s = surf_pair

    if verify_alignment:
        verify_records_alignment(true_s, records)
    elif len(records) != len(true_s):
        raise ValueError(f"Records length ({len(records)}) != surfaces count ({len(true_s)}).")

    surf_mse = np.mean((pred_s - true_s) ** 2, axis=1)
    surf_mae = np.mean(np.abs(pred_s - true_s), axis=1)
    surf_rmse = np.sqrt(surf_mse)

    pair_indices: Dict[str, List[int]] = {}
    cell_indices: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        pair_indices.setdefault(_drug_pair_key(rec), []).append(idx)
        cell_indices.setdefault(_cell_line_key(rec), []).append(idx)

    by_drug_pair = _summarize_group_indices(surf_mse, surf_mae, surf_rmse, pair_indices)
    by_cell_line = _summarize_group_indices(surf_mse, surf_mae, surf_rmse, cell_indices)

    pair_rmses = [v["pooled_rmse"] for v in by_drug_pair.values()]
    cell_rmses = [v["pooled_rmse"] for v in by_cell_line.values()]

    return {
        "by_drug_pair": by_drug_pair,
        "by_cell_line": by_cell_line,
        "summary": {
            "n_surfaces_total": int(len(true_s)),
            "n_drug_pairs": int(len(by_drug_pair)),
            "n_cell_lines": int(len(by_cell_line)),
            "drug_pair_pooled_rmse_mean": float(np.mean(pair_rmses)) if pair_rmses else 0.0,
            "drug_pair_pooled_rmse_median": float(np.median(pair_rmses)) if pair_rmses else 0.0,
            "cell_line_pooled_rmse_mean": float(np.mean(cell_rmses)) if cell_rmses else 0.0,
            "cell_line_pooled_rmse_median": float(np.median(cell_rmses)) if cell_rmses else 0.0,
        },
    }
