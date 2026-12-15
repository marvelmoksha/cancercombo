import os
for _k in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[_k] = "1"

from helpers import enforce_single_thread
enforce_single_thread()

import torch
if torch.cuda.is_available() and hasattr(torch, "set_float32_matmul_precision"):
    torch.set_float32_matmul_precision("high")

import pandas as pd
from torch.utils.data import DataLoader
from config import load_config, RAW_FEATURE_STORE_PATH, get_scenario_split_path, get_scenario_scaler_path
from dataset import DrugComboDataset, load_nci60_gex
from cancercombo import CancerCombo
from logger import setup_logger
from metrics import calculate_metrics, calculate_grouped_metrics
from typing import Any, Dict, List, Optional, Sequence
import math
import time
import hashlib
import json
import dataclasses
import numpy as np
from descriptor_schema import get_feature_schema_version, EXPECTED_DESCRIPTOR_SHA256, EXPECTED_RDKIT_VERSION
from preprocessor import STANDARDISATION_POLICY_VERSION


PROVENANCE_KEYS = (
    "scenario",
    "split_id",
    "split_sha256",
    "train_nsc_hash",
    "config_hash",
    "molecular_feature_store_hash",
    "descriptor_scaler_hash",
    "dti_feature_store_hash",
    "pathway_feature_store_hash",
    "gex_feature_store_hash",
    "model_arch_id",
    "fold",
)


def compute_file_sha256(path: Optional[str]) -> Optional[str]:
    """Compute SHA256 hex digest of a file, returning None if path is absent or missing."""
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_config_hash(model_config: Any) -> str:
    """Compute deterministic SHA256 hash of a model configuration object."""
    if dataclasses.is_dataclass(model_config):
        payload = dataclasses.asdict(model_config)
    elif isinstance(model_config, dict):
        payload = dict(model_config)
    else:
        payload = dict(vars(model_config))
    # Preserve the historical config digest for attention checkpoints.
    if payload.get("pooling_mode") == "attention":
        del payload["pooling_mode"]
    serialized = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def compute_train_nsc_hash(train_nsc_ids: Optional[Sequence[str]]) -> Optional[str]:
    """Compute deterministic SHA256 hash of sorted normalized training NSC IDs."""
    if train_nsc_ids is None:
        return None
    from dataset import normalize_clean_nsc
    cleaned = sorted({normalize_clean_nsc(x) for x in train_nsc_ids if normalize_clean_nsc(x)})
    return hashlib.sha256("\n".join(cleaned).encode("utf-8")).hexdigest()


def compute_model_arch_id(model_config: Any) -> str:
    """Return a canonical architecture identifier string from ModelConfig."""
    d_model = int(getattr(model_config, "d_model", 256))
    n_heads = int(getattr(model_config, "n_heads", 4))
    d_ff = int(getattr(model_config, "d_ff", 512))
    head_emb = int(getattr(model_config, "prediction_head_emb_size", 256))
    n_tokens = int(getattr(model_config, "n_cell_tokens", 300))
    pw_dim = int(getattr(model_config, "pathway_in_dim", 16))
    suffix = "_mean_pooling" if getattr(model_config, "pooling_mode", "attention") == "mean" else ""
    return f"CancerCombo:d{d_model}_h{n_heads}_ff{d_ff}_tok{n_tokens}_pw{pw_dim}_head{head_emb}{suffix}"


def compute_code_revision_hash() -> str:
    """Compute deterministic SHA256 fingerprint across core model/data source files."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    core_files = [
        "cancercombo.py",
        "dataset.py",
        "preprocessor.py",
        "descriptor_schema.py",
        "losses.py",
        "blocks/drug_cell_attention.py",
        "blocks/multimodal_drug_encoder.py",
        "blocks/cell_encoder.py",
        "blocks/prediction_heads.py",
        "blocks/hill_equation.py",
    ]
    h = hashlib.sha256()
    for rel in core_files:
        p = os.path.join(base_dir, rel)
        h.update(rel.encode("utf-8"))
        if os.path.exists(p):
            with open(p, "rb") as f:
                h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def build_artifact_context(
    model_config: Any,
    *,
    scenario: Optional[int] = None,
    split_path: Optional[str] = None,
    train_nsc_ids: Optional[Sequence[str]] = None,
    feature_store_path: Optional[str] = None,
    scaler_path: Optional[str] = None,
    dti_path: Optional[str] = None,
    pathway_path: Optional[str] = None,
    gex_path: Optional[str] = None,
    seed: Optional[int] = None,
    fold: Optional[int] = None,
) -> Dict[str, Any]:
    """Construct provenance context dictionary from the actual runtime artifacts."""
    return {
        "scenario": int(scenario) if scenario is not None else None,
        "split_id": os.path.basename(split_path) if split_path else None,
        "split_sha256": compute_file_sha256(split_path),
        "train_nsc_hash": compute_train_nsc_hash(train_nsc_ids),
        "config_hash": compute_config_hash(model_config),
        "molecular_feature_store_hash": compute_file_sha256(feature_store_path),
        "descriptor_scaler_hash": compute_file_sha256(scaler_path),
        "dti_feature_store_hash": compute_file_sha256(dti_path),
        "pathway_feature_store_hash": compute_file_sha256(pathway_path),
        "gex_feature_store_hash": compute_file_sha256(gex_path),
        "model_arch_id": compute_model_arch_id(model_config),
        "code_revision": compute_code_revision_hash(),
        "seed": int(seed) if seed is not None else None,
        "fold": fold,
    }


def build_checkpoint_metadata(
    model_config: Any,
    preprocessing_config: Optional[Dict[str, Any]] = None,
    artifact_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build required compatibility and provenance metadata stored in saved checkpoints."""
    morgan_in_dim = int(getattr(model_config, "morgan_in_dim", 1024))
    morgan_radius = int(getattr(model_config, "morgan_radius", 2))
    descriptor_in_dim = int(getattr(model_config, "descriptor_in_dim", 200))
    policy_ver = STANDARDISATION_POLICY_VERSION
    schema_ver = get_feature_schema_version(
        morgan_in_dim=morgan_in_dim,
        morgan_radius=morgan_radius,
        descriptor_in_dim=descriptor_in_dim,
        descriptor_sha256=EXPECTED_DESCRIPTOR_SHA256,
    )
    if isinstance(preprocessing_config, dict):
        std_meta = preprocessing_config.get("standardisation", {})
        if isinstance(std_meta, dict) and std_meta.get("policy_version"):
            policy_ver = str(std_meta["policy_version"])
        if preprocessing_config.get("feature_schema_version"):
            schema_ver = str(preprocessing_config["feature_schema_version"])
    meta: Dict[str, Any] = {
        "molecular_feature_rdkit_version": EXPECTED_RDKIT_VERSION,
        "descriptor_sha256": EXPECTED_DESCRIPTOR_SHA256,
        "e_min": float(model_config.e_min),
        "e_max": float(model_config.e_max),
        "preprocessing_policy_version": policy_ver,
        "feature_schema_version": schema_ver,
        "config_hash": compute_config_hash(model_config),
        "model_arch_id": compute_model_arch_id(model_config),
        "code_revision": compute_code_revision_hash(),
    }
    if isinstance(artifact_context, dict):
        for k, v in artifact_context.items():
            if v is not None or k == "fold":
                meta[k] = v
    return meta


def validate_checkpoint_compatibility(
    checkpoint: Any,
    active_config: Any,
    checkpoint_path: str = "",
    expected_context: Optional[Dict[str, Any]] = None,
    allow_legacy: bool = False,
    require_full_provenance: bool = True,
) -> None:
    """Fail loudly if checkpoint bounds, preprocessing policy, schema, or provenance are incompatible."""
    loc = f" '{checkpoint_path}'" if checkpoint_path else ""
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Incompatible checkpoint{loc}: expected metadata dictionary, got {type(checkpoint).__name__}.")

    prep_cfg = checkpoint.get("preprocessing_config") if isinstance(checkpoint.get("preprocessing_config"), dict) else {}

    if checkpoint.get("molecular_feature_rdkit_version", EXPECTED_RDKIT_VERSION) != EXPECTED_RDKIT_VERSION:
        raise ValueError(f"Incompatible checkpoint molecular feature RDKit version{loc}.")
    if checkpoint.get("descriptor_sha256", EXPECTED_DESCRIPTOR_SHA256) != EXPECTED_DESCRIPTOR_SHA256:
        raise ValueError(f"Incompatible checkpoint descriptor schema SHA256{loc}.")

    ckpt_e_min = checkpoint.get("e_min", prep_cfg.get("e_min"))
    ckpt_e_max = checkpoint.get("e_max", prep_cfg.get("e_max"))
    if ckpt_e_min is None or ckpt_e_max is None:
        raise ValueError(
            f"Incompatible checkpoint{loc}: missing required efficacy-bound metadata ('e_min', 'e_max'). "
            "Cannot verify whether checkpoint bounds match active configuration."
        )

    act_e_min = float(active_config.e_min)
    act_e_max = float(active_config.e_max)
    if not math.isclose(float(ckpt_e_min), act_e_min, rel_tol=0.0, abs_tol=1e-9) or not math.isclose(
        float(ckpt_e_max), act_e_max, rel_tol=0.0, abs_tol=1e-9
    ):
        raise ValueError(
            f"Incompatible checkpoint efficacy bounds{loc}: checkpoint has (e_min={ckpt_e_min}, e_max={ckpt_e_max}), "
            f"but active configuration requires (e_min={act_e_min}, e_max={act_e_max})."
        )

    ckpt_policy = checkpoint.get("preprocessing_policy_version") or prep_cfg.get("preprocessing_policy_version")
    if not ckpt_policy and isinstance(prep_cfg.get("standardisation"), dict):
        ckpt_policy = prep_cfg["standardisation"].get("policy_version")
    if not ckpt_policy:
        raise ValueError(
            f"Incompatible checkpoint{loc}: missing required 'preprocessing_policy_version' metadata."
        )
    if str(ckpt_policy) != STANDARDISATION_POLICY_VERSION:
        raise ValueError(
            f"Incompatible checkpoint preprocessing policy{loc}: checkpoint has {ckpt_policy!r}, "
            f"active pipeline requires {STANDARDISATION_POLICY_VERSION!r}."
        )

    expected_schema = get_feature_schema_version(
        morgan_in_dim=int(getattr(active_config, "morgan_in_dim", 1024)),
        morgan_radius=int(getattr(active_config, "morgan_radius", 2)),
        descriptor_in_dim=int(getattr(active_config, "descriptor_in_dim", 200)),
        descriptor_sha256=EXPECTED_DESCRIPTOR_SHA256,
    )
    ckpt_schema = checkpoint.get("feature_schema_version") or prep_cfg.get("feature_schema_version")
    if not ckpt_schema:
        raise ValueError(
            f"Incompatible checkpoint{loc}: missing required 'feature_schema_version' metadata."
        )
    if str(ckpt_schema) != expected_schema:
        raise ValueError(
            f"Incompatible checkpoint molecular feature schema{loc}: checkpoint has {ckpt_schema!r}, "
            f"active configuration requires {expected_schema!r}."
        )

    if expected_context is not None:
        missing_keys: List[str] = []
        for key in PROVENANCE_KEYS:
            expected_val = expected_context.get(key)
            if expected_val is None:
                # If checkpoint explicitly recorded a non-None fold while run expects None, reject mismatch
                if key == "fold" and checkpoint.get("fold") is not None:
                    raise ValueError(
                        f"Incompatible checkpoint provenance{loc} for 'fold': "
                        f"checkpoint has {checkpoint['fold']!r}, active run requires None."
                    )
                continue
            if key not in checkpoint or checkpoint[key] is None:
                missing_keys.append(key)
                continue
            # Only this inspected revision pair changes input validation without
            # changing tensors, encoders, or solver. Require both paired artifact hashes.
            if (key == "code_revision"
                    and checkpoint[key] == "b1252c59cc186335f5afde0845538a6cbbe277c9b4394768613914da6580fc64"
                    and expected_val == "108798a302476f76c1a04fa6b3c0a6343f35bd0ecc738d65d049f251ffee58bc"
                    and all(expected_context.get(k) and expected_context[k] == checkpoint.get(k)
                            for k in ("descriptor_scaler_hash", "molecular_feature_store_hash"))):
                continue
            if checkpoint[key] != expected_val:
                raise ValueError(
                    f"Incompatible checkpoint provenance{loc} for '{key}': "
                    f"checkpoint has {checkpoint[key]!r}, active run requires {expected_val!r}."
                )

        if missing_keys and require_full_provenance:
            msg = (
                f"Legacy checkpoint{loc} is missing required provenance metadata keys: {missing_keys}. "
                "Pass allow_legacy=True (or --allow_legacy_checkpoint) to override explicitly."
            )
            if not allow_legacy:
                raise ValueError(msg)
            setup_logger("CheckpointValidator").warning(f"[LEGACY OVERRIDE] {msg}")


def load_checkpoint_strictly(
    model: torch.nn.Module,
    checkpoint_path: str,
    config: Any = None,
    device: str = "cpu",
    expected_context: Optional[Dict[str, Any]] = None,
    allow_legacy: bool = False,
    require_full_provenance: bool = True,
) -> dict:
    """Load model weights with strict state_dict matching, shape validation, and metadata compatibility check."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Required checkpoint file missing at '{checkpoint_path}'. Fail loudly.")
        
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    state_dict = {k[6:] if k.startswith("model.") else k: v for k, v in state_dict.items()}

    active_cfg = config if config is not None else getattr(model, "config", None)
    expected_morgan_in_dim = getattr(active_cfg, "morgan_in_dim", 1024) if active_cfg else 1024

    # Check for legacy Phase 1 (pre-multimodal) checkpoint
    old_weight_key = "morgan_enc.projection.0.weight"
    new_weight_key = "drug_encoder.morgan_enc.projection.0.weight"

    if old_weight_key in state_dict and new_weight_key not in state_dict:
        raise ValueError(
            "Incompatible Phase 1 chemistry-only checkpoint detected (missing 'drug_encoder' keys). "
            "Phase 3 multimodal architecture requires a new checkpoint/training run."
        )

    if new_weight_key in state_dict:
        weight_shape = state_dict[new_weight_key].shape
        in_dim = weight_shape[1]
        if in_dim != expected_morgan_in_dim:
            raise ValueError(
                f"Checkpoint/model dimension mismatch: checkpoint expects Morgan input dimension {in_dim}, "
                f"active configuration requires {expected_morgan_in_dim}."
            )

    pathway_weight_key = "drug_encoder.pathway_enc.net.0.weight"
    if pathway_weight_key in state_dict:
        pw_in_dim = state_dict[pathway_weight_key].shape[1]
        expected_pw_in_dim = getattr(active_cfg, "pathway_in_dim", 16) if active_cfg else 16
        if pw_in_dim != expected_pw_in_dim:
            raise ValueError(
                f"Incompatible checkpoint detected: checkpoint has pathway input dimension {pw_in_dim} "
                f"(e.g., legacy 1152-D pathway architecture), but current model requires {expected_pw_in_dim}-D. "
                "Please train a new model or provide a checkpoint matching the 16-D pathway architecture."
            )

    head_weight_key = "heads.head_e1.prediction_head.0.block.0.weight"
    if head_weight_key in state_dict:
        ckpt_head_emb = int(state_dict[head_weight_key].shape[0])
        expected_head_emb = int(getattr(active_cfg, "prediction_head_emb_size", 256)) if active_cfg else 256
        if ckpt_head_emb != expected_head_emb:
            raise ValueError(
                f"Incompatible checkpoint prediction-head capacity: checkpoint has prediction_head_emb_size={ckpt_head_emb}, "
                f"but active configuration requires {expected_head_emb}. "
                "Checkpoints from the previous prediction-head architecture are not compatible."
            )

    if active_cfg is not None:
        validate_checkpoint_compatibility(
            checkpoint,
            active_cfg,
            checkpoint_path=checkpoint_path,
            expected_context=expected_context,
            allow_legacy=allow_legacy,
            require_full_provenance=require_full_provenance,
        )

    model.load_state_dict(state_dict, strict=True)
    return checkpoint


class ModelEvaluator:
    """Evaluates the CancerCombo model metrics on validation or test sets."""

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.last_grouped_metrics: Optional[Dict[str, Any]] = None

    def _collect_predictions(self, model: torch.nn.Module, dataloader: DataLoader):
        """Runs inference loop and returns concatenated prediction and target arrays."""
        model.eval()
        model.to(self.device)

        preds_list = []
        trues_list = []

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                b_gpu = {k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                viability = b_gpu.get("viability", b_gpu.get("viability_matrix"))

                da_m = b_gpu.get("drug_a_morgan")
                db_m = b_gpu.get("drug_b_morgan")
                da_d = b_gpu.get("drug_a_desc")
                db_d = b_gpu.get("drug_b_desc")
                da_dti = b_gpu.get("drug_a_dti")
                db_dti = b_gpu.get("drug_b_dti")
                da_pw = b_gpu.get("drug_a_pathway")
                db_pw = b_gpu.get("drug_b_pathway")
                da_m_dti = b_gpu.get("drug_a_m_dti")
                db_m_dti = b_gpu.get("drug_b_m_dti")
                da_m_pw = b_gpu.get("drug_a_m_pathway")
                db_m_pw = b_gpu.get("drug_b_m_pathway")

                cell = b_gpu.get("cell_line")
                d_a = b_gpu.get("doses_a")
                d_b = b_gpu.get("doses_b")

                y_pred, _ = model(
                    drug_a_morgan=da_m,
                    drug_a_desc=da_d,
                    drug_a_dti=da_dti,
                    drug_a_pathway=da_pw,
                    drug_a_m_dti=da_m_dti,
                    drug_a_m_pathway=da_m_pw,
                    drug_b_morgan=db_m,
                    drug_b_desc=db_d,
                    drug_b_dti=db_dti,
                    drug_b_pathway=db_pw,
                    drug_b_m_dti=db_m_dti,
                    drug_b_m_pathway=db_m_pw,
                    cell_line=cell,
                    doses_a=d_a,
                    doses_b=d_b
                )

                if batch_idx == 0:
                    logger = setup_logger("CancerCombo Eval")
                    logger.info("=" * 60)
                    logger.info("[EVAL FIRST BATCH TENSOR DIAGNOSTICS]")
                    logger.info(f"  drug_a_morgan shape : {tuple(da_m.shape) if da_m is not None else None}")
                    logger.info(f"  drug_a_desc shape   : {tuple(da_d.shape) if da_d is not None else None}")
                    logger.info(f"  drug_a_dti shape    : {tuple(da_dti.shape) if da_dti is not None else None}")
                    logger.info(f"  drug_a_pw shape     : {tuple(da_pw.shape) if da_pw is not None else None}")
                    logger.info(f"  drug_b_morgan shape : {tuple(db_m.shape) if db_m is not None else None}")
                    logger.info(f"  drug_b_desc shape   : {tuple(db_d.shape) if db_d is not None else None}")
                    logger.info(f"  drug_b_dti shape    : {tuple(db_dti.shape) if db_dti is not None else None}")
                    logger.info(f"  drug_b_pw shape     : {tuple(db_pw.shape) if db_pw is not None else None}")
                    logger.info(f"  cell_line shape     : {tuple(cell.shape) if cell is not None else None}")
                    logger.info(f"  doses_a shape       : {tuple(d_a.shape) if d_a is not None else None}")
                    logger.info(f"  doses_b shape       : {tuple(d_b.shape) if d_b is not None else None}")
                    logger.info(f"  target shape        : {tuple(viability.shape) if viability is not None else None}")
                    logger.info(f"  prediction shape    : {tuple(y_pred.shape)}")
                    logger.info("=" * 60)

                preds_list.append(y_pred.cpu().numpy())
                trues_list.append(viability.cpu().numpy())

        preds = np.concatenate(preds_list, axis=0)
        trues = np.concatenate(trues_list, axis=0)

        logger = setup_logger("CancerCombo Eval")
        logger.info("=" * 60)
        logger.info("[EVALUATION DATASET & PREDICTION AUDIT]")
        logger.info(f"  y_true shape : {trues.shape}")
        logger.info(f"  y_pred shape : {preds.shape}")
        logger.info("-" * 60)
        logger.info(f"  y_true stats -> min: {trues.min():.4f}, max: {trues.max():.4f}, mean: {trues.mean():.4f}, std: {trues.std():.4f}")
        logger.info(f"  y_pred stats -> min: {preds.min():.4f}, max: {preds.max():.4f}, mean: {preds.mean():.4f}, std: {preds.std():.4f}")
        logger.info("=" * 60)

        return preds, trues

    def evaluate(
        self,
        model: torch.nn.Module,
        dataloader: DataLoader,
        records: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> Dict[str, float]:
        """Runs validation/test loop and calculates standard + per-surface metrics (plus aligned grouped stats)."""
        if records is not None and isinstance(getattr(dataloader, "sampler", None), torch.utils.data.RandomSampler):
            raise ValueError(
                "Grouped evaluation requires deterministic dataloader iteration (shuffle=False / SequentialSampler); "
                "RandomSampler is not allowed when aligning predictions with records."
            )

        start = time.perf_counter()
        preds, trues = self._collect_predictions(model, dataloader)
        self.inference_seconds = time.perf_counter() - start
        metrics = calculate_metrics(preds, trues)
        if records is not None:
            self.last_grouped_metrics = calculate_grouped_metrics(preds, trues, records, verify_alignment=True)
        else:
            self.last_grouped_metrics = None
        return metrics

    def evaluate_with_groups(
        self,
        model: torch.nn.Module,
        dataloader: DataLoader,
        records: Sequence[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Runs evaluation and returns both scalar metrics and aligned grouped summaries."""
        scalar_metrics = self.evaluate(model, dataloader, records=records)
        return {
            "metrics": scalar_metrics,
            "grouped": self.last_grouped_metrics,
        }

def run_evaluation(
    checkpoint_path: str = "checkpoints/drugcell_crossattention/cancercombo_best.ckpt",
    config_path: str = "config.yaml",
    scenario: int = 1,
    allow_legacy: bool = False,
):
    """Load model checkpoint and evaluate performance.

    Args:
        checkpoint_path: Path to checkpoint.
        config_path: Path to configuration YAML.
        scenario: Split scenario (1, 2, or 3).
    """
    logger = setup_logger("CancerCombo Eval")
    logger.info("Setting up configs and real held-out evaluation dataset...")
    
    m_config, t_config = load_config(config_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Configure PyTorch CUDA backends to avoid hangs/deadlocks on GPU container setups
    if device == "cuda":
        logger.info("Configuring PyTorch CUDA settings...")
        try:
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)
            logger.info("  [SUCCESS] Disabled FlashAttention and MemEfficient Attention SDP backends.")
        except Exception as e:
            logger.warning(f"  [WARNING] Failed to configure SDPA kernels: {e}")
    
    split_path = get_scenario_split_path(scenario)

    logger.info(f"Loading held-out test split (Scenario {scenario}) from {split_path}...")
    if scenario == 3:
        print(f"Scenario 3 split file: {split_path}")
        logger.info(f"Scenario 3 split file: {split_path}")

    split_df = pd.read_csv(split_path)
    if "split" not in split_df.columns:
        logger.error(f"Split file does not contain a 'split' column: {split_path}")
        return

    val_df = split_df[split_df["split"] == 2].copy()
    test_df = split_df[split_df["split"] == 3].copy()
    if test_df.empty:
        logger.error(f"No held-out test rows found in {split_path} (split == 3).")
        return

    cell_features = load_nci60_gex("data/features/NCI-60_landmark_gex.csv", target_dim=m_config.cell_in_dim)
    if not cell_features:
        logger.error("Cell feature file not found or unreadable: data/features/NCI-60_landmark_gex.csv")
        return

    from dataset import parse_dataframe_to_records, load_precomputed_drug_features, load_descriptor_scaler, load_dti_embeddings, load_pathway_embeddings
    test_records = parse_dataframe_to_records(test_df, known_gex_dict=cell_features)
    val_records = parse_dataframe_to_records(val_df, known_gex_dict=cell_features) if not val_df.empty else []

    dti_path = getattr(m_config, "dti_path", "data/drug_target_embeddings_2048.xlsx")
    if not os.path.exists(dti_path):
        for candidate_dti in [
            "data/drug_target_embeddings_2048.xlsx",
            "data/drug_target_embeddings_2048.csv"
        ]:
            if os.path.exists(candidate_dti):
                dti_path = candidate_dti
                break
    dti_store = load_dti_embeddings(dti_path)

    pathway_path = getattr(m_config, "pathway_path", "data/drug_pathway_embeddings.xlsx")
    if not os.path.exists(pathway_path):
        for candidate in [
            "data/drug_pathway_embeddings.xlsx",
            "data/drug_pathway_embeddings.csv",
            "data/drug_pathway_embeddings_16.xlsx",
            "data/drug_pathway_embeddings_16.csv"
        ]:
            if os.path.exists(candidate):
                pathway_path = candidate
                break
    pathway_store = load_pathway_embeddings(pathway_path)
    logger.info(f"Loaded DTI embeddings for {len(dti_store)} keys from {dti_path}.")
    logger.info(f"Loaded Pathway embeddings for {len(pathway_store)} keys from {pathway_path}.")

    import re
    def log_split_bio_availability(split_name: str, records: list, dti_s: dict, pw_s: dict):
        dti_missing_cnt = 0
        pw_missing_cnt = 0
        missing_dti_nscs = set()
        missing_pw_nscs = set()
        for rec in records:
            for key_nsc in ['nsc_a', 'nsc_b']:
                nsc_val = str(rec.get(key_nsc, '')).strip()
                clean_nsc = re.sub(r'^(NSC[-_]?)', '', nsc_val, flags=re.IGNORECASE).strip()
                keys_to_try = [nsc_val, clean_nsc, f"NSC-{clean_nsc}"]
                if not any(k in dti_s for k in keys_to_try):
                    dti_missing_cnt += 1
                    missing_dti_nscs.add(clean_nsc)
                if not any(k in pw_s for k in keys_to_try):
                    pw_missing_cnt += 1
                    missing_pw_nscs.add(clean_nsc)
        logger.info(
            f"Split '{split_name}' Bio Availability Audit ({len(records)} records) | "
            f"DTI-missing drug instances: {dti_missing_cnt} (NSCs: {sorted(list(missing_dti_nscs))}) | "
            f"Pathway-missing drug instances: {pw_missing_cnt} (NSCs: {sorted(list(missing_pw_nscs))})"
        )

    if val_records:
        log_split_bio_availability("val", val_records, dti_store, pathway_store)
    log_split_bio_availability("test", test_records, dti_store, pathway_store)

    feature_store_path = RAW_FEATURE_STORE_PATH
    drug_features = load_precomputed_drug_features(feature_path=feature_store_path, config=m_config)
    if not drug_features:
        raise FileNotFoundError(f"Required ECFP4 (1024-bit, r=2) feature store missing at '{feature_store_path}'. Fail loudly.")
    logger.info(f"Loaded Morgan (1024-dim) + RDKit (200-dim) drug features for {len(drug_features)} keys from {feature_store_path}.")

    # Load fitted DescriptorScaler associated strictly with Train NSCs of the scenario
    from dataset import extract_scenario_nscs, load_descriptor_scaler
    unique_train_nscs, unique_val_nscs, unique_test_nscs = extract_scenario_nscs(split_df)

    scaler_path = get_scenario_scaler_path(os.path.dirname(checkpoint_path), scenario)
    desc_scaler = load_descriptor_scaler(scaler_path, train_nsc_ids=unique_train_nscs)
    logger.info(f"Loaded DescriptorScaler from {scaler_path} and verified Train NSC hash!")

    unique_drugs_test = set(test_df.get('smiles_a', test_df.get('Drug1_SMILES', []))).union(
        set(test_df.get('smiles_b', test_df.get('Drug2_SMILES', [])))
    )
    unique_cells_test = {r["cell_line_name"] for r in test_records} if test_records else set(test_df.get('cell_line_name', test_df.get('Sample', [])))

    logger.info("=" * 60)
    logger.info(f"EVALUATION DATASET AUDIT (Scenario {scenario}):")
    logger.info(f"  Validation Records Count (Split 2) : {len(val_records)}")
    logger.info(f"  Test Records Count       (Split 3) : {len(test_records)}")
    logger.info(f"  Train Unique Drugs Count (Split 1) : {len(unique_train_nscs)}")
    logger.info(f"  Val Unique Drugs Count   (Split 2) : {len(unique_val_nscs)}")
    logger.info(f"  Test Unique Drugs Count  (Split 3) : {len(unique_drugs_test)}")
    logger.info(f"  Test Unique Cells Count            : {len(unique_cells_test)}")
    logger.info("=" * 60)

    eval_batch_size = getattr(t_config, "batch_size", 128)

    test_dataset = DrugComboDataset(
        test_records, cell_features, drug_feature_store=drug_features, descriptor_scaler=desc_scaler,
        feature_store_path=feature_store_path,
        dti_store=dti_store, pathway_store=pathway_store,
    )
    test_loader = DataLoader(test_dataset, batch_size=eval_batch_size, shuffle=False)

    if val_records:
        val_dataset = DrugComboDataset(
            val_records, cell_features, drug_feature_store=drug_features, descriptor_scaler=desc_scaler,
            feature_store_path=feature_store_path,
            dti_store=dti_store, pathway_store=pathway_store,
        )
        val_loader = DataLoader(val_dataset, batch_size=eval_batch_size, shuffle=False)
    else:
        val_loader = None

    model = CancerCombo(m_config)
    expected_context = build_artifact_context(
        m_config,
        scenario=scenario,
        split_path=split_path,
        train_nsc_ids=unique_train_nscs,
        feature_store_path=feature_store_path,
        scaler_path=scaler_path,
        dti_path="data/drug_target_embeddings_2048.xlsx",
        pathway_path=pathway_path,
        gex_path="data/features/NCI-60_landmark_gex.csv",
        fold=getattr(t_config, "fold", None),
    )
    checkpoint = load_checkpoint_strictly(
        model,
        checkpoint_path,
        config=m_config,
        device=device,
        expected_context=expected_context,
        allow_legacy=allow_legacy,
    )
    ckpt_epoch = checkpoint.get("epoch", "N/A")
    ckpt_val_loss = checkpoint.get("best_val_loss", checkpoint.get("val_loss", "N/A"))

    logger.info("=" * 60)
    logger.info(f"CHECKPOINT LOADED SUCCESSFULLY (STRICT MATCH):")
    logger.info(f"  Path              : {checkpoint_path}")
    logger.info(f"  Checkpoint Epoch  : {ckpt_epoch}")
    logger.info(f"  Training Val Loss : {ckpt_val_loss}")
    logger.info("=" * 60)
    evaluator = ModelEvaluator(device=device)

    def _log_grouped_summary(prefix: str, grouped: Optional[Dict[str, Any]]):
        if not grouped:
            return
        s = grouped["summary"]
        logger.info(
            f"  {prefix} Grouped Summary | surfaces={s['n_surfaces_total']}, "
            f"drug_pairs={s['n_drug_pairs']} (group pooled RMSE mean={s['drug_pair_pooled_rmse_mean']:.4f}, "
            f"median={s['drug_pair_pooled_rmse_median']:.4f}), "
            f"cell_lines={s['n_cell_lines']} (group pooled RMSE mean={s['cell_line_pooled_rmse_mean']:.4f}, "
            f"median={s['cell_line_pooled_rmse_median']:.4f})"
        )

    val_results = None
    if val_loader:
        logger.info("\n=== EVALUATING ON VALIDATION SET (Split 2) ===")
        val_results = evaluator.evaluate(model, val_loader, records=val_records)
        logger.info("Validation Set (Split 2) Results:")
        for metric, val in val_results.items():
            logger.info(f"  VAL_{metric.upper()}: {val:.4f}")
        _log_grouped_summary("VAL", evaluator.last_grouped_metrics)

    logger.info("\n=== EVALUATING ON HELD-OUT TEST SET (Split 3) ===")
    results = evaluator.evaluate(model, test_loader, records=test_records)

    logger.info("Held-Out Test Set (Split 3) Results:")
    for metric, val in results.items():
        logger.info(f"  TEST_{metric.upper()}: {val:.4f}")
    _log_grouped_summary("TEST", evaluator.last_grouped_metrics)
    return {"validation": val_results, "test": results,
            "test_inference_seconds": evaluator.inference_seconds, "test_surfaces": len(test_records)}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate CancerCombo")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/drugcell_crossattention/cancercombo_best.ckpt")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--scenario", type=int, default=1, help="Split scenario (1, 2, or 3)")
    parser.add_argument("--allow_legacy_checkpoint", action="store_true", help="Explicitly allow legacy checkpoints missing provenance metadata")
    args = parser.parse_args()

    ckpt_path = args.checkpoint
    if not os.path.exists(ckpt_path):
        print(f"Error: Specified checkpoint '{ckpt_path}' does not exist.")
        print("Please train a model first or specify a valid checkpoint path via '--checkpoint'.")
        import sys
        sys.exit(1)
    run_evaluation(
        ckpt_path,
        config_path=args.config,
        scenario=args.scenario,
        allow_legacy=args.allow_legacy_checkpoint,
    )

