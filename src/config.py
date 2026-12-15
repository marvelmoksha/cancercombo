import os
import warnings
try:
    import yaml
except ImportError:
    yaml = None
from dataclasses import dataclass
from typing import Dict, Any, Optional

@dataclass
class ModelConfig:
    d_model: int
    n_heads: int
    d_ff: int
    dropout: float
    morgan_in_dim: int
    morgan_radius: int
    descriptor_in_dim: int
    cell_in_dim: int
    e_min: float
    e_max: float
    c_min: float
    c_max: float
    h_min: float
    h_max: float
    alpha_min: float
    alpha_max: float
    n_cell_tokens: int = 300
    prediction_head_emb_size: int = 256
    dti_in_dim: int = 2048
    dti_hidden_dim_1: int = 1024
    dti_hidden_dim_2: int = 512
    pathway_in_dim: int = 16
    pathway_out_dim: int = 256
    pathway_encoder_dropout: float = 0.20
    dti_modality_dropout: float = 0.20
    pathway_modality_dropout: float = 0.20
    both_biology_dropout: float = 0.10
    drug_emb_dim: int = 256
    pooling_mode: str = "attention"

@dataclass
class TrainingConfig:
    batch_size: int
    epochs: int
    lr: float
    weight_decay: float
    device: str
    checkpoint_dir: str
    save_top_k: int
    num_workers: int
    seed: int
    optimizer_name: str = "AdamW"
    scheduler_name: str = "ReduceLROnPlateau"
    scheduler_monitor: str = "val_rmse"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 10
    min_lr: float = 1.0e-6
    early_stopping_enabled: bool = True
    early_stopping_monitor: str = "val_rmse"
    early_stopping_mode: str = "min"
    early_stopping_patience: int = 40
    early_stopping_min_delta: float = 1.0e-4
    ranking_seed: Optional[int] = None
    dataloader_seed: Optional[int] = None
    cudnn_deterministic: bool = True


def _to_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in ("true", "1", "yes", "y", "t")


def _require_efficacy_bound(model_data: Dict[str, Any], key: str) -> float:
    """Explicitly require and validate an efficacy bound (no silent fallbacks)."""
    if key not in model_data or model_data[key] is None:
        raise ValueError(
            f"Configuration missing required 'model.{key}' parameter. "
            "Silent fallback defaults for efficacy bounds are prohibited."
        )
    raw_val = model_data[key]
    if isinstance(raw_val, bool):
        raise ValueError(f"Configuration 'model.{key}' must be a finite float, got bool {raw_val!r}.")
    try:
        val = float(raw_val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Configuration 'model.{key}' must be a finite float, got {raw_val!r}.") from exc
    if val != val or val in (float("inf"), float("-inf")):
        raise ValueError(f"Configuration 'model.{key}' must be finite, got {raw_val!r}.")
    return val


def load_config(config_path: str = "config.yaml") -> tuple[ModelConfig, TrainingConfig]:
    """Loads configuration parameters from config.yaml and returns dataclass objects.

    Args:
        config_path: Path to the configuration YAML file.

    Returns:
        tuple[ModelConfig, TrainingConfig]: Configuration dataclasses.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If config dict structure is invalid.
        KeyError: If required sections ('model', 'training') are missing.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")
        
    with open(config_path, "r", encoding="utf-8-sig") as f:
        if yaml is not None:
            config_dict = yaml.safe_load(f)
        else:
            content = f.read()
            config_dict = {}
            curr = None
            for line in content.splitlines():
                line_clean = line.split('#')[0].rstrip()
                if not line_clean.strip():
                    continue
                if not line.startswith(' ') and not line.startswith('\t') and line_clean.endswith(':'):
                    curr = line_clean.strip()[:-1].strip().lstrip('\ufeff')
                    config_dict[curr] = {}
                elif curr and ':' in line_clean:
                    k, v = line_clean.split(':', 1)
                    k = k.strip().lstrip('\ufeff')
                    v = v.strip().strip('"').strip("'")
                    if v.lower() == 'true':
                        v = True
                    elif v.lower() == 'false':
                        v = False
                    else:
                        try:
                            if '.' in v or 'e' in v.lower():
                                v = float(v)
                            else:
                                v = int(v)
                        except ValueError:
                            pass
                    config_dict[curr][k] = v

    if not isinstance(config_dict, dict):
        raise ValueError(f"Failed to parse config file at '{config_path}': content is not a dictionary.")

    # Normalize top-level keys
    config_dict = {
        str(k).strip().lstrip('\ufeff'): v
        for k, v in config_dict.items()
    }

    if "model" not in config_dict:
        sections = list(config_dict.keys())
        raise KeyError(f"Configuration file '{config_path}' missing required 'model' section. Available sections: {sections}")

    if "training" not in config_dict:
        sections = list(config_dict.keys())
        raise KeyError(f"Configuration file '{config_path}' missing required 'training' section. Available sections: {sections}")
        
    model_data = config_dict["model"]
    training_data = config_dict["training"]

    if isinstance(model_data, dict):
        model_data = {str(k).strip().lstrip('\ufeff'): v for k, v in model_data.items()}
    else:
        raise ValueError(f"'model' section in config file '{config_path}' must be a key-value dictionary.")

    if isinstance(training_data, dict):
        training_data = {str(k).strip().lstrip('\ufeff'): v for k, v in training_data.items()}
    else:
        raise ValueError(f"'training' section in config file '{config_path}' must be a key-value dictionary.")

    e_min_val = _require_efficacy_bound(model_data, "e_min")
    e_max_val = _require_efficacy_bound(model_data, "e_max")
    if e_min_val < 0.0:
        raise ValueError(f"Configuration 'model.e_min' must be non-negative (>= 0.0); got e_min={e_min_val}.")
    if e_min_val >= e_max_val:
        raise ValueError(
            f"Configuration 'model.e_min' must be strictly less than 'model.e_max'; "
            f"got e_min={e_min_val}, e_max={e_max_val}."
        )

    # Ensure types are correct from YAML loading
    raw_pred_emb = model_data.get("prediction_head_emb_size")
    raw_legacy_emb = model_data.get("emb_size")
    if raw_pred_emb is not None and raw_legacy_emb is not None:
        if isinstance(raw_pred_emb, bool) or isinstance(raw_legacy_emb, bool):
            raise ValueError("Configuration 'prediction_head_emb_size' and 'emb_size' must be integers, not bool.")
        pred_emb_val = int(raw_pred_emb)
        legacy_emb_val = int(raw_legacy_emb)
        if pred_emb_val != legacy_emb_val:
            raise ValueError(
                f"Conflicting configuration keys: 'model.prediction_head_emb_size' ({pred_emb_val}) != "
                f"deprecated 'model.emb_size' ({legacy_emb_val}). Remove 'model.emb_size' or make them match."
            )
        warnings.warn(
            "Configuration key 'model.emb_size' is deprecated and redundant with 'model.prediction_head_emb_size'; "
            "remove 'model.emb_size' from your YAML.",
            DeprecationWarning,
            stacklevel=2,
        )
        resolved_pred_emb = pred_emb_val
    elif raw_pred_emb is not None:
        if isinstance(raw_pred_emb, bool):
            raise ValueError("Configuration 'model.prediction_head_emb_size' must be an integer, not bool.")
        resolved_pred_emb = int(raw_pred_emb)
    elif raw_legacy_emb is not None:
        if isinstance(raw_legacy_emb, bool):
            raise ValueError("Configuration 'model.emb_size' must be an integer, not bool.")
        warnings.warn(
            "Configuration key 'model.emb_size' is deprecated; use 'model.prediction_head_emb_size' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        resolved_pred_emb = int(raw_legacy_emb)
    else:
        resolved_pred_emb = 256

    model_config = ModelConfig(
        d_model=int(model_data.get("d_model", 256)),
        n_heads=int(model_data.get("n_heads", 4)),
        d_ff=int(model_data.get("d_ff", 512)),
        dropout=float(model_data.get("dropout", 0.2)),
        morgan_in_dim=int(model_data.get("morgan_in_dim", 1024)),
        morgan_radius=int(model_data.get("morgan_radius", 2)),
        descriptor_in_dim=int(model_data.get("descriptor_in_dim", 200)),
        cell_in_dim=int(model_data.get("cell_in_dim", 976)),
        n_cell_tokens=int(model_data.get("n_cell_tokens", 300)),
        e_min=e_min_val,
        e_max=e_max_val,
        c_min=float(model_data.get("c_min", 1.0e-6)),
        c_max=float(model_data.get("c_max", 1.0e3)),
        h_min=float(model_data.get("h_min", 0.1)),
        h_max=float(model_data.get("h_max", 10.0)),
        alpha_min=float(model_data.get("alpha_min", 1.0e-4)),
        alpha_max=float(model_data.get("alpha_max", 100.0)),
        pooling_mode=model_data.get("pooling_mode", "attention"),
        prediction_head_emb_size=resolved_pred_emb,
        dti_in_dim=int(model_data.get("dti_in_dim", 2048)),
        dti_hidden_dim_1=int(model_data.get("dti_hidden_dim_1", 1024)),
        dti_hidden_dim_2=int(model_data.get("dti_hidden_dim_2", 512)),
        pathway_in_dim=int(model_data.get("pathway_in_dim", 16)),
        pathway_out_dim=int(model_data.get("pathway_out_dim", 256)),
        pathway_encoder_dropout=float(
            model_data.get("pathway_encoder_dropout", model_data.get("pathway_dropout", 0.20))
        ),
        dti_modality_dropout=float(
            model_data.get("dti_modality_dropout", model_data.get("dti_dropout", 0.20))
        ),
        pathway_modality_dropout=float(
            model_data.get("pathway_modality_dropout", model_data.get("pathway_dropout", 0.20))
        ),
        both_biology_dropout=float(model_data.get("both_biology_dropout", 0.10)),
        drug_emb_dim=int(model_data.get("drug_emb_dim", 256)),
    )

    for dp_name, dp_val in (
        ("dropout", model_config.dropout),
        ("pathway_encoder_dropout", model_config.pathway_encoder_dropout),
        ("dti_modality_dropout", model_config.dti_modality_dropout),
        ("pathway_modality_dropout", model_config.pathway_modality_dropout),
        ("both_biology_dropout", model_config.both_biology_dropout),
    ):
        if not (0.0 <= dp_val < 1.0):
            raise ValueError(
                f"Configuration 'model.{dp_name}' must be in [0.0, 1.0); got {dp_val}."
            )
    
    if model_config.prediction_head_emb_size < 4 or model_config.prediction_head_emb_size % 4 != 0:
        raise ValueError(
            f"Configuration 'model.prediction_head_emb_size' must be >= 4 and divisible by 4; "
            f"got {model_config.prediction_head_emb_size}."
        )

    training_config = TrainingConfig(
        batch_size=int(training_data["batch_size"]),
        epochs=int(training_data["epochs"]),
        lr=float(training_data["lr"]),
        weight_decay=float(training_data["weight_decay"]),
        device=str(training_data.get("device", "cuda")),
        checkpoint_dir=str(training_data.get("checkpoint_dir", "checkpoints/drugcell_crossattention")),
        save_top_k=int(training_data.get("save_top_k", 3)),
        num_workers=int(training_data.get("num_workers", 0)),
        seed=int(training_data.get("seed", 42)),

        optimizer_name=str(training_data.get("optimizer_name", "AdamW")),
        scheduler_name=str(training_data.get("scheduler_name", "ReduceLROnPlateau")),
        scheduler_monitor=str(training_data.get("scheduler_monitor", "val_rmse")),
        scheduler_factor=float(training_data.get("scheduler_factor", 0.5)),
        scheduler_patience=int(training_data.get("scheduler_patience", 10)),
        min_lr=float(training_data.get("min_lr", 1.0e-6)),
        early_stopping_enabled=_to_bool(training_data.get("early_stopping_enabled", True)),
        early_stopping_monitor=str(training_data.get("early_stopping_monitor", "val_rmse")),
        early_stopping_mode=str(training_data.get("early_stopping_mode", "min")),
        early_stopping_patience=int(training_data.get("early_stopping_patience", 40)),
        early_stopping_min_delta=float(training_data.get("early_stopping_min_delta", 1.0e-4)),
        ranking_seed=int(training_data["ranking_seed"]) if training_data.get("ranking_seed") is not None else None,
        dataloader_seed=int(training_data["dataloader_seed"]) if training_data.get("dataloader_seed") is not None else None,
        cudnn_deterministic=_to_bool(training_data.get("cudnn_deterministic", True)),
    )
    if training_config.early_stopping_patience < 1:
        raise ValueError(f"early_stopping_patience must be >= 1, got {training_config.early_stopping_patience}")
    if training_config.early_stopping_min_delta < 0.0:
        raise ValueError(f"early_stopping_min_delta must be >= 0.0, got {training_config.early_stopping_min_delta}")
    if training_config.early_stopping_mode not in ("min", "max"):
        raise ValueError(f"early_stopping_mode must be 'min' or 'max', got {training_config.early_stopping_mode!r}")

    
    return model_config, training_config


RAW_FEATURE_STORE_PATH = "data/features/ecfp4_1024_raw/drug_features_ecfp4_1024_raw.pt"

SCENARIO_CONFIG = {
    1: "data/splits/scenario1_combination.csv",
    2: "data/splits/scenario2_cell.csv",
    3: "data/splits/scenario3_drug_60_20_20.csv",
}


def get_scenario_split_path(scenario: int) -> str:
    """Resolve authoritative scenario split CSV path.

    Raises:
        ValueError: If scenario is not 1, 2, or 3.
        FileNotFoundError: If the authoritative split CSV does not exist on disk.
    """
    if scenario not in SCENARIO_CONFIG:
        raise ValueError(f"Unknown scenario {scenario}. Expected 1, 2, or 3.")
    path = SCENARIO_CONFIG[scenario]
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Authoritative split file missing for Scenario {scenario} at '{path}'. Fail loudly."
        )
    return path


def get_scenario_scaler_path(checkpoint_dir: str, scenario: int) -> str:
    """Return authoritative path for scenario-specific descriptor scaler."""
    return os.path.join(checkpoint_dir, f"descriptor_scaler_s{scenario}.npz")

