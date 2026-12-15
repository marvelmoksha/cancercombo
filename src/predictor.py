import os
import re
import torch
import numpy as np
from typing import Dict, Any, Optional, Sequence, Tuple

from config import ModelConfig, RAW_FEATURE_STORE_PATH
from cancercombo import CancerCombo
from dataset import (
    DescriptorScaler,
    convert_cell_name,
    load_descriptor_scaler,
    load_descriptor_scaler_pkl,
    load_nci60_gex,
    load_preprocessing_and_scaler_for_checkpoint,
    load_dti_embeddings,
    load_pathway_embeddings,
    normalize_clean_nsc,
)
from evaluate import build_artifact_context, load_checkpoint_strictly
from preprocessor import (
    MolecularPreprocessor,
    generate_molecular_features,
    generate_molecular_features_batch,
    get_ordered_descriptor_names,
)
from precompute_molecular_features import (
    validate_nsc_id,
    canonicalize_smiles,
    InvalidSMILESError,
)
from gene_schema import (
    EXPECTED_GENE_COUNT,
    EXPECTED_GENE_ORDER_SHA256,
    get_authoritative_gene_names,
    validate_gene_expression_order,
)
from nsc_mapping import AUTHORITATIVE_NSC_TO_SMILES, AUTHORITATIVE_NSC_TO_DRUG_NAME


EXPRESSION_CONVENTION = "nci60_landmark_training_scale"


def known_cell_expression(cell_line, store):
    """Resolve an exact dataset identifier or its established normalized alias."""
    if not isinstance(cell_line, str) or not cell_line.strip():
        raise ValueError("Scientific prediction requires an explicit cell-line identifier.")
    normalized = convert_cell_name(cell_line)
    for key in (cell_line, normalized, re.sub(r"[^A-Z0-9]", "", normalized.upper())):
        if key in store:
            return store[key]
    raise ValueError(f"Unknown cell line {cell_line!r} in the supplied expression dataset.")


class ConflictingInferenceNSCSMILESError(ValueError):
    """Raised when supplied NSC and SMILES represent conflicting chemical entities."""
    pass


def validate_nsc_smiles_consistency(
    nsc: Any,
    smiles: Any,
    context: str = "",
    reference_map: Optional[Dict[str, Tuple[str, str]]] = None,
) -> None:
    """Verify that supplied NSC identifier corresponds to supplied SMILES structure.

    Rules:
      1. If NSC is None, empty, or NaN, validation is skipped (supports novel SMILES prediction).
      2. If NSC is provided, it is normalized to numeric format via `validate_nsc_id()`.
      3. If normalized NSC is not present in the authoritative reference mapping, raises ValueError.
      4. Supplied SMILES is canonicalized using RDKit (preserving stereochemistry).
      5. Reference SMILES is canonicalized using RDKit (preserving stereochemistry).
      6. If canonical structures do not match, raises ConflictingInferenceNSCSMILESError.

    Args:
        nsc: Raw NSC identifier (int, float, str, or None).
        smiles: Raw SMILES string.
        context: Context label for diagnostic error reporting (e.g. 'Drug A' or 'Batch[3] Drug B').
        reference_map: Optional dictionary mapping clean NSC ID to (raw_smiles, canonical_smiles).
            Defaults to AUTHORITATIVE_NSC_TO_SMILES.

    Raises:
        ValueError: If NSC format is invalid or NSC is unknown in the reference map.
        InvalidSMILESError: If SMILES cannot be parsed by RDKit.
        ConflictingInferenceNSCSMILESError: If supplied SMILES does not match the NSC structure.
    """
    if nsc is None or (isinstance(nsc, float) and np.isnan(nsc)):
        return
    if isinstance(nsc, str) and not nsc.strip():
        return

    clean_nsc = validate_nsc_id(nsc, source=context or None)
    ref_dict = reference_map if reference_map is not None else AUTHORITATIVE_NSC_TO_SMILES

    prefix = f"[{context}] " if context else ""
    if clean_nsc not in ref_dict:
        raise ValueError(
            f"{prefix}Cannot verify NSC {nsc!r} (clean: {clean_nsc!r}): "
            f"NSC identifier is not present in the authoritative reference drug mapping."
        )

    ref_raw, ref_can = ref_dict[clean_nsc]
    input_can = canonicalize_smiles(smiles, nsc_id=clean_nsc, source=context or None)

    if input_can != ref_can:
        raise ConflictingInferenceNSCSMILESError(
            f"{prefix}NSC-SMILES consistency check failed for NSC {clean_nsc!r}: "
            f"supplied SMILES ({smiles!r}, canonical: {input_can!r}) does not match "
            f"authoritative compound structure ({ref_raw!r}, canonical: {ref_can!r})."
        )


class SynergyPredictor:
    """Inference class loaded from a trained checkpoint to run predictions on drug combinations.

    Guarantees numerical equivalence with the training/evaluation pipeline:
      - Uses the shared `generate_molecular_features` / `generate_molecular_features_batch` pipeline.
      - Keeps Morgan fingerprints binary {0, 1} without continuous scaling.
      - Loads and applies the checkpoint-associated TRAIN-only `DescriptorScaler` (never fits during inference).
      - Preserves active biological modality requirements (DTI 2048-D, Pathway 16-D) without fabricating zeros.
    """

    def __init__(
        self,
        checkpoint_path: str,
        config: Optional[ModelConfig] = None,
        device: str = "cpu",
        scaler_path: Optional[str] = None,
        preprocessing_config_path: Optional[str] = None,
        train_nsc_ids: Optional[Sequence[str]] = None,
        dti_store: Optional[Dict[str, np.ndarray]] = None,
        pathway_store: Optional[Dict[str, np.ndarray]] = None,
        dti_path: Optional[str] = None,
        pathway_path: Optional[str] = None,
        nsc_to_smiles_map: Optional[Dict[str, Any]] = None,
        nsc_to_name_map: Optional[Dict[str, str]] = None,
        cell_gex_dict: Optional[Dict[str, np.ndarray]] = None,
        cell_gex_path: Optional[str] = None,
        allow_legacy_checkpoint: bool = False,
    ):
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(device)
        self.nsc_to_smiles_map: Dict[str, Tuple[str, str]] = (
            dict(nsc_to_smiles_map) if nsc_to_smiles_map is not None else AUTHORITATIVE_NSC_TO_SMILES
        )
        self.nsc_to_name_map: Dict[str, str] = (
            dict(nsc_to_name_map) if nsc_to_name_map is not None else AUTHORITATIVE_NSC_TO_DRUG_NAME
        )

        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at '{checkpoint_path}'.")

        raw_ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        if config is None:
            config = raw_ckpt.get("config") if isinstance(raw_ckpt, dict) else None
        if config is None:
            raise ValueError(
                "ModelConfig must be provided or embedded in the checkpoint under 'config'."
            )
        self.config = config

        # Production checkpoints bind the actual NPZ bytes, including its pathway scaler.
        if raw_ckpt.get("descriptor_scaler_hash"):
            if scaler_path is None:
                scaler_path = os.path.join(os.path.dirname(checkpoint_path),
                                           f"descriptor_scaler_s{raw_ckpt['scenario']}.npz")
            if not str(scaler_path).endswith(".npz") or not os.path.isfile(scaler_path):
                raise ValueError(f"Checkpoint requires its verified descriptor/pathway NPZ scaler: {scaler_path}")

        self.model = CancerCombo(self.config)
        expected_context = build_artifact_context(
            self.config,
            train_nsc_ids=train_nsc_ids,
            feature_store_path=RAW_FEATURE_STORE_PATH if raw_ckpt.get("molecular_feature_store_hash") else None,
            scaler_path=scaler_path if (scaler_path and str(scaler_path).endswith(".npz")) else None,
            dti_path=dti_path,
            pathway_path=pathway_path,
            gex_path=cell_gex_path,
        )
        load_checkpoint_strictly(
            self.model,
            checkpoint_path,
            config=self.config,
            device=str(self.device),
            expected_context=expected_context,
            allow_legacy=allow_legacy_checkpoint,
            require_full_provenance=allow_legacy_checkpoint or False,
        )
        self.model.to(self.device)
        self.model.eval()

        # Load checkpoint-paired DescriptorScaler and preprocessing metadata
        if scaler_path is not None and train_nsc_ids is not None:
            if scaler_path.endswith(".pkl"):
                self.descriptor_scaler = load_descriptor_scaler_pkl(scaler_path, train_nsc_ids=list(train_nsc_ids))
            else:
                self.descriptor_scaler = load_descriptor_scaler(scaler_path, train_nsc_ids=list(train_nsc_ids))
            self.preprocessing_config: Dict[str, Any] = {}
        else:
            self.descriptor_scaler, self.preprocessing_config = load_preprocessing_and_scaler_for_checkpoint(
                checkpoint_path=checkpoint_path,
                model_config=self.config,
                scaler_path=scaler_path,
                preprocessing_config_path=preprocessing_config_path,
            )

        if not getattr(self.descriptor_scaler, "is_fitted", False):
            raise RuntimeError("Loaded DescriptorScaler is not fitted.")

        self.morgan_nbits = int(getattr(self.config, "morgan_in_dim", 1024))
        self.morgan_radius = int(getattr(self.config, "morgan_radius", 2))
        self.descriptor_dim = int(getattr(self.config, "descriptor_in_dim", 200))
        self.cell_in_dim = int(getattr(self.config, "cell_in_dim", 976))

        self.preprocessor = MolecularPreprocessor(
            morgan_nbits=self.morgan_nbits,
            morgan_radius=self.morgan_radius,
            n_descriptors=self.descriptor_dim,
        )

        # Verify active RDKit descriptor ordering matches persisted metadata if available
        saved_names = self.preprocessing_config.get("descriptor_names") if self.preprocessing_config else None
        if saved_names:
            active_names = get_ordered_descriptor_names(self.descriptor_dim)
            if list(saved_names) != list(active_names):
                raise ValueError(
                    "RDKit descriptor ordering mismatch between checkpoint preprocessing_config and active environment."
                )

        # Verify authoritative 976-gene ordering manifest and persisted metadata if available
        self.expected_gene_names = get_authoritative_gene_names()
        self.expected_gene_order_sha256 = EXPECTED_GENE_ORDER_SHA256
        if self.cell_in_dim != EXPECTED_GENE_COUNT:
            raise ValueError(
                f"Model cell_in_dim ({self.cell_in_dim}) does not match authoritative gene manifest count ({EXPECTED_GENE_COUNT})."
            )
        if self.preprocessing_config:
            saved_genes = self.preprocessing_config.get("gene_names")
            saved_gene_sha = self.preprocessing_config.get("gene_order_sha256")
            if saved_genes is not None:
                validate_gene_expression_order(
                    saved_genes,
                    expected_names=self.expected_gene_names,
                    expected_sha256=self.expected_gene_order_sha256,
                    context="SynergyPredictor preprocessing_config",
                )
            elif saved_gene_sha is not None and str(saved_gene_sha) != self.expected_gene_order_sha256:
                raise ValueError(
                    f"Gene-order SHA256 mismatch between checkpoint preprocessing_config "
                    f"({saved_gene_sha!r}) and active manifest ({self.expected_gene_order_sha256!r})."
                )

        # Optional frozen biological stores (exact DrugComboDataset lookup contract)
        self.dti_store = dti_store
        if self.dti_store is None and dti_path is not None:
            self.dti_store = load_dti_embeddings(dti_path)
        if self.dti_store is not None:
            if not isinstance(self.dti_store, dict) or len(self.dti_store) == 0:
                raise ValueError("Provided dti_store must be a non-empty dictionary mapping NSC IDs to 2048-D vectors.")

        self.pathway_store = pathway_store
        if self.pathway_store is None and pathway_path is not None:
            self.pathway_store = load_pathway_embeddings(pathway_path)
        if self.pathway_store is not None:
            if not isinstance(self.pathway_store, dict) or len(self.pathway_store) == 0:
                raise ValueError("Provided pathway_store must be a non-empty dictionary mapping NSC IDs to 16-D vectors.")
            self.descriptor_scaler.validate_pathway_scaler(context="SynergyPredictor.__init__")

        self._verified_expression_file = cell_gex_dict is None and cell_gex_path is not None
        self.cell_gex_dict = cell_gex_dict
        if self.cell_gex_dict is None and cell_gex_path is not None:
            self.cell_gex_dict = load_nci60_gex(
                cell_gex_path,
                target_dim=self.cell_in_dim,
                expected_gene_names=self.expected_gene_names,
                validate_gene_order=True,
            )
        if self.cell_gex_dict is not None:
            if not isinstance(self.cell_gex_dict, dict) or len(self.cell_gex_dict) == 0:
                raise ValueError("Provided cell_gex_dict must be a non-empty dictionary mapping cell lines to 976-D vectors.")

    @staticmethod
    def normalize_cell_line_name(cell_line_name: str) -> str:
        """Normalize a cell-line name consistently with training/evaluation using DeepSynBa rules."""
        return convert_cell_name(cell_line_name)

    def validate_cell_line_gene_names(self, gene_names: Sequence[str], context: str = "Inference") -> None:
        """Validate that an inference expression profile's ordered gene identifiers match training."""
        validate_gene_expression_order(
            gene_names,
            expected_names=self.expected_gene_names,
            expected_sha256=self.expected_gene_order_sha256,
            context=context,
        )

    def resolve_cell_line_expression(
        self,
        cell_line_name: str,
        cell_gex_dict: Optional[Dict[str, np.ndarray]] = None,
        cell_line_gene_names: Optional[Sequence[str]] = None,
        cell_line_expression_convention: Optional[str] = None,
    ) -> np.ndarray:
        """Resolve a cell-line name (e.g. 'MDA-MB-468' -> 'MDA_N') to its 976-D float32 expression profile."""
        if cell_line_gene_names is not None:
            self.validate_cell_line_gene_names(
                cell_line_gene_names, context=f"Cell '{cell_line_name}'"
            )
        store = cell_gex_dict if cell_gex_dict is not None else self.cell_gex_dict
        if not isinstance(store, dict) or len(store) == 0:
            raise ValueError(
                "Cell-line expression lookup requires a non-empty cell_gex_dict (passed explicitly or at init)."
            )
        values = known_cell_expression(cell_line_name, store)
        if cell_gex_dict is None and self._verified_expression_file:
            return self._expression_array(values, (self.cell_in_dim,), self.expected_gene_names,
                                          EXPRESSION_CONVENTION)
        return self._expression_array(values, (self.cell_in_dim,), cell_line_gene_names,
                                      cell_line_expression_convention)

    def _expression_array(self, values, shape, gene_names, convention):
        """External profiles must already use the NCI-60 training expression scale."""
        if not isinstance(values, np.ndarray):
            # Mixed boolean/numeric lists otherwise silently promote booleans to numbers.
            if any(isinstance(v, (bool, np.bool_)) for v in np.asarray(values, dtype=object).flat):
                raise ValueError("Gene expression cannot contain boolean values.")
        raw = np.asarray(values)
        if raw.dtype.kind not in "iuf":
            raise ValueError("Gene expression must be real numeric, non-boolean values.")
        arr = np.asarray(raw, dtype=np.float32)
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError(f"Gene expression must be finite with shape {shape}, got {arr.shape}.")
        if gene_names is None:
            raise ValueError("External gene expression requires ordered gene identifiers.")
        self.validate_cell_line_gene_names(gene_names)
        if convention != EXPRESSION_CONVENTION:
            raise ValueError(f"External expression must be supplied on the {EXPRESSION_CONVENTION} scale.")
        return arr

    @staticmethod
    def _validate_and_prepare_doses(
        doses_a: Any,
        doses_b: Any,
        doses_unit: str,
        expected_batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Shared strict validation and explicit unit ('uM' or 'M') handling for predict() and predict_batch()."""
        if not isinstance(doses_unit, str) or doses_unit not in ("uM", "M"):
            raise ValueError(
                f"doses_unit must be explicitly specified as 'uM' or 'M', got {doses_unit!r}"
            )

        if doses_a is None or doses_b is None:
            raise ValueError("Dose arrays doses_a and doses_b cannot be None.")

        try:
            da_arr = np.asarray(doses_a, dtype=np.float32).copy()
            db_arr = np.asarray(doses_b, dtype=np.float32).copy()
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Dose inputs must be numeric arrays: {exc}") from exc

        if expected_batch_size is None:
            if da_arr.ndim != 1 or db_arr.ndim != 1:
                raise ValueError(
                    f"Expected 1D dose vectors for predict(), got shapes {da_arr.shape} and {db_arr.shape}"
                )
            if da_arr.size == 0 or db_arr.size == 0:
                raise ValueError(
                    f"Dose vectors cannot be empty, got shapes {da_arr.shape} and {db_arr.shape}"
                )
        else:
            if da_arr.ndim != 2 or db_arr.ndim != 2:
                raise ValueError(
                    f"Expected 2D dose batches (B, M) and (B, N) for predict_batch(), "
                    f"got shapes {da_arr.shape} and {db_arr.shape}"
                )
            if da_arr.shape[0] != expected_batch_size or db_arr.shape[0] != expected_batch_size:
                raise ValueError(
                    f"Dose batch size mismatch: expected {expected_batch_size}, "
                    f"got doses_a={da_arr.shape[0]} and doses_b={db_arr.shape[0]}"
                )
            if da_arr.shape[1] == 0 or db_arr.shape[1] == 0:
                raise ValueError(
                    f"Batch dose vectors cannot have zero dose levels, got shapes {da_arr.shape} and {db_arr.shape}"
                )

        if not np.all(np.isfinite(da_arr)) or not np.all(np.isfinite(db_arr)):
            raise ValueError("Dose concentrations contain NaN or Inf values.")

        if np.any(da_arr < 0.0) or np.any(db_arr < 0.0):
            raise ValueError("Dose concentrations cannot be negative.")

        if doses_unit == "M":
            da_arr = da_arr * np.float32(1e6)
            db_arr = db_arr * np.float32(1e6)

        return da_arr, db_arr

    def resolve_drug_name(
        self,
        nsc_id: Optional[str],
        drug_name: Optional[str],
        label: str = "Drug",
    ) -> str:
        """Resolve drug name from NSC mapping when NSC ID is available, or require explicit drug_name."""
        has_nsc = nsc_id is not None and not (isinstance(nsc_id, float) and np.isnan(nsc_id)) and str(nsc_id).strip() != ""
        clean_explicit = drug_name.strip() if isinstance(drug_name, str) and drug_name.strip() else None

        if has_nsc:
            clean_nsc = validate_nsc_id(nsc_id, source=label)
            mapped_name = self.nsc_to_name_map.get(clean_nsc)
            if mapped_name is not None:
                if clean_explicit is not None and clean_explicit != mapped_name:
                    raise ValueError(
                        f"[{label}] Explicit drug name {clean_explicit!r} conflicts with authoritative "
                        f"NSC {clean_nsc!r} drug name {mapped_name!r}."
                    )
                return mapped_name
            if clean_explicit is not None:
                return clean_explicit
            raise ValueError(
                f"[{label}] Cannot resolve drug name for NSC {clean_nsc!r}: not found in NSC-to-drug-name mapping "
                f"and no explicit drug name was provided."
            )

        if clean_explicit is not None:
            return clean_explicit
        raise ValueError(
            f"[{label}] Drug identity cannot be established for training pair ordering: "
            f"provide either a valid NSC ID or an explicit non-empty drug name."
        )

    def order_pair_like_training(
        self,
        nsc_a: Optional[str] = None,
        nsc_b: Optional[str] = None,
        drug_name_a: Optional[str] = None,
        drug_name_b: Optional[str] = None,
    ) -> Tuple[bool, str, str]:
        """Determine whether caller pair (A, B) must be swapped to match training order (Drug1 <= Drug2).

        Returns:
            Tuple[bool, str, str]: (needs_swap, resolved_name_a, resolved_name_b)
        """
        name_a = self.resolve_drug_name(nsc_a, drug_name_a, label="Drug A")
        name_b = self.resolve_drug_name(nsc_b, drug_name_b, label="Drug B")
        needs_swap = name_a > name_b
        return needs_swap, name_a, name_b

    @staticmethod
    def _validate_bio_mask(mask_val: Any, label: str) -> float:
        """Validate a biological availability mask is finite and strictly binary {0.0, 1.0}."""
        if isinstance(mask_val, bool):
            raise ValueError(f"{label} availability mask must be float/int 0.0 or 1.0, got bool {mask_val}")
        arr = np.asarray(mask_val)
        if arr.ndim > 0:
            if arr.size != 1:
                raise ValueError(f"{label} availability mask must be scalar, got shape {arr.shape}")
            val = float(arr.reshape(-1)[0])
        else:
            try:
                val = float(arr.item())
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{label} availability mask must be numeric 0.0 or 1.0: {exc}") from exc
        if not np.isfinite(val) or val not in (0.0, 1.0):
            raise ValueError(f"{label} availability mask must be 0.0 or 1.0, got {val}")
        return val

    def preprocess_drug(self, smiles: str) -> Tuple[np.ndarray, np.ndarray]:
        """Generate binary Morgan FP (1024-D) and scaled RDKit descriptors (200-D) for one SMILES."""
        morgan_fp, raw_desc = generate_molecular_features(
            smiles,
            morgan_nbits=self.morgan_nbits,
            morgan_radius=self.morgan_radius,
            n_descriptors=self.descriptor_dim,
            raise_on_invalid=True,
            preprocessor=self.preprocessor,
        )
        scaled_desc = self.descriptor_scaler.transform(raw_desc)
        return morgan_fp, scaled_desc

    def preprocess_drugs_batch(self, smiles_list: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Generate binary Morgan FPs (B, 1024) and scaled RDKit descriptors (B, 200) for a batch."""
        morgan_batch, raw_desc_batch = generate_molecular_features_batch(
            smiles_list,
            morgan_nbits=self.morgan_nbits,
            morgan_radius=self.morgan_radius,
            n_descriptors=self.descriptor_dim,
            raise_on_invalid=True,
            preprocessor=self.preprocessor,
        )
        scaled_desc_batch = self.descriptor_scaler.transform(raw_desc_batch)
        return morgan_batch, scaled_desc_batch

    def _resolve_single_bio(
        self,
        label: str,
        nsc_id: Optional[str],
        explicit_dti: Optional[Any],
        explicit_pathway: Optional[Any],
        explicit_m_dti: Optional[Any],
        explicit_m_pathway: Optional[Any],
    ) -> Tuple[np.ndarray, float, np.ndarray, float]:
        """Resolve biological features using exact DrugComboDataset logic without fabricating zeros."""
        dti_dim = int(getattr(self.config, "dti_in_dim", 2048))
        pw_dim = int(getattr(self.config, "pathway_in_dim", 16))

        if explicit_dti is not None:
            if isinstance(explicit_dti, torch.Tensor):
                explicit_dti = explicit_dti.detach().cpu().numpy()
            dti_arr = np.asarray(explicit_dti, dtype=np.float32)
            if dti_arr.shape != (dti_dim,):
                raise ValueError(f"{label} DTI vector shape mismatch: expected ({dti_dim},), got {dti_arr.shape}")
            if not np.all(np.isfinite(dti_arr)):
                raise ValueError(f"{label} DTI vector contains non-finite (NaN/Inf) values.")
            m_dti = self._validate_bio_mask(explicit_m_dti, f"{label} DTI") if explicit_m_dti is not None else 1.0
        else:
            if explicit_m_dti is not None:
                self._validate_bio_mask(explicit_m_dti, f"{label} DTI")
            if self.dti_store is None:
                raise ValueError(
                    f"DTI modality is required, but {label} has no explicit DTI vector "
                    f"and no dti_store is loaded. Inference will not invent zero DTI vectors."
                )
            clean_nsc = normalize_clean_nsc(nsc_id)
            if not clean_nsc:
                raise ValueError(
                    f"DTI modality is required and dti_store is loaded, but {label} is missing a valid nsc_id "
                    f"(got {nsc_id!r}). Inference will not invent zero DTI vectors."
                )
            raw_key = str(nsc_id).strip()
            keys = [raw_key, clean_nsc, f"NSC-{clean_nsc}"]
            found = next((self.dti_store[k] for k in keys if k in self.dti_store), None)
            if found is not None:
                if isinstance(found, torch.Tensor):
                    found = found.detach().cpu().numpy()
                dti_arr = np.asarray(found, dtype=np.float32)
                if dti_arr.shape != (dti_dim,):
                    raise ValueError(
                        f"Stored DTI vector dimension mismatch for {label} NSC '{clean_nsc}': "
                        f"expected ({dti_dim},), got {dti_arr.shape}"
                    )
                if not np.all(np.isfinite(dti_arr)):
                    raise ValueError(
                        f"Stored DTI vector for {label} NSC '{clean_nsc}' contains non-finite (NaN/Inf) values."
                    )
                m_dti = 1.0
            else:
                dti_arr = np.zeros(dti_dim, dtype=np.float32)
                m_dti = 0.0
            if explicit_m_dti is not None:
                val_m = self._validate_bio_mask(explicit_m_dti, f"{label} DTI")
                if val_m != m_dti:
                    raise ValueError(
                        f"{label} explicit DTI mask ({val_m}) conflicts with store lookup availability ({m_dti})."
                    )

        if explicit_pathway is not None:
            if isinstance(explicit_pathway, torch.Tensor):
                explicit_pathway = explicit_pathway.detach().cpu().numpy()
            pw_arr = np.asarray(explicit_pathway, dtype=np.float32)
            if pw_arr.shape != (pw_dim,):
                raise ValueError(f"{label} Pathway vector shape mismatch: expected ({pw_dim},), got {pw_arr.shape}")
            if not np.all(np.isfinite(pw_arr)):
                raise ValueError(f"{label} Pathway vector contains non-finite (NaN/Inf) values.")
            m_pw = self._validate_bio_mask(explicit_m_pathway, f"{label} Pathway") if explicit_m_pathway is not None else 1.0
        else:
            if explicit_m_pathway is not None:
                self._validate_bio_mask(explicit_m_pathway, f"{label} Pathway")
            if self.pathway_store is None:
                raise ValueError(
                    f"Pathway modality is required, but {label} has no explicit pathway vector "
                    f"and no pathway_store is loaded. Inference will not invent zero pathway vectors."
                )
            clean_nsc = normalize_clean_nsc(nsc_id)
            if not clean_nsc:
                raise ValueError(
                    f"Pathway modality is required and pathway_store is loaded, but {label} is missing a valid nsc_id "
                    f"(got {nsc_id!r}). Inference will not invent zero pathway vectors."
                )
            raw_key = str(nsc_id).strip()
            keys = [raw_key, clean_nsc, f"NSC-{clean_nsc}"]
            found = next((self.pathway_store[k] for k in keys if k in self.pathway_store), None)
            if found is not None:
                if isinstance(found, torch.Tensor):
                    found = found.detach().cpu().numpy()
                pw_arr = np.asarray(found, dtype=np.float32)
                if pw_arr.shape != (pw_dim,):
                    raise ValueError(
                        f"Stored Pathway vector dimension mismatch for {label} NSC '{clean_nsc}': "
                        f"expected ({pw_dim},), got {pw_arr.shape}"
                    )
                if not np.all(np.isfinite(pw_arr)):
                    raise ValueError(
                        f"Stored Pathway vector for {label} NSC '{clean_nsc}' contains non-finite (NaN/Inf) values."
                    )
                m_pw = 1.0
            else:
                pw_arr = np.zeros(pw_dim, dtype=np.float32)
                m_pw = 0.0
            if explicit_m_pathway is not None:
                val_m = self._validate_bio_mask(explicit_m_pathway, f"{label} Pathway")
                if val_m != m_pw:
                    raise ValueError(
                        f"{label} explicit Pathway mask ({val_m}) conflicts with store lookup availability ({m_pw})."
                    )

        if float(m_pw) != 0.0:
            pw_arr = self.descriptor_scaler.transform_pathway(pw_arr, mask=m_pw)
        else:
            pw_arr = np.zeros(pw_dim, dtype=np.float32)

        return dti_arr, m_dti, pw_arr, m_pw

    def predict(
        self,
        smiles_a: str,
        smiles_b: str,
        cell_line_gene_expr: np.ndarray,
        doses_a: np.ndarray,
        doses_b: np.ndarray,
        *,
        doses_unit: str,
        nsc_a: Optional[str] = None,
        nsc_b: Optional[str] = None,
        drug_name_a: Optional[str] = None,
        drug_name_b: Optional[str] = None,
        drug_a_dti: Optional[np.ndarray] = None,
        drug_a_pathway: Optional[np.ndarray] = None,
        drug_b_dti: Optional[np.ndarray] = None,
        drug_b_pathway: Optional[np.ndarray] = None,
        drug_a_m_dti: Optional[float] = None,
        drug_a_m_pathway: Optional[float] = None,
        drug_b_m_dti: Optional[float] = None,
        drug_b_m_pathway: Optional[float] = None,
        cell_line_gene_names: Optional[Sequence[str]] = None,
        cell_line_expression_convention: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run single-combination prediction, enforcing training pair ordering (Drug1 <= Drug2).

        Args:
            smiles_a: SMILES string of Drug A.
            smiles_b: SMILES string of Drug B.
            cell_line_gene_expr: Array of shape (cell_in_dim,).
            doses_a: Dose levels of Drug A.
            doses_b: Dose levels of Drug B.
            doses_unit: Explicit concentration unit, strictly 'uM' or 'M' (no default).
        """
        validate_nsc_smiles_consistency(nsc_a, smiles_a, context="Drug A", reference_map=self.nsc_to_smiles_map)
        validate_nsc_smiles_consistency(nsc_b, smiles_b, context="Drug B", reference_map=self.nsc_to_smiles_map)

        swapped, _, _ = self.order_pair_like_training(
            nsc_a=nsc_a, nsc_b=nsc_b, drug_name_a=drug_name_a, drug_name_b=drug_name_b
        )

        morgan_a, desc_a = self.preprocess_drug(smiles_a)
        morgan_b, desc_b = self.preprocess_drug(smiles_b)

        cell_arr = self._expression_array(cell_line_gene_expr, (self.cell_in_dim,), cell_line_gene_names, cell_line_expression_convention)

        da_arr, db_arr = self._validate_and_prepare_doses(
            doses_a, doses_b, doses_unit=doses_unit, expected_batch_size=None
        )

        dti_a, m_dti_a, pw_a, m_pw_a = self._resolve_single_bio(
            "Drug A", nsc_a, drug_a_dti, drug_a_pathway, drug_a_m_dti, drug_a_m_pathway
        )
        dti_b, m_dti_b, pw_b, m_pw_b = self._resolve_single_bio(
            "Drug B", nsc_b, drug_b_dti, drug_b_pathway, drug_b_m_dti, drug_b_m_pathway
        )

        if swapped:
            morgan_1, desc_1, dti_1, m_dti_1, pw_1, m_pw_1, d_1 = morgan_b, desc_b, dti_b, m_dti_b, pw_b, m_pw_b, db_arr
            morgan_2, desc_2, dti_2, m_dti_2, pw_2, m_pw_2, d_2 = morgan_a, desc_a, dti_a, m_dti_a, pw_a, m_pw_a, da_arr
        else:
            morgan_1, desc_1, dti_1, m_dti_1, pw_1, m_pw_1, d_1 = morgan_a, desc_a, dti_a, m_dti_a, pw_a, m_pw_a, da_arr
            morgan_2, desc_2, dti_2, m_dti_2, pw_2, m_pw_2, d_2 = morgan_b, desc_b, dti_b, m_dti_b, pw_b, m_pw_b, db_arr

        kwargs: Dict[str, Any] = {
            "drug_a_morgan": torch.from_numpy(morgan_1).unsqueeze(0).to(self.device),
            "drug_a_desc": torch.from_numpy(desc_1).unsqueeze(0).to(self.device),
            "drug_a_dti": torch.from_numpy(dti_1).unsqueeze(0).to(self.device),
            "drug_a_m_dti": torch.tensor([m_dti_1], dtype=torch.float32, device=self.device),
            "drug_a_pathway": torch.from_numpy(pw_1).unsqueeze(0).to(self.device),
            "drug_a_m_pathway": torch.tensor([m_pw_1], dtype=torch.float32, device=self.device),
            "drug_b_morgan": torch.from_numpy(morgan_2).unsqueeze(0).to(self.device),
            "drug_b_desc": torch.from_numpy(desc_2).unsqueeze(0).to(self.device),
            "drug_b_dti": torch.from_numpy(dti_2).unsqueeze(0).to(self.device),
            "drug_b_m_dti": torch.tensor([m_dti_2], dtype=torch.float32, device=self.device),
            "drug_b_pathway": torch.from_numpy(pw_2).unsqueeze(0).to(self.device),
            "drug_b_m_pathway": torch.tensor([m_pw_2], dtype=torch.float32, device=self.device),
            "cell_line": torch.from_numpy(cell_arr).unsqueeze(0).to(self.device),
            "doses_a": torch.from_numpy(d_1).unsqueeze(0).to(self.device),
            "doses_b": torch.from_numpy(d_2).unsqueeze(0).to(self.device),
        }

        with torch.no_grad():
            y_pred, params = self.model(**kwargs)

        mat = y_pred.squeeze(0).cpu().numpy()
        e1, e2, e3, log_c1, log_c2, h1, h2, alpha = params
        if swapped:
            mat = mat.T.copy()
            e1, e2 = e2, e1
            log_c1, log_c2 = log_c2, log_c1
            h1, h2 = h2, h1

        return {
            "predicted_viability_matrix": mat,
            "pharmacological_parameters": {
                "e1": float(e1.item()),
                "e2": float(e2.item()),
                "e3": float(e3.item()),
                "log_c1": float(log_c1.item()),
                "log_c2": float(log_c2.item()),
                "c1": float(torch.exp(log_c1).item()),
                "c2": float(torch.exp(log_c2).item()),
                "h1": float(h1.item()),
                "h2": float(h2.item()),
                "alpha": float(alpha.item()),
            },
        }

    def predict_batch(
        self,
        smiles_a_list: Sequence[str],
        smiles_b_list: Sequence[str],
        cell_line_gene_expr_batch: np.ndarray,
        doses_a_batch: np.ndarray,
        doses_b_batch: np.ndarray,
        *,
        doses_unit: str,
        nsc_a_list: Optional[Sequence[Optional[str]]] = None,
        nsc_b_list: Optional[Sequence[Optional[str]]] = None,
        drug_name_a_list: Optional[Sequence[Optional[str]]] = None,
        drug_name_b_list: Optional[Sequence[Optional[str]]] = None,
        drug_a_dti_batch: Optional[np.ndarray] = None,
        drug_a_pathway_batch: Optional[np.ndarray] = None,
        drug_b_dti_batch: Optional[np.ndarray] = None,
        drug_b_pathway_batch: Optional[np.ndarray] = None,
        drug_a_m_dti_batch: Optional[np.ndarray] = None,
        drug_a_m_pathway_batch: Optional[np.ndarray] = None,
        drug_b_m_dti_batch: Optional[np.ndarray] = None,
        drug_b_m_pathway_batch: Optional[np.ndarray] = None,
        cell_line_gene_names: Optional[Sequence[str]] = None,
        cell_line_expression_convention: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run batched combination prediction using batch MF/MD preprocessing and training pair ordering."""
        n = len(smiles_a_list)
        if n == 0:
            raise ValueError("Batch inputs cannot be empty (batch size must be >= 1).")
        if len(smiles_b_list) != n:
            raise ValueError(f"Batch length mismatch: smiles_a={n}, smiles_b={len(smiles_b_list)}")

        for arg_name, arg_val in [
            ("nsc_a_list", nsc_a_list),
            ("nsc_b_list", nsc_b_list),
            ("drug_name_a_list", drug_name_a_list),
            ("drug_name_b_list", drug_name_b_list),
            ("drug_a_dti_batch", drug_a_dti_batch),
            ("drug_a_pathway_batch", drug_a_pathway_batch),
            ("drug_b_dti_batch", drug_b_dti_batch),
            ("drug_b_pathway_batch", drug_b_pathway_batch),
            ("drug_a_m_dti_batch", drug_a_m_dti_batch),
            ("drug_a_m_pathway_batch", drug_a_m_pathway_batch),
            ("drug_b_m_dti_batch", drug_b_m_dti_batch),
            ("drug_b_m_pathway_batch", drug_b_m_pathway_batch),
        ]:
            if arg_val is not None and len(arg_val) != n:
                raise ValueError(f"Batch length mismatch for {arg_name}: expected {n}, got {len(arg_val)}")

        for arr_name, arr_val, expected_ndim in [
            ("drug_a_dti_batch", drug_a_dti_batch, 2),
            ("drug_a_pathway_batch", drug_a_pathway_batch, 2),
            ("drug_b_dti_batch", drug_b_dti_batch, 2),
            ("drug_b_pathway_batch", drug_b_pathway_batch, 2),
            ("drug_a_m_dti_batch", drug_a_m_dti_batch, 1),
            ("drug_a_m_pathway_batch", drug_a_m_pathway_batch, 1),
            ("drug_b_m_dti_batch", drug_b_m_dti_batch, 1),
            ("drug_b_m_pathway_batch", drug_b_m_pathway_batch, 1),
        ]:
            if arr_val is not None:
                arr_np = np.asarray(arr_val)
                if arr_np.ndim != expected_ndim:
                    raise ValueError(
                        f"Expected {expected_ndim}D array for {arr_name}, got shape {arr_np.shape}"
                    )

        swapped_flags = []
        for i in range(n):
            nsc_a_val = nsc_a_list[i] if nsc_a_list is not None else None
            nsc_b_val = nsc_b_list[i] if nsc_b_list is not None else None
            name_a_val = drug_name_a_list[i] if drug_name_a_list is not None else None
            name_b_val = drug_name_b_list[i] if drug_name_b_list is not None else None
            validate_nsc_smiles_consistency(
                nsc_a_val, smiles_a_list[i], context=f"Batch[{i}] Drug A", reference_map=self.nsc_to_smiles_map
            )
            validate_nsc_smiles_consistency(
                nsc_b_val, smiles_b_list[i], context=f"Batch[{i}] Drug B", reference_map=self.nsc_to_smiles_map
            )
            swapped_i, _, _ = self.order_pair_like_training(
                nsc_a=nsc_a_val, nsc_b=nsc_b_val, drug_name_a=name_a_val, drug_name_b=name_b_val
            )
            swapped_flags.append(swapped_i)

        morgan_a, desc_a = self.preprocess_drugs_batch(smiles_a_list)
        morgan_b, desc_b = self.preprocess_drugs_batch(smiles_b_list)

        cell_arr = self._expression_array(cell_line_gene_expr_batch, (n, self.cell_in_dim), cell_line_gene_names, cell_line_expression_convention)

        da_arr, db_arr = self._validate_and_prepare_doses(
            doses_a_batch, doses_b_batch, doses_unit=doses_unit, expected_batch_size=n
        )

        all_swapped = all(swapped_flags)
        any_swapped = any(swapped_flags)
        if any_swapped and not all_swapped and da_arr.shape[1] != db_arr.shape[1]:
            raise ValueError(
                "predict_batch() requires equal dose grid lengths (M == N) when batch items have mixed pair ordering."
            )

        m1_l, d1_l, dti1_l, mdti1_l, pw1_l, mpw1_l, da1_l = [], [], [], [], [], [], []
        m2_l, d2_l, dti2_l, mdti2_l, pw2_l, mpw2_l, db2_l = [], [], [], [], [], [], []
        for i in range(n):
            da, mda, pa, mpa = self._resolve_single_bio(
                f"Drug A[{i}]",
                nsc_a_list[i] if nsc_a_list is not None else None,
                drug_a_dti_batch[i] if drug_a_dti_batch is not None else None,
                drug_a_pathway_batch[i] if drug_a_pathway_batch is not None else None,
                float(drug_a_m_dti_batch[i]) if drug_a_m_dti_batch is not None else None,
                float(drug_a_m_pathway_batch[i]) if drug_a_m_pathway_batch is not None else None,
            )
            db, mdb, pb, mpb = self._resolve_single_bio(
                f"Drug B[{i}]",
                nsc_b_list[i] if nsc_b_list is not None else None,
                drug_b_dti_batch[i] if drug_b_dti_batch is not None else None,
                drug_b_pathway_batch[i] if drug_b_pathway_batch is not None else None,
                float(drug_b_m_dti_batch[i]) if drug_b_m_dti_batch is not None else None,
                float(drug_b_m_pathway_batch[i]) if drug_b_m_pathway_batch is not None else None,
            )
            if swapped_flags[i]:
                m1_l.append(morgan_b[i]); d1_l.append(desc_b[i]); dti1_l.append(db); mdti1_l.append(mdb); pw1_l.append(pb); mpw1_l.append(mpb); da1_l.append(db_arr[i])
                m2_l.append(morgan_a[i]); d2_l.append(desc_a[i]); dti2_l.append(da); mdti2_l.append(mda); pw2_l.append(pa); mpw2_l.append(mpa); db2_l.append(da_arr[i])
            else:
                m1_l.append(morgan_a[i]); d1_l.append(desc_a[i]); dti1_l.append(da); mdti1_l.append(mda); pw1_l.append(pa); mpw1_l.append(mpa); da1_l.append(da_arr[i])
                m2_l.append(morgan_b[i]); d2_l.append(desc_b[i]); dti2_l.append(db); mdti2_l.append(mdb); pw2_l.append(pb); mpw2_l.append(mpb); db2_l.append(db_arr[i])

        kwargs: Dict[str, Any] = {
            "drug_a_morgan": torch.from_numpy(np.stack(m1_l)).to(self.device),
            "drug_a_desc": torch.from_numpy(np.stack(d1_l)).to(self.device),
            "drug_a_dti": torch.from_numpy(np.stack(dti1_l)).to(self.device),
            "drug_a_m_dti": torch.tensor(mdti1_l, dtype=torch.float32, device=self.device),
            "drug_a_pathway": torch.from_numpy(np.stack(pw1_l)).to(self.device),
            "drug_a_m_pathway": torch.tensor(mpw1_l, dtype=torch.float32, device=self.device),
            "drug_b_morgan": torch.from_numpy(np.stack(m2_l)).to(self.device),
            "drug_b_desc": torch.from_numpy(np.stack(d2_l)).to(self.device),
            "drug_b_dti": torch.from_numpy(np.stack(dti2_l)).to(self.device),
            "drug_b_m_dti": torch.tensor(mdti2_l, dtype=torch.float32, device=self.device),
            "drug_b_pathway": torch.from_numpy(np.stack(pw2_l)).to(self.device),
            "drug_b_m_pathway": torch.tensor(mpw2_l, dtype=torch.float32, device=self.device),
            "cell_line": torch.from_numpy(cell_arr).to(self.device),
            "doses_a": torch.from_numpy(np.stack(da1_l)).to(self.device),
            "doses_b": torch.from_numpy(np.stack(db2_l)).to(self.device),
        }

        with torch.no_grad():
            y_pred, params = self.model(**kwargs)

        mats = y_pred.cpu().numpy()
        e1, e2, e3, log_c1, log_c2, h1, h2, alpha = params
        e1_np = e1.squeeze(-1).cpu().numpy()
        e2_np = e2.squeeze(-1).cpu().numpy()
        e3_np = e3.squeeze(-1).cpu().numpy()
        lc1_np = log_c1.squeeze(-1).cpu().numpy()
        lc2_np = log_c2.squeeze(-1).cpu().numpy()
        h1_np = h1.squeeze(-1).cpu().numpy()
        h2_np = h2.squeeze(-1).cpu().numpy()
        a_np = alpha.squeeze(-1).cpu().numpy()

        if all_swapped:
            mats = np.transpose(mats, (0, 2, 1)).copy()
            e1_np, e2_np = e2_np, e1_np
            lc1_np, lc2_np = lc2_np, lc1_np
            h1_np, h2_np = h2_np, h1_np
        else:
            for i, swapped_i in enumerate(swapped_flags):
                if swapped_i:
                    mats[i] = mats[i].T.copy()
                    e1_np[i], e2_np[i] = e2_np[i], e1_np[i]
                    lc1_np[i], lc2_np[i] = lc2_np[i], lc1_np[i]
                    h1_np[i], h2_np[i] = h2_np[i], h1_np[i]

        return {
            "predicted_viability_matrix": mats,
            "pharmacological_parameters": {
                "e1": e1_np,
                "e2": e2_np,
                "e3": e3_np,
                "log_c1": lc1_np,
                "log_c2": lc2_np,
                "c1": np.exp(lc1_np),
                "c2": np.exp(lc2_np),
                "h1": h1_np,
                "h2": h2_np,
                "alpha": a_np,
            },
        }
