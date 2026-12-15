import logging
import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from typing import Tuple, Optional, Dict, Any, Sequence, List

# Central descriptor-order guard — imported here so validation fires on first
# import of preprocessor (which happens before any feature generation).
from descriptor_schema import (
    validate_descriptor_schema as _validate_descriptor_schema,
    EXPECTED_DESCRIPTOR_COUNT,
    EXPECTED_DESCRIPTOR_SHA256,
    compute_descriptor_sha256,
)

try:
    from rdkit.Chem import rdFingerprintGenerator
    HAS_GENERATOR = True
except ImportError:
    HAS_GENERATOR = False

PROTECTED_METALS = {
    'Pt', 'As', 'Fe', 'Cu', 'Zn', 'Au', 'Bi', 'Ga',
    'Ru', 'Sn', 'Sb', 'Ge', 'Ti', 'V', 'Co', 'Ni', 'Pd',
}
STANDARDISATION_POLICY_VERSION = "ecfp4_implicit_h_lfc_uncharger_v2"

DEFAULT_MORGAN_NBITS = 1024
DEFAULT_MORGAN_RADIUS = 2
DEFAULT_N_DESCRIPTORS = 200
RAW_DESCRIPTOR_CLIP_MIN = -1e6
RAW_DESCRIPTOR_CLIP_MAX = 1e6

logger = logging.getLogger(__name__)
_LFC = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_UNCHARGER = rdMolStandardize.Uncharger()


def standardize_smiles_string(smiles: str) -> Tuple[str, bool]:
    """Apply Phase 3 SMILES standardization policy.

    - Molecules containing protected active metals/metalloids are left untouched.
    - All other molecules undergo LargestFragmentChooser(preferOrganic=True) followed by Uncharger.

    Args:
        smiles: Input SMILES string.

    Returns:
        Tuple[str, bool]: (standardized_smiles, was_modified)
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return "", False

    smiles_clean = smiles.strip()
    mol_orig = Chem.MolFromSmiles(smiles_clean)
    if mol_orig is None:
        return "", False

    atom_symbols = {a.GetSymbol() for a in mol_orig.GetAtoms()}
    if atom_symbols.intersection(PROTECTED_METALS):
        return smiles_clean, False

    mol_lfc = _LFC.choose(mol_orig)
    mol_uncharged = _UNCHARGER.uncharge(mol_lfc)
    Chem.SanitizeMol(mol_uncharged)

    std_smiles = Chem.MolToSmiles(mol_uncharged, isomericSmiles=True, canonical=True)
    raw_can = Chem.MolToSmiles(mol_orig, isomericSmiles=True, canonical=True)
    return std_smiles, (std_smiles != raw_can)


def get_ordered_descriptor_names(n_descriptors: int = DEFAULT_N_DESCRIPTORS) -> List[str]:
    """Return the exact ordered list of RDKit descriptor names used by DrugCombo.

    Runs the central descriptor-schema validation on first call, then returns the
    validated list truncated to n_descriptors.  Fails loudly if the installed RDKit
    version produces a different descriptor ordering or SHA256.
    """
    if n_descriptors <= 0:
        raise ValueError(f"n_descriptors must be positive, got {n_descriptors}")
    # Validate schema (cached after first call — zero overhead on subsequent calls)
    validated_names = _validate_descriptor_schema()
    all_names = validated_names if n_descriptors <= EXPECTED_DESCRIPTOR_COUNT else [
        desc[0] for desc in Descriptors._descList
    ]
    if len(all_names) < n_descriptors:
        raise ValueError(
            f"Active RDKit {rdkit.__version__} provides only {len(all_names)} descriptors, "
            f"fewer than requested {n_descriptors}."
        )
    return all_names[:n_descriptors]


class MolecularPreprocessor:
    """Authoritative RDKit chemistry preprocessor mapping SMILES to MF (1024-D) and raw MD (200-D)."""

    def __init__(
        self,
        morgan_nbits: int = DEFAULT_MORGAN_NBITS,
        morgan_radius: int = DEFAULT_MORGAN_RADIUS,
        n_descriptors: int = DEFAULT_N_DESCRIPTORS,
        cache_size: int = 10000,
    ):
        if int(morgan_nbits) <= 0:
            raise ValueError(f"morgan_nbits must be positive, got {morgan_nbits}")
        if int(morgan_radius) < 0:
            raise ValueError(f"morgan_radius must be non-negative, got {morgan_radius}")
        self.morgan_nbits = int(morgan_nbits)
        self.morgan_radius = int(morgan_radius)
        self.n_descriptors = int(n_descriptors)
        self.descriptor_names = get_ordered_descriptor_names(self.n_descriptors)
        self._descriptor_funcs = [getattr(Descriptors, name) for name in self.descriptor_names]
        self.cache_size = cache_size
        self._cache: Dict[Tuple[int, int, int, str], Tuple[np.ndarray, np.ndarray, bool]] = {}
        self._generator = None

    def _get_generator(self):
        if self._generator is None and HAS_GENERATOR:
            self._generator = rdFingerprintGenerator.GetMorganGenerator(
                radius=self.morgan_radius,
                fpSize=self.morgan_nbits,
                includeChirality=False,
                useBondTypes=True,
            )
        return self._generator

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_generator"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._generator = None

    def standardize_smiles(self, smiles: str) -> Tuple[Optional[Chem.Mol], str, bool]:
        """Standardize SMILES using implicit hydrogens (no Chem.AddHs).

        Args:
            smiles: Raw input SMILES string.

        Returns:
            Tuple[Optional[Chem.Mol], str, bool]: (mol_with_implicit_hs_or_None, standardized_smiles, was_modified)
        """
        if not isinstance(smiles, str) or not smiles.strip():
            return None, "", False
        try:
            std_smiles, was_modified = standardize_smiles_string(smiles)
            if not std_smiles:
                return None, "", was_modified
            mol = Chem.MolFromSmiles(std_smiles)
            if mol is None:
                logger.warning(f"RDKit MolFromSmiles returned None after standardization for SMILES {smiles!r} -> {std_smiles!r}")
                return None, "", was_modified
            return mol, std_smiles, was_modified
        except Exception as exc:
            logger.error(f"Unexpected exception during standardize_smiles({smiles!r}): {exc}", exc_info=True)
            return None, "", False

    def smiles_to_mol(self, smiles: str) -> Optional[Chem.Mol]:
        """Convert SMILES to standardised RDKit Mol object with implicit hydrogens."""
        mol, _, _ = self.standardize_smiles(smiles)
        return mol

    def get_morgan_fingerprint(self, mol: Optional[Chem.Mol]) -> np.ndarray:
        """Generate binary Morgan fingerprint bit-vector (float32, unscaled 0/1)."""
        if mol is None:
            raise ValueError("Cannot compute Morgan fingerprint for None Mol object; invalid SMILES must fail loudly.")
        try:
            generator = self._get_generator()
            if generator is not None:
                fp = generator.GetFingerprint(mol)
            else:
                fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(
                    mol, radius=self.morgan_radius, nBits=self.morgan_nbits
                )
            arr = np.zeros((self.morgan_nbits,), dtype=np.int8)
            Chem.DataStructs.ConvertToNumpyArray(fp, arr)
            fp_f32 = arr.astype(np.float32)
            if fp_f32.shape != (self.morgan_nbits,):
                raise ValueError(f"Expected Morgan shape ({self.morgan_nbits},), got {fp_f32.shape}")
            if not np.all(np.isfinite(fp_f32)) or not np.all((fp_f32 == 0.0) | (fp_f32 == 1.0)):
                raise ValueError("Generated Morgan fingerprint contains non-binary or non-finite values.")
            return fp_f32
        except Exception as e:
            logger.error(f"Failed to generate Morgan fingerprint: {e}", exc_info=True)
            raise RuntimeError(f"Morgan fingerprint generation failed: {e}") from e

    def get_physical_descriptors(self, mol: Optional[Chem.Mol]) -> np.ndarray:
        """Generate ordered raw RDKit physical descriptor values with sanitization.

        Contract:
          1. Preserves exact ordering of `self.descriptor_names`.
          2. +Inf and -Inf converted to NaN.
          3. Finite raw descriptor values clipped to [-1e6, +1e6].
          4. NaN values preserved for downstream TRAIN-only DescriptorScaler imputation.
        """
        if mol is None:
            return np.full(self.n_descriptors, np.nan, dtype=np.float32)
        desc_vec = []
        for desc_name, func in zip(self.descriptor_names, self._descriptor_funcs):
            try:
                val = float(func(mol))
                if np.isnan(val) or np.isinf(val):
                    desc_vec.append(np.nan)
                else:
                    desc_vec.append(float(np.clip(val, RAW_DESCRIPTOR_CLIP_MIN, RAW_DESCRIPTOR_CLIP_MAX)))
            except Exception as exc:
                logger.warning(f"RDKit descriptor '{desc_name}' raised exception ({exc}); mapping to NaN for scaler imputation.")
                desc_vec.append(np.nan)
        res = np.array(desc_vec, dtype=np.float32)
        if len(res) != self.n_descriptors:
            raise ValueError(f"Descriptor length mismatch: expected {self.n_descriptors}, got {len(res)}")
        res[np.isinf(res)] = np.nan
        finite_mask = np.isfinite(res)
        res[finite_mask] = np.clip(res[finite_mask], RAW_DESCRIPTOR_CLIP_MIN, RAW_DESCRIPTOR_CLIP_MAX)
        return res

    def generate_molecular_features(
        self,
        smiles: str,
        raise_on_invalid: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Validate SMILES and generate binary Morgan FP and raw RDKit descriptors."""
        try:
            morgan_fp, descriptors, ok = self.process_smiles(smiles)
        except Exception as e:
            if raise_on_invalid:
                raise ValueError(f"Failed to generate molecular features for SMILES {smiles!r}: {e}") from e
            return (
                np.zeros(self.morgan_nbits, dtype=np.float32),
                np.full(self.n_descriptors, np.nan, dtype=np.float32),
            )

        if not ok:
            if raise_on_invalid:
                raise ValueError(f"Invalid or unparseable SMILES string: {smiles!r}")
            return morgan_fp, descriptors

        validate_molecular_feature_arrays(
            morgan_fp,
            descriptors,
            morgan_nbits=self.morgan_nbits,
            n_descriptors=self.n_descriptors,
            context=f"SMILES={smiles!r}",
        )
        return morgan_fp, descriptors

    def process_smiles(self, smiles: str) -> Tuple[np.ndarray, np.ndarray, bool]:
        """Process SMILES string into (morgan_fp, raw_descriptors, is_valid)."""
        if not isinstance(smiles, str) or not smiles.strip():
            return (
                np.zeros(self.morgan_nbits, dtype=np.float32),
                np.full(self.n_descriptors, np.nan, dtype=np.float32),
                False,
            )

        mol, canonical_smiles, _ = self.standardize_smiles(smiles)
        if mol is None:
            return (
                np.zeros(self.morgan_nbits, dtype=np.float32),
                np.full(self.n_descriptors, np.nan, dtype=np.float32),
                False,
            )

        cache_key = (self.morgan_nbits, self.morgan_radius, self.n_descriptors, canonical_smiles)
        if cache_key in self._cache:
            m_fp, desc, ok = self._cache[cache_key]
            return m_fp.copy(), desc.copy(), ok

        morgan_fp = self.get_morgan_fingerprint(mol)
        descriptors = self.get_physical_descriptors(mol)
        res = (morgan_fp, descriptors, True)
        if len(self._cache) < self.cache_size:
            self._cache[cache_key] = res
        return res[0].copy(), res[1].copy(), res[2]


def validate_molecular_feature_arrays(
    morgan: np.ndarray,
    descriptors: np.ndarray,
    morgan_nbits: int = DEFAULT_MORGAN_NBITS,
    n_descriptors: int = DEFAULT_N_DESCRIPTORS,
    context: str = "",
) -> None:
    """Validate shapes, dtypes, finiteness, binary MF constraint, and raw MD bounds."""
    prefix = f"[{context}] " if context else ""
    m_arr = np.asarray(morgan)
    d_arr = np.asarray(descriptors)

    if m_arr.shape != (morgan_nbits,):
        raise ValueError(f"{prefix}Morgan fingerprint shape mismatch: expected ({morgan_nbits},), got {m_arr.shape}")
    if not np.all(np.isfinite(m_arr)):
        raise ValueError(f"{prefix}Morgan fingerprint contains non-finite values.")
    if not np.all((m_arr == 0.0) | (m_arr == 1.0)):
        raise ValueError(f"{prefix}Morgan fingerprint contains non-binary values.")

    if d_arr.shape != (n_descriptors,):
        raise ValueError(f"{prefix}Descriptor vector shape mismatch: expected ({n_descriptors},), got {d_arr.shape}")
    if np.any(np.isinf(d_arr)):
        raise ValueError(f"{prefix}Raw descriptors contain +/-Inf values.")
    finite_vals = d_arr[np.isfinite(d_arr)]
    if len(finite_vals) > 0 and np.any(np.abs(finite_vals) > RAW_DESCRIPTOR_CLIP_MAX):
        raise ValueError(f"{prefix}Raw descriptor absolute value exceeds {RAW_DESCRIPTOR_CLIP_MAX}.")


_DEFAULT_PREPROCESSORS: Dict[Tuple[int, int, int], MolecularPreprocessor] = {}


def get_shared_preprocessor(
    morgan_nbits: int = DEFAULT_MORGAN_NBITS,
    morgan_radius: int = DEFAULT_MORGAN_RADIUS,
    n_descriptors: int = DEFAULT_N_DESCRIPTORS,
) -> MolecularPreprocessor:
    """Return a shared MolecularPreprocessor instance for the given configuration."""
    key = (int(morgan_nbits), int(morgan_radius), int(n_descriptors))
    if key not in _DEFAULT_PREPROCESSORS:
        _DEFAULT_PREPROCESSORS[key] = MolecularPreprocessor(
            morgan_nbits=key[0],
            morgan_radius=key[1],
            n_descriptors=key[2],
        )
    return _DEFAULT_PREPROCESSORS[key]


def generate_molecular_features(
    smiles: str,
    morgan_nbits: int = DEFAULT_MORGAN_NBITS,
    morgan_radius: int = DEFAULT_MORGAN_RADIUS,
    n_descriptors: int = DEFAULT_N_DESCRIPTORS,
    raise_on_invalid: bool = True,
    preprocessor: Optional[MolecularPreprocessor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Single shared molecular feature generator for training, validation, testing, and inference.

    Applies the project's molecular standardisation (leaving protected metals untouched,
    LargestFragmentChooser(preferOrganic=True) + Uncharger, canonicalisation, implicit H), then generates:
      - Morgan fingerprint: binary float32 vector of shape (morgan_nbits,)
      - Raw RDKit descriptors: sanitized float32 vector of shape (n_descriptors,)
        with +/-Inf converted to NaN and finite values clipped to [-1e6, +1e6].
    """
    prep = preprocessor or get_shared_preprocessor(morgan_nbits, morgan_radius, n_descriptors)
    return prep.generate_molecular_features(smiles, raise_on_invalid=raise_on_invalid)


def generate_molecular_features_batch(
    smiles_list: Sequence[str],
    morgan_nbits: int = DEFAULT_MORGAN_NBITS,
    morgan_radius: int = DEFAULT_MORGAN_RADIUS,
    n_descriptors: int = DEFAULT_N_DESCRIPTORS,
    raise_on_invalid: bool = True,
    preprocessor: Optional[MolecularPreprocessor] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batch wrapper calling `generate_molecular_features` per molecule for guaranteed equivalence."""
    prep = preprocessor or get_shared_preprocessor(morgan_nbits, morgan_radius, n_descriptors)
    if len(smiles_list) == 0:
        return (
            np.zeros((0, int(morgan_nbits)), dtype=np.float32),
            np.zeros((0, int(n_descriptors)), dtype=np.float32),
        )
    morgans = []
    descs = []
    for sm in smiles_list:
        m_fp, raw_d = prep.generate_molecular_features(sm, raise_on_invalid=raise_on_invalid)
        morgans.append(m_fp)
        descs.append(raw_d)
    return np.stack(morgans, axis=0).astype(np.float32), np.stack(descs, axis=0).astype(np.float32)


def get_preprocessing_metadata(
    morgan_nbits: int = DEFAULT_MORGAN_NBITS,
    morgan_radius: int = DEFAULT_MORGAN_RADIUS,
    n_descriptors: int = DEFAULT_N_DESCRIPTORS,
    preprocessor: Optional["MolecularPreprocessor"] = None,
) -> Dict[str, Any]:
    """Build complete reproducible metadata describing MF and MD preprocessing settings.

    Now includes descriptor_sha256, descriptor_count, and rdkit_version fields
    required by validate_feature_store_schema().
    """
    prep = preprocessor or get_shared_preprocessor(morgan_nbits, morgan_radius, n_descriptors)
    desc_names = list(prep.descriptor_names[:prep.n_descriptors])
    desc_sha256 = compute_descriptor_sha256(desc_names)
    return {
        "morgan_nbits": int(prep.morgan_nbits),
        "morgan_in_dim": int(prep.morgan_nbits),
        "morgan_radius": int(prep.morgan_radius),
        "fingerprint_settings": {
            "generator": "rdFingerprintGenerator.GetMorganGenerator" if HAS_GENERATOR else "rdMolDescriptors.GetMorganFingerprintAsBitVect",
            "fp_type": "bit_vector",
            "include_chirality": False,
            "use_bond_types": True,
            "use_features": False,
            "count_simulation": False,
            "dtype": "float32",
            "binary_values": [0.0, 1.0],
            "scaled": False,
        },
        "n_descriptors": int(prep.n_descriptors),
        "descriptor_in_dim": int(prep.n_descriptors),
        "descriptor_count": int(prep.n_descriptors),
        "descriptor_names": desc_names,
        "descriptor_ordering": list(desc_names),
        "descriptor_sha256": desc_sha256,
        "descriptor_sanitization": {
            "inf_policy": "convert_to_nan",
            "nan_policy": "preserve_for_train_scaler_median_imputation",
            "raw_clip_min": RAW_DESCRIPTOR_CLIP_MIN,
            "raw_clip_max": RAW_DESCRIPTOR_CLIP_MAX,
        },
        "standardisation": {
            "policy_version": STANDARDISATION_POLICY_VERSION,
            "largest_fragment": "LargestFragmentChooser(preferOrganic=True)",
            "uncharger": "rdMolStandardize.Uncharger",
            "retain_metals": True,
            "protected_metals": sorted(list(PROTECTED_METALS)),
            "canonicalize_smiles": True,
            "add_hs": False,
        },
        "rdkit_version": str(rdkit.__version__),
        "key_type": "NSC",
    }


def validate_standardisation_metadata(metadata: Dict[str, Any], context: str = "") -> None:
    """Validate that a feature store's standardization policy matches the active pipeline.

    Fails loudly if standardization metadata is missing or generated under an
    incompatible standardization policy (preventing stale cache reuse).
    """
    loc = f" in '{context}'" if context else ""
    if not isinstance(metadata, dict):
        raise ValueError(f"Feature store metadata must be a dict{loc}.")

    std_meta = metadata.get("standardisation")
    if not isinstance(std_meta, dict):
        raise ValueError(
            f"Feature store{loc} is missing required 'standardisation' policy metadata. "
            f"Stale feature caches generated without standardization tracking cannot be loaded. "
            f"Regenerate the molecular feature store under policy '{STANDARDISATION_POLICY_VERSION}'."
        )

    stored_version = std_meta.get("policy_version")
    if stored_version != STANDARDISATION_POLICY_VERSION:
        raise ValueError(
            f"Feature store standardization policy mismatch{loc}: "
            f"expected '{STANDARDISATION_POLICY_VERSION}', found {stored_version!r}. "
            f"Regenerate the molecular feature store under the current standardization policy."
        )

    if bool(std_meta.get("add_hs", True)) is not False or bool(std_meta.get("canonicalize_smiles", False)) is not True:
        raise ValueError(
            f"Feature store hydrogen/canonicalization policy mismatch{loc}: "
            f"expected add_hs=False and canonicalize_smiles=True, got add_hs={std_meta.get('add_hs')!r}, "
            f"canonicalize_smiles={std_meta.get('canonicalize_smiles')!r}."
        )
