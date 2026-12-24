# CancerCombo: Multimodal Deep Learning for Anticancer Drug Combination Dose-Response Prediction

CancerCombo predicts how a cancer cell line responds to two anticancer drugs across a range of concentrations. The **4 × 4 dose-response matrix** shows the effects of each drug alone and in combination, allowing researchers to assess whether a predicted effect persists across adjacent concentrations.

## How CancerCombo Works

![CancerCombo architecture showing two drug inputs and a cell-line expression profile feeding a shared drug encoder, drug–cell cross-attention and a bivariate Hill equation that produces a dose-response matrix.](./cancercombo-architecture.webp)

1. **Shared drug encoder.** The same network processes Drug A and Drug B separately. It summarizes each drug’s molecular structure, chemical properties, protein targets and biological pathways.
2. **Gated fusion.** The model learns how much information about targets and pathways to add to each drug’s chemical profile.
3. **Cell-line encoder.** The model turns the selected cell line’s gene expression data into a set of features that describe the cells.
4. **Drug–cell cross-attention.** For each drug, the model weighs which cell features matter most for predicting its effect. This helps explain why the same drug pair can produce different predictions across cell lines.
5. **Dose-response prediction.** The model joins the two drug profiles and predicts eight parameters that describe how the response changes with concentration. A bivariate Hill equation uses these parameters to calculate the **4 × 4 dose-response matrix**.

## Input Format

Provide the two compounds as SMILES and select a supported cell line. No NSC ID is required.

| Input | What to enter |
| --- | --- |
| `smiles_a` | Molecular SMILES for Drug A |
| `smiles_b` | Molecular SMILES for Drug B |
| `cell_line` | Supported NCI-60 cell-line identifier (e.g. `MCF7`) |
| `doses_a`, `doses_b` (optional) | Manual concentration grids, exactly four finite nonnegative numbers per supplied drug |
| `doses_unit` (required with a manual grid) | `uM` (micromolar) or `M` (molar) |

Example JSON for `POST /score` (illustrative external structures; for research only):

```json
{
  "reqId": "smiles-example",
  "smiles_a": "CC(=O)OC1=CC=CC=C1C(=O)O",
  "smiles_b": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
  "cell_line": "MCF7"
}
```

Legacy `nsc_a` and `nsc_b` requests remain supported. An optional NSC must match the supplied SMILES exactly after stereochemistry-preserving canonicalization. 

### Optional manual or automatic concentration selection

If a manual grid is provided, it takes precedence for that drug. Otherwise, each drug independently uses its stored per-NSC modal experimental concentration schedule when an exact identity has a schedule in `src/assets/nsc_doses.json`. Otherwise, the existing fixed fallback grid is used: Drug A `[0, 0.1, 1, 10]` and Drug B `[0, 0.2, 2, 20]`, in micromolar (`uM`). These defaults are illustrative research concentrations, not validated drug-specific or clinical doses. They depend on the requested A/B position. The API returns each selected grid and its source (`manual`, `stored` or `default`). A stored modal schedule is not necessarily the exact concentrations used for a specific pair or cell-line experiment.

For example, add `"doses_a": [0, 0.1, 1, 10]` and `"doses_unit": "uM"` to the JSON request to override Drug A only. Add `doses_b` to override both drugs. Form requests can also use comma-separated values. Omitted, null or blank grids use automatic selection independently. The common unit applies to both returned grids; stored/default values are converted from micromolar if `M` is requested. Without a supplied unit, automatic inference uses `uM`. Invalid manual grids are rejected rather than silently replaced. Internal predictor and benchmark interfaces continue to accept the actual experimental concentrations.

### Biological feature lookup for external datasets

Chemical features are generated from the input SMILES using the existing checkpoint-associated preprocessing and scaler. Exact canonical SMILES matches retain the bundled NSC-keyed DTI and pathway features. For other compounds, the deployment can provide a JSON file via the environment variable `CANCERCOMBO_SMILES_BIOLOGY_PATH`. Its keys are SMILES; each value is an object with optional `dti` (2048 finite values) and `pathway` (16 finite values) arrays. For example, a compound with missing biology can be represented as `{"CCO": {}}`.

Embeddings must be generated using the same feature definitions and representation space as training; dimensions alone do not guarantee compatibility. Pathway values must be supplied **before** the checkpoint pathway scaler is applied. Existing stored biology takes precedence; absent modalities are masked independently with zero placeholders and availability 0. No similar compound's features are substituted. Restart the service after changing the configured JSON file.

The existing checkpoint and architecture are unchanged. The model can return predictions with missing biological features, but accuracy for genuinely external compounds or other feature availability patterns has not been established by this interface change. Cell-line expression is still restricted to the bundled NCI-60 expression schema and supported cell lines.

## Output Format

A successful `POST /score` request returns a JSON object. The main result is `predicted_dose_response_matrix`, a **4 × 4 dose-response matrix** when each drug has four concentrations.

| Field | Description |
| --- | --- |
| `nsc_a`, `nsc_b` | Matched NSC IDs, or null for external compounds |
| `drug_a_name`, `drug_b_name` | Known compound names, or deterministic SMILES labels |
| `drug_a_smiles`, `drug_b_smiles` | Molecular structures in SMILES notation |
| `biological_features` | Per-drug DTI/pathway availability and source: nsc_store, smiles_store, or missing |
| `cell_line` | Selected cancer cell line |
| `doses_a`, `doses_b` | Concentrations for Drug A (rows) and Drug B (columns) |
| `doses_unit` | Concentration unit for both drugs, `uM` (micromolar) or `M` (molar) |
| `dose_source_a`, `dose_source_b` | Concentration provenance for each drug: `manual`, `stored` or `default` |
| `predicted_dose_response_matrix` | Nested arrays of normalized cellular responses, expressed as percentages of the untreated control |

For example, `predicted_dose_response_matrix[1][2]` gives the response at the second concentration of Drug A and the third concentration of Drug B.

If inference fails, the API returns `message` and `error` fields describing the failure.

## Inference Instructions

1. Enter the two SMILES strings and verify the intended structures. Optionally enter manual concentration grids; otherwise concentrations are selected automatically.
2. Select the cell line and choose **Run Model**.
3. Read the concentration labels on both axes. Drug A varies down the rows and Drug B varies across the columns.

## Reading the Dose-Response Matrix

Each entry shows the **normalized cellular response** predicted for a given concentration pair. The following layout assumes both grids start with zero and the remaining concentrations are positive; always read the returned axis labels for manual grids. The untreated control defines the 100% reference. A value of **40** indicates a predicted response equal to 40% of the untreated control, equivalent to a 60% reduction.

| Matrix position | What it represents |
| --- | --- |
| Top-left corner | Untreated control, fixed at 100% |
| First column below the control | Drug A alone at three concentrations |
| First row to the right of the control | Drug B alone at three concentrations |
| Nine interior cells | Both drugs at positive concentrations |

To interpret an interior cell, compare it with the first entry in its row and the top entry in its column. These show how each drug is predicted to perform alone at the same concentration. A lower predicted response for the combination than for either drug alone does not, by itself, establish synergy.

## Model Performance

**New drug combinations** are pairs of drugs that appeared in training with other partners but never together.

We compared five models on 50,545 dose-response matrices from 865 held-out drug pairs.

| Model | RMSE ↓ | Pearson r ↑ | Spearman ρ ↑ |
| --- | ---: | ---: | ---: |
| CancerCombo | **7.8296** | **0.9508** | **0.7847** |
| comboFM | 8.5135 | 0.9414 | 0.7709 |
| comboLTR | 10.4938 | 0.9097 | 0.7486 |
| comboKR | 11.0119 | 0.9028 | 0.7255 |
| DeepSynBa | 14.5632 | 0.8169 | 0.7075 |

Bold values indicate the best result for each metric.

RMSE measures prediction error in percentage points of the normalized response. Pearson r measures linear association, while Spearman ρ measures agreement in rank order.

## Intended Use

Use CancerCombo to prioritize drug pairs and concentration ranges for experimental follow-up. The model limits the predicted response to 100%, so it cannot capture values above the untreated control.

**For preclinical research only.** Cell-line predictions cannot establish patient benefit, safety or clinical dosing.

## NSC ID Lookup

For optional legacy NSC-based inference, use the [NCI-ALMANAC compound list](https://wiki.nci.nih.gov/spaces/NCIDTPdata/pages/338237347/NCI-ALMANAC?preview=/338237347/347474318/ComboCompoundNames_small.txt) to find the NSC ID for a known drug.

## Reproducible inference environment

Use Python 3.12 with the pinned dependencies in `requirements.txt` or create the environment with `conda env create -f environment.yaml`. RDKit 2025.9.4 and NumPy 1.26.4 are required to reproduce the original molecular descriptor values. In the full-model reproducibility audit, NumPy 2.x produced different BertzCT values; NumPy 1.26.4 reproduced all 200 descriptors and 1,024-bit Morgan fingerprints for the 95 active compounds exactly. Do not bypass the descriptor schema or refit the checkpoint's scalers.

The inference repository includes the S1 checkpoint only. The full-model audit verified S1, S2 and S3 with the same dependency combination. The real-checkpoint regression suite is maintained on the dedicated validation branch; see [GitHub Actions](https://github.com/marvelmoksha/cancercombo/actions) for results. No retraining is required for the dependency correction or automatic concentration selection. Benchmark results refer to the original experimental concentrations, not the fallback grids.
