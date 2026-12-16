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

Select two distinct drugs by their NSC identifiers and choose a supported cell line.

| Input | What to enter | Example |
| --- | --- | --- |
| Drug A | First compound’s NSC ID | `118218` |
| Drug B | Second compound’s NSC ID | `673596` |
| Cell line | Cell-line identifier | `MCF7` |

## Output Format

A successful `POST /score` request returns a JSON object. The main result is `predicted_dose_response_matrix`, a **4 × 4 dose-response matrix** when each drug has four concentrations.

| Field | Description |
| --- | --- |
| `nsc_a`, `nsc_b` | NSC IDs for Drugs A and B |
| `drug_a_name`, `drug_b_name` | Compound names |
| `drug_a_smiles`, `drug_b_smiles` | Molecular structures in SMILES notation |
| `cell_line` | Selected cancer cell line |
| `doses_a`, `doses_b` | Concentrations for Drug A (rows) and Drug B (columns) |
| `doses_unit` | Concentration unit for both drugs, either `uM` (micromolar) or `M` (molar) |
| `predicted_dose_response_matrix` | Nested arrays of normalized cellular responses, expressed as percentages of the untreated control |

For example, `predicted_dose_response_matrix[1][2]` gives the response at the second concentration of Drug A and the third concentration of Drug B.

If inference fails, the API returns `message` and `error` fields describing the failure.

## Inference Instructions

1. Enter the two NSC IDs and check that each matches the intended compound.
2. Select the cell line and choose **Run Model**.
3. Read the concentration labels on both axes. Drug A varies down the rows and Drug B varies across the columns.

## Reading the Dose-Response Matrix

Each entry shows the **normalized cellular response** predicted for a given concentration pair. The untreated control defines the 100% reference. A value of **40** indicates a predicted response equal to 40% of the untreated control, equivalent to a 60% reduction.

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
| CancerCombo | **7.8296** | **0.9508** | 0.7847 |
| comboFM | 8.5135 | 0.9414 | **0.7995** |
| comboLTR | 10.4938 | 0.9097 | 0.7486 |
| comboKR | 11.0119 | 0.9028 | 0.7255 |
| DeepSynBa | 14.5632 | 0.8169 | 0.7075 |

Bold values indicate the best result for each metric.

RMSE measures prediction error in percentage points of the normalized response. Pearson r measures linear association, while Spearman ρ measures agreement in rank order.

## Intended Use

Use CancerCombo to prioritize drug pairs and concentration ranges for experimental follow-up. The model limits the predicted response to 100%, so it cannot capture values above the untreated control.

**For preclinical research only.** Cell-line predictions cannot establish patient benefit, safety or clinical dosing.

## NSC ID Lookup

Use the [NCI-ALMANAC compound list](https://wiki.nci.nih.gov/spaces/NCIDTPdata/pages/338237347/NCI-ALMANAC?preview=/338237347/347474318/ComboCompoundNames_small.txt) to find the NSC ID for each drug before running CancerCombo.
