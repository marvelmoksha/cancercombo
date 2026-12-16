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

The benchmark used 251,682 dose-response matrices from a filtered [NCI ALMANAC](https://pubmed.ncbi.nlm.nih.gov/28446463/) dataset covering 95 drugs, 4,328 pairs and 60 cancer cell lines.

| Held out during training | RMSE ↓ | MAE ↓ | R² ↑ |
| --- | ---: | ---: | ---: |
| Drug pairs | 7.82 | 4.66 | 0.904 |
| Cell lines | 13.49 | 8.19 | 0.743 |
| At least one drug in each test pair | 18.61 | 11.06 | 0.416 |

Root mean squared error (RMSE) and mean absolute error (MAE) are expressed in percentage points of the normalized response. Lower errors and higher R² indicate better agreement with measured responses. Predictions were most accurate for new pairings of familiar drugs and least accurate when a drug was unfamiliar.

## Intended Use

Use CancerCombo to prioritize drug pairs and concentration ranges for experimental follow-up. The model limits the predicted response to 100%, so it cannot capture values above the untreated control.

**For preclinical research only.** Cell-line predictions cannot establish patient benefit, safety or clinical dosing.
