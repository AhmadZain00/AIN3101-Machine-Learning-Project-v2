# Regression Modelling of Energy Consumption and Bike-Sharing Demand

**University:** Badr University in Assiut (BUA)
**School:** School of Artificial Intelligence & Data Management
**Course:** AIN3101 — Machine Learning
**Semester:** Fall 2026
**Instructor:** Sara Ahmad
**Project type:** Supervised learning — regression

**Status:** Complete. Phases 1–6 are finished: exploratory analysis, modelling, hyperparameter
tuning, final comparison, and the written report. The report is available at
`report/AIN3101_ML_Project_Report.docx`. All reported numbers were regenerated with the
pre-registered hyperparameter grids after the test-set integrity audit described in
Section 8; the audit record is kept in `_audit/`.

---

## Team

| # | Full name | Student ID |
|---|-----------|------------|
| 1 | Ahmed Zain El-Abidine Abdel-Rashid Abdel-Raggal | 
| 2 | Ibrahim Khalaf Ibrahim Sayed | 
| 3 | Ahmed Abdelrahman Abdel-Moatamed | 

---

## 1. Project Objectives

The project asks a single question: how do the same three regression algorithms behave on two
different real-world prediction problems, and why?

1. Apply three regression families from the course — Ridge Regression, Decision Tree and
   Random Forest — to two independent datasets.
2. Tune each model with a transparent, fully documented manual hyperparameter search.
3. Compare the models fairly: identical splits, identical validation folds and identical
   metrics within each dataset.
4. Explain the observed differences through model bias, variance, feature importance and the
   temporal structure of each dataset.
5. Deliver a reproducible artefact: five executed notebooks, exported metrics, figures, saved
   fitted pipelines and a written report.

Both problems are formulated as **same-interval regression**, not forecasting: no lagged target
and no future information is used as a predictor.

---

## 2. Datasets

### Dataset 1 — Appliances Energy Prediction

| Item | Value |
|------|-------|
| File | `data/appliances/energydata_complete.csv` |
| Source | UCI Machine Learning Repository, dataset ID 374 |
| DOI | [10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G) |
| Reference | Candanedo, L. M., Feldheim, V., & Deramaix, D. (2017). Data driven prediction of energy use in a low energy building. *Energy and Buildings*, 140, 81–89. |
| Licence | CC BY 4.0 |
| Size | 19,735 rows × 29 columns, 10-minute interval, 2016-01-11 to 2016-05-27 |
| Target | `Appliances` — appliance energy use in Wh |
| Predictors used | 30 (after cleaning and calendar features) |

### Dataset 2 — Bike Sharing Demand

| Item | Value |
|------|-------|
| File | `data/bike_sharing/hour.csv` |
| Source | UCI Machine Learning Repository, dataset ID 275 |
| DOI | [10.24432/C5W894](https://doi.org/10.24432/C5W894) |
| Reference | Fanaee-T, H., & Gama, J. (2013). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence*, 2, 113–127. |
| Licence | CC BY 4.0 |
| Size | 17,379 rows × 17 columns, hourly, 2011-01-01 to 2012-12-31 |
| Target | `cnt` — total hourly count of rental bikes |
| Predictors used | 12 (after cleaning and calendar features) |


**Units matter.** Dataset 1 is measured in watt-hours and Dataset 2 in rentals per hour, so raw
MAE and RMSE values are never compared across the two datasets. Every comparison in this project
is model against model *within* one dataset.

---

## 3. Models

The same three model families are applied to both datasets.

1. **Ridge Regression** — linear regression with an L2 penalty. An interpretable baseline that
   shows how much of the signal is linear. `StandardScaler` is part of its pipeline, because the
   penalty acts on coefficients and the sensors differ in scale by orders of magnitude.
2. **Decision Tree Regressor (CART)** — a non-linear model with axis-aligned splits. Easy to read,
   but prone to memorising its training rows.
3. **Random Forest Regressor** — an ensemble of decorrelated trees. Usually the most accurate of
   the three, at the cost of interpretability.

No other models are used.

---

## 4. Methodology

**Splitting.** Chronological 80/20 split on record order, without shuffling: the earliest 80 % of
records train, the latest 20 % test. Because adjacent records in a time series are not
independent, a random split would leak near-duplicate neighbours into both sides; the
chronological split removes that shortcut. The course example uses random splitting — this is a
deliberate, documented deviation.

**Validation.** The training block is divided into five contiguous chunks, giving four
expanding-window folds: fold *k* trains on chunks 1…*k* and validates on chunk *k*+1. Every
validation block is strictly later than its own training rows. The same folds are reused by all
three models within a dataset.

**Tuning.** A manual Python loop over the candidate grid: for each candidate, a fresh pipeline is
fitted on each fold and the mean validation MAE is recorded. The lowest mean validation MAE wins.
Every candidate is exported to CSV, so the search is auditable. The test block is never used for
selection; it is evaluated once per model after the choice is frozen.

**Grids (fixed before any model was fitted, never revised afterwards):**

| Model | Grid |
|-------|------|
| Ridge | `alpha` ∈ {0.01, 0.1, 1, 10, 100, 1000} |
| Decision Tree | `max_depth` ∈ {3, 5, 7, 10, None} × `min_samples_leaf` ∈ {1, 5, 20} |
| Random Forest | `n_estimators` ∈ {100, 200} × `max_depth` ∈ {10, 20, None} |

**Leakage prevention.** `casual` and `registered` (which sum exactly to the target) and the
`instant` record counter are removed; `temp` is removed in favour of `atemp`; `rv1`/`rv2` are
dropped as uninformative duplicates; `StandardScaler` is fitted only inside each pipeline.
Targets are used raw, with no log transformation, so that all metrics remain in the target's own
units. Missing hours in Dataset 2 (165 slots, 0.94 %) are left missing rather than imputed.

**Metrics.** MAE, MSE, RMSE and R², all computed on the held-out test block:
MAE = (1/n)Σ|yᵢ − ŷᵢ|, MSE = (1/n)Σ(yᵢ − ŷᵢ)², RMSE = √MSE, R² = 1 − Σ(yᵢ − ŷᵢ)²/Σ(yᵢ − ȳ)².
MAE is the selection criterion because it is expressed in the target's own units.

---

## 5. Final Results

All six experiments, selected hyperparameters and test metrics (authoritative source:
`results/metrics/final_comparison_all_models.csv`):

| Dataset | Model | Selected hyperparameters | Val. MAE | Test MAE | Test RMSE | Test R² |
|---------|-------|--------------------------|----------|----------|-----------|---------|
| Appliances (Wh) | Ridge Regression | `alpha = 1000` | 53.12 | **46.80** | 84.69 | **0.1346** |
| Appliances (Wh) | Decision Tree | `max_depth = 3`, `min_samples_leaf = 20` | 59.72 | 47.16 | 85.88 | 0.1100 |
| Appliances (Wh) | Random Forest | `n_estimators = 200`, `max_depth = 10` | 77.50 | 163.94 | 202.88 | −3.9662 |
| Bike Sharing (rentals/h) | Ridge Regression | `alpha = 1000` | 100.78 | 124.01 | 168.07 | 0.4189 |
| Bike Sharing (rentals/h) | Decision Tree | `max_depth = 10`, `min_samples_leaf = 5` | 59.50 | 56.81 | 86.52 | 0.8460 |
| Bike Sharing (rentals/h) | Random Forest | `n_estimators = 200`, `max_depth = None` | 53.18 | **46.10** | **71.36** | **0.8953** |

**Best model per dataset**

- **Appliances:** Ridge Regression, test MAE 46.80 Wh and R² = 0.1346. The signal is weak and
  noisy, so heavy shrinkage towards the mean is the best available strategy.
- **Bike Sharing:** Random Forest, test MAE 46.10 rentals per hour and R² = 0.8953. Demand follows
  a strongly interactive calendar pattern that trees represent naturally.

**Random Forest failure on Appliances.** The forest reaches R² = −3.9662 on the appliances test
block, i.e. worse than predicting the training mean. The cause is measured, not assumed: the test
block is one month later in the year, and the indoor temperatures shift by 2.3–2.5 training
standard deviations (mean T9 rises from 18.77 °C to 22.36 °C), leaving up to 50.7 % of test rows
outside the training range of some sensors. A tree can only predict averages of targets seen in
training, so the whole block is routed into the warmest leaves and systematically overpredicted
(mean residual −149.22 Wh). Ridge extrapolates and degrades gracefully instead.

---

## 6. Directory Structure

```text
AIN3101_ML_Project/
│
├── data/
│   ├── appliances/
│   │   └── energydata_complete.csv          # Dataset 1 (UCI 374, CC BY 4.0)
│   └── bike_sharing/
│       └── hour.csv                         # Dataset 2 (UCI 275, CC BY 4.0)
│
├── notebooks/
│   ├── 01_Dataset_1_Appliances_Analysis.ipynb      # EDA, Dataset 1
│   ├── 02_Dataset_1_Appliances_Models.ipynb        # models, tuning, test metrics
│   ├── 03_Dataset_2_Bike_Sharing_Analysis.ipynb    # EDA, Dataset 2
│   ├── 04_Dataset_2_Bike_Sharing_Models.ipynb      # models, tuning, test metrics
│   └── 05_Final_Model_Comparison.ipynb             # cross-dataset comparison
│
├── results/
│   ├── metrics/          # 19 CSV files: per-model grid folds, grid summaries,
│   │                     # split and fold boundaries, final test metrics, comparison
│   ├── figures/          # 28 PNG figures (EDA + modelling + comparison)
│   └── best_models/      # 6 fitted pipelines (.joblib), one per experiment
│
├── report/
│   └── AIN3101_ML_Project_Report.docx       # final report (export to PDF in Word)
│
├── _audit/               # integrity-audit records; do not delete
│   ├── logs/
│   └── phase5_backup_test_informed_grids_2026-11-25/
│
├── README.md
└── requirements.txt
```

### Where to find things

| What | Where |
|------|-------|
| Final report | `report/AIN3101_ML_Project_Report.docx` (A4, 11 pt Times New Roman, 2.54 cm margins) |
| Authoritative metrics | `results/metrics/final_comparison_all_models.csv`, `d1_final_test_metrics.csv`, `d2_final_test_metrics.csv` |
| Hyperparameter search records | `results/metrics/d{1,2}_<model>_grid_summary.csv` and `..._grid_folds.csv` |
| Split and fold boundaries | `results/metrics/d{1,2}_split_boundaries.csv`, `d{1,2}_fold_boundaries.csv` |
| Report figures | `results/figures/` — `d1_hourly_pattern.png`, `d1_correlation_heatmap.png`, `d2_target_by_hour.png`, `d2_target_by_month_season_year.png`, `d1_model_residuals.png`, `d2_model_error_by_hour.png`, `d_all_test_errors.png` |
| Saved best pipelines | `results/best_models/d{1,2}_<model>_pipeline.joblib` (load with `joblib.load`) |

---

## 7. Environment and Installation

- **Python:** 3.13.x (verified with 3.13.9)
- **Libraries:** `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `jupyterlab`,
  `ipykernel`, `nbformat`, `nbconvert`, `python-docx`

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install the dependencies
python -m pip install -r requirements.txt
```

`requirements.txt` also lists `python-docx`, which was used to generate the report. It is not
needed to run the notebooks.

---

## 8. How to Run

Run the notebooks **in numeric order**, from the project root, so that the relative paths
(`../data/...`, `../results/...`) resolve correctly:

```bash
python -m jupyter lab
```

1. `notebooks/01_Dataset_1_Appliances_Analysis.ipynb`
   Exploratory analysis of Dataset 1: structure, missing values, distributions, correlations,
   autocorrelation, calendar patterns. Exports EDA figures.
2. `notebooks/02_Dataset_1_Appliances_Models.ipynb`
   Cleans the data, builds the chronological split and the four expanding folds, runs the three
   grid searches, evaluates the selected pipeline once on the test block, and exports
   `results/metrics/d1_*.csv`, `results/figures/d1_model_*.png` and
   `results/best_models/d1_*.joblib`.
3. `notebooks/03_Dataset_2_Bike_Sharing_Analysis.ipynb`
   Exploratory analysis of Dataset 2, including the missing-hour audit and the calendar and
   weather patterns.
4. `notebooks/04_Dataset_2_Bike_Sharing_Models.ipynb`
   The same modelling protocol for Dataset 2, exporting the matching `d2_*` files.
5. `notebooks/05_Final_Model_Comparison.ipynb`
   Consolidates the exported CSVs into `final_comparison_all_models.csv` and produces the
   cross-dataset comparison figures (`d_all_*.png`).

All notebooks are already executed and their outputs are stored in the files, so the results can
be inspected without re-running anything. `Kernel → Restart & Run All` reproduces every number
deterministically: random seeds and `random_state` values are fixed throughout.

Expected run time is a few minutes; the Random Forest grid searches dominate it.


---

## 9. Integrity Notes

**Test-set integrity audit (Phase 5 re-run).** An earlier Phase 5 run widened the three candidate
grids *after* test scores had been inspected, which made the search space depend on the test
block. That run was rejected. It is preserved for audit in
`_audit/phase5_backup_test_informed_grids_2026-11-25/` (notebooks, metrics, figures and saved
pipelines exactly as they stood) and contributes no number to this README or to the report.
The current results use the grids listed in Section 4, fixed before any model was fitted.

**Known limitations** (discussed in the report, Section 4.6): one chronological split per dataset
and therefore a single test evaluation; weak signal on Dataset 1 (best R² = 0.1346); two Ridge
optima sit at the largest pre-registered `alpha`, and the forest optimum at the largest tree
count; strongly correlated indoor sensors; impurity-based importances; skewed raw targets;
non-imputed missing hours in Dataset 2; and the same-interval framing of `lights` and the weather
variables.

---

## 10. Report

The final report is `report/AIN3101_ML_Project_Report.docx`, written in academic English. It
contains a title page, abstract, introduction, methodology, results for both datasets, technical
discussion (why Random Forest wins on Bike Sharing, why Ridge wins on Appliances, the Random
Forest failure on Appliances, bias–variance and feature importance, temporal distribution shift,
limitations), conclusion, and references. It uses 7 figures from `results/figures/` and 6 tables,
all numbered, captioned and referred to in the text.

To submit as PDF, open the file in Microsoft Word and use **File → Save As → PDF**. The document
is already formatted as A4 with 2.54 cm margins and 11 pt Times New Roman, so no layout changes
are needed.
