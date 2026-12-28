# Sales Lead Scoring & Conversion Prediction

Scores leads for an online education company (X Education) by their probability of converting, so a sales team can call the most promising leads first, and identifies what drives conversion.

> Note: the dataset records whether a lead converted, not whether a customer left, so this is a conversion model, not a churn model.

## Business problem

Only 38.54% of the 9,240 leads in the dataset converted (3,561 of 9,240). Calling every lead equally wastes sales time. This project builds a model that ranks leads by conversion probability and shows which lead attributes matter most.

## Data

- Source: X Education Lead Scoring dataset from Kaggle (`Leads.csv`, 9,240 rows, 37 columns). The raw file is not included in this repo. Download it from Kaggle and place it at `data/raw/Leads.csv`.
- Target: `Converted` (1 = converted, 0 = not).

## Approach

1. **EDA** (`notebooks/01_eda.ipynb`): target balance, missing values (counting "Select" placeholders as missing), duplicates, outliers, conversion rate by feature.
2. **Cleaning** (`notebooks/02_cleaning.ipynb`):
   - Replaced 13,380 "Select" placeholders with missing values.
   - Merged `google` into `Google`; grouped lead sources with fewer than 100 leads into "Other".
   - Dropped 7 columns with more than 45% missing values and 12 near-constant columns (at least 99.85% of rows share one value).
   - Dropped `What matters most to you in choosing a course` (6,528 of its 6,531 answers are identical).
   - Collapsed `Country` into India / Outside India / Missing; labelled other missing text values "Missing".
   - Dropped `Tags` as probable data leakage (see Limitations).
3. **Modelling** (`notebooks/03_modelling.ipynb`):
   - Stratified 80/20 train/test split (7,392 train, 1,848 test; conversion rate 38.54% in train, 38.53% in test).
   - One scikit-learn pipeline: cap `TotalVisits` and `Page Views Per Visit` at the training 99th percentile, median-impute, scale numeric columns, one-hot encode categoricals. All values are learned from training rows only, so nothing leaks from the test set.
   - Models: Logistic Regression and Random Forest, each with and without class weights to handle imbalance. Random Forest used 300 trees and `min_samples_leaf=5`; hyperparameters were not tuned.
   - Each model was also trained **without** `Last Activity` and `Last Notable Activity` as a conservative check.
   - 5-fold stratified cross-validation on the training set as a stability check.

## Results (held-out test set, 1,848 leads, 712 converted)

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| LogReg (default) | 0.8798 | 0.7623 | 0.7163 | 0.7386 |
| LogReg (balanced) | 0.8799 | 0.7295 | 0.7879 | 0.7576 |
| Random Forest (default) | 0.8912 | 0.7991 | 0.7261 | 0.7609 |
| Random Forest (balanced) | 0.8913 | 0.7397 | 0.8062 | 0.7715 |
| LogReg balanced, no activity columns | 0.8511 | 0.7354 | 0.7261 | 0.7307 |
| Random Forest balanced, no activity columns | 0.8620 | 0.7317 | 0.7430 | 0.7373 |

Precision and recall use a 0.5 probability cutoff.

**5-fold cross-validation ROC-AUC (training set):**

| Model | Mean | Std |
|---|---|---|
| LogReg balanced | 0.9013 | 0.0045 |
| Random Forest balanced | 0.9097 | 0.0036 |
| LogReg balanced, no activity columns | 0.8692 | 0.0060 |
| Random Forest balanced, no activity columns | 0.8816 | 0.0054 |

**Confusion matrix** (Random Forest balanced, all features, cutoff 0.5): 934 true negatives, 202 false positives, 138 false negatives, 574 true positives.

Random Forest ranks slightly higher than Logistic Regression in both test and cross-validation results. Class weights raise recall by about 7 to 8 points and lower precision by about 3 to 6 points, with almost no change in ROC-AUC. Removing the activity columns lowers ROC-AUC by about 0.03 for both models.

![ROC curves](reports/figures/04_roc_curves.png)
![Precision-recall](reports/figures/05_precision_recall.png)
![Confusion matrix](reports/figures/06_confusion_matrix.png)

## Lead scores and business use

Using the conservative Random Forest (no activity columns), test leads ranked by score:

| Leads called (by score) | Share of all conversions captured |
|---|---|
| Top 10% | 24.0% |
| Top 20% | 44.8% |
| Top 30% | 62.6% |
| Top 40% | 75.6% |
| Top 50% | 85.1% |

The top-scored 10% of leads converted at 92.4%, and the bottom 10% at 5.9%, against 38.5% overall.

The cutoff sets the trade-off between calls made and conversions reached:

| Cutoff | Leads flagged | Precision | Recall |
|---|---|---|---|
| 0.3 | 56.1% | 0.612 | 0.892 |
| 0.4 | 48.8% | 0.665 | 0.843 |
| 0.5 | 39.1% | 0.732 | 0.743 |
| 0.6 | 33.4% | 0.778 | 0.674 |
| 0.7 | 27.2% | 0.819 | 0.579 |

A team with capacity to call about half the leads would use a cutoff near 0.4. A team with less capacity would use a higher cutoff.

## Top conversion drivers

Permutation importance (Random Forest, no activity columns): drop in test ROC-AUC when a column is shuffled.

| Column | AUC drop |
|---|---|
| Total Time Spent on Website | 0.1363 |
| What is your current occupation | 0.0712 |
| Lead Origin | 0.0194 |
| Specialization | 0.0081 |
| Do Not Email | 0.0068 |
| TotalVisits | 0.0065 |

![Top drivers](reports/figures/07_top_drivers.png)

Logistic Regression odds ratios (no activity columns), holding other features fixed:

- Working Professional: 8.70
- Lead Add Form: 7.59; Welingak Website source: 7.49 (these overlap heavily, see below)
- Time on website: 3.16 per one standard deviation
- Do Not Email = Yes: 0.53
- Occupation missing: 0.19
- Lead Import: 0.26

Recommendations for the sales team, from these associations:
- Prioritise leads with high time on site and working professionals.
- Treat referral and partner-route leads as a high-priority channel.
- Treat leads with no occupation listed as low priority (13.8% conversion in the raw data).

## Limitations

- **Possible leakage.** `Tags` was dropped because several values convert at 97% to 99% (e.g. "Closed by Horizzon") or below 3%, which suggests they are recorded after sales contact. No data dictionary was available to confirm this. `Last Activity` and `Last Notable Activity` may also be recorded after contact, so both versions of each model are reported, and the no-activity numbers are the conservative ones.
- **One test split.** Results come from a single 1,848-lead test set, so small differences between models (for example 0.0001 in AUC) are not meaningful.
- **Overlapping features.** All 534 Reference leads and all 142 Welingak Website leads are Lead Add Form leads, so these are one underlying signal (referral/partner route), and their individual coefficients are not independent.
- **Associations, not causes.** A missing occupation may reflect how the lead was captured, not the lead's intent.
- **Small groups.** Some categories, such as Housewife (10 leads), are too small to treat as drivers.
- **No tuning.** Hyperparameters were not tuned, and class imbalance was handled with class weights only.

## Project structure

```
notebooks/   01_eda.ipynb, 02_cleaning.ipynb, 03_modelling.ipynb
reports/figures/   charts used above
data/        raw and processed data (not tracked in git)
```

## How to run

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m jupyter lab
```

Place `Leads.csv` in `data/raw/`, then run the notebooks in order. `02_cleaning.ipynb` writes `data/processed/leads_clean.csv`, which `03_modelling.ipynb` reads.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, JupyterLab, Git.
