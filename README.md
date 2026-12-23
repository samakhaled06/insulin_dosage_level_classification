# Insulin Dosage Level Classification

Academic machine-learning project using the HUPA-UCM Diabetes Dataset to classify historical delivered bolus records into four **experimental** categories: `None`, `Low`, `Medium`, and `High`.

> **Safety:** This project is for coursework only. Its percentile-based classes are not clinical dosage ranges. The model is not clinically validated and must never be used to calculate, recommend, or change insulin doses.

## Repository structure

```text
Insulin-Dosage-Level-Classification/
├── app.py
├── requirements.txt
├── README.md
├── CONTRIBUTIONS_TEMPLATE.csv
├── GITHUB_TEAMWORK.md
├── notebooks/
│   ├── 00_Data_Cleaning_EDA_Audit.ipynb
│   ├── 01_Logistic_Regression.ipynb
│   ├── 02_Decision_Tree.ipynb
│   ├── 03_Random_Forest.ipynb
│   ├── 04_Linear_SVM.ipynb
│   ├── 05_Gaussian_Naive_Bayes.ipynb
│   ├── 06_ANN_MLP_Adam.ipynb
│   ├── 07_ANN_MLP_SGD.ipynb
│   ├── 08_Model_Comparison.ipynb
│   └── 09_Final_Tuning_and_Evaluation.ipynb
├── models/
│   ├── best_insulin_classifier.joblib
│   ├── model_metadata.joblib
│   └── ARTIFACT_NOTE.md
├── results/
│   ├── all_models_comparison.csv
│   ├── all_models_macro_f1.png
│   ├── final_metrics.csv
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   ├── data_quality_audit.csv
│   └── per_model/            # one metrics CSV (and confusion matrix) per model
├── docs/
│   ├── Project_Report.pdf
│   └── Project_Report.md
└── data/
    └── DATASET_DOWNLOAD.md
```

## Dataset

- Name: HUPA-UCM Diabetes Dataset
- Source: Mendeley Data, DOI: [10.17632/3hbcscwz44.1](https://doi.org/10.17632/3hbcscwz44.1)
- The selected preprocessed data contains 25 participant CSV files.
- The raw ZIP is intentionally not committed to GitHub. Download it from the source and keep it locally; see `data/DATASET_DOWNLOAD.md`.

## Run the notebooks

Every classifier has its **own notebook** (`01`–`07`). Each one is self-contained: it loads and cleans the data, builds the same participant-based split, target classes, preprocessing and oversampling, then trains and evaluates that one model and saves its metrics to `results/per_model/`.

| Notebook | Purpose |
|---|---|
| `00_Data_Cleaning_EDA_Audit` | Cleaning, EDA, duplicate check, IQR outlier audit |
| `01_Logistic_Regression` | Logistic Regression (a classifier) |
| `02_Decision_Tree` | Decision Tree |
| `03_Random_Forest` | Random Forest |
| `04_Linear_SVM` | Linear SVM |
| `05_Gaussian_Naive_Bayes` | Gaussian Naive Bayes |
| `06_ANN_MLP_Adam` | ANN (MLP, Adam optimizer) |
| `07_ANN_MLP_SGD` | ANN (MLP, SGD optimizer) |
| `08_Model_Comparison` | Ranks the seven models by Macro F1 and picks the winner |
| `09_Final_Tuning_and_Evaluation` | GridSearchCV (GroupKFold) on the winner, final test evaluation, saves the GUI model |

Steps:
1. Open the notebooks in Google Colab or Jupyter.
2. Run `01`–`07` in any order (`00` is optional but documents cleaning/EDA).
3. Run `08`, then `09`.
4. In Colab, upload the HUPA-UCM ZIP when prompted and download the generated artifacts at the end. Locally, place the ZIP in `data/` (or set the `HUPA_DIR` environment variable).

> All ten notebooks in this package were executed on the real HUPA-UCM dataset (Python 3.12, scikit-learn 1.9.1, imbalanced-learn 0.14.2) and are saved **with their outputs**. The tables below and the files in `results/` and `models/` were produced by these runs.

## Run the GUI locally

Use Python 3.11 or newer.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The browser will open the Streamlit interface. The GUI accepts historical-record features and returns an experimental class plus model class scores. It does not return an insulin quantity or dosing recommendation.

## Dataset and target

The original combined data contained 309,392 rows and 9 columns. Four records with negative delivered bolus values were excluded, leaving 309,388 rows. The participant-level split used `GroupShuffleSplit` with `random_state=42`: 20 participants for training and 5 unseen participants for testing.

Target construction:
- `None`: delivered bolus equals zero.
- `Low`: positive training bolus up to the training 33rd percentile (2.333333).
- `Medium`: above 2.333333 and up to the training 67th percentile (5.6).
- `High`: above 5.6.

The thresholds are calculated on training participants only. They are experimental bins, not clinical boundaries.

## Model comparison (executed run, saved in the notebooks)

Seven classifiers, ranked by Macro F1 on five held-out participants:

| Model | Accuracy | Macro F1 | ROC-AUC (OvR Macro) |
|---|---:|---:|---:|
| Decision Tree | 95.73% | 0.3197 | 0.5921 |
| Random Forest | 98.45% | 0.3062 | 0.7343 |
| ANN (MLP Adam) | 98.36% | 0.2817 | 0.7777 |
| Gaussian Naive Bayes | 98.38% | 0.2718 | 0.7065 |
| ANN (MLP SGD) | 98.66% | 0.2695 | 0.7535 |
| Linear SVM | 94.57% | 0.2525 | 0.6590 |
| Logistic Regression | 77.36% | 0.2265 | 0.6839 |

Best model by Macro F1: Decision Tree. The full table (with Macro Precision and Macro Recall) is in `results/all_models_comparison.csv`, and each model's own metrics and confusion matrix are in `results/per_model/`.

## Final tuned model (executed run)

- Model: Decision Tree
- Best parameters: `max_depth=None`, `min_samples_leaf=5`
- Best grouped CV Macro F1: 0.3516
- Test Accuracy: 97.40%
- Test Macro Precision: 0.3597
- Test Macro Recall: 0.3396
- Test Macro F1: 0.3355
- Test ROC-AUC (OvR Macro): 0.5825

Accuracy is high mainly because the `None` class dominates. Low and Medium recall remain weak; therefore Macro F1 and the class-level report are essential.

## Important reproducibility note

The notebooks use fixed random seeds and the same participant split (`GroupShuffleSplit`, `random_state=42`), so the thresholds (2.333333 and 5.6), class counts and the selected model are reproducible. Small metric differences can still occur across scikit-learn / imbalanced-learn versions. For example, an earlier Google Colab run gave a Decision Tree baseline Macro F1 of 0.3214 (this package: 0.3197) and a final test Macro F1 of 0.3360 (this package: 0.3355); the model ranking and the best hyperparameters were identical. `requirements.txt` pins the library versions used for the saved model and outputs.

## GitHub teamwork

Every member must make their own genuine commits using their own GitHub account. Do not create commits on behalf of other members. See `GITHUB_TEAMWORK.md` and complete `CONTRIBUTIONS_TEMPLATE.csv`.

## Limitations

- Severe class imbalance (about 98.84% of cleaned records have zero bolus).
- Only 25 participants are available.
- Test performance is based on five held-out participants.
- The available preprocessed files do not include sleep duration, stress, or insulin type; these were not fabricated.
- Oversampling duplicates minority examples and cannot create new information.
- The model is not clinically validated.

## Data quality audit

The source files contained no exact duplicate rows. IQR analysis flagged extreme values in several skewed features. These were reviewed and retained because they may represent genuine physiological or activity observations; they were not automatically deleted. See `results/data_quality_audit.csv`.
