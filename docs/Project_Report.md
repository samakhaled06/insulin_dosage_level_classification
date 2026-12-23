# Insulin Dosage Level Classification
## Machine Learning Project Report

### 1. Introduction
This project applies supervised multi-class classification to historical bolus records from the HUPA-UCM Diabetes Dataset. The output classes are None, Low, Medium, and High. This is an academic experiment, not a clinical dosing system.

### 2. Dataset
The selected dataset contains 25 preprocessed participant CSV files. The combined dataset has 309,392 rows and 9 columns. After excluding four records with invalid negative target values, 309,388 rows remained. Available features include time, glucose, calories, heart rate, steps, basal rate, delivered bolus volume, and carbohydrate input. Sleep duration, stress, and insulin type were not available in the selected preprocessed files.

### 3. Cleaning and EDA
Timestamps and numerical columns were converted to appropriate types. Rows with missing timestamps or target values and negative target values were removed. No exact duplicate rows were found in the source dataset. EDA showed that approximately 98.84% of cleaned records had zero delivered bolus, indicating severe class imbalance.

### 4. Feature Engineering and Target Construction
The project extracted hour, day of week, and time of day. The target was created from delivered bolus volume: None equals zero; positive values were divided into Low, Medium, and High using the training-set 33rd and 67th percentiles. The thresholds were 2.333333 and 5.6. These are experimental data-derived boundaries, not medical thresholds.

### 5. Split and Preprocessing
GroupShuffleSplit was used with random_state=42 to separate 20 participants for training and 5 unseen participants for testing. The input features excluded participant_id and the original target. Numerical features were median-imputed and standardized; time_of_day was imputed with the most frequent value and one-hot encoded. RandomOverSampler was included in the training pipeline to increase minority-class representation. The test set was not oversampled.

### 6. Models
Seven classifiers were evaluated, each in its own notebook with identical data preparation: Logistic Regression, Decision Tree, Random Forest, Linear SVM, Gaussian Naive Bayes, ANN (MLP Adam), and ANN (MLP SGD). All are classification models. The models were evaluated using Accuracy, Macro Precision, Macro Recall, Macro F1, and multiclass ROC-AUC (One-vs-Rest macro).

### 7. Model Comparison

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---:|---:|---:|
| Decision Tree | 0.957 | 0.320 | 0.592 |
| Random Forest | 0.984 | 0.306 | 0.734 |
| ANN (MLP Adam) | 0.984 | 0.282 | 0.778 |
| Gaussian Naive Bayes | 0.984 | 0.272 | 0.707 |
| ANN (MLP SGD) | 0.987 | 0.270 | 0.753 |
| Linear SVM | 0.946 | 0.253 | 0.659 |
| Logistic Regression | 0.774 | 0.226 | 0.684 |

The Decision Tree achieved the highest Macro F1 (0.3197) and was selected as the winner. The SGD neural network had the highest accuracy (0.9866) but a lower Macro F1 (0.2695): accuracy alone is misleading because the None class dominates, whereas Macro F1 weights all four classes equally. All seven models were run in the notebooks on the same participant split and the same preprocessing and oversampling. Per-model results are in `results/per_model/` and the combined table in `results/all_models_comparison.csv`.

### 8. Hyperparameter Tuning
GridSearchCV was applied to the Decision Tree with GroupKFold (3 folds), using Macro F1 as the scoring metric. Best parameters: max_depth=None and min_samples_leaf=5. Best grouped cross-validation Macro F1 was 0.3516.

### 9. Final Evaluation
On the held-out participants, the tuned Decision Tree achieved Accuracy 0.9740, Macro Precision 0.3597, Macro Recall 0.3396, Macro F1 0.3355, and ROC-AUC (OvR Macro) 0.5825. The classification report shows strong performance for None but weak performance for Low and Medium. This is the central limitation of the current model.

### 10. GUI
A Streamlit interface is provided in app.py. It loads the saved model once, accepts historical-record feature values, and displays the predicted experimental class and model class scores. It does not calculate or recommend insulin doses.

### 11. GitHub
The repository includes one notebook per model (plus data-cleaning, comparison and final-tuning notebooks), the saved model, results, documentation, the GUI, and a contribution template. Each team member must make genuine commits using their own GitHub account. Commit evidence should be recorded in the contribution CSV.

### 12. Limitations and Ethics
The dataset contains only 25 participants and is severely imbalanced. The test set contains five participants. Random oversampling duplicates existing minority examples and cannot create new information. Some suggested features are unavailable. The class thresholds are experimental and the model has not been clinically validated. It must not be used for real insulin dosing decisions.

### 13. Conclusion
The project demonstrates an end-to-end ML classification workflow, including participant-based splitting, preprocessing, imbalance handling, a separate notebook for each of seven classifiers, model comparison, tuning, evaluation, and a simple GUI. The tuned Decision Tree was selected by Macro F1, but minority-class performance remains weak. Future work should focus on more participants, event-level formulation, improved class representation, and independent validation.
