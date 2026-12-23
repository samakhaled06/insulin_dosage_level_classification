# Model artifact note

`best_insulin_classifier.joblib` and `model_metadata.joblib` were produced by notebook `09_Final_Tuning_and_Evaluation`
on the real HUPA-UCM dataset (participant split `random_state=42`, Decision Tree tuned with participant-grouped
GridSearchCV, best parameters `max_depth=None`, `min_samples_leaf=5`). They were saved with scikit-learn 1.9.1 and
imbalanced-learn 0.14.2, which are the versions pinned in `requirements.txt`; load them with the same versions.

The metrics in `results/`, the report and the saved notebook outputs all come from this same run. The notebook stores the
oversampler's class sizes as a plain dictionary before saving, so `app.py` can load the model without the notebook's
helper function.
