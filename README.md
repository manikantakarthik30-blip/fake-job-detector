# Fake Job & Internship Detector

A Streamlit application that trains and applies a machine-learning classifier to job and internship listings. It compares four models, reports holdout-test performance for labeled datasets, and provides consistent single-listing and batch inference.

## Features

- CSV upload for model training/evaluation or batch prediction.
- Single-job predictions using the same fitted pipeline as batch prediction.
- Random Forest, XGBoost, Logistic Regression, and Gradient Boosting comparison.
- Text and structured features, model comparison charts, and test-set metrics.
- Downloadable prediction results and a generated sample dataset.

## Technologies

Python 3.12, Streamlit, pandas, NumPy, scikit-learn, XGBoost, SciPy, Matplotlib, and Seaborn.

## Dataset requirements

Upload a CSV with at least one non-empty text column from: `title`, `company_profile`, `description`, `requirements`, `benefits`, or `location`. Every row needs non-empty text. Optional structured columns include `employment_type`, `required_experience`, `required_education`, `telecommuting`, `has_company_logo`, and `has_questions`; missing values are imputed by the training pipeline.

For training and evaluation, provide one target column named `fraudulent`, `fake`, `is_fake`, `label`, `fraud`, `is_fraud`, or `target`. Labels must be present and contain only `0` (real) and `1` (fake). Both classes are required, with at least seven examples in the minority class. A CSV without a target can be used for prediction only after a labeled dataset has trained a model in the current Streamlit session.

The bundled `archive.zip` contains the original fake-job-postings CSV dataset; it is not automatically extracted or loaded by the application.

## Machine-learning workflow

1. Validate the CSV, target labels, and job text.
2. Split labeled rows into stratified training and untouched holdout-test sets.
3. Use a scikit-learn pipeline and `ColumnTransformer` to fit TF-IDF, imputers, and categorical one-hot encoding inside training folds only. Unseen categories are ignored safely at inference.
4. Compare Random Forest, XGBoost, Logistic Regression, and Gradient Boosting with stratified cross-validation on training rows. Use class weighting rather than resampling; XGBoost positive-class scaling and Gradient Boosting sample weights are recalculated inside each model fit, including each cross-validation fold.
5. Select the model with the highest mean cross-validation F1 and refit it on the training subset.
6. Evaluate that selected model once on the untouched test set. Predictions shown for a labeled upload are holdout predictions only; training predictions are not presented as evaluation.
7. Reuse the same fitted feature and model pipeline for single-job and unlabeled batch inference.

## Evaluation methodology

The model leaderboard shows mean training cross-validation F1 and is used for model selection. Accuracy, precision, recall, F1-score, ROC-AUC, average precision, and the confusion matrix are calculated on the untouched holdout test set for the selected model. ROC-AUC and average precision are only meaningful when the test set contains both classes. The displayed **Fake Job Risk Score** is derived from the classifier's positive-class score and is not a calibrated probability.

## Local installation

Use Python 3.12, then run:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Run the pipeline tests with:

```bash
python -m pip install pytest==8.3.4
pytest -q
```

## Streamlit Community Cloud deployment

1. Push the repository to GitHub.
2. In Streamlit Community Cloud, create an app from the repository and select `app.py` as the entry point.
3. Deploy with the pinned packages in `requirements.txt`.

The app does not require paid APIs, hosting, or API keys.

## Limitations

- The model is only as representative as the labeled data supplied by the user; dataset bias and changing scam tactics can reduce performance.
- The risk score is uncalibrated and must not be interpreted as a probability or used as the sole basis for a hiring decision.
- A trained model is session-scoped and is not persisted across Streamlit sessions or deployments.
- Holdout estimates may be unstable for small datasets; the minimum minority-class requirement does not guarantee broad real-world generalization.
