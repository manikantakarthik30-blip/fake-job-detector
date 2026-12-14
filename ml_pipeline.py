"""Leakage-safe training, evaluation, and inference for job listings."""

from __future__ import annotations

import io
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

TARGET_COLUMNS = (
    "fraudulent",
    "fake",
    "is_fake",
    "label",
    "fraud",
    "is_fraud",
    "target",
)
TEXT_COLUMNS = (
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "location",
)
CATEGORICAL_COLUMNS = (
    "employment_type",
    "required_experience",
    "required_education",
)
NUMERIC_COLUMNS = (
    "feat_len",
    "feat_words",
    "feat_exclaim",
    "feat_digit_ratio",
    "feat_unique_ratio",
    "feat_red_flags",
    "telecommuting",
    "has_company_logo",
    "has_questions",
)
RED_FLAGS = (
    "earn money", "work from home", "no experience", "unlimited income",
    "make money fast", "click here", "wire transfer", "western union",
    "money order", "no investment", "be your own boss", "residual income",
    "mlm", "pyramid", "guaranteed income", "whatsapp", "telegram",
    "extra income", "registration fee", "training fee", "deposit required",
    "urgent requirement", "100% genuine", "no qualification needed",
    "part time", "work at home", "home based",
)
MIN_MINORITY_SAMPLES = 7


class FoldAwareXGBClassifier(ClassifierMixin, BaseEstimator):
    """Compute XGBoost's positive-class weight from each fit partition."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 4,
        learning_rate: float = 0.1,
        eval_metric: str = "logloss",
        random_state: int = 42,
        n_jobs: int = 1,
        verbosity: int = 0,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.eval_metric = eval_metric
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbosity = verbosity

    def fit(self, X: Any, y: Any) -> "FoldAwareXGBClassifier":
        labels = np.asarray(y, dtype=int)
        positive = int(np.count_nonzero(labels == 1))
        negative = int(np.count_nonzero(labels == 0))
        if positive == 0 or negative == 0:
            raise ValueError("XGBoost training requires both classes.")
        self.classes_ = np.array([0, 1])
        self.scale_pos_weight_ = negative / positive
        self.estimator_ = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            scale_pos_weight=self.scale_pos_weight_,
            eval_metric=self.eval_metric,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            verbosity=self.verbosity,
        )
        self.estimator_.fit(X, labels)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.estimator_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator_.predict_proba(X)


class FoldAwareGradientBoostingClassifier(ClassifierMixin, BaseEstimator):
    """Apply balanced sample weights calculated from each fit partition."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 2,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "FoldAwareGradientBoostingClassifier":
        labels = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1])
        self.sample_weight_ = compute_sample_weight(
            class_weight="balanced",
            y=labels,
        )
        self.estimator_ = GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
        )
        self.estimator_.fit(X, labels, sample_weight=self.sample_weight_)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return self.estimator_.predict(X)

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.estimator_.predict_proba(X)


def clean_text(text: Any) -> str:
    """Normalize text identically during both training and prediction."""
    if pd.isna(text):
        return ""
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def detect_target(dataframe: pd.DataFrame) -> str | None:
    """Return the first supported target column, case-insensitively."""
    columns = {str(column).strip().lower(): column for column in dataframe.columns}
    return next((columns[name] for name in TARGET_COLUMNS if name in columns), None)


def load_csv(file_bytes: bytes) -> pd.DataFrame:
    """Read CSV bytes and report malformed or empty uploads clearly."""
    if not file_bytes:
        raise ValueError("The uploaded CSV is empty.")
    try:
        dataframe = pd.read_csv(io.BytesIO(file_bytes))
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as error:
        raise ValueError(f"Unable to read CSV: {error}") from error
    if dataframe.empty or len(dataframe.columns) == 0:
        raise ValueError("The uploaded CSV does not contain any job records.")
    return dataframe


def _validate_text_columns(dataframe: pd.DataFrame) -> list[str]:
    available = [column for column in TEXT_COLUMNS if column in dataframe.columns]
    if not available:
        raise ValueError(
            "Missing text columns: include at least one of "
            + ", ".join(TEXT_COLUMNS)
            + "."
        )
    return available


def build_feature_frame(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Build raw text, numeric, and categorical features for the sklearn pipeline."""
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        raise ValueError("Provide a non-empty dataframe of job listings.")
    text_columns = _validate_text_columns(dataframe)
    raw_text = dataframe[text_columns].fillna("").astype(str).agg(" ".join, axis=1)
    normalized_text = raw_text.map(clean_text)
    if normalized_text.eq("").any():
        raise ValueError("Empty job text found. Every listing must include text.")

    word_lists = normalized_text.str.split()
    features = pd.DataFrame(index=dataframe.index)
    features["_text"] = normalized_text
    features["feat_len"] = normalized_text.str.len()
    features["feat_words"] = word_lists.str.len()
    features["feat_exclaim"] = raw_text.str.count("!")
    features["feat_digit_ratio"] = raw_text.map(
        lambda value: sum(character.isdigit() for character in value) / max(len(value), 1)
    )
    features["feat_unique_ratio"] = word_lists.map(
        lambda words: len(set(words)) / max(len(words), 1)
    )
    features["feat_red_flags"] = normalized_text.map(
        lambda text: sum(flag in text for flag in RED_FLAGS)
    )

    for column in ("telecommuting", "has_company_logo", "has_questions"):
        values = (
            pd.to_numeric(dataframe[column], errors="coerce")
            if column in dataframe.columns
            else pd.Series(np.nan, index=dataframe.index)
        )
        features[column] = values

    for column in CATEGORICAL_COLUMNS:
        features[column] = (
            dataframe[column].astype(object).where(dataframe[column].notna(), np.nan)
            if column in dataframe.columns
            else pd.Series(np.nan, index=dataframe.index, dtype=object)
        )
    return features


def validate_labels(dataframe: pd.DataFrame, target: str) -> np.ndarray:
    """Validate labels without coercing missing or malformed values to a class."""
    labels = pd.to_numeric(dataframe[target], errors="coerce")
    if labels.isna().any():
        raise ValueError(f"Target column '{target}' contains missing or invalid labels.")
    if not np.isfinite(labels.to_numpy(dtype=float)).all() or not labels.isin([0, 1]).all():
        raise ValueError(f"Target column '{target}' must contain only 0 and 1.")
    values = labels.astype(int).to_numpy()
    classes, counts = np.unique(values, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Training data must contain both target classes (0 and 1).")
    minority_count = int(counts.min())
    if minority_count < MIN_MINORITY_SAMPLES:
        raise ValueError(
            f"Insufficient minority-class samples: need at least "
            f"{MIN_MINORITY_SAMPLES}, found {minority_count}."
        )
    return values


class JobFeatureTransformer(BaseEstimator, TransformerMixin):
    """Convert input CSV columns into the same engineered features at inference."""

    def fit(self, dataframe: pd.DataFrame, y: Any = None) -> "JobFeatureTransformer":
        build_feature_frame(dataframe)
        return self

    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        return build_feature_frame(dataframe)


def _sparse_to_dense(values: Any) -> Any:
    """Materialize sparse features only for estimators that require dense input."""
    return values.toarray() if sparse.issparse(values) else values


def _make_preprocessor() -> ColumnTransformer:
    text_pipeline = TfidfVectorizer(
        max_features=300,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric_pipeline = SimpleImputer(strategy="median", keep_empty_features=True)
    return ColumnTransformer(
        [
            ("text", text_pipeline, "_text"),
            ("categorical", categorical_pipeline, list(CATEGORICAL_COLUMNS)),
            ("numeric", numeric_pipeline, list(NUMERIC_COLUMNS)),
        ],
        sparse_threshold=1.0,
    )


def _make_models() -> dict[str, Any]:
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        ),
        "XGBoost": FoldAwareXGBClassifier(),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "Gradient Boosting": FoldAwareGradientBoostingClassifier(),
    }

def _make_pipeline(estimator: Any, dense_estimator: bool = False) -> Pipeline:
    steps = [
        ("features", JobFeatureTransformer()),
        ("preprocessor", _make_preprocessor()),
    ]
    if dense_estimator:
        steps.append(("dense_features", FunctionTransformer(_sparse_to_dense, accept_sparse=True)))
    steps.append(("classifier", estimator))
    return Pipeline(steps)


def _risk_scores(pipeline: Pipeline, dataframe: pd.DataFrame) -> np.ndarray:
    probabilities = pipeline.predict_proba(dataframe)
    positive_index = int(np.flatnonzero(pipeline.classes_ == 1)[0])
    return probabilities[:, positive_index] * 100.0


def predict_jobs(bundle: dict[str, Any], dataframe: pd.DataFrame) -> pd.DataFrame:
    """Predict listings with the fitted training pipeline used by batch and single UI."""
    if not bundle or "pipeline" not in bundle:
        raise ValueError("A compatible trained model is required for predictions.")
    features = build_feature_frame(dataframe)
    predictions = bundle["pipeline"].predict(dataframe).astype(int)
    scores = _risk_scores(bundle["pipeline"], dataframe)
    return pd.DataFrame(
        {
            "PREDICTION": predictions,
            "FAKE_JOB_RISK_SCORE": np.round(scores, 1),
            "VERDICT": np.where(predictions == 1, "🚨 FAKE", "✅ REAL"),
            "feat_red_flags": features["feat_red_flags"].to_numpy(),
        },
        index=dataframe.index,
    )


def fit_and_evaluate(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Select by train-only stratified CV, then evaluate the winner once on holdout."""
    target = detect_target(dataframe)
    if target is None:
        raise ValueError("No supported target column was found for model training.")
    labels = validate_labels(dataframe, target)
    build_feature_frame(dataframe)

    all_indices = np.arange(len(dataframe))
    train_indices, test_indices = train_test_split(
        all_indices,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    train_data = dataframe.iloc[train_indices]
    test_data = dataframe.iloc[test_indices]
    train_labels = labels[train_indices]
    test_labels = labels[test_indices]
    train_minority = int(np.unique(train_labels, return_counts=True)[1].min())
    if train_minority < 2:
        raise ValueError("Not enough minority-class samples remain for cross-validation.")

    folds = min(5, train_minority)
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    models = _make_models()
    cv_f1: dict[str, float] = {}
    for name, estimator in models.items():
        candidate = _make_pipeline(estimator, dense_estimator=name == "Gradient Boosting")
        scores = cross_val_score(
            candidate,
            train_data,
            train_labels,
            scoring="f1",
            cv=cv,
            n_jobs=1,
            error_score="raise",
        )
        cv_f1[name] = float(scores.mean())

    best_name = max(cv_f1, key=cv_f1.get)
    selected_pipeline = _make_pipeline(
        models[best_name],
        dense_estimator=best_name == "Gradient Boosting",
    )
    selected_pipeline.fit(train_data, train_labels)
    test_predictions = selected_pipeline.predict(test_data).astype(int)
    test_scores = _risk_scores(selected_pipeline, test_data)
    metrics = {
        "accuracy": float(accuracy_score(test_labels, test_predictions)),
        "precision": float(precision_score(test_labels, test_predictions, zero_division=0)),
        "recall": float(recall_score(test_labels, test_predictions, zero_division=0)),
        "f1": float(f1_score(test_labels, test_predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(test_labels, test_scores)),
        "average_precision": float(average_precision_score(test_labels, test_scores)),
        "confusion_matrix": confusion_matrix(test_labels, test_predictions, labels=[0, 1]),
    }
    bundle = {
        "pipeline": selected_pipeline,
        "model_name": best_name,
        "target": target,
    }
    holdout = test_data.copy()
    holdout["PREDICTION"] = test_predictions
    holdout["FAKE_JOB_RISK_SCORE"] = np.round(test_scores, 1)
    holdout["VERDICT"] = np.where(test_predictions == 1, "🚨 FAKE", "✅ REAL")
    holdout["feat_red_flags"] = build_feature_frame(test_data)["feat_red_flags"]
    return {
        "bundle": bundle,
        "target": target,
        "cv_f1": cv_f1,
        "best_name": best_name,
        "holdout_metrics": metrics,
        "holdout_predictions": holdout,
        "split_indices": {
            "train": train_indices,
            "test": test_indices,
        },
    }


def analyze_csv(file_bytes: bytes, trained_bundle: dict[str, Any] | None = None) -> dict[str, Any]:
    """Train/evaluate labeled CSVs or infer unlabeled CSVs with a fitted model."""
    dataframe = load_csv(file_bytes)
    target = detect_target(dataframe)
    if target is not None:
        result = fit_and_evaluate(dataframe)
        result["predictions"] = result.pop("holdout_predictions")
        return result
    if trained_bundle is None:
        raise ValueError(
            "This CSV has no target labels. A compatible trained model is required; "
            "upload a labeled dataset first to train one."
        )
    predictions = predict_jobs(trained_bundle, dataframe)
    result = dataframe.copy()
    for column in predictions:
        result[column] = predictions[column]
    return {
        "bundle": trained_bundle,
        "target": None,
        "cv_f1": None,
        "best_name": trained_bundle["model_name"],
        "holdout_metrics": None,
        "predictions": result,
    }
