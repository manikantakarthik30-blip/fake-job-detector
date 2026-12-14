import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from ml_pipeline import (
    analyze_csv,
    build_feature_frame,
    detect_target,
    fit_and_evaluate,
    load_csv,
    predict_jobs,
    validate_labels,
    FoldAwareXGBClassifier,
    FoldAwareGradientBoostingClassifier,
)


def make_dataset(size=30, positive_count=8):
    labels = np.array([0] * (size - positive_count) + [1] * positive_count)
    return pd.DataFrame(
        {
            "title": [f"Listing {index}" for index in range(size)],
            "description": [
                f"{'Urgent deposit required work from home' if label else 'Professional engineering role'} "
                f"with unique description token{index}"
                for index, label in enumerate(labels)
            ],
            "employment_type": ["Full-time" if index % 2 else "Contract" for index in range(size)],
            "required_experience": ["Entry" if index % 3 else "Senior" for index in range(size)],
            "telecommuting": [index % 2 for index in range(size)],
            "fraudulent": labels,
        }
    )


def test_csv_loading():
    source = b"title,description,fraudulent\nEngineer,Build software,0\n"
    loaded = load_csv(source)
    assert loaded.loc[0, "title"] == "Engineer"
    with pytest.raises(ValueError, match="Unable to read CSV"):
        load_csv(b'title,description\n"unterminated,description')
    with pytest.raises(ValueError, match="empty"):
        load_csv(b"")


@pytest.mark.parametrize(
    "column",
    ["fraudulent", "fake", "is_fake", "label", "fraud", "is_fraud", "target"],
)
def test_target_detection(column):
    assert detect_target(pd.DataFrame({"title": ["Role"], column: [0]})) == column


def test_missing_and_invalid_labels_are_rejected():
    with pytest.raises(ValueError, match="missing or invalid"):
        validate_labels(pd.DataFrame({"fraudulent": [0, 1, None]}), "fraudulent")
    with pytest.raises(ValueError, match="only 0 and 1"):
        validate_labels(pd.DataFrame({"fraudulent": [0, 1, 2]}), "fraudulent")


def test_single_class_and_insufficient_minority_are_rejected():
    with pytest.raises(ValueError, match="both target classes"):
        validate_labels(pd.DataFrame({"fraudulent": [0] * 10}), "fraudulent")
    labels = [0] * 10 + [1] * 6
    with pytest.raises(ValueError, match="Insufficient minority-class"):
        validate_labels(pd.DataFrame({"fraudulent": labels}), "fraudulent")


def test_empty_text_and_missing_text_columns_are_rejected():
    with pytest.raises(ValueError, match="Empty job text"):
        fit_and_evaluate(
            pd.DataFrame(
                {"title": [""] * 20, "fraudulent": [0] * 10 + [1] * 10}
            )
        )
    with pytest.raises(ValueError, match="Missing text columns"):
        build_feature_frame(pd.DataFrame({"industry": ["Tech"]}))


def test_shared_prediction_handles_unseen_categories_and_valid_scores():
    dataset = make_dataset()
    result = fit_and_evaluate(dataset)
    bundle = result["bundle"]
    new_jobs = pd.DataFrame(
        [
            {
                "title": "New role",
                "description": "A suitable position for experienced applicants",
                "employment_type": "Previously unseen category",
                "required_experience": "Specialist",
            }
        ]
    )
    batch_result = predict_jobs(bundle, new_jobs)
    single_result = predict_jobs(bundle, new_jobs.iloc[[0]])
    assert batch_result["PREDICTION"].tolist() == single_result["PREDICTION"].tolist()
    assert batch_result["FAKE_JOB_RISK_SCORE"].equals(
        single_result["FAKE_JOB_RISK_SCORE"]
    )
    assert batch_result["FAKE_JOB_RISK_SCORE"].between(0, 100).all()


def test_preprocessing_is_train_only_and_holdout_is_separate():
    dataset = make_dataset()
    labels = dataset["fraudulent"].to_numpy()
    train_indices, test_indices = train_test_split(
        np.arange(len(dataset)),
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    holdout_index = int(test_indices[0])
    dataset.loc[holdout_index, "description"] += " holdoutonlytoken"

    result = fit_and_evaluate(dataset)
    actual_train = set(result["split_indices"]["train"])
    actual_test = set(result["split_indices"]["test"])
    assert actual_train.isdisjoint(actual_test)
    assert actual_test == set(test_indices)
    assert set(result["holdout_predictions"].index) == actual_test

    vectorizer = result["bundle"]["pipeline"].named_steps[
        "preprocessor"
    ].named_transformers_["text"]
    assert "holdoutonlytoken" not in vectorizer.vocabulary_
    assert set(result["cv_f1"]) == {
        "Random Forest",
        "XGBoost",
        "Logistic Regression",
        "Gradient Boosting",
    }


def test_unlabeled_csv_requires_and_uses_a_trained_model():
    dataset = make_dataset()
    with pytest.raises(ValueError, match="trained model"):
        analyze_csv(b"title,description\nEngineer,Build software\n")

    bundle = fit_and_evaluate(dataset)["bundle"]
    unlabeled = b"title,description\nEngineer,Build software\n"
    analysis = analyze_csv(unlabeled, bundle)
    assert len(analysis["predictions"]) == 1
    assert analysis["holdout_metrics"] is None



def test_xgboost_imbalance_weight_uses_current_fit_labels():
    estimator = FoldAwareXGBClassifier(n_estimators=2, max_depth=2)
    features = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    labels = np.array([0, 0, 0, 0, 1, 1])
    estimator.fit(features, labels)
    assert estimator.scale_pos_weight_ == pytest.approx(2.0)


def test_gradient_boosting_weights_are_balanced_per_fit_partition():
    estimator = FoldAwareGradientBoostingClassifier(n_estimators=2, max_depth=1)
    features = np.array([[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]])
    labels = np.array([0, 0, 0, 0, 1, 1])
    estimator.fit(features, labels)
    assert estimator.sample_weight_[labels == 0].mean() == pytest.approx(0.75)
    assert estimator.sample_weight_[labels == 1].mean() == pytest.approx(1.5)
