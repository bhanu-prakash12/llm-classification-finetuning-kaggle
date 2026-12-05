from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "raw"
TARGETS = ["winner_model_a", "winner_model_b", "winner_tie"]
FEATURES = ["prompt", "response_a", "response_b"]


def load_csv(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Download and extract the competition data first."
        )
    return pd.read_csv(path)


def make_text(data: pd.DataFrame) -> list[str]:
    missing = set(FEATURES) - set(data.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")

    return (
        "Prompt: "
        + data["prompt"].fillna("").astype(str)
        + "\nResponse A: "
        + data["response_a"].fillna("").astype(str)
        + "\nResponse B: "
        + data["response_b"].fillna("").astype(str)
    ).tolist()


def build_model() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=100_000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=300, tol=1e-3)),
        ]
    )


def main() -> None:
    train = load_csv("train.csv")
    test = load_csv("test.csv")
    sample = load_csv("sample_submission.csv")
    print(
        f"Loaded {len(train)} training and {len(test)} test rows.",
        flush=True,
    )

    missing_targets = set(TARGETS) - set(train.columns)
    if missing_targets:
        raise ValueError(f"Missing target columns: {sorted(missing_targets)}")
    if "id" not in test.columns or "id" not in sample.columns:
        raise ValueError("Both test.csv and sample_submission.csv must contain id.")
    if not all(column in sample.columns for column in TARGETS):
        raise ValueError(f"sample_submission.csv must contain {TARGETS}.")

    target_values = train[TARGETS].to_numpy(dtype=np.float32)
    if not np.isfinite(target_values).all():
        raise ValueError("Training labels contain missing or non-finite values.")
    if not np.isin(target_values, [0.0, 1.0]).all():
        raise ValueError("Expected one-hot labels containing only 0 and 1.")
    if not np.allclose(target_values.sum(axis=1), 1.0):
        raise ValueError("Each training row must have exactly one winning label.")

    labels = target_values.argmax(axis=1)
    if not np.array_equal(np.unique(labels), np.arange(len(TARGETS))):
        raise ValueError("Training data must contain all three outcome classes.")

    train_text = make_text(train)
    test_text = make_text(test)
    fit_text, valid_text, fit_labels, valid_labels = train_test_split(
        train_text,
        labels,
        test_size=0.15,
        random_state=42,
        stratify=labels,
    )

    validation_model = build_model()
    print("Fitting validation model...", flush=True)
    validation_model.fit(fit_text, fit_labels)
    validation_probabilities = validation_model.predict_proba(valid_text)
    print(
        "Validation log loss: "
        f"{log_loss(valid_labels, validation_probabilities, labels=[0, 1, 2]):.6f}"
    )

    model = build_model()
    print("Fitting final model on all training rows...", flush=True)
    model.fit(train_text, labels)
    classifier_classes = model.named_steps["classifier"].classes_
    probability_columns = [TARGETS[class_id] for class_id in classifier_classes]
    predictions = pd.DataFrame(
        model.predict_proba(test_text),
        columns=probability_columns,
    )
    predictions.insert(0, "id", test["id"].to_numpy())

    submission = sample[["id"]].merge(
        predictions,
        on="id",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    submission = submission[sample.columns]
    if len(submission) != len(sample):
        raise ValueError("Submission row count does not match sample_submission.csv.")
    if submission[TARGETS].isna().any().any():
        raise ValueError("Some sample submission IDs have no matching predictions.")

    probabilities = submission[TARGETS].to_numpy()
    if (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError("Predicted probabilities must be between 0 and 1.")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Predicted probabilities must sum to 1 for every row.")

    output_path = ROOT / "submission.csv"
    submission.to_csv(output_path, index=False)
    print(f"Wrote {output_path} with {len(submission)} rows.")
    print(f"Columns: {', '.join(submission.columns)}")


if __name__ == "__main__":
    main()
