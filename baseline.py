"""Train and evaluate a CPU baseline for Kaggle's Name That LLM."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits


def main():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=project_dir / "data")
    parser.add_argument("--output-dir", type=Path, default=project_dir / "outputs")
    parser.add_argument("--predict", action="store_true", help="Also write submission.parquet.")
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv", dtype=str, keep_default_na=False)
    text = train["text"]
    labels = train["model"]
    groups = train["prompt_id"]
    classes = sorted(labels.unique())
    print(f"{len(train):,} passages, {groups.nunique()} prompts, {len(classes)} models.")

    pipeline = make_pipeline(
        TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 5),
            lowercase=False,
            min_df=2,
            max_features=100_000,
            sublinear_tf=True,
        ),
        LogisticRegression(class_weight="balanced", max_iter=400),
    )

    predictions = np.empty(len(train), dtype=object)
    splitter = GroupKFold(n_splits=5)
    with threadpool_limits(limits=4, user_api="blas"):
        for fold, (fit_rows, validation_rows) in enumerate(splitter.split(text, labels, groups), 1):
            classifier = clone(pipeline).fit(text.iloc[fit_rows], labels.iloc[fit_rows])
            fold_predictions = classifier.predict(text.iloc[validation_rows])
            predictions[validation_rows] = fold_predictions
            score = balanced_accuracy_score(labels.iloc[validation_rows], fold_predictions)
            print(f"Fold {fold} balanced accuracy: {score:.4f}", flush=True)

        print(f"\nOverall balanced accuracy: {balanced_accuracy_score(labels, predictions):.4f}")
        print(classification_report(labels, predictions, labels=classes, zero_division=0))

        args.output_dir.mkdir(parents=True, exist_ok=True)
        matrix = pd.DataFrame(
            confusion_matrix(labels, predictions, labels=classes), index=classes, columns=classes
        )
        matrix.to_csv(args.output_dir / "confusion_matrix.csv", index_label="actual_model")
        train[["id", "prompt_id", "model"]].assign(predicted_model=predictions).to_csv(
            args.output_dir / "oof_predictions.csv", index=False
        )

        if args.predict:
            test = pd.read_csv(args.data_dir / "test.csv", dtype=str, keep_default_na=False)
            pipeline.fit(text, labels)
            submission = pd.DataFrame({"id": test["id"], "model": pipeline.predict(test["text"])})
            path = args.output_dir / "submission.parquet"
            submission.to_parquet(path, index=False)
            print(f"Wrote {len(submission):,} predictions to {path}")


if __name__ == "__main__":
    main()
