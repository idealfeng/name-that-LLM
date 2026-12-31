"""Screen class balancing and Flash rescoring on public prompt-grouped OOF scores."""

import argparse
import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FLASH = ("gemini-3.7-flash", "gemini-3.8-flash")
READERS = (
    "pb115_flash_features.csv",
    "pb115_glm53_features.csv",
    "ref_train_phi4_192.csv",
    "ref_train_q14base_192.csv",
)


def read_table(bundle, name):
    with bundle.open(name) as source:
        return pd.read_csv(source, dtype={"id": str, "prompt_id": str})


def check_folds(train, bundle, components):
    folds = read_table(bundle, "folds_pub.csv").set_index("id").loc[train.index]
    if not np.array_equal(components["ids"], train.index):
        raise ValueError("Component IDs must match official train.csv in order")
    if not np.array_equal(components["labels"][components["y"]], train["model"]):
        raise ValueError("Component labels disagree with train.csv")
    if not folds["prompt_id"].equals(train["prompt_id"]):
        raise ValueError("Fold manifest prompt IDs disagree with train.csv")
    if not np.array_equal(components["folds"], folds["fold"]):
        raise ValueError("Component fold assignments disagree with the manifest")
    if train.assign(fold=folds["fold"]).groupby("prompt_id")["fold"].nunique().max() != 1:
        raise ValueError("A prompt appears in more than one fold")
    return folds["fold"].to_numpy()


def balance_scores(logp, prior, strength, target_mix):
    # Match the marginal target and geometric blend used by Dennis v9.
    prob = softmax(logp, axis=1)
    if strength == 0:
        return prob
    marginal = np.maximum(prob.mean(axis=0), 1e-6)
    marginal /= marginal.sum()
    target = (1 - target_mix) * marginal + target_mix * prior
    balanced = prob.copy()
    for _ in range(100):
        balanced *= target / np.maximum(balanced.sum(axis=0), 1e-12)
        balanced /= np.maximum(balanced.sum(axis=1, keepdims=True), 1e-12)
    return (1 - strength) * np.log(prob + 1e-12) + strength * np.log(balanced + 1e-12)


def balanced_accuracy(y, pred, classes):
    counts = np.bincount(y, minlength=classes)
    if (counts == 0).any():
        raise ValueError("Every class must be represented in each scored sample")
    return (np.bincount(y[y == pred], minlength=classes) / counts).mean()


def screen_balance(components, folds):
    labels = components["labels"]
    y = components["y"]
    scores = components["native_q8_plain"].astype(float)
    settings = [(0, 0), (.75, 1), (.50, 1), (.75, .70), (.50, .70)]
    rng = np.random.default_rng(20261231)
    results = []
    for fold in np.unique(folds):
        rows = np.flatnonzero(folds == fold)
        prior = np.bincount(y[folds != fold], minlength=len(labels)) + 1
        prior = prior / prior.sum()
        scenarios = [("complete", 0, rows)]
        for draw in range(20):
            # Both incomplete scenarios retain roughly 40% of the fold.
            rates = rng.permutation(np.linspace(.20, .60, len(labels)))
            random_draw = rng.random(len(rows))
            for name, rate in [("incomplete", .40), ("shifted", rates[y[rows]])]:
                chosen = rows[random_draw < rate]
                if len(np.unique(y[chosen])) == len(labels):
                    scenarios.append((name, draw, chosen))
        for name, draw, subset in scenarios:
            for strength, target_mix in settings:
                pred = balance_scores(scores[subset], prior, strength, target_mix).argmax(axis=1)
                results.append({
                    "scenario": name, "fold": fold, "draw": draw,
                    "strength": strength, "target_mix": target_mix,
                    "n_rows": len(subset),
                    "balanced_accuracy": balanced_accuracy(y[subset], pred, len(labels)),
                })
    return pd.DataFrame(results)


def style_features(text):
    text = text.replace("\r\n", "\n")
    chars = max(1, len(text))
    lines = text.splitlines() or [""]
    features = [np.log1p(chars), np.log1p(len(lines)), chars / len(lines)]
    features.extend(text.count(mark) / chars for mark in (
        "\n", "\n\n", " ", "\t", "—", " — ", "–", "“", "”", "’", "'", '"', "*", "`",
        ":", ";", "!", "?", "(", ")", "[", "]",
    ))
    features.extend(len(re.findall(pattern, text, re.M)) / len(lines) for pattern in (
        r"^\s*#{1,6}\s", r"^\s*[-*+]\s", r"^\s*\d+[.)]\s", r"^\s*```",
    ))
    features.extend([
        sum(char.isdigit() for char in text) / chars,
        sum(char.isupper() for char in text) / chars,
        sum(not char.isascii() for char in text) / chars,
        np.log1p(len(lines[0])),
        np.log1p(len(lines[-1])),
        float(text.rstrip().endswith("?")),
    ])
    return features


def flash_predictions(train, folds, bundle):
    flash = train["model"].isin(FLASH).to_numpy()
    y = train["model"].eq(FLASH[1]).to_numpy()
    style = np.asarray([style_features(text) for text in train["text"]])
    likelihood = [
        read_table(bundle, name).set_index("id").loc[train.index].to_numpy(float)
        for name in READERS
    ]
    features = {
        "style": style,
        "likelihood": np.column_stack(likelihood),
        "style_and_likelihood": np.column_stack([style, *likelihood]),
    }
    oof = {}
    for name, x in features.items():
        x[~np.isfinite(x)] = np.nan
        probabilities = np.empty(len(train))
        for fold in np.unique(folds):
            holdout = folds == fold
            fit = ~holdout & flash
            model = make_pipeline(
                SimpleImputer(strategy="median"), StandardScaler(),
                LogisticRegression(C=.1, class_weight="balanced", max_iter=1000),
            )
            model.fit(x[fit], y[fit])
            probabilities[holdout] = model.predict_proba(x[holdout])[:, 1]
        oof[name] = probabilities
        print(f"Flash-only OOF {name}: "
              f"{balanced_accuracy(y[flash].astype(int), probabilities[flash] > .5, 2):.4f}")
    return pd.DataFrame(oof, index=train.index)


def screen_flash(train, folds, bundle, labels):
    oof = flash_predictions(train, folds, bundle)
    audit = read_table(bundle, "e11b_oof_rows.csv")
    row_map = train.index.get_indexer(audit["id"])
    if (row_map < 0).any() or (
        not np.array_equal(train["prompt_id"].iloc[row_map], audit["prompt_id"])
        or not np.array_equal(train["model"].iloc[row_map], audit["true_model"])
        or not np.array_equal(folds[row_map], audit["fold"])
    ):
        raise ValueError("Audit rows disagree with official labels or prompt folds")
    model_ids = {label: i for i, label in enumerate(labels)}
    flash_37, flash_38 = [model_ids[label] for label in FLASH]
    scores = audit[["logp__" + label for label in labels]].to_numpy()
    runner_up = np.argsort(scores, axis=1)[:, -2:]
    eligible = np.isin(runner_up, [flash_37, flash_38]).all(axis=1)
    margin = np.abs(scores[:, flash_38] - scores[:, flash_37])
    original = audit["pred_model"].map(model_ids).to_numpy()
    y = audit["true_model"].map(model_ids).to_numpy()
    results = []
    for (scenario, draw), indices in audit.groupby(["regime", "draw"]).indices.items():
        truth, baseline = y[indices], original[indices]
        base = balanced_accuracy(truth, baseline, len(labels))
        for name in oof.columns:
            prob = oof[name].to_numpy()[row_map[indices]]
            second_opinion = np.where(prob > .5, flash_38, flash_37)
            for max_margin in (.5, 1.0):
                gate = eligible[indices] & (margin[indices] <= max_margin)
                gate &= np.abs(prob - .5) >= .15
                revised = np.where(gate, second_opinion, baseline)
                is_correct = revised == truth
                was_correct = baseline == truth
                results.append({
                    "scenario": scenario, "draw": draw, "method": name,
                    "max_margin": max_margin, "n_rows": len(indices),
                    "changed": (revised != baseline).sum(),
                    "fixed": (is_correct & ~was_correct).sum(),
                    "broken": (was_correct & ~is_correct).sum(),
                    "baseline": base,
                    "delta": balanced_accuracy(truth, revised, len(labels)) - base,
                })
    return pd.DataFrame(results)


def main():
    project = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=project / "data" / "train.csv")
    parser.add_argument("--bundle", type=Path, default=(
        project / "analysis-data" / "ntl-e11b-audit-oofs-v2" / "ntl-e11b-audit-oofs.zip"
    ))
    parser.add_argument("--output-dir", type=Path, default=project / "outputs" / "validation")
    args = parser.parse_args()
    train = pd.read_csv(args.train, dtype=str, keep_default_na=False).set_index(
        "id", verify_integrity=True
    )
    with zipfile.ZipFile(args.bundle) as bundle:
        with np.load(io.BytesIO(bundle.read("e11b_component_oofs_2699.npz"))) as components:
            folds = check_folds(train, bundle, components)
            balance = screen_balance(components, folds)
            flash = screen_flash(train, folds, bundle, components["labels"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    balance.to_csv(args.output_dir / "balance_q8.csv", index=False)
    flash.to_csv(args.output_dir / "flash_e11b.csv", index=False)
    print("\nMean balanced accuracy on Q8 OOF, by scenario")
    print(balance.pivot_table(index=["strength", "target_mix"], columns="scenario",
                              values="balanced_accuracy").round(5).to_string())
    print("\nMean balanced accuracy change on e11b OOF, by scenario")
    print(flash.pivot_table(index=["method", "max_margin"], columns="scenario",
                            values="delta").round(5).to_string())


if __name__ == "__main__":
    main()
