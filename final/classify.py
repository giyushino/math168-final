"""Can a paper's field be predicted from its network features alone?

Reads data/features.parquet (features.py) and data/citation_edges.parquet, and
evaluates on *seed* papers with stratified k-fold cross-validation (macro-F1):

  1. models     chance, kNN, logistic regression, SVM, gradient boosting on all features
  2. ablation   gradient boosting on each feature group alone / with each group removed
  3. importance permutation importance of each feature on held-out folds
  4. homophily  "predict the most common field among the paper's citation neighbors":
                uses neighbor *labels*, which the feature models never see. This is the
                bar a GNN has to clear to show it learns more than homophily.

Writes:
  data/results_models.csv, data/results_ablation.csv, data/results_importance.csv
  <figures>/confusion_matrix.pdf, <figures>/feature_importance.pdf

Usage:
  uv run python final/classify.py
  uv run python final/classify.py --folds 5 --figures report/figures
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import FEATURE_GROUPS
from visualize import AXIS, BLUES, COL, INK, SERIES, SMALL, heatmap_axes, legend_below, plt, save, shorten


def scaled(model):
    """Fill missing values with the median and z-score each feature before the model.

    kNN, logistic regression and the SVM depend on feature scale; trees do not.
    """
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def make_models(seed: int) -> dict:
    """The feature-based classifiers, with scikit-learn defaults (no tuning)."""
    return {
        # baseline: guesses a field at random with the training class frequencies
        "chance (stratified)": DummyClassifier(strategy="stratified", random_state=seed),
        "kNN (k=15)": scaled(KNeighborsClassifier(n_neighbors=15)),
        "logistic regression": scaled(LogisticRegression(max_iter=2000)),
        "SVM (RBF)": scaled(SVC(C=3.0)),
        "gradient boosting": HistGradientBoostingClassifier(random_state=seed),
    }


def cv_eval(model, X, y, folds):
    """Mean/std macro-F1 and accuracy over folds, plus out-of-fold predictions."""
    f1s, accs = [], []
    pred = np.empty(len(y), dtype=object)

    for tr, te in folds:
        # fresh copy trained on this fold's training seeds
        m = clone(model).fit(X.iloc[tr], y[tr])
        p = m.predict(X.iloc[te])

        # every seed is predicted exactly once, by a model that never saw it
        pred[te] = p
        f1s.append(f1_score(y[te], p, average="macro"))
        accs.append(accuracy_score(y[te], p))

    return np.mean(f1s), np.std(f1s), np.mean(accs), pred


def neighbor_vote(seeds: pd.DataFrame, labels: pd.Series, cites: pd.DataFrame, folds, classes):
    """Predict each held-out seed as the most common field among its citation neighbors.

    Labels of the held-out fold are hidden; every other paper's OpenAlex field is known.
    Neighbors outside the class set count as nothing; with no usable neighbor we fall
    back to the training majority class.
    """
    # undirected adjacency lists: a neighbor is any paper that cites or is cited by the seed
    nbrs: dict[str, list[str]] = {}

    for a, b in cites[["source", "target"]].itertuples(index=False, name=None):
        nbrs.setdefault(a, []).append(b)
        nbrs.setdefault(b, []).append(a)

    ids = seeds["id"].to_numpy()
    y = seeds["field"].to_numpy()
    cls = set(classes)
    f1s, accs = [], []
    no_info = 0

    for tr, te in folds:
        # test seeds may not vote for each other
        hidden = set(ids[te])
        fallback = Counter(y[tr]).most_common(1)[0][0]
        p = []

        for n in ids[te]:
            # count the known fields of the visible neighbors
            votes = Counter(
                labels.get(m) for m in nbrs.get(n, []) if m not in hidden and labels.get(m) in cls
            )

            if votes:
                p.append(votes.most_common(1)[0][0])
            else:
                p.append(fallback)
                no_info += 1

        f1s.append(f1_score(y[te], p, average="macro"))
        accs.append(accuracy_score(y[te], p))

    return np.mean(f1s), np.std(f1s), np.mean(accs), no_info / len(ids)


def fig_confusion(y, pred, classes, title, path):
    """Heatmap of the confusion matrix; each row (true field) sums to 100%."""
    cm = confusion_matrix(y, pred, labels=classes, normalize="true")
    names = [shorten(c) for c in classes]
    fig, ax = plt.subplots(figsize=(COL, 2.7), layout="constrained")
    im = ax.imshow(cm, cmap=BLUES, vmin=0, vmax=1)

    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, f"{cm[i, j]:.0%}", ha="center", va="center", fontsize=SMALL,
                    color="white" if cm[i, j] > 0.5 else INK)

    ax.set_xticks(range(len(classes)), names, rotation=30, ha="right")
    ax.set_yticks(range(len(classes)), names)
    ax.grid(False)
    ax.set_xlabel("Predicted field")
    ax.set_ylabel("True field")
    ax.set_title(title)
    heatmap_axes(fig, ax, im)
    save(fig, path)


def fig_importance(imp: pd.DataFrame, path):
    """Horizontal bar chart of permutation importances, colored by feature group."""
    group_of = {f: g for g, cols in FEATURE_GROUPS.items() for f in cols}
    groups = list(FEATURE_GROUPS)
    colors = dict(zip(groups, SERIES))
    imp = imp.sort_values("mean")
    fig, ax = plt.subplots(figsize=(COL, 0.13 * len(imp) + 1.0), layout="constrained")
    y = np.arange(len(imp))
    ax.barh(y, imp["mean"], xerr=imp["std"], height=0.62,
            color=[colors[group_of[f]] for f in imp.index], error_kw={"ecolor": AXIS, "lw": 0.8})
    ax.set_yticks(y, imp.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled")
    ax.set_title("Permutation importance (gradient boosting)")
    legend_below(fig, [Patch(color=colors[g]) for g in groups], [g.replace("_", " ") for g in groups], ncol=5)
    save(fig, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--figures", type=Path, default=Path("report/figures"))
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.data / "features.parquet")
    cites = pd.read_parquet(args.data / "citation_edges.parquet")
    labels = df.set_index("id")["field"]

    # evaluate on seeds only: they are a random sample of their field, cited works are not
    seeds = df[df["is_seed"]].reset_index(drop=True)

    # drop feature columns that are entirely missing (e.g. institutions in an old download)
    groups = {g: [c for c in cols if seeds[c].notna().any()] for g, cols in FEATURE_GROUPS.items()}
    features = [c for cols in groups.values() for c in cols]
    X, y = seeds[features], seeds["field"].to_numpy()
    classes = sorted(set(y))

    # stratified folds keep 1/6 of each fold in every field; gnn.py and structure.py
    # rebuild this exact split from the same seed
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(X, y))
    print(f"{len(seeds):,} seed papers, {len(classes)} fields, {len(features)} features, {args.folds}-fold CV\n")

    # 1. models on all features
    rows, preds = [], {}

    for name, model in make_models(args.seed).items():
        f1, sd, acc, preds[name] = cv_eval(model, X, y, folds)
        rows.append({"method": name, "uses_neighbor_labels": False, "macro_f1": f1, "f1_std": sd, "accuracy": acc})

    # homophily baseline: the only method here that sees other papers' field labels
    f1, sd, acc, no_info = neighbor_vote(seeds, labels, cites, folds, classes)
    rows.append({"method": "neighbor-label vote", "uses_neighbor_labels": True, "macro_f1": f1, "f1_std": sd, "accuracy": acc})
    res = pd.DataFrame(rows).set_index("method")
    res.to_csv(args.data / "results_models.csv")
    print(res.to_string(float_format="{:.3f}".format))
    print(f"(neighbor vote: {no_info:.0%} of seeds had no labeled neighbor and got the majority class)\n")

    gb = make_models(args.seed)["gradient boosting"]
    fig_confusion(y, preds["gradient boosting"], classes,
                  "Gradient boosting: true vs. predicted field", args.figures / "confusion_matrix.pdf")

    # 2. feature-group ablation: retrain with one group alone, and with one group left out
    rows = [{"features": "all", "macro_f1": res.loc["gradient boosting", "macro_f1"],
             "f1_std": res.loc["gradient boosting", "f1_std"]}]

    for g, cols in groups.items():
        if not cols:
            continue

        f1, sd, _, _ = cv_eval(gb, X[cols], y, folds)
        rows.append({"features": f"only {g}", "macro_f1": f1, "f1_std": sd})
        rest = [c for c in features if c not in cols]
        f1, sd, _, _ = cv_eval(gb, X[rest], y, folds)
        rows.append({"features": f"all minus {g}", "macro_f1": f1, "f1_std": sd})

    abl = pd.DataFrame(rows).set_index("features")
    abl.to_csv(args.data / "results_ablation.csv")
    print("gradient boosting, feature-group ablation:")
    print(abl.to_string(float_format="{:.3f}".format), "\n")

    # 3. permutation importance on held-out folds: shuffle one feature among the test seeds
    # (breaking its link to the label) and measure how much macro-F1 drops
    imps = []

    for tr, te in folds:
        m = clone(gb).fit(X.iloc[tr], y[tr])
        r = permutation_importance(m, X.iloc[te], y[te], scoring="f1_macro", n_repeats=5,
                                   random_state=args.seed)
        imps.append(r.importances_mean)

    imps = np.array(imps)
    imp = pd.DataFrame({"mean": imps.mean(0), "std": imps.std(0)}, index=features)
    imp.sort_values("mean", ascending=False).to_csv(args.data / "results_importance.csv")
    fig_importance(imp, args.figures / "feature_importance.pdf")
    print("permutation importance (drop in macro-F1):")
    print(imp.sort_values("mean", ascending=False).to_string(float_format="{:.3f}".format))
    print(f"\nresults in {args.data}/results_*.csv, figures in {args.figures}/")


if __name__ == "__main__":
    main()
