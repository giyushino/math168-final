"""Summary figure comparing every method on the same 5 folds.

Reads data/results_models.csv (classify.py) and data/results_gnn_seeds.csv (gnn.py
--train-on seeds) and writes <figures>/method_comparison.png.

Usage:
  uv run python final/results_figure.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from visualize import INK_2, OTHER, SERIES, plt

# display names for the method keys used in the results CSVs
NAMES = {
    "chance (stratified)": "chance",
    "kNN (k=15)": "kNN (k = 15)",
    "logistic regression": "logistic regression",
    "SVM (RBF)": "SVM (RBF kernel)",
    "gradient boosting": "gradient boosting",
    "mlp": "MLP (no graph)",
    "sage-degree": "GraphSAGE, degree only",
    "sage-features": "GraphSAGE, node features",
    "neighbor-label vote": "neighbor-label vote",
    "sage-labels": "GraphSAGE, features + neighbor labels",
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--figures", type=Path, default=Path("report/figures"))
    args = p.parse_args()

    # one table of every method: feature models + neighbor vote, then the GNN variants
    res = pd.concat([
        pd.read_csv(args.data / "results_models.csv", index_col="method"),
        pd.read_csv(args.data / "results_gnn_seeds.csv", index_col="method").drop(columns="train_on"),
    ])
    res = res.sort_values("macro_f1")

    # bar color: gray = chance, blue = features only, orange = also uses neighbors' labels
    kind = np.where(res.index == "chance (stratified)", "chance",
                    np.where(res["uses_neighbor_labels"], "labels", "features"))
    color = {"chance": OTHER, "features": SERIES[0], "labels": SERIES[1]}

    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(res))
    ax.barh(y, res["macro_f1"], xerr=res["f1_std"], height=0.62, color=[color[k] for k in kind],
            error_kw={"ecolor": INK_2, "lw": 1})

    # print the score at the end of each bar
    for yi, v in zip(y, res["macro_f1"]):
        ax.text(v + 0.015, yi, f"{v:.2f}", va="center", fontsize=8, color=INK_2)

    ax.set_yticks(y, [NAMES.get(m, m) for m in res.index])
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("macro-F1 (5-fold CV, 6,000 seed papers)")
    ax.set_title("Macro-F1 by method")
    ax.legend(handles=[Patch(color=color["features"], label="network features only"),
                       Patch(color=color["labels"], label="also sees neighbors' field labels")],
              loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(args.figures / "method_comparison.png")
    print(f"wrote {args.figures}/method_comparison.png")


if __name__ == "__main__":
    main()
