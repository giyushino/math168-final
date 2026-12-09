"""
Summary figure comparing every method on the same 5 folds.

Reads data/results_models.csv (classify.py) and data/results_gnn_<gnn_train_on>.csv
(gnn.py) and writes <figures>/method_comparison.pdf. Settings come from the
[results_figure] table of a config file (see config.py).

Usage:
  uv run python final/results_figure.py                      # configs/report.json
  uv run python final/results_figure.py configs/other.json
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from config import load
from visualize import AXIS, COL, INK, NAVY, OTHER, SKY, SMALL, legend_below, plt, save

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
    cfg = load("results_figure")
    cfg.figures.mkdir(parents=True, exist_ok=True)

    # one table of every method: feature models + neighbor vote, then the GNN variants
    res = pd.concat([
        pd.read_csv(cfg.data / "results_models.csv", index_col="method"),
        pd.read_csv(cfg.data / f"results_gnn_{cfg.gnn_train_on}.csv", index_col="method").drop(columns="train_on"),
    ])
    res = res.sort_values("macro_f1")

    # bar color: pale = chance, navy = features only, sky blue = also uses neighbors' labels
    kind = np.where(res.index == "chance (stratified)", "chance",
                    np.where(res["uses_neighbor_labels"], "labels", "features"))
    color = {"chance": OTHER, "features": NAVY, "labels": SKY}

    fig, ax = plt.subplots(figsize=(COL, 2.5), layout="constrained")
    y = np.arange(len(res))
    ax.barh(y, res["macro_f1"], xerr=res["f1_std"], height=0.62, color=[color[k] for k in kind],
            error_kw={"ecolor": AXIS, "lw": 0.8})

    # print the score at the end of each bar
    for yi, v in zip(y, res["macro_f1"]):
        ax.text(v + 0.02, yi, f"{v:.2f}", va="center", fontsize=SMALL, color=INK)

    ax.set_yticks(y, [NAMES.get(m, m) for m in res.index])
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Macro-F1 (5-fold CV, 6,000 seed papers)")
    ax.set_title("Macro-F1 by method")
    legend_below(fig, [Patch(color=color["features"]), Patch(color=color["labels"])],
                 ["Network features only", "Also sees neighbors' field labels"], ncol=2)
    save(fig, cfg.figures / "method_comparison")
    print(f"wrote {cfg.figures}/method_comparison.pdf")


if __name__ == "__main__":
    main()
