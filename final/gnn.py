"""Graph neural networks for field classification, on the same folds as classify.py.

The GNN sees the whole citation graph (seeds + cited works, edges undirected) and
is evaluated on held-out *seed* papers with the same StratifiedKFold split as
classify.py, so macro-F1 values are directly comparable.

Variants (2-layer GraphSAGE unless noted):
  mlp            the node features from features.py, no graph       (sanity check vs. gradient boosting)
  sage-degree    only log in/out degree as input                     (graph shape, almost no node info)
  sage-features  the node features from features.py
  sage-labels    features + one-hot field of every *non-test* node   (compare with neighbor-label vote)

Supervision (--train-on): "all" = every labeled node except the test fold's seeds
(training seeds plus cited works in the 6 fields); "seeds" = training seeds only. 10% of the training seeds are held out for early
stopping. For sage-labels, each epoch hides the label input of the nodes the loss
is computed on, so a node never sees its own label.

Writes data/results_gnn_<train-on>.csv.

Usage:
  uv run python final/gnn.py
  uv run python final/gnn.py --epochs 300 --variants sage-features sage-labels
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from torch import nn
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import to_undirected

from features import FEATURES

VARIANTS = ["mlp", "sage-degree", "sage-features", "sage-labels"]


class Net(nn.Module):
    """Two-layer network: GraphSAGE layers if `graph`, otherwise plain linear layers (MLP).

    A SAGEConv layer combines a node's own vector with the mean of its neighbors' vectors,
    so two layers let a prediction depend on papers up to two citation hops away.
    """

    def __init__(self, d_in: int, d_hid: int, n_cls: int, graph: bool, dropout: float):
        super().__init__()
        self.graph = graph
        self.dropout = dropout

        if graph:
            self.l1, self.l2 = SAGEConv(d_in, d_hid), SAGEConv(d_hid, n_cls)
        else:
            self.l1, self.l2 = nn.Linear(d_in, d_hid), nn.Linear(d_hid, n_cls)

    def forward(self, x, ei):
        # only graph layers take the edge list `ei`
        args = (ei,) if self.graph else ()
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.l1(x, *args))
        x = F.dropout(x, self.dropout, self.training)

        return self.l2(x, *args)


def standardize(x: np.ndarray, fit_rows: np.ndarray) -> np.ndarray:
    """Median-impute and z-score features using statistics of the training rows only."""
    x = np.nan_to_num(x, nan=np.nanmedian(x[fit_rows], axis=0) if len(fit_rows) else 0.0)
    mu, sd = x[fit_rows].mean(0), x[fit_rows].std(0) + 1e-8

    return (x - mu) / sd


def run_fold(variant, x_base, y_all, label_onehot, ei, train_idx, val_idx, test_idx, n_cls, args, dev):
    """Train one variant on one fold and return predicted classes for the test seeds."""
    torch.manual_seed(args.seed)
    use_labels = variant == "sage-labels"
    d_in = x_base.shape[1] + (label_onehot.shape[1] if use_labels else 0)
    model = Net(d_in, args.hidden, n_cls, graph=variant != "mlp", dropout=args.dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    # label input with validation + test nodes hidden; training labels visible
    lab_in = label_onehot.clone()
    lab_in[val_idx] = 0
    lab_in[test_idx] = 0

    def inputs(hide=None):
        """Node input matrix; for sage-labels, features plus label one-hots (minus `hide`)."""
        if not use_labels:
            return x_base

        lab = lab_in

        if hide is not None:
            lab = lab.clone()
            lab[hide] = 0

        return torch.cat([x_base, lab], 1)

    # full-batch training with early stopping on validation macro-F1
    best, best_state, patience = -1.0, None, 0

    for epoch in range(args.epochs):
        model.train()
        opt.zero_grad()

        # loss only on nodes whose own label input is hidden this epoch
        if use_labels:
            tgt = train_idx[torch.rand(len(train_idx), device=dev) < 0.5]
            out = model(inputs(hide=tgt), ei)
        else:
            tgt = train_idx
            out = model(inputs(), ei)

        F.cross_entropy(out[tgt], y_all[tgt]).backward()
        opt.step()

        # check validation score; keep the best weights seen so far
        if epoch % 5 == 0:
            model.eval()

            with torch.no_grad():
                pv = model(inputs(), ei)[val_idx].argmax(1).cpu()

            v = f1_score(y_all[val_idx].cpu(), pv, average="macro")

            if v > best:
                best, patience = v, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                patience += 1

                if patience >= args.patience:
                    break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        return model(inputs(), ei)[test_idx].argmax(1).cpu().numpy()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=10, help="checks (every 5 epochs) without val improvement")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--train-on", choices=["all", "seeds"], default="all",
                   help="supervise on all labeled non-test nodes, or on training seeds only")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_parquet(args.data / "features.parquet")
    cites = pd.read_parquet(args.data / "citation_edges.parquet")

    # class set and fold split exactly as in classify.py
    seeds = df[df["is_seed"]].reset_index(drop=True)
    classes = sorted(seeds["field"].unique())
    y_seed = seeds["field"].to_numpy()
    folds = list(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(seeds, y_seed))

    # node index for every paper; class index per node (-1 = field outside the six classes)
    idx = pd.Series(np.arange(len(df)), index=df["id"])
    cls_idx = {c: i for i, c in enumerate(classes)}
    y_np = df["field"].map(cls_idx).fillna(-1).astype(int).to_numpy()
    seed_nodes = idx[seeds["id"]].to_numpy()
    other_labeled = np.where((y_np >= 0) & ~df["is_seed"].to_numpy())[0]

    # edge list as node indices, made undirected so information flows both along and
    # against citations
    src = idx.reindex(cites["source"]).to_numpy()
    dst = idx.reindex(cites["target"]).to_numpy()
    ei = to_undirected(torch.tensor(np.stack([src, dst]), dtype=torch.long)).to(dev)

    # one-hot field for label input: 6 classes + "other field"; unknown field -> zeros
    onehot = np.zeros((len(df), len(classes) + 1), dtype=np.float32)
    onehot[y_np >= 0, y_np[y_np >= 0]] = 1
    onehot[(y_np < 0) & df["field"].notna().to_numpy(), -1] = 1
    label_onehot = torch.tensor(onehot, device=dev)

    # input features of each variant, before standardization
    feats = [c for c in FEATURES if df[c].notna().any()]
    raw = {
        "mlp": df[feats].to_numpy(np.float64),
        "sage-degree": df[["log_in_degree", "log_out_degree"]].to_numpy(np.float64),
        "sage-features": df[feats].to_numpy(np.float64),
        "sage-labels": df[feats].to_numpy(np.float64),
    }
    y_all = torch.tensor(np.maximum(y_np, 0), device=dev)

    print(f"graph: {len(df):,} nodes, {ei.shape[1] // 2:,} undirected edges, device={dev}")
    print(f"{len(seeds):,} seeds, {len(other_labeled):,} other labeled nodes, {args.folds}-fold CV\n")

    rng = np.random.default_rng(args.seed)
    rows = []

    for variant in args.variants:
        t0 = time.time()
        f1s, accs = [], []

        for tr, te in folds:
            # split this fold's training seeds 90/10 into train / early-stopping validation
            tr = rng.permutation(tr)
            n_val = len(tr) // 10
            val_nodes, tr_seed_nodes = seed_nodes[tr[:n_val]], seed_nodes[tr[n_val:]]
            test_nodes = seed_nodes[te]
            train_nodes = (np.concatenate([tr_seed_nodes, other_labeled]) if args.train_on == "all"
                           else tr_seed_nodes)
            x = torch.tensor(standardize(raw[variant], train_nodes), dtype=torch.float32, device=dev)
            t = lambda a: torch.tensor(a, dtype=torch.long, device=dev)  # noqa: E731
            pred = run_fold(variant, x, y_all, label_onehot, ei, t(train_nodes), t(val_nodes), t(test_nodes),
                            len(classes), args, dev)
            true = y_np[test_nodes]
            f1s.append(f1_score(true, pred, average="macro"))
            accs.append(accuracy_score(true, pred))

        rows.append({"method": variant, "uses_neighbor_labels": variant == "sage-labels",
                     "macro_f1": np.mean(f1s), "f1_std": np.std(f1s), "accuracy": np.mean(accs)})
        print(f"{variant:<14} macro-F1 {np.mean(f1s):.3f} ± {np.std(f1s):.3f}   acc {np.mean(accs):.3f}"
              f"   ({time.time() - t0:.0f}s)")

    res = pd.DataFrame(rows).set_index("method")
    res.insert(0, "train_on", args.train_on)
    out = args.data / f"results_gnn_{args.train_on}.csv"
    res.to_csv(out)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
