"""
Course-style structural analysis of the citation graph (Math 168 lecture measures).

Everything here follows a definition from the Math 168 lecture notes, cited inline:

  1. components / small world   giant weakly connected component and mean shortest-path
                                length vs. ln(n)                              (Lec 11 Sec. 2)
  2. degree tails               power-law exponent of the in-degree tail by the
                                approximate discrete MLE                      (Lec 12 Sec. 2)
  3. modularity of the fields   Q of the partition "group = OpenAlex field",
                                with the configuration-model null k_i k_j/2m  (Lec 11 Def. 1.6)
  4. community detection        modularity maximization *without* labels: a greedy
                                (Louvain) heuristic and the spectral bisection from the
                                leading eigenvector of the modularity matrix B (Lec 20)
  5. communities vs. fields     do detected communities recover the fields, and do they
                                explain the "position" features (HITS hub score)?
                                Evaluated on the same folds as classify.py.
  6. is the hub score special?  the hub score is the first singular vector of the
                                citation matrix and concentrates on the densest field.
                                (a) use the top k singular vectors as features instead;
                                (b) remove the densest field and recompute the hub score
                                                                 (Lec 7 Sec. 1.2, Lec 21 Sec. 3)

Writes:
  data/results_structure.json, data/results_community.csv, data/results_spectral.csv
  <figures>/community_fields.pdf

Settings come from the [structure] table of a config file (see config.py).

Usage:
  uv run python final/structure.py                      # configs/report.json
  uv run python final/structure.py configs/other.json
"""

from __future__ import annotations

import json
from collections import Counter

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, svds
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, adjusted_mutual_info_score, f1_score
from sklearn.model_selection import StratifiedKFold

from classify import cv_eval
from config import load
from features import FEATURE_GROUPS, build_graph
from visualize import BLUES, COL, INK, SMALL, heatmap_axes, plt, save, shorten


# ---- 1. components and small-world effect (Lec 11 Sec. 2.1-2.2) --------------
def small_world(U: nx.Graph, n_sources: int, seed: int) -> dict:
    """
    Giant-component share and mean distance l, estimated by BFS from random sources.
    """
    giant = U.subgraph(max(nx.connected_components(U), key=len))
    rng = np.random.default_rng(seed)
    sources = rng.choice(np.array(giant.nodes), size=min(n_sources, len(giant)), replace=False)
    total, pairs, longest = 0, 0, 0

    for s in sources:
        # one BFS gives the distances d_sj from s to every other node j of the component
        d = nx.single_source_shortest_path_length(giant, s)
        total += sum(d.values())
        pairs += len(d) - 1
        longest = max(longest, max(d.values()))

    return {
        "giant_fraction": len(giant) / len(U),
        "mean_distance": total / pairs,
        "ln_n": float(np.log(len(giant))),
        # max distance seen from the sampled sources
        "diameter_lower_bound": longest,
    }


# ---- 2. power-law tail of the degree distribution (Lec 12 Sec. 2) ------------
def powerlaw_alpha(k: np.ndarray, k_min: int) -> tuple[float, float, int]:
    """
    Approximate discrete MLE  alpha = 1 + N [sum_i ln(k_i / (k_min - 1/2))]^-1.

    Sum over the N nodes with k_i >= k_min; the lecture's rule of thumb is k_min >= 6.
    Returns (alpha, standard error (alpha - 1)/sqrt(N), N).
    """
    tail = k[k >= k_min]
    alpha = 1 + len(tail) / np.log(tail / (k_min - 0.5)).sum()

    return float(alpha), float((alpha - 1) / np.sqrt(len(tail))), len(tail)


# ---- 3. modularity of a given partition (Lec 11 Def. 1.6) --------------------
def modularity(A: sp.csr_matrix, g: np.ndarray) -> tuple[float, float]:
    """
    Q = (1/2m) sum_ij (A_ij - k_i k_j / 2m) delta(g_i, g_j), and its maximum Q_max.

    Computed per group c as  Q = sum_c [e_cc - a_c^2], where e_cc is the fraction of
    edge ends inside c and a_c the fraction of edge ends attached to c. Q_max is the
    value for a perfectly assortative network with the same a_c (every e_cc = a_c).
    """
    k = np.asarray(A.sum(1)).ravel()
    two_m = k.sum()
    codes = pd.factorize(g)[0]

    # n x groups indicator
    G = sp.csr_matrix((np.ones(len(codes)), (np.arange(len(codes)), codes)))
    e_cc = (G.T @ A @ G).diagonal() / two_m
    a_c = (G.T @ k) / two_m

    return float((e_cc - a_c**2).sum()), float(1 - (a_c**2).sum())


# ---- 4. community detection by modularity maximization (Lec 20) --------------
def spectral_bisection(A: sp.csr_matrix, seed: int = 0) -> np.ndarray:
    """
    Two-way split from the leading eigenvector of B = A - k k^T / 2m (Lec 20 Sec. 1.2).

    B is dense, so we never form it: as in the lecture's aside, the product
    Bx = Ax - (k^T x / 2m) k costs O(n + m) and is all the Lanczos solver needs.
    Returns s in {-1, +1}^n with s_i = sign(u_i).
    """
    k = np.asarray(A.sum(1)).ravel()
    two_m = k.sum()
    B = LinearOperator(A.shape, matvec=lambda x: A @ x - k * (k @ x) / two_m, dtype=float)

    # largest algebraic eigenvalue; the start vector must not be constant because B1 = 0
    v0 = np.random.default_rng(seed).standard_normal(A.shape[0])
    _, u = eigsh(B, k=1, which="LA", v0=v0)

    return np.where(u[:, 0] >= 0, 1, -1)


def louvain(U: nx.Graph, seed: int) -> pd.Series:
    """
    Greedy modularity maximization (Louvain): the multi-group version of the
    hill-climbing heuristic of Lec 20 Sec. 1.1. Returns community id per node,
    numbered from 0 in order of decreasing size.
    """
    comms = sorted(nx.community.louvain_communities(U, seed=seed), key=len, reverse=True)

    return pd.Series({n: i for i, c in enumerate(comms) for n in c}, name="community")


# ---- 5. communities vs. fields ----------------------------------------------
def community_vote(seeds, labels, comm, folds, classes):
    """
    Predict a held-out seed as the majority field of its detected community.

    The analogue of classify.neighbor_vote with "same community" in place of "adjacent":
    labels of the held-out fold are hidden, all other papers' fields are known.
    """
    ids, y = seeds["id"].to_numpy(), seeds["field"].to_numpy()
    known = labels[labels.isin(classes)]
    f1s, accs = [], []

    for tr, te in folds:
        # hide the test fold's own labels
        visible = known.drop(ids[te])
        majority = visible.groupby(comm.reindex(visible.index).to_numpy()).agg(lambda s: s.mode().iat[0])
        fallback = Counter(y[tr]).most_common(1)[0][0]
        p = comm.reindex(ids[te]).map(majority).fillna(fallback).to_numpy()
        f1s.append(f1_score(y[te], p, average="macro"))
        accs.append(accuracy_score(y[te], p))

    return np.mean(f1s), np.std(f1s), np.mean(accs)


def eta_squared(x: np.ndarray, groups: np.ndarray) -> float:
    """
    Share of the variance of x explained by group membership (between-group / total).
    """
    df = pd.DataFrame({"x": x, "g": groups})
    means = df.groupby("g")["x"].transform("mean")

    return float(((means - df["x"].mean()) ** 2).sum() / ((df["x"] - df["x"].mean()) ** 2).sum())


def fig_community_fields(comm, labels, classes, path, top=10):
    """
    Heatmap: field composition (columns) of the largest detected communities (rows).
    """
    lab = labels.where(labels.isin(classes), "Other")
    tab = pd.crosstab(comm.reindex(lab.index), lab).reindex(columns=[*classes, "Other"], fill_value=0)
    tab = tab.loc[tab.sum(axis=1).sort_values(ascending=False).index[:top]]
    share = tab.div(tab.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(COL, 0.19 * top + 1.0), layout="constrained")
    im = ax.imshow(share.values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")

    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=SMALL, color="white" if v > 0.5 else INK)

    ax.set_xticks(range(share.shape[1]), [shorten(c) for c in share.columns], rotation=30, ha="right")
    ax.set_yticks(range(top), [f"{i + 1}  (n = {n:,})" for i, n in enumerate(tab.sum(axis=1))])
    ax.set_ylabel("Community (largest first)")
    ax.grid(False)
    ax.set_xlabel("OpenAlex field of the community's papers")
    ax.set_title("Field composition of the largest communities")
    heatmap_axes(fig, ax, im)
    save(fig, path)


# ---- 6. hub score as the first of several spectral coordinates (Lec 7, Lec 21) ----
def hub_vectors(M: sp.csr_matrix, k: int, seed: int = 0) -> np.ndarray:
    """
    Top-k "hub-side" singular vectors of the citation matrix, one column each.

    M[u, v] = 1 if u cites v, so M = A^T in the lecture's convention and the hub vector
    (leading eigenvector of A^T A = M M^T, Lec 7 Sec. 1.2) is the first left singular
    vector of M. Columns are ordered from the largest singular value down.
    """
    U, S, _ = svds(M, k=k, random_state=seed)
    U = U[:, np.argsort(-S)]

    # a singular vector is defined up to sign; fix it so the largest entry is positive
    return U * np.sign(U[np.abs(U).argmax(0), range(k)])


def score_by_field(model, X, y, folds, classes) -> dict:
    """
    Macro-F1 over the folds (as everywhere else) plus the F1 of each field separately,
    computed from the out-of-fold predictions.
    """
    f1, sd, _, pred = cv_eval(model, X, y, folds)
    per = f1_score(y, pred.astype(str), average=None, labels=classes)

    return {"macro_f1": f1, "f1_std": sd, **{shorten(c): v for c, v in zip(classes, per)}}


def main() -> None:
    cfg = load("structure")
    cfg.figures.mkdir(parents=True, exist_ok=True)

    works = pd.read_parquet(cfg.data / "works.parquet")
    cites = pd.read_parquet(cfg.data / "citation_edges.parquet")
    df = pd.read_parquet(cfg.data / "features.parquet")
    labels = df.set_index("id")["field"]

    # same seeds, classes and folds as classify.py / gnn.py, so scores are comparable
    seeds = df[df["is_seed"]].reset_index(drop=True)
    y = seeds["field"].to_numpy()
    classes = sorted(set(y))
    folds = list(StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.seed).split(seeds, y))

    # directed: edge u -> v means u cites v
    G = build_graph(works, cites)
    U = G.to_undirected()
    nodes = list(U.nodes)

    # symmetric adjacency
    A = nx.to_scipy_sparse_array(U, nodelist=nodes, format="csr", dtype=float)
    out: dict = {"n": len(nodes), "m": U.number_of_edges()}

    # 1. components and small world
    out["small_world"] = small_world(U, cfg.bfs_sources, cfg.seed)
    sw = out["small_world"]
    print(f"giant component {sw['giant_fraction']:.1%} of nodes; mean distance {sw['mean_distance']:.2f} "
          f"vs ln(n) = {sw['ln_n']:.2f}; largest distance seen {sw['diameter_lower_bound']}")

    # 2. power-law exponent of the in-degree (citations received within the sample), per field
    in_deg = pd.Series(dict(G.in_degree()))
    out["alpha_in_degree"] = {}
    print(f"\nin-degree tail exponent (MLE, k_min = {cfg.k_min}):")

    for name, ids in [("all papers", labels.index), *((c, labels.index[labels == c]) for c in classes)]:
        a, se, n_tail = powerlaw_alpha(in_deg.reindex(ids).to_numpy(), cfg.k_min)
        out["alpha_in_degree"][name] = {"alpha": a, "se": se, "n_tail": n_tail}
        print(f"  {shorten(name):<18} alpha = {a:.2f} ± {se:.2f}   (N = {n_tail:,})")

    # 3. modularity of the field partition; papers outside the six fields form one "Other" group
    # 3. modularity of the field partition, (a) on the subgraph induced by the six sampled
    # fields and (b) on the whole graph with every other paper in one "Other" group
    six = np.flatnonzero(labels.reindex(nodes).isin(classes).to_numpy())
    Q, Q_max = modularity(A[six][:, six], labels.reindex(nodes).to_numpy()[six])
    out["field_partition"] = {"Q": Q, "Q_max": Q_max, "Q_over_Qmax": Q / Q_max}
    print(f"\nfield partition (six-field subgraph): Q = {Q:.3f}, Q_max = {Q_max:.3f}, Q/Q_max = {Q / Q_max:.3f}")
    field_groups = labels.where(labels.isin(classes), "Other").reindex(nodes).to_numpy()
    Q, Q_max = modularity(A, field_groups)
    out["field_partition_with_other"] = {"Q": Q, "Q_max": Q_max, "Q_over_Qmax": Q / Q_max}
    print(f"field partition (whole graph, + Other): Q = {Q:.3f}, Q_max = {Q_max:.3f}, Q/Q_max = {Q / Q_max:.3f}")

    # 4a. Louvain communities, found without any labels
    comm = louvain(U, cfg.seed)
    Q_louvain, _ = modularity(A, comm.reindex(nodes).to_numpy())
    sizes = comm.value_counts()
    out["isolated_nodes"] = int((np.asarray(A.sum(1)).ravel() == 0).sum())
    in_six = labels.index[labels.isin(classes)]
    ami = adjusted_mutual_info_score(labels[in_six], comm.reindex(in_six))

    # purity: share of papers whose field is the most common field of their community
    purity = (pd.crosstab(comm.reindex(in_six).to_numpy(), labels[in_six].to_numpy()).max(axis=1).sum() / len(in_six))
    out["louvain"] = {"Q": Q_louvain, "n_communities": int(len(sizes)),
                      "n_communities_100plus": int((sizes >= 100).sum()), "AMI_with_field": ami, "purity": purity}
    print(f"Louvain: {len(sizes)} communities ({(sizes >= 100).sum()} with >= 100 papers), Q = {Q_louvain:.3f}, "
          f"AMI with field = {ami:.3f}, purity = {purity:.3f}")
    fig_community_fields(comm, labels, classes, cfg.figures / "community_fields.pdf")

    # 4b. spectral bisection on the giant component: which fields land on each side?
    giant = max(nx.connected_components(U), key=len)
    gi = np.array([i for i, n in enumerate(nodes) if n in giant])
    s = spectral_bisection(A[gi][:, gi])
    side = pd.Series(s, index=np.array(nodes)[gi])
    Q_spec, _ = modularity(A[gi][:, gi], s)
    side_field = labels.reindex(side.index)
    keep = side_field.isin(classes).to_numpy()
    comp = pd.crosstab(side_field[keep].to_numpy(), side[keep].to_numpy(), normalize="index")
    out["spectral_bisection"] = {"Q": Q_spec, "share_on_positive_side": {c: float(comp.loc[c].get(1, 0)) for c in classes}}
    print(f"\nspectral bisection (leading eigenvector of B): Q = {Q_spec:.3f}; share of each field with s_i = +1:")

    for c in classes:
        print(f"  {shorten(c):<18} {comp.loc[c].get(1, 0):.1%}")

    # 5a. how much of each position feature is explained by community membership alone?
    # (communities beyond the 100 largest are lumped into one code, so that tiny
    # communities holding a single seed cannot explain variance trivially)
    seed_comm = np.minimum(comm.reindex(seeds["id"]).to_numpy(), 100)
    hub = np.log10(seeds["hub"].to_numpy() + 1e-30)
    out["eta2_log_hub_by_community"] = eta_squared(hub, seed_comm)
    out["seeds_in_100_largest_communities"] = float((seed_comm < 100).mean())
    out["eta2_log_hub_by_field"] = eta_squared(hub, y)
    print(f"\nvariance of log10(hub score) of seeds explained by community: {out['eta2_log_hub_by_community']:.2f}"
          f", by field: {out['eta2_log_hub_by_field']:.2f}")

    # 5b. classification on the classify.py folds
    rows = []
    f1, sd, acc = community_vote(seeds, labels, comm, folds, classes)
    rows.append({"method": "community-label vote", "uses_labels_of_others": True, "macro_f1": f1, "f1_std": sd, "accuracy": acc})

    # community id (lumped as above) as a label-free categorical feature for gradient boosting
    X = seeds[[c for cols in FEATURE_GROUPS.values() for c in cols]].copy()
    X["community"] = seed_comm
    position = FEATURE_GROUPS["position"]
    feature_sets = {
        "GB: community id only": ["community"],
        "GB: all 15 features": [c for c in X if c != "community"],
        "GB: all 15 + community id": list(X.columns),
        "GB: no position features": [c for c in X if c not in position and c != "community"],
        "GB: community id instead of position": [c for c in X if c not in position],
    }

    for name, cols in feature_sets.items():
        gb = HistGradientBoostingClassifier(random_state=cfg.seed,
                                            categorical_features=["community"] if "community" in cols else None)
        f1, sd, acc, _ = cv_eval(gb, X[cols], y, folds)
        rows.append({"method": name, "uses_labels_of_others": False, "macro_f1": f1, "f1_std": sd, "accuracy": acc})

    res = pd.DataFrame(rows).set_index("method")
    res.to_csv(cfg.data / "results_community.csv")
    print("\n" + res.to_string(float_format="{:.3f}".format))

    # 6. Is the hub score special to one field? It is the first singular vector of the
    # citation matrix and concentrates on the densest block (physics in this sample).
    M = nx.to_scipy_sparse_array(G, nodelist=nodes, format="csr", dtype=float)
    seed_rows = pd.Series(np.arange(len(nodes)), index=nodes).reindex(seeds["id"]).to_numpy()
    gb = HistGradientBoostingClassifier(random_state=cfg.seed)
    features = [c for c in X if c != "community"]
    other = [c for c in features if c not in position]
    spec = {
        "all 15 features": score_by_field(gb, X[features], y, folds, classes),
        "all except hub score": score_by_field(gb, X[[c for c in features if c != "hub"]], y, folds, classes),
        "hub score only": score_by_field(gb, X[["hub"]], y, folds, classes),
    }

    # 6a. more spectral coordinates: the top k singular vectors instead of the first one
    for k in cfg.spectral_k:
        V = pd.DataFrame(hub_vectors(M, k, cfg.seed)[seed_rows], columns=[f"sv{j + 1}" for j in range(k)])
        spec[f"top {k} singular vectors"] = score_by_field(gb, V, y, folds, classes)
        spec[f"non-position features + top {k} singular vectors"] = score_by_field(
            gb, pd.concat([X[other].reset_index(drop=True), V], axis=1), y, folds, classes)

    # 6b. remove the field the hub score concentrates on, recompute it on the remaining
    # graph, and repeat the with/without-hub comparison on the remaining fields
    hub75 = seeds.groupby("field")["hub"].quantile(0.75)
    densest = hub75.idxmax()
    rest = np.flatnonzero((labels.reindex(nodes) != densest).to_numpy())
    hub_rest = pd.Series(hub_vectors(M[rest][:, rest], 1, cfg.seed)[:, 0], index=np.array(nodes)[rest]).abs()
    s2 = seeds[seeds["field"] != densest].reset_index(drop=True)
    y2 = s2["field"].to_numpy()
    classes2 = [c for c in classes if c != densest]
    folds2 = list(StratifiedKFold(cfg.folds, shuffle=True, random_state=cfg.seed).split(s2, y2))
    X2 = s2[features].assign(hub=s2["id"].map(hub_rest).to_numpy())
    hub75_rest = X2.groupby(y2)["hub"].quantile(0.75)
    spec[f"without {shorten(densest)}: all 15 features"] = score_by_field(gb, X2, y2, folds2, classes2)
    spec[f"without {shorten(densest)}: all except hub score"] = score_by_field(
        gb, X2[[c for c in features if c != "hub"]], y2, folds2, classes2)

    spec = pd.DataFrame(spec).T.rename_axis("inputs")
    spec.to_csv(cfg.data / "results_spectral.csv")
    out["hub_75th_percentile_by_field"] = hub75.to_dict()
    out["hub_75th_percentile_without_densest_field"] = {"removed": densest, **hub75_rest.to_dict()}
    print(f"\nhub score concentrates on {shorten(densest)}; with that field removed and the hub score recomputed, "
          f"it concentrates on {shorten(hub75_rest.idxmax())}")
    print(spec.to_string(float_format="{:.3f}".format, na_rep="-"))

    (cfg.data / "results_structure.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {cfg.data}/results_structure.json, {cfg.data}/results_community.csv, {cfg.data}/results_spectral.csv, "
          f"{cfg.figures}/community_fields.pdf")


if __name__ == "__main__":
    main()
