"""Exploratory figures + per-field network summary for data produced by ingest.py.

Writes to figures/:
  field_counts.png       papers per field (seed vs. cited/hydrated)
  citation_mixing.png    share of each field's citations that go to each field
  degree_ccdf.png        degree distributions of the citation graph, per field
  global_degree_ccdf.png OpenAlex cited_by_count / reference-list length, per field
  node_metrics.png       per-paper degree, clustering coefficient, team size, by field
  network_layout.png     force-directed drawing of the densest part of the graph
  field_summary.csv      graph-level metrics per field (citation + coauthor graphs)

Usage:
  uv run python final/visualize.py                 # reads data/, writes figures/
  uv run python final/visualize.py --data data --out figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

# ---- style ---------------------------------------------------------------
# Categorical slots in fixed order (validated for CVD separation); "Other" is gray.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
OTHER = "#b4b2a9"
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": "#d6d5ce",
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#ebeae4",
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "font.size": 9,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "figure.dpi": 150,
    }
)


def shorten(name: str) -> str:
    """Short display name for long OpenAlex field names."""
    return {
        "Biochemistry, Genetics and Molecular Biology": "Biochem/Genetics",
        "Business, Management and Accounting": "Business",
        "Economics, Econometrics and Finance": "Economics",
        "Pharmacology, Toxicology and Pharmaceutics": "Pharmacology",
        "Agricultural and Biological Sciences": "Agri/Bio Sciences",
        "Physics and Astronomy": "Physics",
    }.get(name, name)


# ---- loading -------------------------------------------------------------
def load(data: Path):
    """Read the ingest.py tables; returns works, both edge lists, the seed fields and their colors."""
    works = pd.read_parquet(data / "works.parquet")
    cites = pd.read_parquet(data / "citation_edges.parquet")
    coauth = pd.read_parquet(data / "coauthor_edges.parquet")

    works["field"] = works["field"].fillna("Unknown").map(shorten)

    # The fields that seeds were sampled from are the classification labels;
    # everything else that got pulled in through references is "Other".
    seed_fields = works.loc[works["is_seed"], "field"].value_counts().index.tolist()

    if len(seed_fields) > len(SERIES):
        raise SystemExit(f"{len(seed_fields)} fields > {len(SERIES)} colors; plot a subset")

    works["label"] = works["field"].where(works["field"].isin(seed_fields), "Other")
    colors = dict(zip(seed_fields, SERIES)) | {"Other": OTHER}

    return works, cites, coauth, seed_fields, colors


def build_graphs(works, cites, coauth):
    """Directed citation graph G (u -> v: u cites v) and weighted co-authorship graph A."""
    G = nx.DiGraph()
    G.add_nodes_from(works["id"])
    G.add_edges_from(cites[["source", "target"]].itertuples(index=False, name=None))
    A = nx.Graph()
    A.add_weighted_edges_from(coauth.itertuples(index=False, name=None))

    return G, A


# ---- figures -------------------------------------------------------------
def fig_field_counts(works, fields, colors, out):
    """Stacked bars: number of seed papers and of cited works in each field."""
    order = fields + ["Other"]
    seed = works[works["is_seed"]]["label"].value_counts().reindex(order, fill_value=0)
    cited = works[~works["is_seed"]]["label"].value_counts().reindex(order, fill_value=0)

    fig, ax = plt.subplots(figsize=(7, 3.6))
    y = np.arange(len(order))[::-1]
    c = [colors[f] for f in order]
    ax.barh(y, seed, color=c, height=0.62, edgecolor=SURFACE, linewidth=2)
    ax.barh(y, cited, left=seed, color=c, alpha=0.4, height=0.62, edgecolor=SURFACE, linewidth=2)

    for yi, s, k in zip(y, seed, cited):
        ax.text(s + k, yi, f"  {s + k:,}", va="center", color=INK_2, fontsize=8)

    ax.set_yticks(y, order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("papers")
    ax.set_title("Papers per field (solid = seeds, light = cited works)")
    fig.tight_layout()
    fig.savefig(out / "field_counts.png")
    plt.close(fig)


def fig_citation_mixing(works, cites, fields, out):
    """Mixing matrix: share of each field's citations (rows) going to each field (columns).

    A strong diagonal is homophily / assortative mixing by field (Lec 11 Def. 1.3).
    """
    lab = works.set_index("id")["label"]

    # field of the citing and of the cited paper for every edge, then count pairs
    e = pd.DataFrame({"src": cites["source"].map(lab), "dst": cites["target"].map(lab)})
    order = fields + ["Other"]
    m = pd.crosstab(e["src"], e["dst"]).reindex(index=fields, columns=order, fill_value=0)
    share = m.div(m.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    im = ax.imshow(share.values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")

    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.5 else INK)

    ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax.set_yticks(range(len(fields)), fields)
    ax.grid(False)
    ax.set_xlabel("cited paper's field")
    ax.set_ylabel("citing paper's field")
    ax.set_title("Where each field's citations go (row-normalized)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, format=lambda x, _: f"{x:.0%}")
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "citation_mixing.png")
    plt.close(fig)


def fig_degree_ccdf(G, works, fields, colors, out):
    """In- and out-degree distributions per field as P(k) = fraction of nodes with degree >= k.

    This is the cumulative distribution of Lec 12 Def. 2.3; a power-law tail is a straight
    line on these log-log axes.
    """
    lab = works.set_index("id")["label"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)

    for ax, (name, deg) in zip(axes, [("in-degree (times cited in sample)", G.in_degree),
                                      ("out-degree (references in sample)", G.out_degree)]):
        d = pd.Series(dict(deg))

        for f in fields:
            x = np.sort(d[lab.reindex(d.index) == f].values)

            # zeros cannot be drawn on a log axis
            x = x[x > 0]

            if len(x) == 0:
                continue

            # share of papers with degree >= x[i]
            ccdf = 1 - np.arange(len(x)) / len(x)
            ax.loglog(x, ccdf, color=colors[f], label=f, linewidth=1.6)

        ax.set_xlabel(name)
        ax.grid(which="minor", visible=False)

    axes[0].set_ylabel("P(degree ≥ k)")
    axes[0].set_title("Citation-graph degree distributions (CCDF)")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "degree_ccdf.png")
    plt.close(fig)


def fig_global_degree_ccdf(works, fields, colors, out):
    # OpenAlex full-record counts for seed papers: unlike the in-sample degrees
    # above, these do not depend on which papers we happened to sample.
    seeds = works[works["is_seed"]]
    series = [
        ("times cited (OpenAlex cited_by_count)", seeds["cited_by_count"].fillna(0)),
        ("references (length of reference list)", seeds["referenced_works"].map(len)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)

    for ax, (name, vals) in zip(axes, series):
        for f in fields:
            x = np.sort(vals[seeds["label"] == f].values)
            x = x[x > 0]

            if len(x) == 0:
                continue

            ax.loglog(x, 1 - np.arange(len(x)) / len(x), color=colors[f], label=f, linewidth=1.6)

        ax.set_xlabel(name)
        ax.grid(which="minor", visible=False)

    axes[0].set_ylabel("P(degree ≥ k)")
    axes[0].set_title("Global degree distributions of seed papers (CCDF)")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "global_degree_ccdf.png")
    plt.close(fig)


def node_table(G, works):
    """Per-paper degrees, clustering coefficient and author count, for the box plots."""
    U = G.to_undirected()
    df = works.set_index("id")[["label", "is_seed", "author_ids"]].copy()
    df["in_degree"] = pd.Series(dict(G.in_degree()))
    df["out_degree"] = pd.Series(dict(G.out_degree()))
    df["clustering"] = pd.Series(nx.clustering(U))
    df["n_authors"] = df["author_ids"].map(len)

    return df.drop(columns="author_ids")


def fig_node_metrics(nodes, fields, colors, out):
    """Box plots of four per-paper features, one box per field."""
    # all papers (seeds + the works they cite): seeds are recent, so they are
    # rarely cited by other sampled papers and their in-degree is ~always 0
    seeds = nodes
    panels = [
        ("out_degree", "references to other papers in sample", True),
        ("in_degree", "citations from papers in sample", True),
        ("clustering", "local clustering coefficient", False),
        ("n_authors", "authors per paper", True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    pos = np.arange(len(fields))[::-1]

    for ax, (col, title, log) in zip(axes, panels):
        data = [seeds.loc[seeds["label"] == f, col].dropna().values for f in fields]

        # plot log10(1 + x) but label the ticks with the original values
        if log:
            data = [np.log10(d + 1) for d in data]

        bp = ax.boxplot(data, positions=pos, orientation="horizontal", widths=0.55, patch_artist=True,
                        showfliers=False, medianprops={"color": INK, "linewidth": 1.5},
                        whiskerprops={"color": INK_2}, capprops={"color": INK_2})

        for patch, f in zip(bp["boxes"], fields):
            patch.set_facecolor(colors[f])
            patch.set_edgecolor(SURFACE)

        if log:
            hi = max((d.max() for d in data if len(d)), default=1)
            vals = [v for v in (0, 1, 3, 10, 30, 100, 300, 1000) if np.log10(v + 1) <= hi + 0.05]
            ax.set_xticks(np.log10(np.array(vals) + 1), [str(v) for v in vals])

        ax.set_title(title, fontsize=9, fontweight="normal", color=INK_2)
        ax.grid(axis="y", visible=False)

    axes[0].set_yticks(pos, fields)
    fig.suptitle("Per-paper network features, by field (log scale except clustering)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "node_metrics.png")
    plt.close(fig)


def fig_network_layout(G, works, fields, colors, out, max_nodes, seed):
    """Force-directed drawing of the largest component among the highest-degree papers."""
    U = G.to_undirected()

    # the full graph is too large to draw: keep the max_nodes best-connected papers
    deg = dict(U.degree())
    top = sorted(deg, key=deg.get, reverse=True)[:max_nodes]
    H = U.subgraph(top)
    H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
    lab = works.set_index("id")["label"]
    pos = nx.spring_layout(H, seed=seed, k=1.5 / np.sqrt(len(H)), iterations=100)

    fig, ax = plt.subplots(figsize=(8, 8))
    nx.draw_networkx_edges(H, pos, ax=ax, edge_color="#c9c8c0", width=0.25, alpha=0.5)

    # draw Other first so labeled fields sit on top
    for f in ["Other"] + fields:
        nodes = [n for n in H if lab.get(n) == f]
        nx.draw_networkx_nodes(H, pos, nodelist=nodes, ax=ax, node_size=10,
                               node_color=colors[f], edgecolors=SURFACE, linewidths=0.3,
                               label=f"{f} ({len(nodes)})")

    ax.set_axis_off()
    ax.legend(loc="lower left", fontsize=8, markerscale=2)
    ax.set_title(f"Citation network: {len(H):,} best-connected papers, colored by field")
    fig.tight_layout()
    fig.savefig(out / "network_layout.png")
    plt.close(fig)


# ---- graph-level summary -------------------------------------------------
def field_summary(G, A, works, nodes, coauth, fields):
    """One row of graph-level statistics per field (Table 1 of the report)."""
    lab = works.set_index("id")["label"]
    edges = list(G.edges())
    src = lab.reindex([u for u, _ in edges]).values
    dst = lab.reindex([v for _, v in edges]).values

    # an author's field = the most common label among their papers in the sample
    author_field = (
        works[["label", "author_ids"]].explode("author_ids").dropna()
        .groupby("author_ids")["label"].agg(lambda s: s.mode().iat[0])
    )

    rows = []

    for f in fields:
        # undirected citation subgraph induced by this field's papers
        members = [n for n in G if lab.get(n) == f]
        sub = G.subgraph(members).to_undirected()
        out_edges = (src == f).sum()

        # co-authorship subgraph induced by this field's authors
        authors = [a for a in author_field.index[author_field == f] if a in A]
        asub = A.subgraph(authors)
        seeds = nodes[(nodes["label"] == f) & nodes["is_seed"]]
        rows.append({
            "field": f,
            "papers": len(members),
            "seed_papers": len(seeds),
            "mean_authors_per_paper": seeds["n_authors"].mean(),
            "frac_citations_within_field": ((src == f) & (dst == f)).sum() / max(out_edges, 1),
            "cit_avg_degree": 2 * sub.number_of_edges() / max(len(sub), 1),
            "cit_avg_clustering": nx.average_clustering(sub) if len(sub) else np.nan,
            "cit_transitivity": nx.transitivity(sub) if len(sub) else np.nan,
            "authors": len(authors),
            "coauth_avg_degree": 2 * asub.number_of_edges() / max(len(asub), 1),
            "coauth_avg_clustering": nx.average_clustering(asub) if len(asub) else np.nan,
            "coauth_components": nx.number_connected_components(asub) if len(asub) else 0,
        })

    return pd.DataFrame(rows).set_index("field")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--layout-nodes", type=int, default=3000, help="max nodes in network drawing")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    works, cites, coauth, fields, colors = load(args.data)
    G, A = build_graphs(works, cites, coauth)
    print(f"citation graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    print(f"coauthor graph: {A.number_of_nodes():,} authors, {A.number_of_edges():,} edges")

    nodes = node_table(G, works)
    nodes.to_parquet(args.data / "node_features.parquet")

    fig_field_counts(works, fields, colors, args.out)
    fig_citation_mixing(works, cites, fields, args.out)
    fig_degree_ccdf(G, works, fields, colors, args.out)
    fig_global_degree_ccdf(works, fields, colors, args.out)
    fig_node_metrics(nodes, fields, colors, args.out)
    fig_network_layout(G, works, fields, colors, args.out, args.layout_nodes, args.seed)

    summary = field_summary(G, A, works, nodes, coauth, fields)
    summary.to_csv(args.out / "field_summary.csv")

    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print("\n", summary)

    print(f"\nfigures written to {args.out}/, node features to {args.data}/node_features.parquet")


if __name__ == "__main__":
    main()
