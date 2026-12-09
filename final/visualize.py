"""
Exploratory figures + per-field network summary for data produced by ingest.py.

Writes to the figures directory (vector PDFs, sized for a PNAS column or page width):
  field_counts.pdf       papers per field (seed vs. cited/hydrated)
  citation_mixing.pdf    share of each field's citations that go to each field
  degree_ccdf.pdf        degree distributions of the citation graph, per field
  global_degree_ccdf.pdf OpenAlex cited_by_count / reference-list length, per field
  node_metrics.pdf       per-paper degree, clustering coefficient, team size, by field
  network_layout.pdf     force-directed drawing of the densest part of the graph
  field_summary.csv      graph-level metrics per field (citation + coauthor graphs)

This module also defines the plot style shared by every figure script.

Settings come from the [visualize] table of a config file (see config.py).

Usage:
  uv run python final/visualize.py                      # configs/report.toml
  uv run python final/visualize.py configs/other.toml
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from config import load as load_config

# ---- style ---------------------------------------------------------------
# Blue-family palette on a white background. Plots with two or three series use the
# blues only. Six fields cannot be told apart in blues alone, so the categorical slots
# add three accents; related fields get related hues (CS / physics / mathematics in
# blues, medicine / biochemistry in warm colors). "Other" is a pale slate.
NAVY = "#0b2e59"
BLUE = "#0a7bf0"
SKY = "#2bb8f5"
CORAL = "#ef5d60"
TEAL = "#17a398"
AMBER = "#f2a900"
SERIES = [BLUE, SKY, CORAL, NAVY, TEAL, AMBER, "#5c6fe0", "#8fa6bf"]
OTHER = "#d3dce6"
SURFACE = "#ffffff"
INK = "#000000"
INK_2 = "#000000"
GRID = "#e3eaf2"
AXIS = "#b8c4d1"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#e6f5fe", "#a9e0fb", "#2bb8f5", "#0a7bf0", "#0046b0", "#0b2e59"]
)

# Figure widths in inches at final printed size (PNAS: one column 8.7 cm, two columns 17.8 cm),
# so the font sizes below are the sizes on the page (PNAS asks for 6-12 pt).
COL = 3.43
WIDE = 7.0

# font size of numbers written inside heatmap cells and next to bars
SMALL = 5.5

# vector output; "pdf" or "svg"
FIG_FORMAT = "pdf"


# Open Sans, the sans face of the report's captions and headings. It ships with TeX Live, so
# register that copy if the system has none; otherwise fall back to another sans font.
for _ttf in Path("/usr/share/texmf-dist/fonts/truetype/ascender/opensans").glob("OpenSans-*.ttf"):
    font_manager.fontManager.addfont(_ttf)
FONT = ["Open Sans", "Noto Sans", "DejaVu Sans"]


plt.rcParams.update(
    {
        "font.family": FONT,
        # math (axis exponents, symbols in labels) in the same face as the text
        "mathtext.fontset": "custom",
        "mathtext.rm": "sans",
        "mathtext.it": "sans:italic",
        "mathtext.bf": "sans:bold",
        "axes.formatter.use_mathtext": True,
        "font.size": 6.5,
        "text.color": INK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.titlesize": 7.5,
        "axes.titleweight": "normal",
        "axes.titlelocation": "left",
        "axes.titlepad": 6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "xtick.minor.size": 0,
        "ytick.major.size": 0,
        "ytick.minor.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 6,
        "lines.linewidth": 1.2,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        # embed fonts as TrueType in PDFs, and as outlines in SVGs
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    }
)


def save(fig, path) -> None:
    """
    Write the figure as a vector file (extension replaced by FIG_FORMAT) and close it.
    """
    fig.savefig(Path(path).with_suffix("." + FIG_FORMAT))
    plt.close(fig)


def legend_below(fig, handles=None, labels=None, ncol=3) -> None:
    """
    Frameless legend centered under the axes, as in the reference style.
    """
    if handles is None:
        handles, labels = fig.axes[0].get_legend_handles_labels()

    fig.legend(handles, labels, loc="outside lower center", ncol=ncol, handlelength=1.6, columnspacing=1.2)


# line styles cycled together with the colors, so curves stay distinguishable in grayscale
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]


def heatmap_axes(fig, ax, im) -> None:
    """
    Shared finish for heatmaps: no spines or tick marks, percent colorbar without outline.
    """
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02, format=lambda x, _: f"{x:.0%}")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)


def shorten(name: str) -> str:
    """
    Short display name for long OpenAlex field names.
    """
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
    """
    Read the ingest.py tables; returns works, both edge lists, the seed fields and their colors.
    """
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
    """
    Directed citation graph G (u -> v: u cites v) and weighted co-authorship graph A.
    """
    G = nx.DiGraph()
    G.add_nodes_from(works["id"])
    G.add_edges_from(cites[["source", "target"]].itertuples(index=False, name=None))
    A = nx.Graph()
    A.add_weighted_edges_from(coauth.itertuples(index=False, name=None))

    return G, A


# ---- figures -------------------------------------------------------------
def fig_field_counts(works, fields, colors, out):
    """
    Stacked bars: number of seed papers and of cited works in each field.
    """
    order = fields + ["Other"]
    seed = works[works["is_seed"]]["label"].value_counts().reindex(order, fill_value=0)
    cited = works[~works["is_seed"]]["label"].value_counts().reindex(order, fill_value=0)

    fig, ax = plt.subplots(figsize=(COL, 2.2), layout="constrained")
    y = np.arange(len(order))[::-1]
    c = [colors[f] for f in order]
    ax.barh(y, seed, color=c, height=0.62, edgecolor=SURFACE, linewidth=1)
    ax.barh(y, cited, left=seed, color=c, alpha=0.4, height=0.62, edgecolor=SURFACE, linewidth=1)

    for yi, s, k in zip(y, seed, cited):
        ax.text(s + k, yi, f"  {s + k:,}", va="center", color=INK, fontsize=SMALL)

    ax.set_yticks(y, order)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Papers")
    ax.set_title("Papers per field (solid = seeds, light = cited works)")
    save(fig, out / "field_counts")


def fig_citation_mixing(works, cites, fields, out):
    """
    Mixing matrix: share of each field's citations (rows) going to each field (columns).

    A strong diagonal is homophily / assortative mixing by field (Lec 11 Def. 1.3).
    """
    lab = works.set_index("id")["label"]

    # field of the citing and of the cited paper for every edge, then count pairs
    e = pd.DataFrame({"src": cites["source"].map(lab), "dst": cites["target"].map(lab)})
    order = fields + ["Other"]
    m = pd.crosstab(e["src"], e["dst"]).reindex(index=fields, columns=order, fill_value=0)
    share = m.div(m.sum(axis=1), axis=0)

    fig, ax = plt.subplots(figsize=(COL, 2.5), layout="constrained")
    im = ax.imshow(share.values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")

    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=SMALL,
                    color="white" if v > 0.5 else INK)

    ax.set_xticks(range(len(order)), order, rotation=30, ha="right")
    ax.set_yticks(range(len(fields)), fields)
    ax.grid(False)
    ax.set_xlabel("Cited paper's field")
    ax.set_ylabel("Citing paper's field")
    ax.set_title("Where each field's citations go")
    heatmap_axes(fig, ax, im)
    save(fig, out / "citation_mixing")


def fig_degree_ccdf(G, works, fields, colors, out):
    """
    In- and out-degree distributions per field as P(k) = fraction of nodes with degree >= k.

    This is the cumulative distribution of Lec 12 Def. 2.3; a power-law tail is a straight
    line on these log-log axes.
    """
    lab = works.set_index("id")["label"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.3), sharey=True, layout="constrained")

    for ax, (name, deg) in zip(axes, [("In-degree k (times cited)", G.in_degree),
                                      ("Out-degree k (references)", G.out_degree)]):
        d = pd.Series(dict(deg))

        for f in fields:
            x = np.sort(d[lab.reindex(d.index) == f].values)

            # zeros cannot be drawn on a log axis
            x = x[x > 0]

            if len(x) == 0:
                continue

            # share of papers with degree >= x[i]
            ccdf = 1 - np.arange(len(x)) / len(x)
            ax.loglog(x, ccdf, color=colors[f], label=f, linestyle=LINESTYLES[fields.index(f) % len(LINESTYLES)])

        ax.set_xlabel(name)
        ax.grid(which="minor", visible=False)

    axes[0].set_ylabel("Share of papers with degree ≥ k")
    axes[0].set_title("Degree distributions by field")
    legend_below(fig)
    save(fig, out / "degree_ccdf")


def fig_global_degree_ccdf(works, fields, colors, out):
    # OpenAlex full-record counts for seed papers: unlike the in-sample degrees
    # above, these do not depend on which papers we happened to sample.
    seeds = works[works["is_seed"]]
    series = [
        ("Times cited k (OpenAlex)", seeds["cited_by_count"].fillna(0)),
        ("References k (list length)", seeds["referenced_works"].map(len)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.3), sharey=True, layout="constrained")

    for ax, (name, vals) in zip(axes, series):
        for f in fields:
            x = np.sort(vals[seeds["label"] == f].values)
            x = x[x > 0]

            if len(x) == 0:
                continue

            ax.loglog(x, 1 - np.arange(len(x)) / len(x), color=colors[f], label=f,
                      linestyle=LINESTYLES[fields.index(f) % len(LINESTYLES)])

        ax.set_xlabel(name)
        ax.grid(which="minor", visible=False)

    axes[0].set_ylabel("Share of papers with degree ≥ k")
    axes[0].set_title("Global degree distributions of seed papers")
    legend_below(fig)
    save(fig, out / "global_degree_ccdf")


def node_table(G, works):
    """
    Per-paper degrees, clustering coefficient and author count, for the box plots.
    """
    U = G.to_undirected()
    df = works.set_index("id")[["label", "is_seed", "author_ids"]].copy()
    df["in_degree"] = pd.Series(dict(G.in_degree()))
    df["out_degree"] = pd.Series(dict(G.out_degree()))
    df["clustering"] = pd.Series(nx.clustering(U))
    df["n_authors"] = df["author_ids"].map(len)

    return df.drop(columns="author_ids")


def fig_node_metrics(nodes, fields, colors, out):
    """
    Box plots of four per-paper features, one box per field.
    """
    # all papers (seeds + the works they cite): seeds are recent, so they are
    # rarely cited by other sampled papers and their in-degree is ~always 0
    seeds = nodes
    panels = [
        ("out_degree", "References to papers in sample", True),
        ("in_degree", "Citations from papers in sample", True),
        ("clustering", "Local clustering coefficient", False),
        ("n_authors", "Authors per paper", True),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(WIDE, 1.9), sharey=True, layout="constrained")
    pos = np.arange(len(fields))[::-1]

    for ax, (col, title, log) in zip(axes, panels):
        data = [seeds.loc[seeds["label"] == f, col].dropna().values for f in fields]

        # plot log10(1 + x) but label the ticks with the original values
        if log:
            data = [np.log10(d + 1) for d in data]

        bp = ax.boxplot(data, positions=pos, orientation="horizontal", widths=0.55, patch_artist=True,
                        showfliers=False, medianprops={"color": SURFACE, "linewidth": 1.2},
                        whiskerprops={"color": AXIS, "linewidth": 0.8}, capprops={"color": AXIS, "linewidth": 0.8})

        for patch, f in zip(bp["boxes"], fields):
            patch.set_facecolor(colors[f])
            patch.set_edgecolor(colors[f])

        if log:
            hi = max((d.max() for d in data if len(d)), default=1)
            vals = [v for v in (0, 1, 3, 10, 30, 100, 300, 1000) if np.log10(v + 1) <= hi + 0.05]
            ax.set_xticks(np.log10(np.array(vals) + 1), [str(v) for v in vals])

        ax.set_title(title)
        ax.grid(axis="y", visible=False)

    axes[0].set_yticks(pos, fields)
    save(fig, out / "node_metrics")


def fig_network_layout(G, works, fields, colors, out, max_nodes, seed):
    """
    Force-directed drawing of the largest component among the highest-degree papers.
    """
    U = G.to_undirected()

    # the full graph is too large to draw: keep the max_nodes best-connected papers
    deg = dict(U.degree())
    top = sorted(deg, key=deg.get, reverse=True)[:max_nodes]
    H = U.subgraph(top)
    H = H.subgraph(max(nx.connected_components(H), key=len)).copy()
    lab = works.set_index("id")["label"]
    pos = nx.spring_layout(H, seed=seed, k=1.5 / np.sqrt(len(H)), iterations=100)

    fig, ax = plt.subplots(figsize=(COL, COL), layout="constrained")

    # tens of thousands of edges: drawn as a bitmap inside the vector file to keep it small
    edges = nx.draw_networkx_edges(H, pos, ax=ax, edge_color=AXIS, width=0.15, alpha=0.5)
    edges.set_rasterized(True)

    # draw Other first so labeled fields sit on top
    for f in ["Other"] + fields:
        nodes = [n for n in H if lab.get(n) == f]
        nx.draw_networkx_nodes(H, pos, nodelist=nodes, ax=ax, node_size=2.5,
                               node_color=colors[f], edgecolors=SURFACE, linewidths=0.1,
                               label=f"{f} ({len(nodes)})")

    ax.set_axis_off()
    ax.set_aspect("auto")
    ax.set_title(f"Citation network: {len(H):,} best-connected papers")
    legend_below(fig, *ax.get_legend_handles_labels(), ncol=3)

    for h in fig.legends[0].legend_handles:
        h.set_sizes([14])

    save(fig, out / "network_layout")


# ---- graph-level summary -------------------------------------------------
def field_summary(G, A, works, nodes, coauth, fields):
    """
    One row of graph-level statistics per field (Table 1 of the report).
    """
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
    cfg = load_config("visualize")
    cfg.figures.mkdir(parents=True, exist_ok=True)

    works, cites, coauth, fields, colors = load(cfg.data)
    G, A = build_graphs(works, cites, coauth)
    print(f"citation graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    print(f"coauthor graph: {A.number_of_nodes():,} authors, {A.number_of_edges():,} edges")

    nodes = node_table(G, works)
    nodes.to_parquet(cfg.data / "node_features.parquet")

    fig_field_counts(works, fields, colors, cfg.figures)
    fig_citation_mixing(works, cites, fields, cfg.figures)
    fig_degree_ccdf(G, works, fields, colors, cfg.figures)
    fig_global_degree_ccdf(works, fields, colors, cfg.figures)
    fig_node_metrics(nodes, fields, colors, cfg.figures)
    fig_network_layout(G, works, fields, colors, cfg.figures, cfg.layout_nodes, cfg.seed)

    summary = field_summary(G, A, works, nodes, coauth, fields)
    summary.to_csv(cfg.figures / "field_summary.csv")

    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print("\n", summary)

    print(f"\nfigures written to {cfg.figures}/, node features to {cfg.data}/node_features.parquet")


if __name__ == "__main__":
    main()
