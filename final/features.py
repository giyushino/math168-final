"""Per-paper feature table for field classification, built on the combined citation graph.

Reads data/works.parquet + data/citation_edges.parquet (from ingest.py) and writes
data/features.parquet: one row per paper with a `field` label, an `is_seed` flag,
and the numeric columns listed in FEATURE_GROUPS.

No feature uses any neighbor's field label, so a classifier trained on these
measures "does structure identify a field", not citation homophily. Methods that
do use neighbor labels (label propagation, GNNs) should be compared separately.

Notes on the sample:
  - "sample" features (in/out degree, PageRank, clustering, ...) are computed on
    the seeds + the works they cite, so they depend on how the graph was sampled.
  - "global" features come straight from OpenAlex and do not depend on sampling.
  - Seeds and hydrated (cited) works have very different degree profiles;
    train/evaluate on seeds only, or at least stratify by `is_seed`.

Usage:
  uv run python final/features.py
  uv run python final/features.py --data data --betweenness-k 1000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

FEATURE_GROUPS = {
    # OpenAlex full-record counts: independent of our sampling
    "global": ["log_cited_by", "log_citations_per_year", "log_n_references"],
    # degree within the sampled graph
    "sample_degree": ["log_in_degree", "log_out_degree", "frac_refs_in_sample", "log_avg_neighbor_degree"],
    # local neighborhood shape within the sampled graph
    "local": ["clustering", "core_number"],
    # position in the whole sampled graph. HITS in particular concentrates on the densest
    # region (physics here), so its magnitude largely encodes "how close to that cluster",
    # i.e. community membership: closer to homophily than to a local property.
    "position": ["pagerank", "hub", "authority", "betweenness"],
    # not network properties of the citation graph, but cheap and informative
    "team": ["log_n_authors", "log_n_institutions"],
}
FEATURES = [c for cols in FEATURE_GROUPS.values() for c in cols]


def build_graph(works: pd.DataFrame, cites: pd.DataFrame) -> nx.DiGraph:
    """Directed citation graph: an edge u -> v means paper u cites paper v.

    In the Math 168 convention (Lec 6, Comment 1.9) this is the entry A_vu = 1, i.e.
    A_ij = 1 when j cites i, so in-degree = row sum = citations received.
    """
    G = nx.DiGraph()
    G.add_nodes_from(works["id"])
    G.add_edges_from(cites[["source", "target"]].itertuples(index=False, name=None))
    G.remove_edges_from(nx.selfloop_edges(G))

    return G


def graph_features(G: nx.DiGraph, betweenness_k: int, seed: int) -> pd.DataFrame:
    """Per-node network measures; each one is defined in the lecture cited next to it."""
    # clustering, k-core and betweenness ignore edge direction
    U = G.to_undirected()
    t = time.time()

    # print how long each measure took
    def step(name):
        nonlocal t
        print(f"  {name:<22} {time.time() - t:5.1f}s")
        t = time.time()

    f = pd.DataFrame(index=pd.Index(list(G.nodes), name="id"))

    # degree centrality (Lec 6 Sec. 1.1): in-degree = times cited, out-degree = references
    f["in_degree"] = pd.Series(dict(G.in_degree()))
    f["out_degree"] = pd.Series(dict(G.out_degree()))
    f["avg_neighbor_degree"] = pd.Series(nx.average_neighbor_degree(U))
    step("degrees")

    # PageRank (Lec 7 Sec. 1.1): centrality flows from citing to cited papers, divided by
    # the citing paper's out-degree; alpha = 0.85 is the usual damping factor
    f["pagerank"] = pd.Series(nx.pagerank(G, alpha=0.85))
    step("pagerank")

    # hubs and authorities (Lec 7 Sec. 1.2): leading singular vectors of the adjacency
    # matrix. A hub cites many good authorities; an authority is cited by many good hubs.
    try:
        hubs, auths = nx.hits(G, max_iter=1000, normalized=True)
    except nx.PowerIterationFailedConvergence:
        hubs, auths = {}, {}

    f["hub"] = pd.Series(hubs)
    f["authority"] = pd.Series(auths)
    step("hits")

    # local clustering coefficient (Lec 9 Sec. 1): fraction of pairs of a node's neighbors
    # that are linked
    f["clustering"] = pd.Series(nx.clustering(U))
    step("clustering")

    # core number (Lec 8 Def. 2.5): the largest k such that the node is in a k-core
    f["core_number"] = pd.Series(nx.core_number(U))
    step("k-core")

    # betweenness (Lec 8 Def. 1.1), estimated from shortest paths out of k random sources
    # instead of all n: exact betweenness is too slow for 65k nodes
    k = min(betweenness_k, U.number_of_nodes())
    f["betweenness"] = pd.Series(nx.betweenness_centrality(U, k=k, normalized=True, seed=seed))
    step(f"betweenness (k={k})")

    # e.g. HITS scores if the power iteration did not converge
    return f.fillna(0.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--betweenness-k", type=int, default=500, help="pivot nodes for approximate betweenness")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    works = pd.read_parquet(args.data / "works.parquet")
    cites = pd.read_parquet(args.data / "citation_edges.parquet")

    # year the data was downloaded, used to turn citation counts into citations per year
    meta_path = args.data / "meta.json"
    fetched_year = (
        int(json.loads(meta_path.read_text())["fetched_at"][:4]) if meta_path.exists() else time.localtime().tm_year
    )

    G = build_graph(works, cites)
    print(f"citation graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    g = graph_features(G, args.betweenness_k, args.seed)

    # labels and bookkeeping columns (never used as model inputs)
    w = works.set_index("id")
    df = pd.DataFrame(index=w.index)
    df["field"] = w["field"]
    df["subfield"] = w["subfield"]
    df["is_seed"] = w["is_seed"]
    df["year"] = w["year"]

    # "global" group: counts from the full OpenAlex record. log(1 + x) tames heavy tails.
    n_refs = w["referenced_works"].map(len)

    # years the paper has had to collect citations
    age = (fetched_year - w["year"]).clip(lower=0) + 1
    df["log_cited_by"] = np.log1p(w["cited_by_count"].fillna(0))
    df["log_citations_per_year"] = np.log1p(w["cited_by_count"].fillna(0) / age)
    df["log_n_references"] = np.log1p(n_refs)

    # "sample_degree", "local" and "position" groups: measures on the sampled graph
    df = df.join(g)
    df["log_in_degree"] = np.log1p(df.pop("in_degree"))
    df["frac_refs_in_sample"] = (df["out_degree"] / n_refs.replace(0, np.nan)).fillna(0.0)
    df["log_out_degree"] = np.log1p(df.pop("out_degree"))
    df["log_avg_neighbor_degree"] = np.log1p(df.pop("avg_neighbor_degree"))

    # "team" group: degree of the paper in the bipartite paper-author / paper-institution networks
    df["log_n_authors"] = np.log1p(w["author_ids"].map(len))
    inst = w["institution_ids"] if "institution_ids" in w else pd.Series(np.nan, index=w.index)
    df["log_n_institutions"] = np.log1p(inst.map(lambda x: len(x) if x is not None else np.nan))

    if df["log_n_institutions"].isna().all():
        print("note: no institution_ids in works.parquet (re-run ingest.py); column left as NaN")

    df = df[["field", "subfield", "is_seed", "year", *FEATURES]].reset_index()
    out = args.data / "features.parquet"
    df.to_parquet(out, index=False)

    seeds = df[df["is_seed"]]
    print(f"\nwrote {out}: {len(df):,} papers ({len(seeds):,} seeds), {len(FEATURES)} features")

    with pd.option_context("display.width", 250, "display.max_columns", None, "display.float_format", "{:.2f}".format):
        print("\nseed-paper feature medians by field:")
        print(seeds.groupby("field")[FEATURES].median().T)


if __name__ == "__main__":
    main()
