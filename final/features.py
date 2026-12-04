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
    G = nx.DiGraph()
    G.add_nodes_from(works["id"])
    G.add_edges_from(cites[["source", "target"]].itertuples(index=False, name=None))
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def graph_features(G: nx.DiGraph, betweenness_k: int, seed: int) -> pd.DataFrame:
    U = G.to_undirected()
    t = time.time()

    def step(name):
        nonlocal t
        print(f"  {name:<22} {time.time() - t:5.1f}s")
        t = time.time()

    f = pd.DataFrame(index=pd.Index(list(G.nodes), name="id"))
    f["in_degree"] = pd.Series(dict(G.in_degree()))
    f["out_degree"] = pd.Series(dict(G.out_degree()))
    f["avg_neighbor_degree"] = pd.Series(nx.average_neighbor_degree(U))
    step("degrees")
    f["pagerank"] = pd.Series(nx.pagerank(G, alpha=0.85))
    step("pagerank")
    try:
        hubs, auths = nx.hits(G, max_iter=1000, normalized=True)
    except nx.PowerIterationFailedConvergence:
        hubs, auths = {}, {}
    f["hub"] = pd.Series(hubs)
    f["authority"] = pd.Series(auths)
    step("hits")
    f["clustering"] = pd.Series(nx.clustering(U))
    step("clustering")
    f["core_number"] = pd.Series(nx.core_number(U))
    step("k-core")
    k = min(betweenness_k, U.number_of_nodes())
    f["betweenness"] = pd.Series(nx.betweenness_centrality(U, k=k, normalized=True, seed=seed))
    step(f"betweenness (k={k})")
    return f.fillna(0.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--betweenness-k", type=int, default=500, help="pivot nodes for approximate betweenness")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    works = pd.read_parquet(args.data / "works.parquet")
    cites = pd.read_parquet(args.data / "citation_edges.parquet")
    meta_path = args.data / "meta.json"
    fetched_year = (
        int(json.loads(meta_path.read_text())["fetched_at"][:4]) if meta_path.exists() else time.localtime().tm_year
    )

    G = build_graph(works, cites)
    print(f"citation graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")
    g = graph_features(G, args.betweenness_k, args.seed)

    w = works.set_index("id")
    df = pd.DataFrame(index=w.index)
    df["field"] = w["field"]
    df["subfield"] = w["subfield"]
    df["is_seed"] = w["is_seed"]
    df["year"] = w["year"]

    n_refs = w["referenced_works"].map(len)
    age = (fetched_year - w["year"]).clip(lower=0) + 1  # years the paper has had to collect citations
    df["log_cited_by"] = np.log1p(w["cited_by_count"].fillna(0))
    df["log_citations_per_year"] = np.log1p(w["cited_by_count"].fillna(0) / age)
    df["log_n_references"] = np.log1p(n_refs)

    df = df.join(g)
    df["log_in_degree"] = np.log1p(df.pop("in_degree"))
    df["frac_refs_in_sample"] = (df["out_degree"] / n_refs.replace(0, np.nan)).fillna(0.0)
    df["log_out_degree"] = np.log1p(df.pop("out_degree"))
    df["log_avg_neighbor_degree"] = np.log1p(df.pop("avg_neighbor_degree"))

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
