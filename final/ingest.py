"""Ingest a labeled citation-author network from OpenAlex.

Pipeline:
  1. For each chosen OpenAlex *field*, draw a random sample of "seed" articles
     whose primary topic belongs to that field.
  2. Optionally "hydrate" the works those seeds cite (one hop), so the citation
     graph has real edges between labeled nodes instead of a sparse random sample.
  3. Write tidy parquet tables:
       data/works.parquet           one row per paper (labels, year, authors, refs)
       data/citation_edges.parquet  citing -> cited, both endpoints in the node set
       data/coauthor_edges.parquet  author pairs weighted by # shared papers
       data/meta.json               run parameters

Usage:
  uv run python final/ingest.py                      # 6 default fields, 300 seeds each
  uv run python final/ingest.py --per-field 1000 --fields 17 26 31
  uv run python final/ingest.py --list-fields        # print OpenAlex field ids
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyalex
from pyalex import Fields, Works

# Computer Science, Physics & Astronomy, Medicine, Mathematics,
# Social Sciences, Biochemistry/Genetics/Molecular Biology
DEFAULT_FIELDS = [17, 31, 27, 26, 33, 13]

# fields of an OpenAlex work record that we download
SELECT = [
    "id",
    "display_name",
    "publication_year",
    "cited_by_count",
    "primary_topic",
    "referenced_works",
    "authorships",
]

# OpenAlex allows up to 100 ids in one OR filter
BATCH = 100


def short(oa_id: str | None) -> str | None:
    """'https://openalex.org/W123' -> 'W123', 'https://openalex.org/fields/17' -> '17'."""
    if oa_id is None:
        return None

    return oa_id.rsplit("/", 1)[-1]


def flatten(work: dict, is_seed: bool) -> dict:
    """Turn one nested OpenAlex work record into a flat row of works.parquet."""
    # primary topic -> subfield -> field -> domain is OpenAlex's four-level hierarchy
    topic = work.get("primary_topic") or {}
    sub = topic.get("subfield") or {}
    field = topic.get("field") or {}
    domain = topic.get("domain") or {}
    authorships = work.get("authorships") or []
    authors = [
        short(a["author"]["id"])
        for a in authorships
        if a.get("author") and a["author"].get("id")
    ]
    institutions = sorted({
        short(inst["id"])
        for a in authorships
        for inst in a.get("institutions") or []
        if inst.get("id")
    })

    return {
        "id": short(work["id"]),
        "title": work.get("display_name"),
        "year": work.get("publication_year"),
        "cited_by_count": work.get("cited_by_count"),
        "domain": domain.get("display_name"),
        "field_id": short(field.get("id")),
        "field": field.get("display_name"),
        "subfield_id": short(sub.get("id")),
        "subfield": sub.get("display_name"),
        "topic_id": short(topic.get("id")),
        "topic": topic.get("display_name"),
        "is_seed": is_seed,
        "referenced_works": [short(r) for r in work.get("referenced_works") or []],
        "author_ids": authors,
        "institution_ids": institutions,
    }


def sample_field(field_id: int, n: int, years: str, seed: int) -> list[dict]:
    """Random sample of n journal articles of one field with at least 5 references (the seeds)."""
    query = (
        Works()
        .filter(
            primary_topic={"field": {"id": f"fields/{field_id}"}},
            publication_year=years,
            type="article",
            referenced_works_count=">4",
        )
        .sample(n, seed=seed)
        .select(SELECT)
    )
    out: list[dict] = []

    for page in query.paginate(method="page", per_page=200, n_max=n):
        out.extend(flatten(w, is_seed=True) for w in page)

    return out


def fetch_batch(ids: list[str]) -> list[dict]:
    """Download up to BATCH works by id in a single request."""
    page = Works().filter(openalex_id="|".join(ids)).select(SELECT).get(per_page=BATCH)

    return [flatten(w, is_seed=False) for w in page]


def hydrate(ids: list[str], workers: int) -> list[dict]:
    """Download the cited works in parallel batches."""
    batches = [ids[i : i + BATCH] for i in range(0, len(ids), BATCH)]
    out: list[dict] = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, rows in enumerate(pool.map(fetch_batch, batches), 1):
            out.extend(rows)

            if i % 25 == 0 or i == len(batches):
                print(f"  hydrated {i}/{len(batches)} batches ({time.time() - t0:.0f}s)")

    return out


def citation_edges(works: pd.DataFrame) -> pd.DataFrame:
    """Edges source -> target (source cites target) with both endpoints in the node set."""
    nodes = set(works["id"])
    rows = [
        (src, dst)
        for src, refs in zip(works["id"], works["referenced_works"])
        for dst in refs
        if dst in nodes and dst != src
    ]

    return pd.DataFrame(rows, columns=["source", "target"]).drop_duplicates()


def coauthor_edges(works: pd.DataFrame, max_authors: int) -> pd.DataFrame:
    """Co-authorship edges: one per pair of authors, weighted by their number of joint papers.

    This is the one-mode projection of the bipartite paper-author network onto authors.
    """
    # Hyper-authored papers (e.g. 3000-author physics collaborations) would add
    # millions of pairs and swamp the structure; Newman (2001) faces the same issue.
    counts: Counter[tuple[str, str]] = Counter()

    for authors in works["author_ids"]:
        uniq = sorted(set(authors))

        if 2 <= len(uniq) <= max_authors:
            counts.update(itertools.combinations(uniq, 2))

    return pd.DataFrame(
        [(a, b, w) for (a, b), w in counts.items()],
        columns=["author_a", "author_b", "weight"],
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fields", type=int, nargs="+", default=DEFAULT_FIELDS, help="OpenAlex field ids")
    p.add_argument("--per-field", type=int, default=300, help="seed papers per field (max 10000)")
    p.add_argument("--years", default="2015-2019", help="publication_year filter, e.g. 2018 or 2015-2019")
    p.add_argument("--seed", type=int, default=0, help="random seed for OpenAlex sampling")
    p.add_argument("--no-hydrate", action="store_true", help="skip fetching cited works")
    p.add_argument("--max-refs", type=int, default=None, help="cap on # cited works to hydrate")
    p.add_argument("--max-authors", type=int, default=50, help="skip papers with more authors for coauthor edges")
    p.add_argument("--workers", type=int, default=4, help="parallel requests while hydrating")
    p.add_argument("--out", type=Path, default=Path("data"))
    p.add_argument("--list-fields", action="store_true")
    args = p.parse_args()

    pyalex.config.max_retries = 5
    pyalex.config.retry_backoff_factor = 0.5
    pyalex.config.email = os.environ.get("OPENALEX_EMAIL")
    pyalex.config.api_key = os.environ.get("OPENALEX_API_KEY")

    if args.list_fields:
        for f in sorted(Fields().get(per_page=50), key=lambda f: int(short(f["id"]))):
            print(f"{short(f['id']):>3}  {f['display_name']}")

        return

    args.out.mkdir(parents=True, exist_ok=True)

    # step 1: seeds
    seeds: list[dict] = []

    for fid in args.fields:
        rows = sample_field(fid, args.per_field, args.years, args.seed)
        label = rows[0]["field"] if rows else "?"
        print(f"field {fid:>2} ({label}): {len(rows)} seed papers")
        seeds.extend(rows)

    works = pd.DataFrame(seeds).drop_duplicates("id")

    # step 2: add the works the seeds cite (one hop)
    if not args.no_hydrate:
        known = set(works["id"])

        # most-cited-by-seeds first, so a --max-refs cap keeps the best-connected nodes.
        # The cap is split evenly across fields: a single global ranking lets fields whose
        # papers share many references (e.g. math) take the whole budget.
        per_field = None if args.max_refs is None else args.max_refs // works["field_id"].nunique()
        ref_ids: list[str] = []

        for _, grp in works.groupby("field_id"):
            counts = Counter(r for refs in grp["referenced_works"] for r in refs if r not in known)
            ref_ids.extend(r for r, _ in counts.most_common(per_field))

        ref_ids = list(dict.fromkeys(ref_ids))
        print(f"hydrating {len(ref_ids)} cited works ({len(ref_ids) // BATCH + 1} requests)")
        refs = pd.DataFrame(hydrate(ref_ids, args.workers))

        if not refs.empty:
            works = pd.concat([works, refs], ignore_index=True).drop_duplicates("id")

    # step 3: edge lists and output tables
    cites = citation_edges(works)
    coauth = coauthor_edges(works, args.max_authors)

    works.to_parquet(args.out / "works.parquet", index=False)
    cites.to_parquet(args.out / "citation_edges.parquet", index=False)
    coauth.to_parquet(args.out / "coauthor_edges.parquet", index=False)
    meta = vars(args) | {"out": str(args.out), "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))

    print(
        f"\nwrote {args.out}/: {len(works)} works ({works['is_seed'].sum()} seeds), "
        f"{len(cites)} citation edges, {len(coauth)} coauthor edges"
    )


if __name__ == "__main__":
    main()
