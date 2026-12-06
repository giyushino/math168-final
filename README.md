# math168-final

Math 168 final project (Tyler Do, Andrew Suh, Allan Zhang): can a paper's research
field be identified from the structure of the citation network? Data from
[OpenAlex](https://openalex.org); report in `report/report.tex` (PNAS template), compiled to `report/report.pdf`.

## Running

Requires [uv](https://docs.astral.sh/uv/) and, for the report, a LaTeX distribution with `latexmk`.
Run every command from the repository root, in this order:

```sh
uv sync

# 1. download seeds + the works they cite from OpenAlex into data/ (needs network access;
#    optionally set OPENALEX_EMAIL / OPENALEX_API_KEY)
uv run python final/ingest.py --per-field 1000 --max-refs 60000

# 2. exploratory figures and the per-field summary table
uv run python final/visualize.py --out report/figures

# 3. the 15 per-paper network features -> data/features.parquet
uv run python final/features.py

# 4. feature-based classifiers, neighbor-label vote, ablation, permutation importance
uv run python final/classify.py

# 5. MLP and GraphSAGE variants (GPU optional)
uv run python final/gnn.py --train-on seeds

# 6. degree-distribution tails, modularity, community detection
uv run python final/structure.py

# 7. method-comparison figure, then the report
uv run python final/results_figure.py
(cd report && latexmk -pdf report.tex)
```

`data/` is not tracked; steps 3-7 only need the files written by step 1.

## Files

| File | Purpose |
|---|---|
| `final/ingest.py` | sample seed papers per field and the works they cite |
| `final/visualize.py` | exploratory figures, per-field summary |
| `final/features.py` | per-paper features (degree, clustering, k-core, PageRank, hubs/authorities, betweenness, team size) |
| `final/classify.py` | kNN, logistic regression, SVM, gradient boosting, neighbor-label vote |
| `final/gnn.py` | MLP and GraphSAGE variants on the same folds |
| `final/structure.py` | power-law tails, modularity of the field partition, community detection |
| `final/results_figure.py` | summary figure of all methods |
| `loadin_stats.ipynb` | early exploration of OpenAlex |
