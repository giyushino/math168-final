# math168-final

Math 168 final project (Tyler Do, Andrew Suh, Allan Zhang): can a paper's research
field be identified from the structure of the citation network? Data from
[OpenAlex](https://openalex.org).

- Report (PNAS format): `report/report.pdf`
- Presentation slides: `slides/slides.pdf`

## Running

Requires [uv](https://docs.astral.sh/uv/).
Run every command from the repository root, in this order. Each script reads its settings from
`configs/report.json` (the experiments in the report); pass another config path as the only
argument to change them, e.g. `uv run python final/classify.py configs/other.json`. The keys are
documented in `final/config.py`.

```sh
uv sync

# 1. download seeds + the works they cite from OpenAlex into data/ (needs network access;
#    optionally set OPENALEX_EMAIL / OPENALEX_API_KEY)
uv run python final/ingest.py

# 2. exploratory figures and the per-field summary table
uv run python final/visualize.py

# 3. the 15 per-paper network features -> data/features.parquet
uv run python final/features.py

# 4. feature-based classifiers, neighbor-label vote, ablation, permutation importance
uv run python final/classify.py

# 5. MLP and GraphSAGE variants (GPU optional)
uv run python final/gnn.py

# 6. degree-distribution tails, modularity, community detection
uv run python final/structure.py

# 7. method-comparison figure
uv run python final/results_figure.py
```

`data/` is not tracked; steps 3-7 only need the files written by step 1. Figures are written to
`report/figures/`.

## Rebuilding the PDFs

The PDFs above are the compiled deliverables. The LaTeX sources (`report/report.tex`,
`slides/slides.tex`) may not be included in this repository; if they are, rebuild with a LaTeX
distribution that provides `latexmk`. The slides reuse the figures in `report/figures/`.

```sh
(cd report && latexmk -pdf report.tex)
(cd slides && latexmk -pdf slides.tex)
```

## Files

| File | Purpose |
|---|---|
| `configs/report.json` | settings of every experiment in the report |
| `final/config.py` | reads a config file; documents every key |
| `final/ingest.py` | sample seed papers per field and the works they cite |
| `final/visualize.py` | exploratory figures, per-field summary |
| `final/features.py` | per-paper features (degree, clustering, k-core, PageRank, hubs/authorities, betweenness, team size) |
| `final/classify.py` | kNN, logistic regression, SVM, gradient boosting, neighbor-label vote |
| `final/gnn.py` | MLP and GraphSAGE variants on the same folds |
| `final/structure.py` | power-law tails, modularity of the field partition, community detection |
| `final/results_figure.py` | summary figure of all methods |
| `report/figures/` | figures written by steps 2, 6 and 7 |
| `report/report.pdf` | the report |
| `slides/slides.pdf` | the presentation slides |
| `loadin_stats.ipynb` | early exploration of OpenAlex |
