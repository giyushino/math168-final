"""
Experiment configuration, read from a JSON file instead of command-line flags.

A config file has shared top-level keys and one object per script. A script sees
the shared keys merged with its own object, its own values taking precedence:

  {
    "data": "data",
    "seed": 0,
    "features": {"betweenness_k": 500}
  }

Every script takes the config path as its only argument, defaulting to
configs/report.json (the settings used in the report):

  uv run python final/features.py
  uv run python final/features.py configs/my_experiment.json

Keys (see configs/report.json for the values used in the report):

  shared
    data            directory of the parquet tables and results_*.csv
    figures         directory the figures are written to
    seed            random seed for sampling, folds, models, Louvain, ...
    folds           stratified k-fold CV; classify, gnn and structure must agree
  ingest
    fields          OpenAlex field ids (list them with `final/ingest.py --list-fields`)
    per_field       seed papers per field (OpenAlex max 10000)
    years           publication_year filter, e.g. "2018" or "2015-2019"
    hydrate         also download the works the seeds cite
    max_refs        cap on cited works to download, split evenly across fields; null = no cap
    max_authors     papers with more authors are left out of the coauthor edges
    workers         parallel requests while downloading cited works
  visualize
    layout_nodes    papers in the force-directed network drawing
  features
    betweenness_k   random sources for approximate betweenness
  gnn
    variants        any of "mlp", "sage-degree", "sage-features", "sage-labels"
    train_on        "seeds": training seeds only; "all": also every labeled cited work
    epochs, hidden, dropout, lr
    patience        validation checks (every 5 epochs) without improvement before stopping
  structure
    bfs_sources     random BFS sources for the mean shortest-path length
    k_min           start of the power-law tail for the in-degree MLE
    spectral_k      numbers of leading singular vectors of the citation matrix tried as features
  results_figure
    gnn_train_on    which gnn.py run to plot (reads data/results_gnn_<gnn_train_on>.csv)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

DEFAULT = Path("configs/report.json")

# keys holding directories, returned as Path objects
PATH_KEYS = {"data", "figures"}


class Config(dict):
    """
    Settings of one script; values are read as attributes, e.g. cfg.seed.
    """

    def __getattr__(self, key: str):
        try:
            return self[key]
        except KeyError:
            raise SystemExit(f"config {self.path}: missing key '{key}' in \"{self.section}\" or the top level") from None


def load(section: str, path: str | Path | None = None) -> Config:
    """
    Read the shared keys plus the object `section` from the config file.

    The path is the first command-line argument if given, else configs/report.json.
    """
    if path is None:
        path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT

    path = Path(path)
    raw = json.loads(path.read_text())

    if section not in raw:
        raise SystemExit(f"config {path}: no \"{section}\" object")

    shared = {k: v for k, v in raw.items() if not isinstance(v, dict)}
    cfg = Config(shared | raw[section])

    for k in PATH_KEYS & cfg.keys():
        cfg[k] = Path(cfg[k])

    # stored outside the dict so they do not show up in saved settings (e.g. meta.json)
    cfg.__dict__.update(path=path, section=section)

    print(f"config: {path} [{section}]")

    return cfg
