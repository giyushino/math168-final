"""
Experiment configuration, read from a TOML file instead of command-line flags.

A config file has shared top-level keys (data, figures, seed, folds) and one table
per script ([ingest], [features], [classify], ...). A script sees the shared keys
merged with its own table, its own values taking precedence:

  data = "data"
  seed = 0

  [features]
  betweenness_k = 500

Every script takes the config path as its only argument, defaulting to
configs/report.toml (the settings used in the report):

  uv run python final/features.py
  uv run python final/features.py configs/my_experiment.toml
"""

from __future__ import annotations

import sys
import tomllib
from pathlib import Path

DEFAULT = Path("configs/report.toml")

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
            raise SystemExit(f"config {self.path}: missing key '{key}' in [{self.section}] or the top level") from None


def load(section: str, path: str | Path | None = None) -> Config:
    """
    Read the shared keys plus table [section] from the config file.

    The path is the first command-line argument if given, else configs/report.toml.
    """
    if path is None:
        path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT

    path = Path(path)
    raw = tomllib.loads(path.read_text())

    if section not in raw:
        raise SystemExit(f"config {path}: no [{section}] table")

    shared = {k: v for k, v in raw.items() if not isinstance(v, dict)}
    cfg = Config(shared | raw[section])

    for k in PATH_KEYS & cfg.keys():
        cfg[k] = Path(cfg[k])

    # stored outside the dict so they do not show up in saved settings (e.g. meta.json)
    cfg.__dict__.update(path=path, section=section)

    print(f"config: {path} [{section}]")

    return cfg
