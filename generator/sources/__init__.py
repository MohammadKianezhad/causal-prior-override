"""
generator.sources - pluggable grounding sources for the benchmark.

Each source is a separate module exposing one function:

    load_groundings(config_path: Optional[str] = None) -> list[Grounding]

The pipeline picks ONE source at generation time via `--source <name>`.
Datasets are never mixed.

To add a new source (e.g. CauseNet, ConceptNet, a custom file):
  1. Create `generator/sources/<name>.py` with a `load_groundings()` function
     that returns `list[Grounding]`.
  2. Register the module in the `SOURCES` dict below.
  3. Document the source's config file location in its module docstring.
"""

from __future__ import annotations

from typing import Optional

from generator.grounding import Grounding

from . import bnlearn, synthetic, yaml_source

# Registry of all available sources. Adding a new source is a one-line edit.
SOURCES = {
    "yaml":      yaml_source,   # hand-curated entries in data/groundings.yaml
    "bnlearn":   bnlearn,        # expert-validated Bayesian networks (Tier 2)
    "synthetic": synthetic,      # random DAGs, zero-prior baseline (Tier 4)
    # "causenet": causenet,      # future
}


def load(source: str, config_path: Optional[str] = None) -> list[Grounding]:
    """Load groundings from a single named source.

    Parameters
    ----------
    source : str
        Name of the source - must be a key in `SOURCES`.
    config_path : str, optional
        Path to the source's config file. If None, each source uses its own
        canonical default location (see the source module's docstring).

    Returns
    -------
    list[Grounding]
        Ready to drop into the rest of the generator pipeline. The result
        will be EMPTY rather than throw if e.g. files are missing - the
        offending source prints a helpful warning so generation can still
        complete partially.
    """
    if source not in SOURCES:
        raise ValueError(
            f"Unknown source {source!r}. Registered: {sorted(SOURCES)}"
        )
    return SOURCES[source].load_groundings(config_path)


def available_sources() -> list[str]:
    return list(SOURCES.keys())
