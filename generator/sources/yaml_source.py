"""
yaml_source.py - load hand-curated groundings from `data/groundings.yaml`.

This is the original source the project shipped with. The actual YAML parsing
and validation lives in `generator/grounding.py` (kept there because the
Grounding dataclass + nonsense-token assignment also live there). This module
is just a thin adapter so the YAML source plugs into the `sources` registry
the same way bnlearn does.

Config
------
The YAML "config" IS the data file itself - there's no separate config knob.
Default location: `data/groundings.yaml`.
"""

from __future__ import annotations

from typing import Optional

from generator.grounding import Grounding, load_groundings as _load_yaml_file


def load_groundings(config_path: Optional[str] = None) -> list[Grounding]:
    """Load all hand-curated groundings from a YAML file.

    Parameters
    ----------
    config_path : str, optional
        Path to the YAML grounding file. None = use the default
        (`data/groundings.yaml`).
    """
    return _load_yaml_file(config_path)
