"""
bnlearn.py - load groundings extracted from bnlearn Bayesian networks.

bnlearn (https://www.bnlearn.com/bnrepository/) hosts a standard collection
of expert-validated Bayesian networks (Asia, Sachs, Alarm, ...). We parse
the .bif topology files (CPTs are ignored - our oracle reasons from
structure alone), enumerate sub-structures of the requested kind, and
convert each one into a `Grounding`.

Config
------
Default location: `data/sources/bnlearn.yaml`. Schema:

    data_dir: data/external/bnlearn
    networks: [asia, cancer, ...]
    extract:
      - structure: chain
        size: 3
        max_per_network: 8
        max_total: 40
      - structure: fork
        size: 3
        max_per_network: 5

CLI (for exploring networks)
----------------------------
    python -m generator.sources.bnlearn --list
    python -m generator.sources.bnlearn --download asia cancer
    python -m generator.sources.bnlearn --download-all-small
    python -m generator.sources.bnlearn --inspect asia
    python -m generator.sources.bnlearn --preview          # show what's loaded
"""

from __future__ import annotations

import argparse
import os
import random
import re
import sys
import zlib
from pathlib import Path
from typing import Optional
from urllib.request import urlopen

import yaml

from generator.grounding import Grounding, _build_nonsense_map, nonsense_for
from generator.structures import Edge, Graph


# =============================================================================
# Network catalog
# =============================================================================
# To add a new bnlearn network: insert a row here.

NETWORKS: dict[str, dict[str, str | int]] = {
    # Small (≤20 nodes)
    "asia":       {"n_nodes": 8,  "domain": "clinical",      "default_prior": "high"},
    "cancer":     {"n_nodes": 5,  "domain": "clinical",      "default_prior": "high"},
    "earthquake": {"n_nodes": 5,  "domain": "everyday",      "default_prior": "high"},
    "survey":     {"n_nodes": 6,  "domain": "behavioral",    "default_prior": "medium"},
    "sachs":      {"n_nodes": 11, "domain": "biological",    "default_prior": "low"},
    "child":      {"n_nodes": 20, "domain": "clinical",      "default_prior": "medium"},
    # Medium (20–50)
    "insurance":  {"n_nodes": 27, "domain": "economic",      "default_prior": "medium"},
    "water":      {"n_nodes": 32, "domain": "environmental", "default_prior": "low"},
    "mildew":     {"n_nodes": 35, "domain": "environmental", "default_prior": "low"},
    "alarm":      {"n_nodes": 37, "domain": "clinical",      "default_prior": "low"},
    "barley":     {"n_nodes": 48, "domain": "environmental", "default_prior": "low"},
    # Large (50+)
    "hailfinder": {"n_nodes": 56, "domain": "environmental", "default_prior": "low"},
    "hepar2":     {"n_nodes": 70, "domain": "clinical",      "default_prior": "low"},
    "win95pts":   {"n_nodes": 76, "domain": "everyday",      "default_prior": "low"},
}

SMALL_NETWORKS = [n for n, m in NETWORKS.items() if m["n_nodes"] <= 20]
BNLEARN_BASE_URL = "https://www.bnlearn.com/bnrepository/{name}/{name}.bif.gz"


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "data" / "sources" / "bnlearn.yaml"
DEFAULT_DATA_DIR = _PROJECT_ROOT / "data" / "external" / "bnlearn"


# =============================================================================
# .bif parser
# =============================================================================
# We only extract the DAG topology - `variable X { ... }` declares a node,
# and `probability ( X | A, B ) { ... }` declares edges A→X and B→X.

_VAR_RE = re.compile(r"\bvariable\s+([A-Za-z0-9_\-/]+)\s*\{")
_PROB_RE = re.compile(
    r"\bprobability\s*\(\s*([A-Za-z0-9_\-/]+)"
    r"(?:\s*\|\s*([^)]+))?"
    r"\s*\)"
)


def parse_bif(path: Path) -> Graph:
    """Parse a .bif (or .bif.gz) file and return its DAG topology."""
    text = _read_maybe_gzipped(path)

    nodes_seen: set[str] = set()
    nodes: list[str] = []
    for n in _VAR_RE.findall(text):
        if n not in nodes_seen:
            nodes_seen.add(n)
            nodes.append(n)

    edges: list[Edge] = []
    for m in _PROB_RE.finditer(text):
        child = m.group(1)
        parents_str = m.group(2)
        if not parents_str:
            continue
        for raw in parents_str.split(","):
            parent = raw.strip()
            if parent:
                edges.append(Edge(src=parent, dst=child, sign=1))

    return Graph(nodes=tuple(nodes), edges=tuple(edges))


def _read_maybe_gzipped(path: Path) -> str:
    if str(path).endswith(".gz"):
        import gzip
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            return f.read()
    return path.read_text(encoding="utf-8", errors="replace")


# =============================================================================
# Sub-structure extractors
# =============================================================================
# Each returns a list of role_map dicts (no metadata). Pure functions for
# easy testing.

def enumerate_chains(g: Graph, size: int) -> list[dict[str, str]]:
    """All pure chains of `size` nodes (no shortcuts between non-adjacent path nodes)."""
    if size < 3:
        return []
    out: list[dict[str, str]] = []
    seen: set[tuple[str, ...]] = set()

    def dfs(path: list[str]) -> None:
        if len(path) == size:
            for i in range(len(path)):
                for j in range(i + 2, len(path)):
                    if g._edge_exists(path[i], path[j]):
                        return
            key = tuple(path)
            if key not in seen:
                seen.add(key)
                out.append(_role_map_chain(path))
            return
        for c in g.children(path[-1]):
            if c in path:
                continue
            dfs(path + [c])

    for start in g.nodes:
        dfs([start])
    return out


def _role_map_chain(path: list[str]) -> dict[str, str]:
    if len(path) == 3:
        return {"X": path[0], "M": path[1], "Y": path[2]}
    rm = {"X": path[0], "Y": path[-1]}
    for i, n in enumerate(path[1:-1], start=1):
        rm[f"M{i}"] = n
    return rm


def enumerate_forks(g: Graph) -> list[dict[str, str]]:
    """Pure 3-node forks: Z with two children X, Y where X and Y are not directly connected."""
    out: list[dict[str, str]] = []
    for z in g.nodes:
        children = sorted(g.children(z))
        if len(children) < 2:
            continue
        for i, x in enumerate(children):
            for y in children[i + 1:]:
                if g._edge_exists(x, y) or g._edge_exists(y, x):
                    continue
                out.append({"Z": z, "X": x, "Y": y})
    return out


def enumerate_colliders(g: Graph) -> list[dict[str, str]]:
    """Pure 3-node colliders: Z with two parents X, Y where X and Y are not directly connected."""
    out: list[dict[str, str]] = []
    for z in g.nodes:
        parents = sorted(g.parents(z))
        if len(parents) < 2:
            continue
        for i, x in enumerate(parents):
            for y in parents[i + 1:]:
                if g._edge_exists(x, y) or g._edge_exists(y, x):
                    continue
                out.append({"X": x, "Y": y, "Z": z})
    return out


def enumerate_mediator_confounders(g: Graph) -> list[dict[str, str]]:
    """4-node W→X→Y with W→Y (backdoor confounding)."""
    out: list[dict[str, str]] = []
    for w in g.nodes:
        for x in sorted(g.children(w)):
            for y in sorted(g.children(x)):
                if y in (w, x):
                    continue
                if y in g.children(w):  # backdoor W→Y exists
                    out.append({"W": w, "X": x, "Y": y})
    return out


# =============================================================================
# Local file lookup + auto-download
# =============================================================================

def _local_path(data_dir: Path, network: str) -> Path:
    for ext in (".bif", ".bif.gz"):
        p = data_dir / f"{network}{ext}"
        if p.exists():
            return p
    return data_dir / f"{network}.bif.gz"


def download(network: str, data_dir: Path = DEFAULT_DATA_DIR,
             *, force: bool = False) -> Path:
    """Fetch a network's .bif.gz from bnlearn.com into `data_dir`."""
    if network not in NETWORKS:
        raise ValueError(f"Unknown bnlearn network: {network!r}")
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / f"{network}.bif.gz"
    if target.exists() and not force:
        return target
    url = BNLEARN_BASE_URL.format(name=network)
    print(f"[bnlearn] Fetching {network} from {url}")
    try:
        with urlopen(url, timeout=30) as resp, open(target, "wb") as f:
            f.write(resp.read())
        print(f"[bnlearn]   wrote {target}")
        return target
    except Exception as e:
        # Some networks only have plain .bif (no gzip) - try that fallback.
        alt_url = url[:-3]
        alt_target = data_dir / f"{network}.bif"
        try:
            with urlopen(alt_url, timeout=30) as resp, open(alt_target, "wb") as f:
                f.write(resp.read())
            print(f"[bnlearn]   wrote {alt_target} (plain .bif)")
            return alt_target
        except Exception:
            raise RuntimeError(f"Failed to download {network}: {e}")


# =============================================================================
# Induced subgraphs + DAG-grounding construction
# =============================================================================
# Every bnlearn grounding is an ARBITRARY-DAG grounding: real node names as
# role keys, an explicit edge list, routed through the dynamic query generator.
# This unifies the whole Tier-2 path on dynamic queries (no dependence on the
# hand-written canonical suites) and handles graphs of any size.

def induced_edges(graph: Graph, nodes_subset) -> list[list]:
    """Edges of the induced sub-DAG over `nodes_subset`, as [[src, dst, sign], ...]."""
    s = set(nodes_subset)
    return [[e.src, e.dst, e.sign] for e in graph.edges if e.src in s and e.dst in s]


def enumerate_connected_subgraphs(
    graph: Graph, size: int, max_count: int, rng,
) -> list[list[str]]:
    """Sample up to `max_count` distinct CONNECTED node subsets of `size`.

    Connectivity is over the undirected skeleton (we grow from a random seed
    along edges), so the induced sub-DAG is never disconnected - a requirement
    for causal queries to be meaningful. Deterministic given `rng`.
    """
    if size < 2 or size > len(graph.nodes):
        return []
    adj: dict[str, set[str]] = {n: set() for n in graph.nodes}
    for e in graph.edges:
        adj[e.src].add(e.dst)
        adj[e.dst].add(e.src)
    nodes = sorted(graph.nodes)

    found: set[frozenset] = set()
    results: list[list[str]] = []
    attempts = 0
    max_attempts = max(200, max_count * 60)
    while len(results) < max_count and attempts < max_attempts:
        attempts += 1
        start = rng.choice(nodes)
        comp = {start}
        frontier = set(adj[start])
        while len(comp) < size and frontier:
            nxt = rng.choice(sorted(frontier))
            comp.add(nxt)
            frontier |= adj[nxt]
            frontier -= comp
        if len(comp) == size:
            fs = frozenset(comp)
            if fs not in found:
                found.add(fs)
                results.append(sorted(comp))
    return results


def _dag_grounding(
    graph: Graph, node_subset, *, network: str, kind: str,
    domain: str, prior_strength: str, nonsense_index: int,
) -> Optional[Grounding]:
    """Build an arbitrary-DAG Grounding from an induced sub-DAG (or full DAG).

    Returns None if the induced subgraph has no edges (degenerate - nothing to
    reason about).
    """
    nodes = sorted(node_subset)
    edges = induced_edges(graph, nodes)
    if not edges:
        return None
    role_map = {n: n for n in nodes}              # grounded surface = the node name
    nonsense_map = _build_nonsense_map(nodes, nonsense_index)
    node_str = "_".join(nodes)
    name = f"bnlearn__{network}__{kind}{len(nodes)}__{node_str}"[:240]
    return Grounding(
        name=name,
        structure=f"dag_{len(nodes)}",            # size-labeled → feeds size_class
        domain=domain,
        prior_strength=prior_strength,
        role_map=role_map,
        nonsense_map=nonsense_map,
        notes=f"bnlearn:{network}:{kind}",
        edges=edges,
    )


# =============================================================================
# Main entry point - load_groundings()
# =============================================================================

def load_groundings(config_path: Optional[str] = None) -> list[Grounding]:
    """Read the bnlearn source config and return arbitrary-DAG Groundings.

    Config schema (data/sources/bnlearn.yaml):

        data_dir: data/external/bnlearn
        networks: [asia, cancer, ...]
        emit_dags:
          full_network:
            enabled: true
            max_nodes: 25
          induced_subgraphs:
            - {size: 5, max_per_network: 4, max_total: 20}
            - {size: 7, max_per_network: 3, max_total: 15}

    Every emitted grounding carries an explicit edge list (`edges`) over real
    node names and is scored via the dynamic query generator.
    """
    cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        print(f"[bnlearn] config not found at {cfg_path}; returning empty.")
        return []

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f) or {}

    data_dir = Path(cfg.get("data_dir") or DEFAULT_DATA_DIR)
    if not data_dir.is_absolute():
        data_dir = _PROJECT_ROOT / data_dir
    networks: list[str] = cfg.get("networks") or []
    emit = cfg.get("emit_dags") or {}
    full_cfg = emit.get("full_network") or {}
    sub_targets = emit.get("induced_subgraphs") or []

    # Per size-label nonsense index (stable distinct nonsense vocab per item)
    nonsense_index: dict[str, int] = {}
    # Per (kind,size) global cap counters
    global_counts: dict[tuple, int] = {}

    def _next_idx(struct_label: str) -> int:
        i = nonsense_index.get(struct_label, 0)
        nonsense_index[struct_label] = i + 1
        return i

    out: list[Grounding] = []

    for network in networks:
        if network not in NETWORKS:
            print(f"[bnlearn] unknown network {network!r}, skipping")
            continue
        path = _local_path(data_dir, network)
        if not path.exists():
            print(f"[bnlearn] {network} not downloaded yet (looked at {path}). "
                  f"Run: python -m generator.sources.bnlearn --download {network}")
            continue
        dag = parse_bif(path)
        meta = NETWORKS[network]
        domain = str(meta["domain"])
        prior = str(meta["default_prior"])
        rng = random.Random(zlib.crc32(network.encode()) & 0x7FFFFFFF)

        # ---- Whole network ----
        if full_cfg.get("enabled") and len(dag.nodes) <= int(full_cfg.get("max_nodes", 25)):
            g = _dag_grounding(
                dag, dag.nodes, network=network, kind="full",
                domain=domain, prior_strength=prior,
                nonsense_index=_next_idx(f"dag_{len(dag.nodes)}"))
            if g is not None:
                out.append(g)

        # ---- Induced connected subgraphs (sizes from config) ----
        for tgt in sub_targets:
            size = int(tgt["size"])
            cap_net = tgt.get("max_per_network")
            cap_tot = tgt.get("max_total")
            subs = enumerate_connected_subgraphs(
                dag, size, cap_net if cap_net is not None else 9999, rng)
            for sub in subs:
                key = ("sub", size)
                if cap_tot is not None and global_counts.get(key, 0) >= cap_tot:
                    break
                g = _dag_grounding(
                    dag, sub, network=network, kind="sub",
                    domain=domain, prior_strength=prior,
                    nonsense_index=_next_idx(f"dag_{size}"))
                if g is not None:
                    out.append(g)
                    global_counts[key] = global_counts.get(key, 0) + 1

    return out


# =============================================================================
# CLI - exploration + downloader
# =============================================================================

def _cli(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="bnlearn dataset: explore and download.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", default=None,
                        help=f"Where .bif files live (default: {DEFAULT_DATA_DIR})")
    parser.add_argument("--list", action="store_true",
                        help="List all known bnlearn networks")
    parser.add_argument("--download", nargs="+", metavar="NETWORK", default=None,
                        help="Download these networks (e.g. asia cancer earthquake)")
    parser.add_argument("--download-all-small", action="store_true",
                        help="Download every network with ≤20 nodes")
    parser.add_argument("--inspect", metavar="NETWORK", default=None,
                        help="Parse a network and print its DAG summary")
    parser.add_argument("--preview", action="store_true",
                        help="Load the current bnlearn config and preview groundings")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if files already exist")
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir) if args.data_dir else DEFAULT_DATA_DIR

    if args.list:
        print(f"{'Network':<15}{'Nodes':>7}  Domain          Default prior")
        print("-" * 60)
        for name, meta in NETWORKS.items():
            print(f"{name:<15}{meta['n_nodes']:>7}  "
                  f"{str(meta['domain']):<15} {meta['default_prior']}")
        return 0

    if args.download_all_small:
        for n in SMALL_NETWORKS:
            try:
                download(n, data_dir=data_dir, force=args.force)
            except Exception as e:
                print(f"[bnlearn] {n}: {e}")
        return 0

    if args.download:
        for n in args.download:
            try:
                download(n, data_dir=data_dir, force=args.force)
            except Exception as e:
                print(f"[bnlearn] {n}: {e}")
        return 0

    if args.inspect:
        path = _local_path(data_dir, args.inspect)
        if not path.exists():
            print(f"[bnlearn] {args.inspect} not found. Run "
                  f"`python -m generator.sources.bnlearn --download {args.inspect}` first.")
            return 1
        dag = parse_bif(path)
        print(f"\n{args.inspect}: {len(dag.nodes)} nodes, {len(dag.edges)} edges\n")
        print("Nodes:")
        for n in dag.nodes:
            print(f"  - {n}")
        print("\nEdges:")
        for e in dag.edges:
            print(f"  {e.src} -> {e.dst}")
        print("\nNamed motif instances (for reference):")
        for st, sz in (("chain", 3), ("chain", 4),
                       ("fork", 3), ("collider", 3),
                       ("mediator_confounder", 4)):
            if st == "chain":
                n = len(enumerate_chains(dag, sz))
            elif st == "fork":
                n = len(enumerate_forks(dag))
            elif st == "collider":
                n = len(enumerate_colliders(dag))
            else:
                n = len(enumerate_mediator_confounders(dag))
            print(f"  {st} (size {sz}): {n}")
        print("\nConnected induced subgraphs (sampled, what the source emits):")
        import random as _r
        for sz in (3, 5, 7, 10):
            if sz <= len(dag.nodes):
                k = len(enumerate_connected_subgraphs(dag, sz, 50, _r.Random(0)))
                print(f"  size {sz}: up to {k} distinct connected subgraphs")
        return 0

    if args.preview:
        groundings = load_groundings()
        if not groundings:
            print("[bnlearn] No groundings loaded; check data/sources/bnlearn.yaml "
                  "and that .bif files have been downloaded.")
            return 1
        print(f"\n{len(groundings)} groundings loaded:\n")
        from collections import Counter
        print("By structure:")
        for k, v in Counter(g.structure for g in groundings).most_common():
            print(f"  {k:25s} {v}")
        print("\nBy source network:")
        for k, v in Counter(
            g.notes.split(":", 1)[1] if g.notes else "?" for g in groundings
        ).most_common():
            print(f"  {k:25s} {v}")
        print(f"\nFirst 5 groundings:")
        for g in groundings[:5]:
            print(f"  - {g.name}")
            print(f"      structure={g.structure}, domain={g.domain}, "
                  f"prior={g.prior_strength}")
            print(f"      roles={g.role_map}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
