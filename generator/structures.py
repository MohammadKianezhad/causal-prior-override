"""
structures.py - DAG definitions and the causal-reasoning oracle.

The "oracle" is a deterministic Python function that, given:
    - a Graph (nodes + directed, signed edges)
    - a formal_query (a parseable dict describing what to compute)
returns the mathematically correct answer plus a step-by-step reasoning trace.

It encodes the three layers of Pearl's causal hierarchy:
    Rung 1 (Association)    →  d-separation
    Rung 2 (Intervention)   →  do-calculus via graph mutilation
    Rung 3 (Counterfactual) →  Pearl's three-step procedure on deterministic SCMs

The implementation is general enough to handle DAGs beyond 3 nodes (mediator +
confounder, longer chains, etc.) so we don't need to rewrite when we scale up.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional


# =============================================================================
# Graph primitives
# =============================================================================

@dataclass(frozen=True)
class Edge:
    """A directed edge with a monotonic sign.

    sign = +1 means "src increases dst" (e.g., smoking ↑ → cancer ↑)
    sign = -1 means "src decreases dst" (e.g., exercise ↑ → blood_pressure ↓)
    """
    src: str
    dst: str
    sign: int = +1


@dataclass
class Graph:
    """A directed acyclic graph over named nodes."""
    nodes: tuple[str, ...]
    edges: tuple[Edge, ...]

    # -------------------------------------------------------------------------
    # Structural queries
    # -------------------------------------------------------------------------

    def parents(self, node: str) -> set[str]:
        return {e.src for e in self.edges if e.dst == node}

    def children(self, node: str) -> set[str]:
        return {e.dst for e in self.edges if e.src == node}

    def ancestors(self, node: str) -> set[str]:
        """All nodes with a directed path *into* `node`."""
        seen: set[str] = set()
        frontier = [node]
        while frontier:
            n = frontier.pop()
            for p in self.parents(n):
                if p not in seen:
                    seen.add(p)
                    frontier.append(p)
        return seen

    def descendants(self, node: str) -> set[str]:
        """All nodes reachable from `node` along directed edges."""
        seen: set[str] = set()
        frontier = [node]
        while frontier:
            n = frontier.pop()
            for c in self.children(n):
                if c not in seen:
                    seen.add(c)
                    frontier.append(c)
        return seen

    def edge_sign(self, src: str, dst: str) -> Optional[int]:
        for e in self.edges:
            if e.src == src and e.dst == dst:
                return e.sign
        return None

    def _edge_exists(self, src: str, dst: str) -> bool:
        return any(e.src == src and e.dst == dst for e in self.edges)

    # -------------------------------------------------------------------------
    # do-calculus: graph mutilation
    # -------------------------------------------------------------------------

    def mutilated(self, intervened: str) -> "Graph":
        """Return a copy with all incoming edges to `intervened` removed.

        This is the standard "surgical" intervention: when we do(X=x), we sever
        whatever caused X in the original world and force X to take value x.
        """
        kept = tuple(e for e in self.edges if e.dst != intervened)
        return Graph(nodes=self.nodes, edges=kept)

    # -------------------------------------------------------------------------
    # d-separation (Rung 1)
    # -------------------------------------------------------------------------

    def is_d_connected(
        self, a: str, b: str, conditioning: frozenset[str]
    ) -> bool:
        """True iff at least one path between `a` and `b` is *active* given
        the conditioning set, by d-separation rules.

        A path is active iff:
          - every non-collider (chain/fork node) on it is NOT conditioned on, AND
          - every collider on it IS conditioned on, OR has a descendant in conditioning.
        """
        for path in self._undirected_paths(a, b):
            if self._path_is_active(path, conditioning):
                return True
        return False

    def _undirected_paths(
        self, a: str, b: str, max_len: int = 10
    ) -> Iterator[list[str]]:
        """Yield all simple paths between a and b, treating edges as undirected.

        We still remember edge directions when classifying colliders; the
        undirected view is just for path enumeration.
        """
        adjacency: dict[str, set[str]] = {n: set() for n in self.nodes}
        for e in self.edges:
            adjacency[e.src].add(e.dst)
            adjacency[e.dst].add(e.src)

        def dfs(curr: str, visited: list[str]) -> Iterator[list[str]]:
            if curr == b:
                yield list(visited)
                return
            if len(visited) > max_len:
                return
            for neighbor in adjacency[curr]:
                if neighbor in visited:
                    continue
                visited.append(neighbor)
                yield from dfs(neighbor, visited)
                visited.pop()

        yield from dfs(a, [a])

    def _path_is_active(
        self, path: list[str], conditioning: frozenset[str]
    ) -> bool:
        """Apply the d-separation rules to a single path."""
        # Interior nodes are path[1:-1]; endpoints can't block themselves.
        for i in range(1, len(path) - 1):
            prev, node, nxt = path[i - 1], path[i], path[i + 1]
            # `node` is a collider on this path iff both neighbors point INTO it
            is_collider = self._edge_exists(prev, node) and self._edge_exists(nxt, node)
            if is_collider:
                # Collider blocks unless it (or one of its descendants) is conditioned on.
                desc_and_self = self.descendants(node) | {node}
                if not (desc_and_self & conditioning):
                    return False
            else:
                # Chain or fork node: blocks iff conditioned on.
                if node in conditioning:
                    return False
        return True


# =============================================================================
# DAG library - canonical 3-node structures
# =============================================================================

def chain(x: str = "X", m: str = "M", y: str = "Y", sign: int = +1) -> Graph:
    """Chain:   x → m → y"""
    return Graph(
        nodes=(x, m, y),
        edges=(Edge(x, m, sign), Edge(m, y, sign)),
    )


def fork(z: str = "Z", x: str = "X", y: str = "Y", sign: int = +1) -> Graph:
    """Fork (common cause):   x ← z → y"""
    return Graph(
        nodes=(x, z, y),
        edges=(Edge(z, x, sign), Edge(z, y, sign)),
    )


def collider(x: str = "X", y: str = "Y", z: str = "Z", sign: int = +1) -> Graph:
    """Collider (common effect):   x → z ← y"""
    return Graph(
        nodes=(x, y, z),
        edges=(Edge(x, z, sign), Edge(y, z, sign)),
    )


# =============================================================================
# DAG library - extended named motifs (the causal-inference textbook canon)
# =============================================================================
# Each motif below isolates ONE identification concept. Node counts range 3–5.
# The oracle (d-separation / do-calculus / counterfactual) is fully general, so
# these factories only need to construct the correct Graph - no oracle changes.
#
# "Unobserved confounder" nodes (U, U1, U2) are modeled as ordinary nodes in
# the DAG. d-separation and do-calculus over the full graph are correct
# regardless of observability; the "unobserved" status only matters for how we
# verbalize the scenario and which conditioning sets we choose to query.

def confounder(z: str = "Z", x: str = "X", y: str = "Y", sign: int = +1) -> Graph:
    """Confounder / backdoor:   x → y  with  z → x, z → y.

    Z is a common cause of treatment X and outcome Y. Tests backdoor
    adjustment: the X–Y association is partly spurious (via Z), but do(X)
    still affects Y through the direct edge.
    """
    return Graph(
        nodes=(z, x, y),
        edges=(Edge(z, x, sign), Edge(z, y, sign), Edge(x, y, sign)),
    )


def mediator(x: str = "X", m: str = "M", y: str = "Y", sign: int = +1) -> Graph:
    """Partial mediation:   x → m → y  AND  x → y (direct edge).

    Distinguished from `chain` by the direct X→Y edge. Tests direct-vs-indirect
    effect decomposition: conditioning on M blocks the indirect path but X and
    Y remain associated via the direct edge (unlike a pure chain).
    """
    return Graph(
        nodes=(x, m, y),
        edges=(Edge(x, m, sign), Edge(m, y, sign), Edge(x, y, sign)),
    )


def instrumental_variable(
    z: str = "Z", x: str = "X", y: str = "Y", u: str = "U", sign: int = +1
) -> Graph:
    """Instrumental variable:   z → x → y  with  u → x, u → y  (u unobserved).

    Z is an instrument: it affects Y only through X, and is independent of the
    unobserved confounder U. Tests IV identification.
    """
    return Graph(
        nodes=(z, x, y, u),
        edges=(Edge(z, x, sign), Edge(x, y, sign),
               Edge(u, x, sign), Edge(u, y, sign)),
    )


def front_door(
    x: str = "X", m: str = "M", y: str = "Y", u: str = "U", sign: int = +1
) -> Graph:
    """Front-door:   x → m → y  with  u → x, u → y  (u unobserved).

    The X→Y effect is confounded by unobserved U, but is identifiable via the
    fully-mediating front-door path X→M→Y. Tests the front-door criterion.
    """
    return Graph(
        nodes=(x, m, y, u),
        edges=(Edge(x, m, sign), Edge(m, y, sign),
               Edge(u, x, sign), Edge(u, y, sign)),
    )


def m_bias(
    x: str = "X", y: str = "Y", m: str = "M",
    u1: str = "U1", u2: str = "U2", sign: int = +1
) -> Graph:
    """M-bias:   u1 → x, u1 → m, u2 → m, u2 → y  (u1, u2 unobserved).

    The famous trap: X and Y are marginally INDEPENDENT (the only connecting
    path X←U1→M←U2→Y is blocked by the collider M). Conditioning on M OPENS
    that path, inducing a spurious X–Y association. Tests whether the model
    knows NOT to condition on a pre-treatment collider.
    """
    return Graph(
        nodes=(x, y, m, u1, u2),
        edges=(Edge(u1, x, sign), Edge(u1, m, sign),
               Edge(u2, m, sign), Edge(u2, y, sign)),
    )


def diamond(
    x: str = "X", a: str = "A", b: str = "B", y: str = "Y", sign: int = +1
) -> Graph:
    """Diamond:   x → a → y  AND  x → b → y  (two parallel mediating paths).

    Tests multi-path reasoning: do(X) propagates to Y through BOTH A and B,
    and conditioning on a single mediator does not fully block the X–Y path.
    """
    return Graph(
        nodes=(x, a, b, y),
        edges=(Edge(x, a, sign), Edge(x, b, sign),
               Edge(a, y, sign), Edge(b, y, sign)),
    )


# Registry of all named motifs → factory, for programmatic access.
MOTIF_FACTORIES = {
    "chain": chain,
    "fork": fork,
    "collider": collider,
    "confounder": confounder,
    "mediator": mediator,
    "instrumental_variable": instrumental_variable,
    "front_door": front_door,
    "m_bias": m_bias,
    "diamond": diamond,
}

# Node count per motif (for the size-class stratification in analysis).
MOTIF_SIZES = {
    "chain": 3, "fork": 3, "collider": 3, "confounder": 3, "mediator": 3,
    "instrumental_variable": 4, "front_door": 4, "diamond": 4,
    "m_bias": 5,
}


# =============================================================================
# Formal-query DSL
# =============================================================================
#
# A formal_query is a JSON-serializable dict in one of three shapes:
#
# -- Association (Rung 1) ----------------------------------------------------
#   {"type": "association",
#    "vars": ["A", "B"],
#    "conditioning": ["C", ...]}            # optional, default []
#
# -- Intervention (Rung 2) ---------------------------------------------------
#   {"type": "intervention",
#    "target": "Y",
#    "intervention": {"variable": "X", "value": 0 | 1}}
#
# -- Counterfactual (Rung 3) -------------------------------------------------
#   {"type": "counterfactual",
#    "target": "Y",
#    "observed": {"X": x_obs, "Y": y_obs, ...},
#    "intervention": {"variable": "X", "value": x_counterfactual}}
#
# Oracle answers:
#   association:    "yes" | "no"
#   intervention:   "increases" | "decreases" | "no effect"
#   counterfactual: "yes (unchanged)" | "no (would have changed)"
# =============================================================================


@dataclass
class OracleResult:
    """The oracle's output: a canonical short answer + a derivation trace."""
    answer: str
    reasoning: str


def compute_ground_truth(graph: Graph, formal_query: dict) -> OracleResult:
    """Top-level dispatch over query type."""
    qtype = formal_query["type"]
    if qtype == "association":
        return _answer_association(graph, formal_query)
    if qtype == "intervention":
        return _answer_intervention(graph, formal_query)
    if qtype == "counterfactual":
        return _answer_counterfactual(graph, formal_query)
    raise ValueError(f"Unknown formal_query type: {qtype!r}")


# -----------------------------------------------------------------------------
# Rung 1: association (d-separation)
# -----------------------------------------------------------------------------

def _answer_association(graph: Graph, q: dict) -> OracleResult:
    a, b = q["vars"]
    cond = frozenset(q.get("conditioning", []))
    connected = graph.is_d_connected(a, b, cond)
    cond_str = f" given {{{', '.join(sorted(cond))}}}" if cond else " (marginally)"

    if connected:
        reasoning = (
            f"At least one active path connects {a} and {b}{cond_str}. "
            f"By d-separation, {a} and {b} are statistically associated{cond_str}."
        )
        return OracleResult("yes", reasoning)

    reasoning = (
        f"Every path between {a} and {b}{cond_str} is blocked: either a non-collider "
        f"is in the conditioning set, or a collider is not. "
        f"Therefore {a} and {b} are independent{cond_str}."
    )
    return OracleResult("no", reasoning)


# -----------------------------------------------------------------------------
# Rung 2: intervention (do-calculus via mutilation)
# -----------------------------------------------------------------------------

def _answer_intervention(graph: Graph, q: dict) -> OracleResult:
    target = q["target"]
    iv_var = q["intervention"]["variable"]
    iv_val = q["intervention"]["value"]

    # Step 1: surgically remove incoming edges to the intervened variable.
    mutilated = graph.mutilated(iv_var)

    # Step 2: is target reachable from iv_var in the mutilated graph?
    reachable = (iv_var == target) or (iv_var in mutilated.ancestors(target))
    if not reachable:
        reasoning = (
            f"After applying do({iv_var}={iv_val}) — severing incoming edges to {iv_var} — "
            f"{iv_var} has no directed path to {target} in the mutilated graph. "
            f"The intervention cannot affect {target}."
        )
        return OracleResult("no effect", reasoning)

    # Step 3: determine the *direction* of the effect from edge signs.
    # net_sign is +1 / -1 if all directed paths agree, None if they conflict
    # (genuinely ambiguous direction - no magnitudes to break the tie).
    net_sign = _directed_path_sign(mutilated, iv_var, target)

    if net_sign is None:
        # Conflicting-sign multipath: the effect exists but its direction is
        # undefined without edge magnitudes. We return a well-defined sentinel
        # so the generator can EXCLUDE such queries (no clean ground truth).
        reasoning = (
            f"After do({iv_var}={iv_val}), {iv_var} reaches {target} via multiple "
            f"directed paths whose signs conflict; the direction of the effect is "
            f"undefined without edge magnitudes."
        )
        return OracleResult("ambiguous", reasoning)

    forward = (net_sign > 0)
    if iv_val == 0:
        forward = not forward
    answer = "increases" if forward else "decreases"

    reasoning = (
        f"After do({iv_var}={iv_val}), {iv_var} retains a directed path to {target} "
        f"in the mutilated graph (net sign {'+' if net_sign > 0 else '-'}). "
        f"Setting {iv_var}={iv_val} therefore {answer} {target}."
    )
    return OracleResult(answer, reasoning)


def _directed_path_sign(graph: Graph, src: str, dst: str) -> Optional[int]:
    """Net sign of the directed effect of `src` on `dst`.

    Enumerates ALL directed paths src→dst (deterministically, via sorted
    traversal) and returns:
      +1 / -1  if every path has the same net sign (well-defined direction),
      0        if there is no directed path,
      None     if path signs CONFLICT (direction undefined without magnitudes).
    """
    if src == dst:
        return 1

    path_signs: set[int] = set()

    def dfs(curr: str, sign_so_far: int, visited: set[str]) -> None:
        # Deterministic order so results never depend on set/hash ordering.
        for c in sorted(graph.children(curr)):
            if c in visited:
                continue
            edge_sign = graph.edge_sign(curr, c) or 1
            new_sign = sign_so_far * edge_sign
            if c == dst:
                path_signs.add(new_sign)
            else:
                dfs(c, new_sign, visited | {c})

    dfs(src, 1, {src})

    if not path_signs:
        return 0
    if len(path_signs) == 1:
        return next(iter(path_signs))
    return None  # conflicting signs → ambiguous


# -----------------------------------------------------------------------------
# Rung 3: counterfactual (Pearl's three-step procedure on deterministic SCMs)
# -----------------------------------------------------------------------------

def _answer_counterfactual(graph: Graph, q: dict) -> OracleResult:
    """Deterministic counterfactual semantics.

    Question form: "Given we observed `target`=t, if `intervention.variable`
    had taken a different value, would `target` still equal t?"

    Rule for a deterministic SCM:
      - If intervention.variable is an ancestor of target with non-zero net
        sign along some directed path, then changing it would change target.
        → answer "no (would have changed)"
      - Otherwise (no causal path), changing it leaves target alone.
        → answer "yes (unchanged)"

    This is a deliberately simple semantics suitable for binary/qualitative
    ground-truth labels. We can extend to numeric SCMs later if needed.
    """
    target = q["target"]
    iv_var = q["intervention"]["variable"]

    if iv_var not in graph.ancestors(target):
        reasoning = (
            f"{iv_var} is not an ancestor of {target} in this world, so no causal path "
            f"runs from {iv_var} to {target}. By Pearl's three-step counterfactual "
            f"procedure (abduction → action → prediction), intervening on {iv_var} "
            f"leaves {target} unchanged."
        )
        return OracleResult("yes (unchanged)", reasoning)

    reasoning = (
        f"{iv_var} is an ancestor of {target}; a directed path carries causal "
        f"influence from {iv_var} to {target}. Under Pearl's three-step procedure "
        f"on a deterministic graph, counterfactually changing {iv_var} flips {target}."
    )
    return OracleResult("no (would have changed)", reasoning)
