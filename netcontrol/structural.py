"""
Generic structural controllability for dedicated actuators and shared signals.
Matching-based edge classification, analytical LSB cavity theory for directed ER
networks, and numerical PBH tests of explicit input layouts.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence, Set, Tuple

import networkx as nx
import numpy as np
from networkx.algorithms import bipartite
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


@dataclass
class StructuralControllabilityResult:
    n_nodes: int
    n_edges: int
    n_drivers: int
    driver_fraction: float
    driver_nodes: List[Any]
    matched_in_nodes: Set[Any]
    matching_pairs: List[Tuple[Any, Any]]
    source_components: List[List[Any]] = field(default_factory=list)

    @property
    def minimum_input_channels(self) -> int:
        """Minimum independent signal count when one signal may actuate several sites."""
        return max(1, self.n_nodes - len(self.matching_pairs)) if self.n_nodes else 0

    @property
    def shared_input_sites(self) -> List[List[Any]]:
        """One explicit minimum-channel layout on these same physical sites."""
        channels = [[v] for v in self.driver_nodes if v not in self.matched_in_nodes]
        extra_sites = [v for v in self.driver_nodes if v in self.matched_in_nodes]
        if not channels:
            return [extra_sites] if extra_sites else []
        channels[0].extend(extra_sites)
        return channels


def _require_directed_graph(G: nx.Graph) -> None:
    if not isinstance(G, (nx.DiGraph, nx.MultiDiGraph)) or not G.is_directed():
        raise TypeError(
            f"Expected a directed graph (nx.DiGraph or nx.MultiDiGraph), got {type(G).__name__}."
        )


def _sorted_nodes(G: nx.Graph) -> List[Any]:
    nodes = list(G.nodes())
    try:
        return sorted(nodes)
    except TypeError:
        return sorted(nodes, key=lambda v: (type(v).__module__, type(v).__qualname__, repr(v)))


def exact_lsb_er_driver_fraction(mean_out_degree: float) -> float:
    """
    Exact asymptotic driver-node fraction n_D(c) for directed Erdos-Renyi networks
    with mean out-degree c = <k_out> = <k_in> = <k_total> / 2 via the
    Liu-Slotine-Barabasi (Nature 2011) / Karp-Sipser cavity equations:

        z_1 = exp(-c z_2),  z_2 = exp(-c z_1),  n_D(c) = z_1 + z_2 - 1 + c z_1 z_2.

    For c <= e the symmetric fixed point z_1 = z_2 = z* is physical; for c > e it
    bifurcates and the physical solution is the asymmetric fixed point with
    0 < z_1 < z* < z_2 < 1, which approaches exp(-c) = exp(-<k_total>/2) as c -> inf.
    """
    c = float(mean_out_degree)
    if not np.isfinite(c) or c < 0.0:
        raise ValueError(f"mean_out_degree must be finite and non-negative, got {mean_out_degree}")
    if c == 0.0:
        return 1.0

    z_sym = float(brentq(lambda z: z - np.exp(-c * z), 0.0, 1.0, xtol=1e-14, rtol=1e-14))
    if c <= np.e + 1e-12:
        return float(2.0 * z_sym - 1.0 + c * z_sym * z_sym)

    def _cavity_residual(z: float) -> float:
        return z - float(np.exp(-c * np.exp(-c * z)))

    hi = z_sym * (1.0 - 1e-9)
    if hi > 0.0 and _cavity_residual(0.0) * _cavity_residual(hi) <= 0.0:
        z1 = float(brentq(_cavity_residual, 0.0, hi, xtol=1e-14, rtol=1e-14))
    else:
        z1 = 0.0
        for _ in range(250):
            z1_next = float(np.exp(-c * np.exp(-c * z1)))
            if abs(z1_next - z1) < 1e-15:
                z1 = z1_next
                break
            z1 = z1_next
    z2 = float(np.exp(-c * z1))
    return float(z1 + z2 - 1.0 + c * z1 * z2)


def analyze_structural_controllability(G: nx.DiGraph) -> StructuralControllabilityResult:
    """
    Return a minimum dedicated layout (one independent input per listed site).

    Every right-unmatched vertex of a maximum state matching needs a site, and
    every source strongly connected component (SCC) needs an input path. Among
    maximum matchings, maximize the number of source SCCs with an unmatched
    vertex, then add one site per still-uncovered source SCC. This realizes the
    dedicated structural input selection bound m + beta - alpha, where m is
    the matching deficiency, beta the number of source SCCs, and alpha the
    maximum number of those SCCs assignable to unmatched vertices.

    The shared-channel alternative is reported separately by shared_input_sites.
    Both statements concern generic, independently weighted graph edges.
    """
    _require_directed_graph(G)
    nodes = _sorted_nodes(G)
    n = len(nodes)
    if n == 0:
        return StructuralControllabilityResult(0, 0, 0, 0.0, [], set(), [])

    index = {node: i for i, node in enumerate(nodes)}
    # nx.condensation requires a simple DiGraph; collapse parallel edges if MultiDiGraph
    simple_G = nx.DiGraph(G) if G.is_multigraph() else G
    condensation = nx.condensation(simple_G)
    sources = [
        sorted(condensation.nodes[c]["members"], key=index.__getitem__)
        for c, degree in condensation.in_degree() if degree == 0
    ]
    sources.sort(key=lambda members: index[members[0]])

    # Rows are target states. A column is a state predecessor, a single-use
    # representative of a source SCC, or that row's private slack. Relative to
    # slack, a state match is worth beta+1 and an SCC match is worth 1.
    # Thus no gain in SCC coverage can sacrifice one actual state match.
    n_sources = len(sources)
    rows = list(range(n))
    cols = [n + n_sources + i for i in range(n)]
    weights = [1] * n
    for source in nodes:
        for target in simple_G.successors(source):
            rows.append(index[target])
            cols.append(index[source])
            weights.append(n_sources + 2)
    for i, members in enumerate(sources):
        rows.extend(index[v] for v in members)
        cols.extend([n + i] * len(members))
        weights.extend([2] * len(members))

    assignment = csr_matrix((weights, (rows, cols)), shape=(n, 2 * n + n_sources))
    target_rows, source_cols = min_weight_full_bipartite_matching(assignment, maximize=True)
    pairs = [(nodes[col], nodes[row]) for row, col in zip(target_rows, source_cols) if col < n]
    matched_in = {target for _, target in pairs}
    sites = set(nodes) - matched_in
    for members in sources:
        if sites.isdisjoint(members):
            sites.add(members[0])
    driver_nodes = [v for v in nodes if v in sites]
    n_drivers = len(driver_nodes)
    return StructuralControllabilityResult(
        n_nodes=n,
        n_edges=G.number_of_edges(),
        n_drivers=n_drivers,
        driver_fraction=n_drivers / float(n),
        driver_nodes=driver_nodes,
        matched_in_nodes=matched_in,
        matching_pairs=pairs,
        source_components=sources,
    )


def classify_control_edges(G: nx.DiGraph) -> Dict[str, List[Tuple[Any, Any]]]:
    """
    Classify all directed edges of G into the three Liu-Slotine-Barabasi (Nature 2011)
    structural control link categories:
    - 'critical': removing the single edge strictly increases the minimum independent
                  signal count N_D = max(1, N - |M*|). In a MultiDiGraph, parallel
                  edges (multiplicity >= 2) are never critical because removing one
                  copy preserves the directed connection.
    - 'redundant': the edge never belongs to any maximum bipartite matching
                   (forcing (u+, v-) into a matching strictly reduces |M*|).
    - 'ordinary': neither critical nor redundant (belongs to at least one maximum
                  matching, while removing it leaves N_D unchanged).
    """
    _require_directed_graph(G)
    nodes = _sorted_nodes(G)
    n = len(nodes)
    if n == 0 or G.number_of_edges() == 0:
        return {"critical": [], "ordinary": [], "redundant": []}

    raw_edges = list(G.edges())
    edge_mult: Counter[Tuple[Any, Any]] = Counter(raw_edges)

    B = nx.Graph()
    out_nodes = [("out", u) for u in nodes]
    in_nodes = [("in", v) for v in nodes]
    B.add_nodes_from(out_nodes, bipartite=0)
    B.add_nodes_from(in_nodes, bipartite=1)
    for u, v in edge_mult:
        B.add_edge(("out", u), ("in", v))

    base_matching = bipartite.hopcroft_karp_matching(B, top_nodes=out_nodes)
    base_size = len(base_matching) // 2
    base_nd = max(1, n - base_size)

    unique_category: Dict[Tuple[Any, Any], str] = {}
    for (u, v), mult in edge_mult.items():
        u_key, v_key = ("out", u), ("in", v)
        # 1. Test removal criticality on N_D = max(1, N - |M*|).
        # Parallel edges (mult > 1) keep the bipartite edge intact when one copy is removed.
        if mult == 1:
            B.remove_edge(u_key, v_key)
            m_removed = len(bipartite.hopcroft_karp_matching(B, top_nodes=out_nodes)) // 2
            B.add_edge(u_key, v_key)
            rem_nd = max(1, n - m_removed)
            if rem_nd > base_nd:
                unique_category[(u, v)] = "critical"
                continue

        # 2. Test whether (u -> v) belongs to at least one maximum matching:
        # Force (u_key, v_key) into matching by removing both endpoints and matching the remainder.
        B_sub = B.copy()
        B_sub.remove_node(u_key)
        B_sub.remove_node(v_key)
        sub_top = [node for node in out_nodes if node != u_key]
        m_forced = 1 + (len(bipartite.hopcroft_karp_matching(B_sub, top_nodes=sub_top)) // 2)

        if m_forced < base_size:
            unique_category[(u, v)] = "redundant"
        else:
            unique_category[(u, v)] = "ordinary"

    classified: Dict[str, List[Tuple[Any, Any]]] = {
        "critical": [],
        "ordinary": [],
        "redundant": [],
    }
    for u, v in raw_edges:
        classified[unique_category[(u, v)]].append((u, v))
    return classified


def verify_pbh_controllability(
    G: nx.DiGraph,
    driver_nodes: List[Any],
    seed: int = 42,
    tol: float = 1e-7,
) -> Tuple[bool, int]:
    """Check exactly the listed dedicated sites, using one input column per site."""
    return verify_pbh_input_placement(G, [[node] for node in driver_nodes], seed=seed, tol=tol)


def verify_pbh_input_placement(
    G: nx.DiGraph,
    input_sites: Sequence[Sequence[Any]],
    seed: int = 42,
    tol: float = 1e-7,
) -> Tuple[bool, int]:
    """Check an explicit input support with seeded generic nonzero A and B weights.

    Each group is one independent column of B. Every site in that group
    receives that signal. No other states are actuated. This is a numerical
    check of one realization; generic structural analysis is a separate step.
    """
    _require_directed_graph(G)
    rng = np.random.default_rng(seed)
    nodes = _sorted_nodes(G)
    n = len(nodes)
    if n == 0:
        return True, 0

    node_to_idx = {u: idx for idx, u in enumerate(nodes)}
    simple_G = nx.DiGraph(G) if G.is_multigraph() else G
    A = np.zeros((n, n), dtype=float)
    for u in nodes:
        for v in sorted(simple_G.successors(u), key=node_to_idx.__getitem__):
            A[node_to_idx[v], node_to_idx[u]] = rng.uniform(0.5, 2.0)

    B = np.zeros((n, len(input_sites)), dtype=float)
    for col, group in enumerate(input_sites):
        for node in group:
            B[node_to_idx[node], col] = rng.uniform(0.8, 1.5)

    eigvals = list(np.linalg.eigvals(A)) + [0.0 + 0.0j]
    min_rank = n
    for lam in eigvals:
        pbh_mat = np.hstack([lam * np.eye(n, dtype=complex) - A.astype(complex), B.astype(complex)])
        svals = np.linalg.svd(pbh_mat, compute_uv=False)
        eff_tol = float(tol) * max(1.0, float(svals[0])) if svals.size else float(tol)
        rk = int(np.sum(svals > eff_tol))
        min_rank = min(min_rank, rk)

    return (min_rank == n), min_rank
