"""Regression tests covering all P0, P1, P2, and P3 audit findings."""

from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import networkx as nx
import numpy as np
import pytest
import torch

from netcontrol import (
    GraphNeuralPinningController,
    analyze_structural_controllability,
    build_continuous_system_matrix,
    classify_control_edges,
    erdos_renyi_directed,
    exact_lsb_er_driver_fraction,
    minimum_energy_trajectory,
    reaction_cascade_network,
    scale_free_directed,
    select_actuators_baseline,
    select_actuators_submodular,
    simulate_nonlinear_pinning,
    small_world_directed,
    train_neural_pinning_controller,
    verify_pbh_input_placement,
)
from netcontrol import editorial_style as es
from netcontrol.gramian_lqr import build_input_matrix, gramian_metrics
from netcontrol.neural_pinning import build_structural_features, rollout_pinning_torch
from scripts.neural_pinning_comparison import BoundedAffine, FiniteHorizonLQRPolicy, finite_horizon_gains


def test_exact_lsb_er_cavity_theory_matches_analytical_and_asymptotic_values():
    assert exact_lsb_er_driver_fraction(0.0) == pytest.approx(1.0)
    assert exact_lsb_er_driver_fraction(1.0) == pytest.approx(0.45593809, abs=1e-6)
    assert exact_lsb_er_driver_fraction(2.0) == pytest.approx(0.21607357, abs=1e-6)
    assert exact_lsb_er_driver_fraction(3.0) == pytest.approx(0.07231254, abs=1e-6)
    assert exact_lsb_er_driver_fraction(4.0) == pytest.approx(0.02215969, abs=1e-6)
    assert exact_lsb_er_driver_fraction(5.5) == pytest.approx(0.00437416, abs=1e-6)
    assert exact_lsb_er_driver_fraction(7.0) == pytest.approx(0.00093317, abs=1e-6)
    # Approaches exp(-c) = exp(-<k_total>/2) as c grows large
    assert exact_lsb_er_driver_fraction(9.0) == pytest.approx(np.exp(-9.0), rel=0.01)
    # Continuous across bifurcation c = e
    assert exact_lsb_er_driver_fraction(np.e - 1e-6) == pytest.approx(
        exact_lsb_er_driver_fraction(np.e + 1e-6), abs=1e-5
    )
    with pytest.raises(ValueError):
        exact_lsb_er_driver_fraction(-1.0)
    with pytest.raises(ValueError):
        exact_lsb_er_driver_fraction(float("nan"))


def test_minimum_energy_trajectory_guards_ill_conditioned_reg0_and_reports_simulated_error():
    def _chain(n: int):
        g = nx.DiGraph([(i, i + 1) for i in range(n - 1)])
        for u, v in g.edges():
            g[u][v]["weight"] = 1.0
        A = build_continuous_system_matrix(g, damping=1.0, coupling=0.5)
        B = build_input_matrix(n, [0])
        return A, B

    # Well-conditioned chain N=6 succeeds at reg=0 with accurate simulated terminal error
    A6, B6 = _chain(6)
    r6 = minimum_energy_trajectory(A6, B6, np.ones(6), np.zeros(6), horizon=2.0, reg=0.0)
    assert r6["conditioning_ok"] is True
    assert r6["simulated_terminal_error"] < 1e-7
    assert r6["invertible_rank"] == 6

    # Severely ill-conditioned chains N=10, N=12 MUST reject reg=0 instead of returning blown-up trajectories
    for n in (10, 12):
        An, Bn = _chain(n)
        with pytest.raises(ValueError, match="ill-conditioned|outside"):
            minimum_energy_trajectory(An, Bn, np.ones(n), np.zeros(n), horizon=2.0, reg=0.0)
        # Regularized steering remains numerically stable and simulated residual matches analytical
        reg_res = minimum_energy_trajectory(An, Bn, np.ones(n), np.zeros(n), horizon=2.0, reg=1e-4)
        assert reg_res["conditioning_ok"] is True
        assert reg_res["exact_target_reachable"] is False
        assert reg_res["exact_target_energy"] is None
        assert reg_res["simulated_terminal_error"] == pytest.approx(reg_res["terminal_error"], abs=1e-7)

    # Empty n=0 edge case
    r0 = minimum_energy_trajectory(np.zeros((0, 0)), np.zeros((0, 0)), np.zeros(0), np.zeros(0), horizon=1.0, reg=1e-4)
    assert r0["reachability_rank"] == 0 and r0["simulated_terminal_error"] == 0.0


def test_structural_rejects_undirected_and_handles_multigraph_parallel_edges():
    undir = nx.path_graph(4)
    with pytest.raises(TypeError):
        analyze_structural_controllability(undir)
    with pytest.raises(TypeError):
        classify_control_edges(undir)
    with pytest.raises(TypeError):
        verify_pbh_input_placement(undir, [[0]])

    # MultiDiGraph with parallel backup edges (0->1, 0->1, 1->2):
    # Removing one copy of (0->1) preserves the connection, so neither (0->1) copy is critical;
    # (1->2) has multiplicity 1 and is critical.
    mg = nx.MultiDiGraph([(0, 1), (0, 1), (1, 2)])
    sc_mg = analyze_structural_controllability(mg)
    assert sc_mg.n_drivers == 1 and sc_mg.driver_nodes == [0]
    ec_mg = classify_control_edges(mg)
    assert ec_mg["critical"] == [(1, 2)]
    assert ec_mg["ordinary"] == [(0, 1), (0, 1)]
    assert ec_mg["redundant"] == []


def test_topologies_edge_cases_and_non_integer_node_ids():
    # reaction_cascade_network(n=5) must return EXACTLY 5 nodes (was 6 before fix)
    for n in (3, 4, 5, 6, 7):
        gc = reaction_cascade_network(n=n, branch_factor=2.0, seed=11)
        assert gc.number_of_nodes() == n
    with pytest.raises(ValueError):
        reaction_cascade_network(n=2)

    # small_world_directed rejects k_out >= n (no self-loops) and preserves exact edge count n * k_out
    with pytest.raises(ValueError):
        small_world_directed(n=5, k_out=5, p_rewire=0.0)
    sw = small_world_directed(n=10, k_out=3, p_rewire=0.5, seed=42)
    assert sw.number_of_edges() == 30
    assert list(nx.selfloop_edges(sw)) == []

    # scale_free_directed(n=1) emits no warnings and returns 1 node, 0 edges
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sf1 = scale_free_directed(n=1, mean_degree=1.0, seed=42)
    assert sf1.number_of_nodes() == 1 and sf1.number_of_edges() == 0
    assert len(caught) == 0

    # erdos_renyi_directed validates bounds
    er0 = erdos_renyi_directed(n=0, mean_degree=2.0)
    assert er0.number_of_nodes() == 0
    with pytest.raises(ValueError):
        erdos_renyi_directed(n=5, mean_degree=-1.0)

    # Arbitrary non-integer node labels across system matrix, features, and baseline selectors
    g_str = nx.DiGraph([("a", "b"), ("b", "c"), ("a", "c"), ("c", "d")])
    for u, v in g_str.edges():
        g_str[u][v]["weight"] = 1.0
    A_str = build_continuous_system_matrix(g_str)
    assert A_str.shape == (4, 4)
    adj, feats = build_structural_features(g_str, ["a"])
    assert adj.shape == (4, 4) and feats.shape == (4, 3)
    for strat in ("out_degree", "betweenness", "pagerank", "random"):
        sel, met = select_actuators_baseline(g_str, A_str, budget_k=2, strategy=strat, seed=7)
        assert len(sel) == 2 and all(s in g_str.nodes() for s in sel)
        assert np.isfinite(met["normalized_log_det"])


def test_gramian_and_submodular_input_validation():
    with pytest.raises(ValueError):
        gramian_metrics(np.eye(2), reg=0.0)
    with pytest.raises(ValueError):
        gramian_metrics(np.eye(2), reg=-1e-5)
    m0 = gramian_metrics(np.zeros((0, 0)), reg=1e-5)
    assert m0["normalized_log_det"] == 0.0

    A = -np.eye(4)
    with pytest.raises(ValueError):
        select_actuators_submodular(A, budget_k=2, reg=0.0)
    with pytest.raises(ValueError):
        select_actuators_submodular(A, budget_k=-1)
    with pytest.raises(ValueError):
        select_actuators_submodular(A, budget_k=2, mandatory_nodes=[9])

    sel0, met0 = select_actuators_submodular(A, budget_k=0)
    assert sel0 == [] and met0["normalized_log_det"] == 0.0
    sel_empty, _ = select_actuators_submodular(np.zeros((0, 0)), budget_k=2)
    assert sel_empty == []


def test_editorial_style_holm_precision_and_qa_gates():
    # Full precision preserved (no round(..., 6) -> 0.0 truncation)
    ps = [1.65e-24, 1.65e-24, 0.02]
    adj = es.holm_adjust(ps)
    assert adj[0] == pytest.approx(4.95e-24, rel=1e-12)
    assert adj[1] == pytest.approx(4.95e-24, rel=1e-12)
    assert adj[2] == pytest.approx(0.02, rel=1e-12)

    for bad in ([float("nan")], [-0.1], [1.2]):
        with pytest.raises(ValueError):
            es.holm_adjust(bad)

    # QA gates reject figure legends with frameon=True and FancyBboxPatch
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 90.0 * es.MM))
    ax = fig.add_axes([0.1, 0.2, 0.8, 0.6])
    ax.plot([0, 1], [0, 1], label="Series")
    fig.legend(frameon=True)
    fig.canvas.draw()
    with pytest.raises(AssertionError, match="frameon=True"):
        es.enforce_qa_gates(fig)
    plt.close(fig)

    fig2 = plt.figure(figsize=(194.0 * es.MM, 90.0 * es.MM))
    ax2 = fig2.add_axes([0.1, 0.2, 0.8, 0.6])
    ax2.add_patch(FancyBboxPatch((0.2, 0.2), 0.2, 0.2))
    fig2.canvas.draw()
    with pytest.raises(AssertionError, match="FancyBboxPatch"):
        es.enforce_qa_gates(fig2)
    plt.close(fig2)


def test_pinning_reusable_lqr_affine_mask_neighborhood_gate_and_bistable():
    # Reusable FiniteHorizonLQRPolicy can be rolled out multiple times without StopIteration
    A = -np.eye(3)
    B = build_input_matrix(3, [0])
    sched = finite_horizon_gains(A, B, horizon=1.0, steps=10)
    pol = FiniteHorizonLQRPolicy(sched, u_max=6.0)
    A_t = torch.tensor(A, dtype=torch.float32)
    x0 = torch.ones((2, 3), dtype=torch.float32)
    _, xs1, _ = rollout_pinning_torch(A_t, x0, [0], pol, horizon=1.0, n_steps=10)
    _, xs2, _ = rollout_pinning_torch(A_t, x0, [0], pol, horizon=1.0, n_steps=10)
    assert torch.allclose(xs1, xs2)

    # BoundedAffine respects observation mask and applies bias
    aff = BoundedAffine(torch.ones(1, 3), torch.tensor([[1.0, 0.0, 1.0]]))
    with torch.no_grad():
        aff.bias.fill_(0.5)
    x_test = torch.tensor([[1.0, 50.0, -1.0], [1.0, -50.0, -1.0]])
    out = aff(x_test).detach().flatten()
    assert out[0] == pytest.approx(out[1]) and out[0] > 0.0

    # GNN preserves u(0) == 0 exactly and permits 1-hop feedforward when e_pinned == 0
    g = nx.DiGraph([(0, 1), (1, 2)])
    for u, v in g.edges():
        g[u][v]["weight"] = 1.0
    adj, feats = build_structural_features(g, [0])
    torch.manual_seed(0)
    gnn = GraphNeuralPinningController(3, [0], adj, feats, hidden_dim=16, u_max=5.0)
    assert float(gnn(torch.zeros(3)).abs().max()) == 0.0
    # Node 0 has error 0, neighbor node 1 has error 2.0 -> neighborhood gate is active
    u_ff = gnn(torch.tensor([0.0, 2.0, 0.0]))
    assert torch.isfinite(u_ff).all()

    # Explicit ValueError (not AssertionError) on missing K_lqr / gnn_controller
    with pytest.raises(ValueError, match="K_lqr"):
        simulate_nonlinear_pinning(A, np.ones(3), [0], mode="lqr_pinning", K_lqr=None)
    with pytest.raises(ValueError, match="gnn_controller"):
        simulate_nonlinear_pinning(A, np.ones(3), [0], mode="gnn_pinning", gnn_controller=None)

    # bistable_sync regime and custom hidden_dim / u_max
    sim_bi = simulate_nonlinear_pinning(A, np.ones(3), [0], mode="linear_pinning", horizon=1.0, n_steps=10, regime="bistable_sync")
    assert np.isfinite(sim_bi["total_j"])
    ctrl_custom, losses_custom = train_neural_pinning_controller(
        g, A, [0], [0], np.ones(3), horizon=1.0, n_steps=10, epochs=3, hidden_dim=12, u_max=4.0, seed=1
    )
    assert ctrl_custom.u_max == 4.0 and len(losses_custom) == 3
