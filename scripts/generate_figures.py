"""Render print-native WRM-style editorial figures (600 DPI, 194 mm width) for NetControl-Pinning-Lab.

Enforces all 5 programmatic WRM Editorial QA Gates via netcontrol.editorial_style.save_editorial_png:
  1. Canvas width in [180.0, 200.5] mm (194.0 mm)
  2. Zero framed legends (frameon=False)
  3. Zero FancyBboxPatch
  4. Minimum rendered font size >= 9.0 pt across every text, tick, label, and legend
  5. Zero pixel-level text bounding-box overlaps
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from netcontrol import (
    analyze_structural_controllability,
    build_continuous_system_matrix,
    classify_control_edges,
    editorial_style as es,
    exact_lsb_er_driver_fraction,
    minimum_energy_trajectory,
    reaction_cascade_network,
    solve_lqr_controller,
    verify_pbh_controllability,
)
from netcontrol.gramian_lqr import build_input_matrix
from netcontrol.neural_pinning import rollout_pinning_torch
from scripts.compute_holdout_inference import compute_holdout_inference
from scripts.neural_pinning_comparison import (
    CAP,
    Q as Q_PIN,
    R as R_PIN,
    SEED as PIN_SEED,
    STEPS as PIN_STEPS,
    T as PIN_T,
    FiniteHorizonLQRPolicy,
    _model_set,
    finite_horizon_gains,
    set_or_train_weights,
)


def build_network_topology_figure(exp2_summary: dict | None, out_path: Path) -> None:
    """Figure 1: (a) Cascade topology & edge criticality, (b) 4-node disjoint-cycle wiring & PBH rank."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 108.0 * es.MM))

    ax_a = fig.add_axes([0.025, 0.145, 0.535, 0.755])
    ax_b_top = fig.add_axes([0.625, 0.620, 0.345, 0.280])
    ax_b_mat = fig.add_axes([0.720, 0.165, 0.140, 0.355])
    ax_b_bar = fig.add_axes([0.875, 0.165, 0.095, 0.355])

    # --- (a) Directed cascade network (parameters read dynamically from exp2_summary) ---
    es.style_panel_clean_heatmap(ax_a)
    n_nodes = int(exp2_summary["n_nodes"]) if exp2_summary is not None else 32
    graph_seed = int(exp2_summary.get("graph_seed", 42)) if exp2_summary is not None else 42
    branch_factor = float(exp2_summary.get("branch_factor", 2.2)) if exp2_summary is not None else 2.2

    G = reaction_cascade_network(n=n_nodes, branch_factor=branch_factor, seed=graph_seed)
    sc_res = analyze_structural_controllability(G)
    edge_classes = classify_control_edges(G)
    _, pbh_rank_live = verify_pbh_controllability(G, sc_res.driver_nodes, seed=graph_seed)

    n_drivers = int(exp2_summary["n_drivers"]) if exp2_summary is not None else sc_res.n_drivers
    pbh_rank = int(exp2_summary["pbh_rank"]) if exp2_summary is not None else pbh_rank_live

    es.add_panel_header(
        ax_a,
        "a",
        f"{n_nodes}-node cascade ({n_drivers} actuators; PBH {pbh_rank}/{n_nodes})",
        x_title=0.085,
        y=1.025,
    )

    # Staggered horizontal rows of 8 nodes each -> generous spacing, zero label overlap
    pos: dict[int, tuple[float, float]] = {}
    n_per_row = 8
    n_rows = int(np.ceil(n_nodes / n_per_row))
    for r_idx in range(n_rows):
        y_row = (n_rows - 1 - r_idx) + 0.05
        x_shift = 0.36 if (r_idx % 2 == 1) else 0.0
        start = r_idx * n_per_row
        end = min(n_nodes, start + n_per_row)
        for idx, u in enumerate(range(start, end)):
            pos[u] = (idx * 1.05 + x_shift, y_row)

    def _draw_edges(edgelist: list[tuple[int, int]], color: str, lw: float, ls: str, alpha: float, rad: float, z: int) -> None:
        for u, v in edgelist:
            p_u = pos[u]
            p_v = pos[v]
            arr = FancyArrowPatch(
                p_u,
                p_v,
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>,head_length=3.6,head_width=2.3",
                color=color,
                linewidth=lw,
                linestyle=ls,
                alpha=alpha,
                shrinkA=9.2,
                shrinkB=9.5,
                zorder=z,
            )
            ax_a.add_patch(arr)

    _draw_edges(edge_classes["redundant"], es.C_SLATE, 0.80, "--", 0.50, 0.09, 1)
    _draw_edges(edge_classes["ordinary"], es.C_BLUE, 0.85, "-", 0.38, -0.07, 2)
    _draw_edges(edge_classes["critical"], es.C_BURGUNDY, 2.05, "-", 0.96, 0.05, 3)

    driver_set = set(sc_res.driver_nodes)
    other_nodes = [u for u in G.nodes() if u not in driver_set]

    ax_a.scatter(
        [pos[u][0] for u in other_nodes],
        [pos[u][1] for u in other_nodes],
        s=225,
        facecolors=es.PANEL_BG,
        edgecolors=es.C_TEAL,
        linewidths=1.25,
        zorder=4,
    )
    ax_a.scatter(
        [pos[u][0] for u in sc_res.driver_nodes],
        [pos[u][1] for u in sc_res.driver_nodes],
        s=255,
        facecolors=es.HERO_WASH,
        edgecolors=es.C_BURGUNDY,
        linewidths=1.85,
        zorder=5,
    )
    for u in G.nodes():
        x_u, y_u = pos[u]
        ax_a.text(
            x_u,
            y_u,
            str(u),
            ha="center",
            va="center",
            fontsize=9.0,
            color=(es.C_BURGUNDY if u in driver_set else es.INK),
            zorder=6,
        )

    ax_a.set_xlim(-0.55, 8.25)
    ax_a.set_ylim(-0.42, n_rows - 0.48)
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    leg_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=es.HERO_WASH,
               markeredgecolor=es.C_BURGUNDY, markeredgewidth=1.8, markersize=7.5,
               label=f"Actuator ({sc_res.n_drivers})"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=es.PANEL_BG,
               markeredgecolor=es.C_TEAL, markeredgewidth=1.25, markersize=7.0,
               label=f"State ({len(other_nodes)})"),
        Line2D([0], [0], color=es.C_BURGUNDY, lw=2.0, ls="-",
               label=f"Critical ({len(edge_classes['critical'])})"),
        Line2D([0], [0], color=es.C_BLUE, lw=1.2, ls="-",
               label=f"Ordinary ({len(edge_classes['ordinary'])})"),
        Line2D([0], [0], color=es.C_SLATE, lw=1.1, ls="--",
               label=f"Redundant ({len(edge_classes['redundant'])})"),
    ]
    ax_a.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.49, -0.02),
        ncol=3,
        fontsize=9.0,
        columnspacing=0.75,
        handlelength=1.25,
        handletextpad=0.35,
    )

    # --- (b) Two-disconnected-cycle diagnostic (4 nodes: 0 <-> 1 and 2 <-> 3) ---
    es.style_panel_clean_heatmap(ax_b_top)
    es.add_panel_header(
        ax_b_top,
        "b",
        "Disjoint cycles: shared vs. dedicated",
        x_title=0.125,
        y=1.075,
    )

    c_xy = {0: (-0.62, 0.12), 1: (-0.20, 0.12), 2: (0.20, 0.12), 3: (0.62, 0.12)}
    for u_c, v_c in [(0, 1), (1, 0), (2, 3), (3, 2)]:
        arr_c = FancyArrowPatch(
            c_xy[u_c],
            c_xy[v_c],
            connectionstyle="arc3,rad=0.32",
            arrowstyle="-|>,head_length=3.8,head_width=2.4",
            color=es.INK,
            linewidth=1.35,
            shrinkA=10.5,
            shrinkB=10.5,
            zorder=3,
        )
        ax_b_top.add_patch(arr_c)

    for nid, (cx, cy) in c_xy.items():
        is_act = nid in (0, 2)
        ax_b_top.scatter(
            [cx], [cy],
            s=250,
            facecolors=(es.HERO_WASH if is_act else es.PANEL_BG),
            edgecolors=(es.C_BURGUNDY if is_act else es.C_TEAL),
            linewidths=(1.75 if is_act else 1.2),
            zorder=4,
        )
        ax_b_top.text(cx, cy, str(nid), ha="center", va="center", fontsize=9.2, color=es.INK, zorder=5)

    ax_b_top.text(-0.41, 0.62, r"Cycle $C_1$", ha="center", va="center", fontsize=9.2, color=es.INK)
    ax_b_top.text(0.41, 0.62, r"Cycle $C_2$", ha="center", va="center", fontsize=9.2, color=es.INK)
    ax_b_top.plot([0.0, 0.0], [-0.28, 0.68], color=es.SEP_LINE, ls=":", lw=1.0)
    ax_b_top.text(0.0, -0.34, "No coupling between cycles", ha="center", va="center", fontsize=9.0, color=es.REF_LINE)
    ax_b_top.set_xlim(-0.88, 0.88)
    ax_b_top.set_ylim(-0.48, 0.80)
    ax_b_top.set_xticks([])
    ax_b_top.set_yticks([])

    cyc_ctrl = (
        exp2_summary["two_disjoint_cycles_control"]
        if exp2_summary is not None
        else {"pbh_rank_one_site": 3, "pbh_rank_dedicated": 4, "pbh_rank_shared": 4}
    )
    es.style_panel_clean_heatmap(ax_b_mat)
    w_mat = np.array([
        [1, 0, 0, 0],
        [1, 0, 2, 0],
        [1, 0, 1, 0],
    ])
    cell_colors = {0: es.PANEL_BG, 1: es.HERO_WASH, 2: es.TEAL_WASH}
    cell_text = {0: "0", 1: r"$u_1$", 2: r"$u_2$"}
    for r_i in range(3):
        for c_i in range(4):
            code = int(w_mat[r_i, c_i])
            rect = plt.Rectangle((c_i - 0.46, 2 - r_i - 0.40), 0.92, 0.80,
                                 facecolor=cell_colors[code], edgecolor="white", linewidth=1.2)
            ax_b_mat.add_patch(rect)
            ax_b_mat.text(
                c_i, 2 - r_i, cell_text[code],
                ha="center", va="center", fontsize=9.2,
                color=(es.C_BURGUNDY if code == 1 else (es.C_TEAL if code == 2 else es.C_SLATE)),
            )

    ax_b_mat.set_xlim(-0.5, 3.5)
    ax_b_mat.set_ylim(-0.55, 2.55)
    ax_b_mat.set_xticks([0, 1, 2, 3])
    ax_b_mat.set_xticklabels(["0", "1", "2", "3"], fontsize=9.0)
    ax_b_mat.set_xlabel("State node", fontsize=9.5)
    ax_b_mat.set_yticks([2, 1, 0])
    ax_b_mat.set_yticklabels([
        "Node 0 (m=1)",
        "Ded. 0,2 (m=2)",
        "Shared 0&2 (m=1)",
    ], fontsize=9.0)
    ax_b_mat.text(1.5, 2.72, "Input matrix B", ha="center", va="bottom", fontsize=9.2, color=es.INK)

    es.style_panel_horizontal(ax_b_bar)
    ranks = [
        cyc_ctrl["pbh_rank_shared"],
        cyc_ctrl["pbh_rank_dedicated"],
        cyc_ctrl["pbh_rank_one_site"],
    ]
    bar_cols = [es.C_BURGUNDY, es.C_TEAL, es.C_SLATE]
    ax_b_bar.axhspan(-0.40, 0.40, color=es.HERO_WASH, zorder=0)
    for y_pos, rk, col in zip([0, 1, 2], ranks, bar_cols):
        ax_b_bar.barh([y_pos], [rk], height=0.52, color=col, zorder=3)
        ax_b_bar.text(rk * 0.5, y_pos, f"{rk}/4", ha="center", va="center", fontsize=9.0, color="white", zorder=4)

    ax_b_bar.axvline(4.0, color=es.REF_LINE, ls="--", lw=0.85, zorder=2)
    ax_b_bar.set_yticks([])
    ax_b_bar.set_xlim(0, 4.85)
    ax_b_bar.set_ylim(-0.55, 2.55)
    ax_b_bar.set_xticks([0, 2, 4])
    ax_b_bar.set_xlabel("PBH rank", fontsize=9.5)
    ax_b_bar.text(2.8, 2.72, "Rank", ha="center", va="bottom", fontsize=9.2, color=es.INK)

    es.save_editorial_png(fig, out_path)


def build_driver_scaling_figure(exp1_summary: dict, inference: dict, out_path: Path) -> None:
    """Figure 2: (a) 120-node driver scaling law vs exact LSB cavity theory & exp(-<k_out>), (b) Source-SCC overhead."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 90.0 * es.MM))

    ax_a = fig.add_axes([0.082, 0.175, 0.395, 0.675])
    ax_b = fig.add_axes([0.580, 0.175, 0.390, 0.675])

    # --- (a) Minimum independent input fraction n_D = N_D / N across mean out-degrees ---
    es.style_panel_tinted(ax_a)
    n_nodes = int(exp1_summary["n_nodes"])
    es.add_panel_header(ax_a, "a", f"Shared input fraction (N = {n_nodes})", x_title=0.105, y=1.035)

    k_vals = np.array(exp1_summary["k_values"], dtype=float)
    fam_specs = [
        ("Scale-Free (γ=2.2, Heterogeneous)", r"Scale-Free ($\gamma = 2.2$)", es.C_BURGUNDY, "o", "-"),
        ("Scale-Free (γ=2.8, Moderate)", r"Scale-Free ($\gamma = 2.8$)", es.C_BLUE, "s", "-"),
        ("Erdős–Rényi (Random)", "Erdos-Renyi (ER)", es.C_TEAL, "^", "-"),
    ]
    er_means_pct = None
    for fam_key, disp_lbl, col, mk, ls in fam_specs:
        means, stds = [], []
        for kv in k_vals:
            vals = [
                t["minimum_input_channels"] / float(n_nodes)
                for t in exp1_summary["trials"]
                if t["family"] == fam_key and float(t["target_mean_out_degree"]) == float(kv)
            ]
            means.append(float(np.mean(vals)) * 100.0)
            stds.append(float(np.std(vals)) * 100.0)
        mu_arr = np.array(means)
        sd_arr = np.array(stds)
        if fam_key == "Erdős–Rényi (Random)":
            er_means_pct = mu_arr
        ax_a.plot(k_vals, mu_arr, color=col, marker=mk, ls=ls, lw=1.85, markersize=4.8, label=disp_lbl, zorder=4)
        ax_a.fill_between(
            k_vals,
            np.maximum(0.0, mu_arr - sd_arr),
            mu_arr + sd_arr,
            color=col,
            alpha=0.14,
            zorder=2,
        )

    # Smooth theoretical curves: exact LSB/Karp-Sipser cavity equation AND large-c asymptote exp(-c)
    k_dense = np.linspace(float(k_vals.min()), float(k_vals.max()), 160)
    lsb_dense_pct = np.array([exact_lsb_er_driver_fraction(c) * 100.0 for c in k_dense])
    exp_dense_pct = np.exp(-k_dense) * 100.0

    ax_a.plot(k_dense, lsb_dense_pct, color=es.C_CHARCOAL, ls="-", lw=1.55, label="Exact LSB cavity (ER)", zorder=3)
    ax_a.plot(k_dense, exp_dense_pct, color=es.C_BRONZE, ls="--", lw=1.40, label=r"Asymptote $\exp(-\langle k_{\mathrm{out}}\rangle)$", zorder=3)

    # Dynamic data-driven callout at <k_out> = 4
    k4_idx = int(np.argmin(np.abs(k_vals - 4.0)))
    er_k4_pct = float(er_means_pct[k4_idx]) if er_means_pct is not None else 0.0
    lsb_k4_pct = exact_lsb_er_driver_fraction(4.0) * 100.0
    exp_k4_pct = float(np.exp(-4.0) * 100.0)
    ax_a.annotate(
        f"c = 4: ER {er_k4_pct:.2f}%\nLSB {lsb_k4_pct:.2f}% | exp(-4) {exp_k4_pct:.2f}%",
        xy=(4.0, er_k4_pct + 0.5),
        xytext=(4.75, 29.5),
        fontsize=9.0,
        color=es.INK,
        va="center",
        ha="left",
        arrowprops={"arrowstyle": "->", "color": es.REF_LINE, "lw": 0.85},
        zorder=5,
    )

    ax_a.set_xlim(0.7, 9.3)
    ax_a.set_ylim(-1.5, 74.0)
    ax_a.set_xticks([1, 3, 5, 7, 9])
    ax_a.set_xlabel(r"Mean out-degree $c = \langle k_{\mathrm{out}} \rangle$ ($\langle k_{\mathrm{tot}}\rangle = 2c$)")
    ax_a.set_ylabel(r"Shared input fraction $n_D$ (%)")
    ax_a.legend(loc="upper right", fontsize=9.0, handlelength=1.4, handletextpad=0.35, labelspacing=0.26)

    # --- (b) Dedicated actuator fraction (m + beta - alpha)/N vs shared input fraction max(1,m)/N ---
    es.style_panel_tinted(ax_b)
    ds_info = inference["benchmark_exact_summaries"]["driver_scaling_120"]
    ovh_series = ds_info["cyclic_source_scc_overhead"]["series"]
    n_ovh = int(ds_info["cyclic_source_scc_overhead"]["n_nodes"])
    es.add_panel_header(ax_b, "b", f"Source-SCC overhead (PBH {n_ovh}/{n_ovh})", x_title=0.105, y=1.035)

    xs_b = np.array([r["n_cyclic_source_sccs"] for r in ovh_series], dtype=float)
    shr_pct = np.array([r["shared_fraction"] * 100.0 for r in ovh_series], dtype=float)
    ded_pct = np.array([r["dedicated_fraction"] * 100.0 for r in ovh_series], dtype=float)

    ax_b.fill_between(xs_b, shr_pct, ded_pct, color=es.GAP_SHADE, alpha=0.85, zorder=2, label=r"Overhead $(\beta - \alpha)/N$")
    ax_b.plot(xs_b, ded_pct, color=es.C_BURGUNDY, marker="o", lw=1.95, markersize=5.0,
              label=r"Dedicated $(m + \beta - \alpha)/N$", zorder=4)
    ax_b.plot(xs_b, shr_pct, color=es.C_TEAL, marker="s", ls="--", lw=1.80, markersize=4.8,
              label=r"Shared $\max(1, m)/N$", zorder=4)

    last_rec = ovh_series[-1]
    max_bc = int(last_rec["n_cyclic_source_sccs"])
    max_ovh_sites = int(last_rec["source_scc_overhead_sites"])
    m_fixed = int(last_rec["matching_deficiency_m"])
    ax_b.text(
        max_bc * 0.62,
        float(shr_pct[-1]) + 0.30 * float(ded_pct[-1] - shr_pct[-1]),
        f"+{max_ovh_sites} sites\nat {max_bc} cycles",
        fontsize=9.0,
        color=es.C_BURGUNDY,
        va="center",
    )
    ax_b.text(
        0.5,
        float(shr_pct[0]) - 2.3,
        f"Fixed bottleneck m = {m_fixed} ({shr_pct[0]:.2f}%)",
        fontsize=9.0,
        color=es.C_TEAL,
        va="center",
    )

    ax_b.set_xlim(-0.6, float(xs_b.max()) + 0.8)
    ax_b.set_ylim(0.5, float(ded_pct.max()) + 4.8)
    ax_b.set_xticks([0, 4, 8, 12, 16])
    ax_b.set_xlabel(r"Upstream cyclic source SCCs $\beta_c$")
    ax_b.set_ylabel("Required actuator fraction (%)")
    ax_b.legend(loc="upper left", fontsize=9.0, handlelength=1.4, handletextpad=0.35, labelspacing=0.30)

    es.save_editorial_png(fig, out_path)


def build_actuator_submodular_figure(
    exp3_summary: dict,
    out_path: Path,
    inference: dict | None = None,
) -> None:
    """Figure 3: (a) Gramian log-volume vs budget K, (b) Energy vs terminal error at K=10, (c) Tolerance crossover."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 140.0 * es.MM))

    ax_a = fig.add_axes([0.082, 0.560, 0.390, 0.325])
    ax_b = fig.add_axes([0.585, 0.560, 0.385, 0.325])
    ax_c = fig.add_axes([0.082, 0.095, 0.888, 0.345])

    strat_specs = [
        ("Submodular Greedy", "CELF Greedy", es.C_BURGUNDY, "o", "-", 2.05),
        ("Out-Degree Hubs", "Weighted Out-Degree", es.C_TEAL, "s", "-", 1.75),
        ("PageRank", "Reverse PageRank", es.C_BLUE, "^", "-", 1.65),
        ("Random", "Random", es.C_SLATE, "D", "--", 1.50),
        ("Betweenness", "Betweenness", es.C_BRONZE, "v", ":", 1.60),
    ]

    # --- (a) Controllability Gramian log-volume across budgets ---
    es.style_panel_tinted(ax_a)
    es.add_panel_header(ax_a, "a", "Gramian log-volume vs. budget K", x_title=0.105, y=1.04)

    budgets = exp3_summary["budgets"]
    runs = exp3_summary["runs"]
    all_y = []
    for key, disp, col, mk, ls, lw in strat_specs:
        ys = [next(r["normalized_log_det"] for r in runs if r["strategy"] == key and r["budget"] == b) for b in budgets]
        all_y.extend(ys)
        ax_a.plot(budgets, ys, color=col, marker=mk, ls=ls, lw=lw, markersize=4.8, label=disp, zorder=4 if key == "Submodular Greedy" else 3)

    ax_a.set_xticks(budgets)
    ax_a.set_xlim(min(budgets) - 0.6, max(budgets) + 0.6)
    ax_a.set_ylim(min(all_y) - 12.0, max(all_y) + 18.0)
    ax_a.set_yticks([75, 125, 175, 225])
    ax_a.set_xlabel("Actuator budget K")
    ax_a.set_ylabel(r"$\log\det(I + W_c / \epsilon)$")
    ax_a.legend(
        loc="lower center",
        bbox_to_anchor=(1.18, 1.12),
        ncol=5,
        fontsize=9.0,
        columnspacing=0.85,
        handlelength=1.35,
        handletextpad=0.35,
    )

    # --- (b) Applied input energy E vs terminal error ||x(T) - x_f||_2 at K = 10 ---
    es.style_panel_tinted(ax_b)
    ridge = float(exp3_summary["protocol"]["steering_ridge"])
    ridge_exp = int(round(np.log10(ridge)))
    es.add_panel_header(ax_b, "b", rf"Energy vs. error at K = 10 ($\lambda = 10^{{{ridge_exp}}}$)", x_title=0.105, y=1.04)

    k10 = exp3_summary["budget_10_comparison"]
    n_sys = int(exp3_summary["protocol"]["nodes"])
    # Relative offsets from each point's actual data coordinates (no hardcoded coordinates)
    lbl_offset_b = {
        "Submodular Greedy": (0.020, 2.0, "left"),
        "PageRank": (-0.018, 22.0, "right"),
        "Random": (-0.017, -6.0, "right"),
        "Out-Degree Hubs": (-0.016, 44.0, "right"),
        "Betweenness": (-0.011, -10.0, "right"),
    }
    for key, disp, col, mk, _, _ in strat_specs:
        rec = k10[key]
        err = float(rec["terminal_error"])
        eng = float(rec["input_energy"])
        rk = int(rec["reachability_rank"])
        ax_b.scatter([err], [eng], s=54, color=col, marker=mk, zorder=5)
        dx, dy, ha_align = lbl_offset_b[key]
        short = disp.replace("Weighted ", "").replace("Reverse ", "")
        ax_b.text(err + dx, eng + dy, f"{short} ({rk}/{n_sys})", fontsize=9.0, color=es.INK, ha=ha_align, va="center")

    ax_b.set_xlim(0.14, 0.57)
    ax_b.set_ylim(65, 445)
    ax_b.set_xticks([0.2, 0.3, 0.4, 0.5])
    ax_b.set_xlabel(r"Terminal error $||x(T) - x_f||_2$")
    ax_b.set_ylabel("Applied input energy E")

    # --- (c) Equal-tolerance minimum input energy crossover at K = 10 ---
    es.style_panel_tinted(ax_c)
    es.add_panel_header(
        ax_c,
        "c",
        "Minimum input energy under matched endpoint tolerance (K = 10)",
        x_title=0.045,
        y=1.04,
    )

    A30 = np.asarray(exp3_summary["system_matrix"], dtype=float)
    x0_30 = np.asarray(exp3_summary["initial_state"], dtype=float)
    xf_30 = np.asarray(exp3_summary["target_state"], dtype=float)
    horizon_30 = float(exp3_summary["protocol"]["horizon"])
    tau_grid = tuple(float(v) for v in np.linspace(0.36, 0.525, 65))

    for key, disp, col, mk, ls, lw in strat_specs:
        sel_nodes = k10[key]["selected_nodes"]
        B30 = build_input_matrix(len(A30), sel_nodes)
        traj = minimum_energy_trajectory(A30, B30, x0_30, xf_30, horizon=horizon_30, reg=ridge, endpoint_tolerances=tau_grid)
        xs_t, ys_e = [], []
        for item in traj["tolerance_comparison"]:
            if item["feasible"] and item["input_energy"] is not None and item["input_energy"] > 0:
                xs_t.append(item["tolerance"])
                ys_e.append(item["input_energy"])
        ax_c.plot(xs_t, ys_e, color=col, ls=ls, lw=lw, zorder=4 if key in ("Submodular Greedy", "Out-Degree Hubs") else 3)

        for item in k10[key]["tolerance_comparison"]:
            if item["feasible"] and item["input_energy"] is not None:
                ax_c.scatter([item["tolerance"]], [item["input_energy"]], s=42, color=col, marker=mk, zorder=5)

    ax_c.set_yscale("log")
    for tol_mark in exp3_summary["protocol"]["endpoint_tolerances"]:
        ax_c.axvline(float(tol_mark), color=es.REF_LINE, ls="--", lw=0.9, zorder=2)

    # Dynamically extract or compute exact crossover and benchmarked values
    if inference is not None and "benchmark_exact_summaries" in inference:
        xo = inference["benchmark_exact_summaries"]["actuator_selection_30"]["greedy_vs_out_degree_crossover"]
        tau_cross = float(xo["crossover_tolerance_l2"])
        e_cross = float(xo["crossover_input_energy"])
    else:
        Bg = build_input_matrix(len(A30), k10["Submodular Greedy"]["selected_nodes"])
        Bo = build_input_matrix(len(A30), k10["Out-Degree Hubs"]["selected_nodes"])

        def _ediff(tval: float) -> float:
            eg = minimum_energy_trajectory(A30, Bg, x0_30, xf_30, horizon_30, reg=ridge, endpoint_tolerances=(tval,))
            eo = minimum_energy_trajectory(A30, Bo, x0_30, xf_30, horizon_30, reg=ridge, endpoint_tolerances=(tval,))
            return float(eg["tolerance_comparison"][0]["input_energy"] - eo["tolerance_comparison"][0]["input_energy"])

        tau_cross = float(brentq(_ediff, 0.45, 0.50))
        e_cross = float(
            minimum_energy_trajectory(A30, Bg, x0_30, xf_30, horizon_30, reg=ridge, endpoint_tolerances=(tau_cross,))[
                "tolerance_comparison"
            ][0]["input_energy"]
        )

    def _tol_energy(strat_key: str, tol_target: float) -> float:
        for item in k10[strat_key]["tolerance_comparison"]:
            if abs(float(item["tolerance"]) - tol_target) < 1e-6:
                return float(item["input_energy"])
        raise KeyError(f"Tolerance {tol_target} not found for {strat_key}")

    g_045 = _tol_energy("Submodular Greedy", 0.45)
    o_045 = _tol_energy("Out-Degree Hubs", 0.45)
    b_045 = _tol_energy("Betweenness", 0.45)
    g_050 = _tol_energy("Submodular Greedy", 0.50)
    o_050 = _tol_energy("Out-Degree Hubs", 0.50)

    ax_c.scatter([tau_cross], [e_cross], s=52, facecolors="white", edgecolors=es.C_CHARCOAL, linewidths=1.5, zorder=6)
    ax_c.text(
        0.363,
        210.0,
        f"Greedy {g_045:.2f} < Out-Deg. {o_045:.2f}\n(at tol. = 0.45)",
        fontsize=9.0,
        color=es.C_BURGUNDY,
        va="center",
    )
    ax_c.text(
        0.528,
        12.8,
        f"Out-Deg. {o_050:.2f} < Greedy {g_050:.2f} (at 0.50)",
        fontsize=9.0,
        color=es.C_TEAL,
        va="center",
        ha="right",
    )
    ax_c.text(
        0.496,
        36000.0,
        f"Betweenness: {b_045:,.0f} (at 0.45)",
        fontsize=9.0,
        color=es.C_BRONZE,
        va="center",
        ha="right",
    )
    ax_c.annotate(
        rf"Crossover $\tau^* = {tau_cross:.3f}$",
        xy=(tau_cross, e_cross * 1.18),
        xytext=(tau_cross - 0.007, 560.0),
        fontsize=9.0,
        color=es.INK,
        ha="center",
        va="center",
        arrowprops={"arrowstyle": "->", "color": es.REF_LINE, "lw": 0.85},
        zorder=6,
    )

    ax_c.set_xlim(0.358, 0.535)
    ax_c.set_ylim(8.5, 80000.0)
    ax_c.set_xticks([0.38, 0.42, 0.45, 0.48, 0.50, 0.52])
    ax_c.set_xticklabels(["0.38", "0.42", "0.45", "0.48", "0.50", "0.52"])
    ax_c.set_xlabel(r"Allowed terminal error tolerance $\tau$ ($||x(T) - x_f||_2 \leq \tau$)")
    ax_c.set_ylabel("Minimum input energy E (log scale)")

    es.save_editorial_png(fig, out_path)


def build_neural_pinning_figure(
    holdouts: dict,
    inference: dict,
    results_dir: Path,
    out_path: Path,
) -> None:
    """Figure 4: (a) 80-holdout trajectories (mean + 10-90%), (b) Forest plot vs Local linear, (c) Energy vs state cost."""
    es.apply_editorial_rc()
    fig = plt.figure(figsize=(194.0 * es.MM, 146.0 * es.MM))

    ax_a = fig.add_axes([0.080, 0.555, 0.375, 0.335])
    ax_b = fig.add_axes([0.640, 0.555, 0.330, 0.335])
    ax_c = fig.add_axes([0.085, 0.088, 0.885, 0.352])

    # --- (a) Closed-loop state norm ||x(t)||_2 trajectories (80 holdouts, mean + 10-90% band) ---
    es.style_panel_tinted(ax_a)
    proto = holdouts["protocol"]
    pbh_rk = int(proto.get("pbh_rank_pinned", 28))
    es.add_panel_header(ax_a, "a", f"80-holdout state norm (PBH {pbh_rk}/28)", x_title=0.105, y=1.04)

    g28 = reaction_cascade_network(n=28, branch_factor=2.3, seed=PIN_SEED)
    lin_dyn = proto["linear_dynamics"]
    A28 = build_continuous_system_matrix(
        g28, damping=float(lin_dyn["damping"]), coupling=float(lin_dyn["coupling"])
    )
    A28_t = torch.tensor(A28, dtype=torch.float32)
    drv28 = list(proto["driver_indicator_nodes"])
    pins28 = list(proto["pinned_nodes"])
    B28 = build_input_matrix(len(g28), pins28)
    K28_np, _ = solve_lqr_controller(A28, B28, q_weight=Q_PIN, r_weight=R_PIN)
    K28_t = torch.tensor(K28_np, dtype=torch.float32)
    schedule28 = finite_horizon_gains(A28, B28, horizon=PIN_T, steps=PIN_STEPS)
    models28 = _model_set(g28, drv28, pins28, K28_t)
    set_or_train_weights(models28, A28_t, pins28, torch.zeros((1, 28)), results_dir, replay=True)

    s80 = holdouts["splits"]["additional_80"]
    x80_t = torch.tensor([r["x0"] for r in s80], dtype=torch.float32)

    finite_policy = FiniteHorizonLQRPolicy(schedule28, u_max=CAP)
    traj_specs = [
        ("self_only", "Self-only NN", models28["self_only"], es.C_SLATE, "--", 1.50, True),
        ("finite_lqr", "Finite LQR", finite_policy, es.C_BRONZE, ":", 1.70, False),
        ("local_linear", "Local linear", models28["local_linear"], es.C_BLUE, "-.", 1.65, False),
        ("local_affine", "Local affine", models28["local_affine"], es.C_PLUM, ":", 1.65, False),
        ("gnn", "1-hop GNN", models28["gnn"], es.C_BURGUNDY, "-", 2.15, True),
        ("full_linear", "Full linear", models28["full_linear"], es.C_TEAL, "--", 1.80, False),
    ]
    y_min_a, y_max_a = float("inf"), float("-inf")
    with torch.no_grad():
        for m_key, m_lbl, ctrl_fn, col, ls, lw, show_band in traj_specs:
            ts_t, xs_t, _ = rollout_pinning_torch(A28_t, x80_t, pins28, ctrl_fn, PIN_T, PIN_STEPS)
            norms = np.linalg.norm(xs_t.numpy(), axis=2)
            t_arr = ts_t.numpy()
            mu = np.mean(norms, axis=1)
            p10 = np.percentile(norms, 10, axis=1)
            p90 = np.percentile(norms, 90, axis=1)
            y_min_a = min(y_min_a, float(p10.min()))
            y_max_a = max(y_max_a, float(p90.max()))
            ax_a.plot(t_arr, mu, color=col, ls=ls, lw=lw, label=m_lbl, zorder=5 if m_key == "gnn" else 4)
            if show_band:
                ax_a.fill_between(t_arr, p10, p90, color=col, alpha=0.13, zorder=2)

    ax_a.set_xlim(0.0, float(PIN_T))
    ax_a.set_ylim(max(0.0, y_min_a - 0.6), y_max_a + 1.0)
    ax_a.set_xticks([0, 1, 2, 3, 4])
    ax_a.set_xlabel("Time t (s)")
    ax_a.set_ylabel(r"State norm $||x(t)||_2$")
    ax_a.legend(
        loc="upper right",
        fontsize=9.0,
        ncol=1,
        handlelength=1.4,
        handletextpad=0.35,
        labelspacing=0.20,
    )

    # --- (b) Horizontal forest / paired contrast plot vs Local linear (N = 80) ---
    es.style_panel_horizontal(ax_b)
    es.add_panel_header(ax_b, "b", r"Paired $\Delta J$ vs. Local linear", x_title=0.125, y=1.04)

    f_map = {r["policy_a"]: r for r in inference["forest_vs_local_linear_80"]}
    p_sum = inference["policy_summaries"]["additional_80"]
    forest_rows = [
        ("full_linear", f"Full linear ({p_sum['full_linear']['total_j_mean']:.1f})", es.C_TEAL, es.SAND_WASH),
        ("gnn", f"1-hop GNN ({p_sum['gnn']['total_j_mean']:.1f})", es.C_BURGUNDY, es.HERO_WASH),
        ("local_affine", f"Local affine ({p_sum['local_affine']['total_j_mean']:.1f})", es.C_PLUM, "white"),
        ("finite_lqr", f"Finite LQR ({p_sum['finite_lqr']['total_j_mean']:.1f})", es.C_BRONZE, es.ROW_STRIPE),
        ("care", f"CARE-LQR ({p_sum['care']['total_j_mean']:.1f})", es.C_BLUE, "white"),
        ("self_only", f"Self-only ({p_sum['self_only']['total_j_mean']:.1f})", es.C_SLATE, es.ROW_STRIPE),
    ]

    all_los = [f_map[pk]["bootstrap_95ci"][0] for pk, *_ in forest_rows]
    all_his = [f_map[pk]["bootstrap_95ci"][1] for pk, *_ in forest_rows]
    span_x = max(10.0, max(all_his) - min(all_los))
    xlim_lo = min(min(all_los) - 0.14 * span_x, -15.0)
    xlim_hi = max(max(all_his) + 0.42 * span_x, 25.0)
    pad_txt = 0.03 * (xlim_hi - xlim_lo)

    nf = len(forest_rows)
    for idx, (pk, ylbl, col, bg_col) in enumerate(forest_rows):
        yp = nf - 1 - idx
        rec = f_map[pk]
        mv = rec["mean_diff"]
        lo, hi = rec["bootstrap_95ci"]
        sig_star = "*" if rec["wilcoxon_p_holm"] < 0.05 else ""
        ax_b.axhspan(yp - 0.42, yp + 0.42, color=bg_col, zorder=0)
        ax_b.errorbar(
            [mv], [yp],
            xerr=[[max(0.0, mv - lo)], [max(0.0, hi - mv)]],
            fmt="o",
            color=col,
            markersize=4.8,
            lw=1.5,
            capsize=2.8,
            zorder=4,
        )
        lbl_str = f"{mv:+.1f}{sig_star}"
        if mv < 0 and (hi + pad_txt + 0.16 * (xlim_hi - xlim_lo)) < 0:
            ax_b.text(hi + pad_txt, yp, lbl_str, fontsize=9.0, color=es.INK, va="center", ha="left")
        elif mv < 0:
            ax_b.text(max(0.0, hi) + pad_txt, yp, lbl_str, fontsize=9.0, color=es.INK, va="center", ha="left")
        else:
            ax_b.text(hi + pad_txt, yp, lbl_str, fontsize=9.0, color=es.INK, va="center", ha="left")

    ax_b.axvline(0.0, color=es.REF_LINE, ls="--", lw=0.95, zorder=2)
    ax_b.set_yticks(range(nf))
    ax_b.set_yticklabels([r[1] for r in reversed(forest_rows)], fontsize=9.0)
    ax_b.set_xlim(xlim_lo, xlim_hi)
    ax_b.set_ylim(-0.55, nf - 0.45)

    loc_mean = float(p_sum["local_linear"]["total_j_mean"])
    max_p_holm = max(float(f_map[pk]["wilcoxon_p_holm"]) for pk, *_ in forest_rows)
    if max_p_holm > 0.0 and max_p_holm < 1e-3:
        p_exp = int(np.ceil(np.log10(max_p_holm)))
        sig_note = rf"*Holm $p < 10^{{{p_exp}}}$"
    else:
        sig_note = f"*Holm p <= {max_p_holm:.3g}"
    ax_b.set_xlabel(rf"$\Delta J$ vs. Local {loc_mean:.1f} ({sig_note})")

    # --- (c) Applied input energy vs state running + terminal cost across all policies ---
    es.style_panel_tinted(ax_c)
    n_pol = len(p_sum)
    es.add_panel_header(
        ax_c,
        "c",
        f"Applied input energy vs. state running + terminal cost across all {n_pol} policies (N = 80)",
        x_title=0.045,
        y=1.04,
    )

    # Compute empirical Pareto frontier dynamically from actual means
    sorted_pols = sorted(p_sum.keys(), key=lambda k: p_sum[k]["applied_input_energy_mean"])
    pareto_keys: list[str] = []
    best_state_cost = float("inf")
    for k in sorted_pols:
        sc_val = p_sum[k]["state_cost_plus_terminal_mean"]
        if sc_val < best_state_cost:
            pareto_keys.append(k)
            best_state_cost = sc_val

    px = [p_sum[k]["applied_input_energy_mean"] for k in pareto_keys]
    py = [p_sum[k]["state_cost_plus_terminal_mean"] for k in pareto_keys]
    ax_c.plot(px, py, color=es.C_TEAL, ls="--", lw=1.15, alpha=0.75, zorder=2, label="Empirical Pareto frontier")

    # Style and clean offset annotations (relative offsets in data units from actual point positions)
    c_specs = [
        ("uncontrolled", "Uncontrolled", es.C_CHARCOAL, "X", (8.0, 0.0, "left", False)),
        ("random_proportional", "Random + Prop.", es.C_SLATE, "v", (10.0, 30.0, "left", False)),
        ("proportional", "Greedy + Prop.", es.C_BLUE, "P", (10.0, 20.0, "left", False)),
        ("self_only", "Self-only NN (0-hop)", es.C_PLUM, "D", (16.0, 560.0, "center", True)),
        ("care", "Steady-state CARE", es.C_BRONZE, "^", (-15.0, 300.0, "center", True)),
        ("finite_lqr", "Finite-horizon LQR", es.C_BRONZE, "s", (-46.0, -290.0, "center", True)),
        ("local_linear", "Local linear (1-hop)", es.C_BLUE, "o", (14.0, 265.0, "center", True)),
        ("local_affine", "Local affine (bias)", es.C_PLUM, "h", (6.0, -340.0, "center", True)),
        ("full_linear", "Full-state linear", es.C_TEAL, "*", (40.0, -270.0, "center", True)),
        ("gnn", "1-hop GNN", es.C_BURGUNDY, "o", (42.0, 230.0, "center", True)),
    ]

    all_ex, all_sy = [], []
    for pk, disp, col, mk, (dx, dy, ha_c, use_arrow) in c_specs:
        if pk not in p_sum:
            continue
        rec = p_sum[pk]
        ex = rec["applied_input_energy_mean"]
        esd = rec["applied_input_energy_sd"]
        sy = rec["state_cost_plus_terminal_mean"]
        ssd = rec["state_cost_plus_terminal_sd"]
        all_ex.extend([ex - esd, ex + esd, ex + dx])
        all_sy.extend([sy - ssd, sy + ssd, sy + dy])
        ax_c.errorbar(
            [ex], [sy],
            xerr=[esd], yerr=[ssd],
            fmt=mk,
            color=col,
            markersize=(7.5 if mk == "*" else 5.5),
            lw=1.1,
            capsize=2.5,
            zorder=5 if pk in ("gnn", "full_linear") else 4,
        )
        t_col = es.C_BURGUNDY if pk == "gnn" else es.INK
        if use_arrow:
            ax_c.annotate(
                disp,
                xy=(ex, sy),
                xytext=(ex + dx, sy + dy),
                fontsize=9.0,
                color=t_col,
                ha=ha_c,
                va="center",
                arrowprops={"arrowstyle": "-", "color": es.SEP_LINE, "lw": 0.8},
                zorder=6,
            )
        else:
            ax_c.text(ex + dx, sy + dy, disp, fontsize=9.0, color=t_col, ha=ha_c, va="center", zorder=6)

    ax_c.set_xlim(min(-10.0, min(all_ex) - 18.0), max(all_ex) + 46.0)
    ax_c.set_ylim(max(0.0, min(all_sy) - 210.0), max(all_sy) + 260.0)
    ax_c.set_xlabel(r"Mean applied input energy $E_{\mathrm{app}}$ ($\pm 1$ SD)")
    ax_c.set_ylabel(r"State cost $3\,\mathrm{ISE} + 12\,||x(T)||_2^2$")
    ax_c.legend(loc="upper right", fontsize=9.0, handlelength=1.5)

    es.save_editorial_png(fig, out_path)


def main() -> None:
    results_dir = ROOT / "results"
    assets_dir = ROOT / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    bench = json.loads((results_dir / "benchmark_summary.json").read_text(encoding="utf-8"))
    holdouts = json.loads((results_dir / "neural_pinning_holdouts.json").read_text(encoding="utf-8"))
    inf_path = results_dir / "holdout_paired_inference.json"
    inference = (
        json.loads(inf_path.read_text(encoding="utf-8"))
        if inf_path.exists()
        else compute_holdout_inference(results_dir)
    )

    build_network_topology_figure(
        bench["experiment_2_reaction_cascade_structural"],
        assets_dir / "network_control_topology.png",
    )
    build_driver_scaling_figure(
        bench["experiment_1_scaling_law"],
        inference,
        assets_dir / "driver_scaling_law.png",
    )
    build_actuator_submodular_figure(
        bench["experiment_3_submodular_gramian"],
        assets_dir / "actuator_submodular_benchmark.png",
        inference=inference,
    )
    build_neural_pinning_figure(
        holdouts,
        inference,
        results_dir,
        assets_dir / "neural_pinning_trajectories.png",
    )


if __name__ == "__main__":
    main()
