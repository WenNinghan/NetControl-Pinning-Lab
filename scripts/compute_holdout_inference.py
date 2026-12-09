"""Compute paired non-parametric statistical inference on held-out pinning trials
and compile exact summary metrics from benchmark_summary.json.

Reads (without modifying):
  - results/neural_pinning_holdouts.json
  - results/benchmark_summary.json
Writes (when write=True):
  - results/holdout_paired_inference.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Sequence

import networkx as nx
import numpy as np
from scipy.optimize import brentq
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from netcontrol import (
    analyze_structural_controllability,
    exact_lsb_er_driver_fraction,
    minimum_energy_trajectory,
    verify_pbh_controllability,
    verify_pbh_input_placement,
)
from netcontrol.editorial_style import holm_adjust, paired_bootstrap_ci
from netcontrol.gramian_lqr import build_input_matrix


POLICY_LABELS = {
    "uncontrolled": "Uncontrolled cascade",
    "random_proportional": "Random actuators + proportional",
    "proportional": "Greedy actuators + proportional",
    "care": "Steady-state CARE-LQR",
    "finite_lqr": "Finite-horizon Riccati LQR",
    "local_linear": "Local linear feedback (1-hop, zero bias)",
    "local_affine": "Local affine feedback (1-hop, with bias)",
    "full_linear": "Full-state linear feedback",
    "self_only": "Self-only neural controller",
    "gnn": "1-hop GNN",
}

PRIMARY_CONTRASTS = [
    (
        "gnn_minus_local_linear",
        "gnn",
        "local_linear",
        "1-hop GNN minus Local linear feedback (identical 1-hop observation mask, zero bias)",
    ),
    (
        "gnn_minus_local_affine",
        "gnn",
        "local_affine",
        "1-hop GNN minus Local affine feedback (isolates nonlinear 1-hop message passing beyond bias)",
    ),
    (
        "full_linear_minus_gnn",
        "full_linear",
        "gnn",
        "Full-state linear feedback minus 1-hop GNN (cost of restricting 28-node state to 1-hop neighborhood)",
    ),
    (
        "gnn_minus_finite_lqr",
        "gnn",
        "finite_lqr",
        "1-hop GNN minus Finite-horizon Riccati LQR",
    ),
    (
        "gnn_minus_care",
        "gnn",
        "care",
        "1-hop GNN minus Steady-state CARE-LQR",
    ),
    (
        "gnn_minus_self_only",
        "gnn",
        "self_only",
        "1-hop GNN minus Self-only neural controller (isolates 1-hop neighbor message passing)",
    ),
    (
        "proportional_minus_random_proportional",
        "proportional",
        "random_proportional",
        "Greedy actuators + proportional minus Random actuators + proportional (8-actuator placement contrast)",
    ),
]


def _wilcoxon_two_sided(diff: np.ndarray) -> tuple[float, float, str]:
    """Run exact two-sided Wilcoxon signed-rank test when no ties/zeros; fallback to approx.

    For a two-sided test, orient `diff` so the majority sign is negative (`W_+ <= W_-`),
    evaluating the exact distribution in the lower tail to avoid float64 `1 - cdf`
    cancellation to `0.0` when all differences are positive.
    """
    if np.allclose(diff, 0.0):
        return 0.0, 1.0, "degenerate_zero"
    nonzero = diff[diff != 0.0]
    has_zeros = nonzero.size != diff.size
    has_ties = np.unique(np.abs(nonzero)).size != nonzero.size
    oriented = -diff if int(np.sum(diff > 0.0)) > int(np.sum(diff < 0.0)) else diff
    if not has_zeros and not has_ties:
        res = wilcoxon(oriented, alternative="two-sided", method="exact")
        return float(res.statistic), float(res.pvalue), "exact"
    res = wilcoxon(oriented, alternative="two-sided", method="approx")
    return float(res.statistic), float(res.pvalue), "asymptotic_normal"


def _evaluate_contrast_family(
    rows: list[dict],
    contrasts: Sequence[tuple[str, str, str, str]],
    field: str,
    n_boot: int = 10000,
    seed: int = 2026,
) -> list[dict]:
    records = []
    raw_ps = []
    for cid, pol_a, pol_b, desc in contrasts:
        va = np.array([r["scores"][pol_a][field] for r in rows], dtype=np.float64)
        vb = np.array([r["scores"][pol_b][field] for r in rows], dtype=np.float64)
        diff = va - vb
        mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(diff, n_boot=n_boot, seed=seed)
        wins_a_lower = int(np.sum(diff < 0.0))
        wins_a_higher = int(np.sum(diff > 0.0))
        stat, p_raw, w_method = _wilcoxon_two_sided(diff)
        raw_ps.append(p_raw)
        records.append({
            "contrast_id": cid,
            "policy_a": pol_a,
            "policy_b": pol_b,
            "description": desc,
            "metric": field,
            "n_trials": len(rows),
            "mean_a": float(np.mean(va)),
            "mean_b": float(np.mean(vb)),
            "mean_diff": mean_diff,
            "pct_diff_vs_b": float(100.0 * mean_diff / np.mean(vb)) if np.mean(vb) != 0 else None,
            "bootstrap_95ci": [ci_lo, ci_hi],
            "median_diff": float(np.median(diff)),
            "iqr_diff": [float(np.percentile(diff, 25)), float(np.percentile(diff, 75))],
            "min_diff": float(np.min(diff)),
            "max_diff": float(np.max(diff)),
            "a_lower_count": wins_a_lower,
            "a_higher_count": wins_a_higher,
            "win_fraction_a_lower": f"{wins_a_lower}/{len(rows)}",
            "wilcoxon_method": w_method,
            "wilcoxon_statistic": stat,
            "wilcoxon_p_raw": p_raw,
        })

    adj_full = holm_adjust(raw_ps)
    for rec, ph in zip(records, adj_full):
        rec["wilcoxon_p_holm"] = ph
    return records


def _summarize_policies(rows: list[dict]) -> dict[str, dict]:
    policies = list(rows[0]["scores"].keys())
    out: dict[str, dict] = {}
    for pol in policies:
        j_tot = np.array([r["scores"][pol]["total_j"] for r in rows], dtype=np.float64)
        j_run = np.array([r["scores"][pol]["running_j"] for r in rows], dtype=np.float64)
        j_term = j_tot - j_run
        ise = np.array([r["scores"][pol]["ise_state"] for r in rows], dtype=np.float64)
        e_app = np.array([r["scores"][pol]["applied_input_energy"] for r in rows], dtype=np.float64)
        e_smp = np.array([r["scores"][pol]["control_energy"] for r in rows], dtype=np.float64)
        t_nrm = np.array([r["scores"][pol]["terminal_norm"] for r in rows], dtype=np.float64)
        min_coords = np.array([r["scores"][pol]["minimum_coordinate"] for r in rows], dtype=np.float64)
        settled_cnt = sum(1 for r in rows if r["scores"][pol]["settling_time"] is not None)
        state_running_cost = 3.0 * ise
        out[pol] = {
            "label": POLICY_LABELS.get(pol, pol),
            "n_trials": len(rows),
            "total_j_mean": float(np.mean(j_tot)),
            "total_j_sd": float(np.std(j_tot)),
            "total_j_median": float(np.median(j_tot)),
            "total_j_p10_p90": [float(np.percentile(j_tot, 10)), float(np.percentile(j_tot, 90))],
            "running_j_mean": float(np.mean(j_run)),
            "state_cost_plus_terminal_mean": float(np.mean(state_running_cost + j_term)),
            "state_cost_plus_terminal_sd": float(np.std(state_running_cost + j_term)),
            "terminal_cost_mean": float(np.mean(j_term)),
            "ise_state_mean": float(np.mean(ise)),
            "applied_input_energy_mean": float(np.mean(e_app)),
            "applied_input_energy_sd": float(np.std(e_app)),
            "sampled_control_energy_mean": float(np.mean(e_smp)),
            "terminal_norm_mean": float(np.mean(t_nrm)),
            "min_coordinate": float(np.min(min_coords)),
            "negative_trajectories": int(np.sum(min_coords < -1e-6)),
            "settled_count": int(settled_cnt),
        }
    return out


def _compute_source_scc_overhead_series() -> dict:
    """Deterministic 120-node demonstration of dedicated (m + beta - alpha)/N vs shared m/N.

    Constructs 120-node directed networks with beta_c upstream zero-inflow 3-cycles feeding
    an intermediate reversible cycle and a 7-sink terminal out-star bottleneck (fixing m = 7
    while varying source-SCC overhead beta - alpha from 0 to 15, all verified PBH rank 120/120).
    """
    n_nodes = 120
    cycle_counts = [0, 2, 4, 6, 8, 10, 12, 16]
    records = []
    for beta_c in cycle_counts:
        g = nx.DiGraph()
        g.add_nodes_from(range(n_nodes))
        for c_idx in range(beta_c):
            b0 = 3 * c_idx
            g.add_edges_from([(b0, b0 + 1), (b0 + 1, b0 + 2), (b0 + 2, b0)])

        ring = list(range(3 * beta_c, 113))
        for i in range(len(ring)):
            g.add_edge(ring[i], ring[(i + 1) % len(ring)])
        for c_idx in range(beta_c):
            g.add_edge(3 * c_idx, ring[c_idx % len(ring)])
        for s_node in range(113, 120):
            g.add_edge(ring[-1], s_node)

        sc = analyze_structural_controllability(g)
        ok_ded, rk_ded = verify_pbh_controllability(g, sc.driver_nodes, seed=42)
        ok_shr, rk_shr = verify_pbh_input_placement(g, sc.shared_input_sites, seed=42)
        if not (ok_ded and rk_ded == n_nodes):
            raise RuntimeError(f"Dedicated PBH check failed for beta_c={beta_c}: {rk_ded}/{n_nodes}")
        if not (ok_shr and rk_shr == n_nodes):
            raise RuntimeError(f"Shared PBH check failed for beta_c={beta_c}: {rk_shr}/{n_nodes}")

        m_def = sc.n_nodes - len(sc.matching_pairs)
        shared_ch = sc.minimum_input_channels
        ded_sites = sc.n_drivers
        records.append({
            "n_cyclic_source_sccs": beta_c,
            "n_total_source_sccs_beta": len(sc.source_components),
            "matching_deficiency_m": int(m_def),
            "minimum_shared_channels": int(shared_ch),
            "minimum_dedicated_sites": int(ded_sites),
            "source_scc_overhead_sites": int(ded_sites - shared_ch),
            "shared_fraction": round(shared_ch / n_nodes, 6),
            "dedicated_fraction": round(ded_sites / n_nodes, 6),
            "overhead_fraction": round((ded_sites - shared_ch) / n_nodes, 6),
            "pbh_rank_dedicated": int(rk_ded),
            "pbh_rank_shared": int(rk_shr),
        })
    return {
        "n_nodes": n_nodes,
        "description": (
            "120-node networks with beta_c upstream zero-inflow 3-cycles feeding an intermediate "
            "ring and a 7-sink terminal bottleneck (m = 7 shared channels constant at 5.83%, while "
            "dedicated sites m + beta - alpha increase from 7 to 22; all PBH verified 120/120)."
        ),
        "series": records,
    }


def _summarize_benchmarks(bench: dict) -> dict:
    e1 = bench["experiment_1_scaling_law"]
    n_nodes = e1["n_nodes"]
    k_vals = e1["k_values"]
    families = [
        "Scale-Free (γ=2.2, Heterogeneous)",
        "Scale-Free (γ=2.8, Moderate)",
        "Erdős–Rényi (Random)",
    ]
    scaling_curves = {}
    for fam in families:
        pts = []
        for kv in k_vals:
            ts = [t for t in e1["trials"] if t["family"] == fam and float(t["target_mean_out_degree"]) == float(kv)]
            ch = np.array([t["minimum_input_channels"] / n_nodes for t in ts], dtype=float)
            ded = np.array([t["minimum_dedicated_sites"] / n_nodes for t in ts], dtype=float)
            pts.append({
                "target_mean_out_degree": kv,
                "shared_fraction_mean": float(np.mean(ch)),
                "shared_fraction_sd": float(np.std(ch)),
                "dedicated_fraction_mean": float(np.mean(ded)),
                "dedicated_fraction_sd": float(np.std(ded)),
                "overhead_mean": float(np.mean(ded - ch)),
            })
        scaling_curves[fam] = pts

    # Dynamically compute actual source-SCC and beta - alpha counts across all 120 trials
    trials = e1["trials"]
    n_total_trials = len(trials)
    n_nonsingleton_scc_trials = sum(1 for t in trials if int(t.get("n_nonsingleton_source_sccs", 0)) > 0)
    n_positive_beta_minus_alpha = sum(1 for t in trials if int(t.get("beta_minus_alpha", 0)) > 0)
    n_dedicated_gt_shared = sum(
        1 for t in trials if int(t["minimum_dedicated_sites"]) > int(t["minimum_input_channels"])
    )

    er_k4_pt = next(
        pt for pt in scaling_curves["Erdős–Rényi (Random)"] if float(pt["target_mean_out_degree"]) == 4.0
    )
    er_k4_observed_mean = float(er_k4_pt["shared_fraction_mean"])
    exp_neg_k_ref = [float(np.exp(-kv)) for kv in k_vals]
    lsb_cavity_ref = [exact_lsb_er_driver_fraction(kv) for kv in k_vals]

    e2 = bench["experiment_2_reaction_cascade_structural"]
    e3 = bench["experiment_3_submodular_gramian"]

    # Compute exact equal-tolerance crossover tau* between CELF Greedy and Out-Degree at K=10
    # directly from the recorded Exp 3 matrix, initial state, and selected nodes.
    A30 = np.asarray(e3["system_matrix"], dtype=float)
    x0_30 = np.asarray(e3["initial_state"], dtype=float)
    xf_30 = np.asarray(e3["target_state"], dtype=float)
    horizon_30 = float(e3["protocol"]["horizon"])
    ridge_30 = float(e3["protocol"]["steering_ridge"])
    sel_g = e3["budget_10_comparison"]["Submodular Greedy"]["selected_nodes"]
    sel_o = e3["budget_10_comparison"]["Out-Degree Hubs"]["selected_nodes"]
    Bg = build_input_matrix(len(A30), sel_g)
    Bo = build_input_matrix(len(A30), sel_o)

    def _energy_diff(tau: float) -> float:
        eg = minimum_energy_trajectory(A30, Bg, x0_30, xf_30, horizon_30, reg=ridge_30, endpoint_tolerances=(tau,))
        eo = minimum_energy_trajectory(A30, Bo, x0_30, xf_30, horizon_30, reg=ridge_30, endpoint_tolerances=(tau,))
        return float(eg["tolerance_comparison"][0]["input_energy"] - eo["tolerance_comparison"][0]["input_energy"])

    tau_cross = float(brentq(_energy_diff, 0.45, 0.50))
    e_cross = float(
        minimum_energy_trajectory(A30, Bg, x0_30, xf_30, horizon_30, reg=ridge_30, endpoint_tolerances=(tau_cross,))[
            "tolerance_comparison"
        ][0]["input_energy"]
    )

    k10_summary = {}
    for strat, row in e3["budget_10_comparison"].items():
        t_map = {
            f"{c['tolerance']:.2f}": c["input_energy"]
            for c in row["tolerance_comparison"]
        }
        k10_summary[strat] = {
            "normalized_log_det": float(row["normalized_log_det"]),
            "reachability_rank": int(row["reachability_rank"]),
            "invertible_rank": int(row.get("invertible_rank", row["reachability_rank"])),
            "input_energy": float(row["input_energy"]),
            "terminal_error": float(row["terminal_error"]),
            "simulated_terminal_error": float(row.get("simulated_terminal_error", row["terminal_error"])),
            "regularized_objective": float(row["regularized_objective"]),
            "exact_target_energy": None if row["exact_target_energy"] is None else float(row["exact_target_energy"]),
            "minimum_terminal_error": float(row["minimum_terminal_error"]),
            "equal_tolerance_energy": t_map,
        }

    return {
        "driver_scaling_120": {
            "n_nodes": n_nodes,
            "n_trials_per_point": e1["n_trials_per_family_per_degree"],
            "n_total_trials": n_total_trials,
            "k_values": k_vals,
            "exp_neg_k_reference": exp_neg_k_ref,
            "lsb_cavity_exact_reference": lsb_cavity_ref,
            "er_k4_observed_mean": er_k4_observed_mean,
            "exp_neg_k_ref_k4": float(np.exp(-4.0)),
            "lsb_cavity_exact_k4": exact_lsb_er_driver_fraction(4.0),
            "n_trials_with_nonsingleton_source_scc": n_nonsingleton_scc_trials,
            "n_trials_with_positive_beta_minus_alpha": n_positive_beta_minus_alpha,
            "n_trials_with_dedicated_gt_shared": n_dedicated_gt_shared,
            "ensembles": scaling_curves,
            "random_ensemble_overhead_note": (
                f"Across all {n_total_trials} ER and Goh-Kahng-Kim Scale-Free realizations, "
                f"{n_nonsingleton_scc_trials}/{n_total_trials} graphs contain non-singleton source SCCs "
                f"and {n_positive_beta_minus_alpha}/{n_total_trials} graphs have beta - alpha = 1 "
                "(specifically full-graph strongly connected realizations with perfect matching m = 0, beta = 1, alpha = 0). "
                f"Because shared channels carry the lower bound max(1, m), dedicated sites exceed shared channels "
                f"in {n_dedicated_gt_shared}/{n_total_trials} realizations."
            ),
            "cyclic_source_scc_overhead": _compute_source_scc_overhead_series(),
        },
        "topology_cascade_32": {
            "n_nodes": e2["n_nodes"],
            "n_edges": e2["n_edges"],
            "n_drivers_dedicated": e2["n_drivers"],
            "minimum_input_channels_shared": e2["minimum_input_channels"],
            "pbh_rank": e2["pbh_rank"],
            "edge_counts": e2["edge_counts"],
            "two_disjoint_cycles_control": e2["two_disjoint_cycles_control"],
        },
        "actuator_selection_30": {
            "n_nodes": e3["protocol"]["nodes"],
            "budgets": e3["budgets"],
            "k10_comparison": k10_summary,
            "greedy_vs_out_degree_crossover": {
                "crossover_tolerance_l2": round(tau_cross, 6),
                "crossover_input_energy": round(e_cross, 4),
                "tau_0.45_greedy_energy": round(k10_summary["Submodular Greedy"]["equal_tolerance_energy"]["0.45"], 4),
                "tau_0.45_out_degree_energy": round(k10_summary["Out-Degree Hubs"]["equal_tolerance_energy"]["0.45"], 4),
                "tau_0.50_greedy_energy": round(k10_summary["Submodular Greedy"]["equal_tolerance_energy"]["0.50"], 4),
                "tau_0.50_out_degree_energy": round(k10_summary["Out-Degree Hubs"]["equal_tolerance_energy"]["0.50"], 4),
            },
        },
    }


def compute_holdout_inference(results_dir: Path | None = None, write: bool = True) -> dict:
    res_dir = results_dir or (ROOT / "results")
    holdout_path = res_dir / "neural_pinning_holdouts.json"
    bench_path = res_dir / "benchmark_summary.json"

    holdouts = json.loads(holdout_path.read_text(encoding="utf-8"))
    bench = json.loads(bench_path.read_text(encoding="utf-8"))

    orig_10 = holdouts["splits"]["original_10"]
    add_80 = holdouts["splits"]["additional_80"]
    pooled_90 = orig_10 + add_80

    forest_vs_local_specs = [
        ("full_linear_vs_local_linear", "full_linear", "local_linear", "Full-state linear minus Local linear"),
        ("gnn_vs_local_linear", "gnn", "local_linear", "1-hop GNN minus Local linear"),
        ("local_affine_vs_local_linear", "local_affine", "local_linear", "Local affine (bias) minus Local linear"),
        ("finite_lqr_vs_local_linear", "finite_lqr", "local_linear", "Finite-horizon LQR minus Local linear"),
        ("care_vs_local_linear", "care", "local_linear", "Steady-state CARE-LQR minus Local linear"),
        ("self_only_vs_local_linear", "self_only", "local_linear", "Self-only NN minus Local linear"),
    ]

    local_gap_80 = (
        np.mean([r["scores"]["local_linear"]["total_j"] for r in add_80])
        - np.mean([r["scores"]["full_linear"]["total_j"] for r in add_80])
    )
    gnn_gain_80 = (
        np.mean([r["scores"]["local_linear"]["total_j"] for r in add_80])
        - np.mean([r["scores"]["gnn"]["total_j"] for r in add_80])
    )

    proto = holdouts["protocol"]
    pinned_nodes = proto["pinned_nodes"]
    rand_pins = proto["random_pinned_nodes"]

    ood_summaries = {
        split_name: _summarize_policies(split_rows)
        for split_name, split_rows in holdouts.get("ood_eval", {}).items()
    }

    payload = {
        "metadata": {
            "source_holdout_file": "results/neural_pinning_holdouts.json",
            "source_holdout_sha256": hashlib.sha256(holdout_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
            "source_benchmark_file": "results/benchmark_summary.json",
            "bootstrap_resamples": 10000,
            "bootstrap_seed": 2026,
            "confidence_level": 0.95,
            "paired_test": (
                "Exact two-sided Wilcoxon signed-rank test (with fallback to asymptotic normal if ties/zeros) "
                "and full-precision Holm-Bonferroni step-down multiplicity adjustment"
            ),
            "available_policies": list(add_80[0]["scores"].keys()),
            "pbh_controllable_pinned": bool(proto.get("pbh_controllable_pinned", False)),
            "pbh_rank_pinned": int(proto.get("pbh_rank_pinned", 0)),
            "gnn_random_actuators_present": False,
            "actuator_placement_contrast_note": (
                f"neural_pinning_holdouts.json evaluates greedy actuators {pinned_nodes} "
                f"(covering all {len(proto['driver_indicator_nodes'])} structural roots; PBH {proto.get('pbh_rank_pinned', 28)}/28) "
                f"vs. random actuators {rand_pins} under identical bounded proportional feedback "
                "('proportional' vs. 'random_proportional'); all learned neural/linear/affine controllers share the fixed 8 greedy actuators."
            ),
            "gnn_fraction_of_global_linear_gap_recovered_80": (
                round(float(gnn_gain_80 / local_gap_80), 6) if local_gap_80 != 0.0 else None
            ),
        },
        "policy_summaries": {
            "original_10": _summarize_policies(orig_10),
            "additional_80": _summarize_policies(add_80),
            "pooled_90": _summarize_policies(pooled_90),
        },
        "ood_policy_summaries": ood_summaries,
        "long_horizon_T20": holdouts.get("long_horizon_T20", {}),
        "paired_contrasts": {
            "additional_80": {
                "total_j": _evaluate_contrast_family(add_80, PRIMARY_CONTRASTS, "total_j"),
                "applied_input_energy": _evaluate_contrast_family(
                    add_80, PRIMARY_CONTRASTS, "applied_input_energy"
                ),
            },
            "pooled_90": {
                "total_j": _evaluate_contrast_family(pooled_90, PRIMARY_CONTRASTS, "total_j"),
                "applied_input_energy": _evaluate_contrast_family(
                    pooled_90, PRIMARY_CONTRASTS, "applied_input_energy"
                ),
            },
        },
        "forest_vs_local_linear_80": _evaluate_contrast_family(
            add_80, forest_vs_local_specs, "total_j"
        ),
        "benchmark_exact_summaries": _summarize_benchmarks(bench),
    }

    if write:
        out_path = res_dir / "holdout_paired_inference.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    payload = compute_holdout_inference()
    print("Saved results/holdout_paired_inference.json")
    print("Primary N=80 total_j contrasts:")
    for c in payload["paired_contrasts"]["additional_80"]["total_j"]:
        lo, hi = c["bootstrap_95ci"]
        print(
            f"  {c['contrast_id']:38s}: mean={c['mean_diff']:8.3f} "
            f"[{lo:8.3f}, {hi:8.3f}] | wins={c['win_fraction_a_lower']} | "
            f"method={c['wilcoxon_method']} | p_holm={c['wilcoxon_p_holm']:.3e}"
        )


if __name__ == "__main__":
    main()
