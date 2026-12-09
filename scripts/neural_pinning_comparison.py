"""Train or replay the fixed synthetic-graph feedback comparison for benchmark 4.

    python -m scripts.neural_pinning_comparison
    python -m scripts.neural_pinning_comparison --replay
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
import torch
from torch import nn

from netcontrol import (
    build_continuous_system_matrix,
    reaction_cascade_network,
    select_actuators_baseline,
    select_actuators_submodular,
    solve_lqr_controller,
    verify_pbh_controllability,
)
from netcontrol.gramian_lqr import build_input_matrix
from netcontrol.neural_pinning import (
    GraphNeuralPinningController,
    build_structural_features,
    fit_pinning_feedback,
    rollout_pinning_torch,
    sampled_pinning_metrics,
    training_initial_states,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"
RECORDS = "neural_pinning_holdouts.json"
WEIGHTS = "neural_feedback_weights.npz"
T, STEPS = 4.0, 80
T_LONG, STEPS_LONG = 20.0, 400
Q, R, QF = 3.0, 0.08, 12.0
CAP, SEED = 6.0, 2026
EPOCHS, LR = 80, 0.035
SPLITS = {"original_10": (9090, 10), "additional_80": (16219, 80)}
OOD_SPLITS = {
    "ood_small": (30001, 20, 0.05, 0.25),
    "ood_large": (30002, 20, 3.5, 6.0),
    "ood_negative": (30003, 20, -3.0, -1.0),
    "ood_mixed_sign": (30004, 20, -3.0, 3.0),
}
LABELS = {
    "uncontrolled": "Uncontrolled cascade",
    "random_proportional": "Random actuators + proportional",
    "proportional": "Gramian selection + proportional",
    "care": "CARE LQR",
    "finite_lqr": "Finite-horizon LQR",
    "local_linear": "Trained one-hop linear",
    "local_affine": "Trained one-hop affine",
    "full_linear": "Trained full-state linear",
    "self_only": "Self-only neural",
    "gnn": "One-hop GNN",
}


class BoundedLinear(nn.Module):
    """Zero-bias bounded linear feedback respecting an explicit observation mask."""

    def __init__(self, gain: torch.Tensor, mask: torch.Tensor):
        super().__init__()
        self.gain = nn.Parameter(gain.clone())
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CAP * torch.tanh(-(x @ (self.gain * self.mask).T) / CAP)


class BoundedAffine(nn.Module):
    """Bounded affine feedback (linear mask + per-actuator learnable bias)."""

    def __init__(self, gain: torch.Tensor, mask: torch.Tensor):
        super().__init__()
        self.gain = nn.Parameter(gain.clone())
        self.bias = nn.Parameter(torch.zeros(gain.shape[0], dtype=gain.dtype))
        self.register_buffer("mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return CAP * torch.tanh((-(x @ (self.gain * self.mask).T) + self.bias) / CAP)


class FiniteHorizonLQRPolicy:
    """Stateless, reusable step-indexed bounded finite-horizon Riccati LQR policy."""

    accepts_step_index = True

    def __init__(self, schedule: torch.Tensor, u_max: float = CAP):
        self.schedule = schedule
        self.u_max = float(u_max)

    def __call__(self, x: torch.Tensor, step_idx: int = 0) -> torch.Tensor:
        idx = min(max(int(step_idx), 0), self.schedule.shape[0] - 1)
        gain = self.schedule[idx]
        return self.u_max * torch.tanh(-(x @ gain.T) / self.u_max)


def finite_horizon_gains(A: np.ndarray, B: np.ndarray, horizon: float = T, steps: int = STEPS) -> torch.Tensor:
    """Riccati gains at the controller sample times, integrating backwards from Qf."""
    n = A.shape[0]
    brb = B @ B.T / R
    eye = np.eye(n)

    def reverse_riccati(_, flat):
        P = flat.reshape(n, n)
        return (A.T @ P + P @ A - P @ brb @ P + Q * eye).ravel()

    solution = solve_ivp(
        reverse_riccati,
        (0.0, float(horizon)),
        (QF * eye).ravel(),
        method="DOP853",
        t_eval=np.linspace(0.0, float(horizon), int(steps) + 1),
        rtol=1e-10,
        atol=1e-11,
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    gains = [B.T @ flat.reshape(n, n) / R for flat in solution.y.T[::-1]]
    return torch.tensor(np.stack(gains), dtype=torch.float32)


def set_or_train_weights(models, A, pins, train_x, results_dir, replay):
    weights = results_dir / WEIGHTS
    if replay:
        with np.load(weights, allow_pickle=False) as archive:
            for name, model in models.items():
                model.load_state_dict({
                    k: torch.from_numpy(archive[f"{name}.{k}"])
                    for k in model.state_dict()
                })
                model.eval()
        return {}
    histories = {}
    arrays = {}
    for name, model in models.items():
        histories[name] = fit_pinning_feedback(
            model,
            A,
            pins,
            train_x,
            T,
            STEPS,
            EPOCHS,
            LR,
            Q,
            R,
            QF,
            "pollutant_cascade",
        )
        for k, value in model.state_dict().items():
            arrays[f"{name}.{k}"] = value.detach().numpy()
    with weights.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    weights.with_suffix(".tmp").replace(weights)
    return histories


def _model_set(graph, drivers, pins, gain):
    adj, features = build_structural_features(graph, drivers)
    masks = (adj[pins, :] > 0).float()
    models = {
        "local_linear": BoundedLinear(gain, masks),
        "local_affine": BoundedAffine(gain, masks),
        "full_linear": BoundedLinear(gain, torch.ones_like(masks)),
    }
    for name, messages in [("self_only", torch.eye(len(graph))), ("gnn", adj)]:
        torch.manual_seed(SEED)
        models[name] = GraphNeuralPinningController(len(graph), pins, messages, features, u_max=CAP)
    return models


def _evaluate_policy(controller, A, x0s, pins, horizon: float = T, steps: int = STEPS):
    with torch.no_grad():
        ts, xs, us = rollout_pinning_torch(A, x0s, pins, controller, horizon, steps)
    return ts.numpy(), xs.numpy(), us.numpy(), sampled_pinning_metrics(ts.numpy(), xs.numpy(), us.numpy(), Q, R, QF)


def _pack_split_rows(split_states: dict[str, torch.Tensor], metrics: dict[str, dict]) -> dict[str, list[dict]]:
    rows = {}
    start = 0
    for name, inputs in split_states.items():
        rows[name] = []
        for index, state in enumerate(inputs):
            scores = {}
            for method, values in metrics.items():
                scores[method] = {}
                for key, series in values.items():
                    val = float(series[start + index])
                    scores[method][key] = None if key == "settling_time" and np.isnan(val) else val
            rows[name].append({"index": index, "x0": state.tolist(), "scores": scores})
        start += len(inputs)
    return rows


def evaluate_feedback(results_dir: Path, replay: bool = False) -> dict:
    """Evaluate every policy on in-distribution, long-horizon (T=20), and OOD initial states."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / RECORDS
    previous = json.loads(path.read_text(encoding="utf8")) if replay else None
    weight_path = results_dir / WEIGHTS
    if replay and hashlib.sha256(weight_path.read_bytes()).hexdigest() != previous["protocol"]["weights_sha256"]:
        raise ValueError("The feedback weights do not match the recorded holdout experiment")

    torch.set_num_threads(1)
    graph = reaction_cascade_network(n=28, branch_factor=2.3, seed=SEED)
    n = len(graph)
    A = build_continuous_system_matrix(graph, damping=0.55, coupling=0.36)
    A32 = torch.tensor(A, dtype=torch.float32)

    # All 7 structural drivers are zero-in-degree roots; include ALL 7 inside budget K=8
    # so the controlled 28-node network is 28/28 PBH structurally controllable.
    drivers = sorted(v for v in graph if graph.in_degree(v) == 0)
    pins, _ = select_actuators_submodular(A, budget_k=8, horizon=2.5, mandatory_nodes=drivers)
    pbh_ok, pbh_rank = verify_pbh_controllability(graph, pins, seed=SEED)
    if not pbh_ok or pbh_rank != n:
        raise RuntimeError(f"Expected 28/28 PBH controllability on pinned nodes {pins}, got {pbh_rank}/{n}")

    rand_pins, _ = select_actuators_baseline(graph, A, budget_k=8, strategy="random", seed=99)
    _, rand_pbh_rank = verify_pbh_controllability(graph, rand_pins, seed=SEED)

    B = build_input_matrix(n, pins)
    K_np, _ = solve_lqr_controller(A, B, q_weight=Q, r_weight=R)
    K = torch.tensor(K_np, dtype=torch.float32)
    schedule_t4 = finite_horizon_gains(A, B, horizon=T, steps=STEPS)
    schedule_t20 = finite_horizon_gains(A, B, horizon=T_LONG, steps=STEPS_LONG)

    xref = np.random.default_rng(SEED).uniform(1.2, 2.8, n)
    train_x = training_initial_states(xref, 8, SEED)
    models = _model_set(graph, drivers, pins, K)
    histories = set_or_train_weights(models, A32, pins, train_x, results_dir, replay)

    def bounded(raw: torch.Tensor) -> torch.Tensor:
        return CAP * torch.tanh(raw / CAP)

    policies_t4 = {
        "uncontrolled": lambda x: torch.zeros(x.shape[0], len(pins)),
        "random_proportional": lambda x: bounded(-2.4 * x[:, rand_pins]),
        "proportional": lambda x: bounded(-2.4 * x[:, pins]),
        "care": lambda x: bounded(-x @ K.T),
        "finite_lqr": FiniteHorizonLQRPolicy(schedule_t4, u_max=CAP),
        **models,
    }
    policies_t20 = {
        **policies_t4,
        "finite_lqr": FiniteHorizonLQRPolicy(schedule_t20, u_max=CAP),
    }

    # 1. Primary in-distribution splits (T = 4.0)
    split_states = {"reference_in_training": train_x[:1]}
    for name, (seed, count) in SPLITS.items():
        states = np.random.default_rng(seed).uniform(1.0, 3.0, (count, n))
        split_states[name] = torch.tensor(states, dtype=torch.float32)
    cat_states = torch.cat(list(split_states.values()))
    primary_metrics = {
        name: _evaluate_policy(ctrl, A32, cat_states, rand_pins if name == "random_proportional" else pins, T, STEPS)[3]
        for name, ctrl in policies_t4.items()
    }
    rows = _pack_split_rows(split_states, primary_metrics)

    # 2. Out-of-distribution (OOD) initial-state splits (T = 4.0, 20 trials each)
    ood_states = {}
    for name, (seed, count, lo, hi) in OOD_SPLITS.items():
        states = np.random.default_rng(seed).uniform(lo, hi, (count, n))
        ood_states[name] = torch.tensor(states, dtype=torch.float32)
    cat_ood = torch.cat(list(ood_states.values()))
    ood_metrics = {
        name: _evaluate_policy(ctrl, A32, cat_ood, rand_pins if name == "random_proportional" else pins, T, STEPS)[3]
        for name, ctrl in policies_t4.items()
    }
    ood_rows = _pack_split_rows(ood_states, ood_metrics)

    # 3. Long-horizon stability evaluation (T = 20.0, dt = 0.05, 400 steps on original_10)
    long_x0 = split_states["original_10"]
    idx_t4 = int(round(4.0 / (T_LONG / STEPS_LONG)))
    idx_t10 = int(round(10.0 / (T_LONG / STEPS_LONG)))
    idx_t20 = STEPS_LONG
    long_horizon_policies = {}
    for name, ctrl in policies_t20.items():
        act_pins = rand_pins if name == "random_proportional" else pins
        _, xs_long, _, met_long = _evaluate_policy(ctrl, A32, long_x0, act_pins, T_LONG, STEPS_LONG)
        norms = np.linalg.norm(xs_long, axis=2)  # (401, 10)
        settled_mask = ~np.isnan(met_long["settling_time"])
        long_horizon_policies[name] = {
            "mean_norm_t4": float(np.mean(norms[idx_t4])),
            "mean_norm_t10": float(np.mean(norms[idx_t10])),
            "mean_norm_t20": float(np.mean(norms[idx_t20])),
            "max_norm_t20": float(np.max(norms[idx_t20])),
            "mean_total_j": float(np.mean(met_long["total_j"])),
            "mean_applied_input_energy": float(np.mean(met_long["applied_input_energy"])),
            "min_coordinate": float(np.min(met_long["minimum_coordinate"])),
            "settled_count": int(np.sum(settled_mask)),
            "n_trials": int(long_x0.shape[0]),
            "diverged_count": int(np.sum(~np.isfinite(norms[idx_t20]) | (norms[idx_t20] > 1.5 * norms[idx_t4]))),
        }

    protocol = {
        "graph": "reaction_cascade_network(n=28, branch_factor=2.3, seed=2026)",
        "linear_dynamics": {"damping": 0.55, "coupling": 0.36},
        "regime": "pollutant_cascade",
        "driver_indicator_nodes": drivers,
        "pinned_nodes": pins,
        "pbh_controllable_pinned": bool(pbh_ok),
        "pbh_rank_pinned": int(pbh_rank),
        "random_pinned_nodes": rand_pins,
        "pbh_rank_random_pinned": int(rand_pbh_rank),
        "selection": (
            "Greedy logdet at T=2.5 with all 7 structural root drivers mandatory "
            "(28/28 PBH controllable); input columns follow actuator selection order."
        ),
        "training_seed": SEED,
        "training_initial_states": train_x.tolist(),
        "test_uniform_interval": [1.0, 3.0],
        "test_seeds": {k: seed for k, (seed, _) in SPLITS.items()},
        "ood_specs": {
            k: {"seed": seed, "n": count, "interval": [lo, hi]}
            for k, (seed, count, lo, hi) in OOD_SPLITS.items()
        },
        "horizon": T,
        "steps": STEPS,
        "long_horizon": T_LONG,
        "long_horizon_steps": STEPS_LONG,
        "long_horizon_finite_lqr_note": (
            "Finite-horizon LQR uses a horizon-matched Riccati schedule (T=20.0, 400 steps) "
            "for the T=20 stability evaluation; all learned policies use frozen T=4 weights."
        ),
        "q_state": Q,
        "r_control": R,
        "q_terminal": QF,
        "u_max": CAP,
        "training": (
            f"{EPOCHS} Adam epochs, initial lr={LR} with CosineAnnealingLR (eta_min={LR * 0.05:.4g}), "
            "gradient norm clipped to 5; best training-ensemble checkpoint restored for all five trained policies."
        ),
        "linear_training": (
            "Initialized from CARE; local_linear (1-hop, zero bias), local_affine (1-hop, learnable bias), "
            "and full_linear (28-state, zero bias), all with smooth tanh actuation."
        ),
        "neural_training": (
            "Identical initialization, architecture, and static node features; "
            "self_only replaces the message matrix by I before training; GNN uses 1-hop neighborhood-norm equilibrium gating."
        ),
        "weights": WEIGHTS,
        "weights_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
        "precision": "CPU float32 fixed-step RK4 with zero-order-held controls; metrics accumulated in float64",
        "quadrature": (
            "J uses exact piecewise-constant ZOH applied input energy (sum_k dt_k ||u_k||^2) "
            "plus trapezoidal state ISE and terminal penalty; sampled trapezoidal control_energy is retained as diagnostic."
        ),
        "settling_time": "null when the state norm never settles below 15% of its initial value before the horizon.",
        "torch_version": str(torch.__version__),
        "numpy_version": np.__version__,
    }
    record = {
        "protocol": protocol,
        "training_loss_history": histories,
        "splits": rows,
        "ood_eval": ood_rows,
        "long_horizon_T20": {
            "initial_states_split": "original_10",
            "horizon": T_LONG,
            "steps": STEPS_LONG,
            "policies": long_horizon_policies,
        },
    }
    if replay:
        verify_replay(previous["splits"], rows)
        if "ood_eval" in previous:
            verify_replay(previous["ood_eval"], ood_rows)
        if "long_horizon_T20" in previous:
            _verify_long_horizon_replay(previous["long_horizon_T20"]["policies"], long_horizon_policies)
        return previous
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
    temp.replace(path)
    return record


def _verify_long_horizon_replay(archived: dict, recomputed: dict) -> None:
    if archived.keys() != recomputed.keys():
        raise ValueError("Long-horizon replay policy names differ")
    for method, actual in recomputed.items():
        prior = archived[method]
        if actual.keys() != prior.keys():
            raise ValueError(f"Long-horizon replay fields differ for {method}")
        for key, value in actual.items():
            old = prior[key]
            if isinstance(value, int):
                if value != old:
                    raise ValueError(f"Long-horizon replay mismatch {method}/{key}: {value} vs {old}")
            else:
                np.testing.assert_allclose(value, old, rtol=2e-5, atol=1e-5, equal_nan=False, err_msg=f"T20/{method}/{key}")


def verify_replay(archived, recomputed):
    """Verify the full split, policy and metric inventories before comparing numbers."""
    if archived.keys() != recomputed.keys():
        raise ValueError("Replay split names differ")
    for name, actual_rows in recomputed.items():
        prior_rows = archived[name]
        if len(prior_rows) != len(actual_rows):
            raise ValueError(f"Replay split size differs: {name}")
        for prior, actual in zip(prior_rows, actual_rows):
            index = actual["index"]
            if prior.keys() != actual.keys() or prior["index"] != index:
                raise ValueError(f"Replay row identity differs: {name}/{index}")
            np.testing.assert_array_equal(actual["x0"], prior["x0"])
            if prior["scores"].keys() != actual["scores"].keys():
                raise ValueError(f"Replay policy names differ: {name}/{index}")
            for method, values in actual["scores"].items():
                previous = prior["scores"][method]
                if values.keys() != previous.keys():
                    raise ValueError(f"Replay metric fields differ: {name}/{index}/{method}")
                for field, value in values.items():
                    old = previous[field]
                    where = f"{name}/{index}/{method}/{field}"
                    if old is None or value is None:
                        if value is not old:
                            raise ValueError(f"Replay missing value differs: {where}")
                    else:
                        np.testing.assert_allclose(
                            value, old, rtol=2e-5, atol=1e-5, equal_nan=False, err_msg=where
                        )


def mean_metric(rows, method, field):
    return float(np.mean([row["scores"][method][field] for row in rows]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="load archived policy weights and verify all per-initial-state costs",
    )
    args = parser.parse_args()
    evaluate_feedback(RESULTS, replay=args.replay)
    print("Replayed archived trials." if args.replay else f"Saved weights and trials in {RESULTS}.")
