"""
Controllability Gramian (Exact Van Loan Finite-Horizon & Hurwitz-Shifted Infinite-Horizon
Lyapunov), Minimum-Energy Optimal Control Trajectory, CELF Lazy Greedy Submodular Actuator
Selection, and Continuous-Time Algebraic Riccati LQR.
"""

from __future__ import annotations

import heapq
from typing import Any, Dict, List, Literal, Sequence, Tuple

import networkx as nx
import numpy as np
from scipy.linalg import expm, solve_continuous_are, solve_continuous_lyapunov
from scipy.optimize import brentq
from scipy.special import expit

from .structural import _sorted_nodes


def build_input_matrix(n_nodes: int, actuator_nodes: Sequence[int]) -> np.ndarray:
    """Create B matrix in R^{N x M} with unit columns at selected actuator nodes."""
    if n_nodes < 0:
        raise ValueError(f"n_nodes must be non-negative, got {n_nodes}")
    m = len(actuator_nodes)
    B = np.zeros((n_nodes, m), dtype=float)
    for j, node in enumerate(actuator_nodes):
        idx = int(node)
        if idx < 0 or idx >= n_nodes:
            raise ValueError(f"Actuator index {idx} out of bounds for n_nodes={n_nodes}")
        B[idx, j] = 1.0
    return B


def stabilize_hurwitz_matrix(
    A: np.ndarray,
    stability_margin: float = 1e-2,
) -> Tuple[np.ndarray, float]:
    """
    Ensure continuous-time Hurwitz stability (`max_k Re lambda_k(A_shift) <= -stability_margin`)
    prior to solving infinite-horizon Lyapunov equations `A W_c + W_c A^T + B B^T = 0`.

    Returns `(A_shifted, shift_amount)` where `A_shifted = A - shift_amount * I`.
    If `A` is already strictly Hurwitz with spectral abscissa `<= -stability_margin`,
    `shift_amount = 0.0` and `A` is returned unshifted.
    """
    if A.size == 0:
        return A.copy(), 0.0
    spectral_abscissa = float(np.max(np.real(np.linalg.eigvals(A))))
    if spectral_abscissa > -stability_margin:
        shift = spectral_abscissa + stability_margin
        return A - shift * np.eye(A.shape[0], dtype=float), float(shift)
    return A.copy(), 0.0


def compute_infinite_horizon_gramian(
    A: np.ndarray,
    B: np.ndarray,
    stability_margin: float = 1e-2,
) -> Tuple[np.ndarray, float]:
    """
    Compute the infinite-horizon Controllability Gramian solving the continuous-time
    Lyapunov equation:
        A_s W_c + W_c A_s^T + B B^T = 0
    after applying a minimal Hurwitz stability shift `A_s = A - shift * I` if `A` is
    marginally stable or unstable (since `W_c` is positive semidefinite iff `A_s` is Hurwitz).
    """
    n = A.shape[0]
    if n == 0 or B.size == 0:
        return np.zeros((n, n), dtype=float), 0.0
    A_s, shift = stabilize_hurwitz_matrix(A, stability_margin=stability_margin)
    W = solve_continuous_lyapunov(A_s, -(B @ B.T))
    W = 0.5 * (W + W.T)
    return W, shift


def compute_controllability_gramian(
    A: np.ndarray,
    B: np.ndarray,
    horizon: float = 2.0,
    n_steps: int = 80,
    method: Literal["van_loan", "simpson"] = "van_loan",
) -> np.ndarray:
    """
    Compute the finite-horizon Controllability Gramian:
        W_c(T) = int_0^T exp(A t) B B^T exp(A^T t) dt

    By default (`method="van_loan"`), uses Van Loan's (IEEE TAC, 1978) exact 2N x 2N block
    matrix exponential identity for machine-precision (~1e-15) quadrature-free evaluation:
        exp([[ -A, B B^T ], [ 0, A^T ]] * T) = [[ exp(-A T), exp(-A T) W_c(T) ], [ 0, exp(A^T T) ]]
        => W_c(T) = exp(A^T T)^T @ M_{12}.
    Also supports composite Simpson's 1/3 rule (`method="simpson"`, enforcing even `n_steps`).
    """
    n = A.shape[0]
    if n == 0 or B.size == 0 or horizon <= 0.0:
        return np.zeros((n, n), dtype=float)

    BBT = B @ B.T
    if method == "van_loan":
        # Van Loan (IEEE TAC, 1978, Algorithm 1): Scaling-and-squaring block exponential
        # Keeps ||A * h||_1 <= 0.5 on the base step to prevent exp(-A*T) conditioning loss
        norm_A = float(np.linalg.norm(A, ord=1))
        n_squarings = max(0, int(np.ceil(np.log2(max(1.0, 2.0 * norm_A * float(horizon))))))
        h = float(horizon) / float(2 ** n_squarings)

        block = np.zeros((2 * n, 2 * n), dtype=float)
        block[:n, :n] = -A
        block[:n, n:] = BBT
        block[n:, n:] = A.T
        exp_block = expm(block * h)
        m12 = exp_block[:n, n:]
        phi = exp_block[n:, n:].T  # exp(A * h)
        W = phi @ m12
        W = 0.5 * (W + W.T)

        for _ in range(n_squarings):
            W = W + phi @ W @ phi.T
            W = 0.5 * (W + W.T)
            phi = phi @ phi

        return W

    if method == "simpson":
        steps = max(2, int(n_steps))
        if steps % 2 == 1:
            steps += 1
        ts = np.linspace(0.0, horizon, steps + 1)
        dt = horizon / float(steps)

        W = np.zeros((n, n), dtype=float)
        for idx, t in enumerate(ts):
            weight = 1.0
            if 0 < idx < steps:
                weight = 4.0 if (idx % 2 == 1) else 2.0
            eat = expm(A * t)
            W += weight * (eat @ BBT @ eat.T)

        W *= dt / 3.0
        return 0.5 * (W + W.T)

    raise ValueError(f"Unsupported Gramian integration method: {method}")


def gramian_metrics(W: np.ndarray, reg: float = 1e-6) -> Dict[str, float]:
    """
    Compute energy-related spectral metrics of the Controllability Gramian, including both
    raw volumetric `log_det = log det(W_c + reg * I)` and the normalized non-negative
    monotone submodular gain `normalized_log_det = log det(I + reg^{-1} W_c) >= 0`.
    """
    if not np.isfinite(reg) or reg <= 0.0:
        raise ValueError(f"reg must be finite and strictly positive, got {reg}")
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError(f"W must be a square 2D matrix, got shape {W.shape}")
    n = W.shape[0]
    if n == 0:
        return {
            "lambda_min": 0.0,
            "lambda_max": 0.0,
            "trace": 0.0,
            "log_det": 0.0,
            "normalized_log_det": 0.0,
            "mean_inverse_eig": 0.0,
            "condition_number": 1.0,
        }
    eigvals = np.linalg.eigvalsh(W)
    eigvals_clipped = np.maximum(eigvals, 0.0)
    lam_min = float(eigvals_clipped[0])
    lam_max = float(eigvals_clipped[-1])
    trace_val = float(np.sum(eigvals_clipped))
    log_det = float(np.sum(np.log(eigvals_clipped + reg)))
    normalized_log_det = float(log_det - n * np.log(reg))
    avg_energy = float(np.mean(1.0 / (eigvals_clipped + reg)))
    cond_num = float((lam_max + reg) / (lam_min + reg))
    return {
        "lambda_min": lam_min,
        "lambda_max": lam_max,
        "trace": trace_val,
        "log_det": log_det,
        "normalized_log_det": normalized_log_det,
        "mean_inverse_eig": avg_energy,
        "condition_number": cond_num,
    }


def _reachability_factor(A: np.ndarray, B: np.ndarray, horizon: float) -> np.ndarray:
    """Square root L with W = L L.T; retain weak directions before squaring singular values."""
    n = A.shape[0]
    if n == 0 or horizon == 0 or not B.size:
        return np.empty((n, 0))
    # Scale the base interval to ||Ah||_1 <= 0.5 for Gauss-Legendre quadrature.
    scale = max(1.0, 2.0 * horizon * np.linalg.norm(A, ord=1))
    doublings = int(np.ceil(np.log2(scale)))
    h = horizon / 2**doublings
    nodes, weights = np.polynomial.legendre.leggauss(16)
    terms = [np.sqrt(w * h / 2) * (expm(A * ((z + 1) * h / 2)) @ B)
             for z, w in zip(nodes, weights)]
    factor = np.linalg.qr(np.column_stack(terms).T, mode="r").T
    phi = expm(A * h)
    for _ in range(doublings):
        # W(2h) = W(h) + exp(Ah) W(h) exp(Ah).T.
        combined = np.column_stack((factor, phi @ factor))
        factor = np.linalg.qr(combined.T, mode="r").T
        phi = phi @ phi
    return factor


def _matched_endpoint(tolerance, gains, coordinates, error_floor, numerical_atol):
    """Minimum continuous input energy subject to ||x(T)-xf|| <= tolerance."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Endpoint tolerances must be finite and nonnegative")
    record = {"tolerance": float(tolerance), "feasible": True}
    uncontrolled = float(np.hypot(error_floor, np.linalg.norm(coordinates)))
    if uncontrolled <= tolerance + numerical_atol:
        return {**record, "input_energy": 0.0, "terminal_error": uncontrolled}
    if tolerance + numerical_atol < error_floor:
        return {**record, "feasible": False, "input_energy": None, "terminal_error": None}
    if tolerance <= error_floor + numerical_atol:
        return {**record, "input_energy": float(np.linalg.norm(coordinates / gains)**2),
                "terminal_error": error_floor}

    # The terminal residual grows continuously from its floor to the free response
    # as the ridge weight moves from zero to infinity. Work in log space.
    log_eigenvalues = 2 * np.log(gains)

    def residual(log_ridge):
        residual_coordinates = expit(log_ridge - log_eigenvalues) * coordinates
        return float(np.hypot(error_floor, np.linalg.norm(residual_coordinates)))

    log_ridge = brentq(lambda v: residual(v) - tolerance,
                       float(log_eigenvalues.min() - 80), float(log_eigenvalues.max() + 80))
    input_coordinates = expit(log_eigenvalues - log_ridge) * (coordinates / gains)
    return {**record, "input_energy": float(np.linalg.norm(input_coordinates)**2),
            "terminal_error": residual(log_ridge)}


def minimum_energy_trajectory(
    A: np.ndarray,
    B: np.ndarray,
    x0: np.ndarray,
    xf: np.ndarray,
    horizon: float = 2.0,
    n_steps: int = 80,
    reg: float = 1e-6,
    endpoint_tolerances: Tuple[float, ...] = (),
) -> dict:
    """Unconstrained finite-horizon linear steering in continuous time.

    With reg > 0 minimize integral ||u||^2 dt + ||x(T)-xf||^2/reg.
    The legacy key energy now aliases input_energy (the actual input integral);
    its former, penalty-inclusive value is returned as regularized_objective.
    With reg == 0 enforce an exact endpoint and raise for an unreachable or
    numerically non-invertible target (modes below sqrt(eps) * sigma_max).
    Always computes and returns `simulated_terminal_error = ||x(T) - xf||_2`
    from the forward-integrated trajectory to guard against catastrophic cancellation.
    """
    if not np.isfinite(horizon) or not np.isfinite(reg) or horizon < 0 or reg < 0 or n_steps < 1:
        raise ValueError("Require horizon >= 0, reg >= 0 and n_steps >= 1")
    n = A.shape[0]
    m = B.shape[1] if B.ndim == 2 else 0
    if n == 0:
        ts = np.linspace(0.0, horizon, n_steps + 1)
        metric_reg = reg if reg > 0 else 1e-6
        return {
            "t": ts, "x": np.zeros((n_steps + 1, 0)), "u": np.zeros((n_steps + 1, m)),
            "energy": 0.0, "input_energy": 0.0,
            "terminal_error": 0.0, "simulated_terminal_error": 0.0,
            "terminal_penalty": 0.0, "regularized_objective": 0.0,
            "reachability_rank": 0, "rank_tolerance": 0.0,
            "invertible_rank": 0, "invertible_tolerance": 0.0,
            "conditioning_ok": True,
            "exact_target_reachable": True, "exact_target_energy": 0.0,
            "minimum_terminal_error": 0.0, "endpoint_numerical_atol": 0.0,
            "tolerance_comparison": [
                {"tolerance": float(tol), "feasible": True, "input_energy": 0.0, "terminal_error": 0.0}
                for tol in endpoint_tolerances
            ],
            "gramian_metric_regularization": metric_reg,
            "gramian_metrics": gramian_metrics(np.zeros((0, 0)), reg=metric_reg),
        }

    delta = xf - expm(A * horizon) @ x0
    factor = _reachability_factor(A, B, horizon)
    basis_full, values, _ = np.linalg.svd(factor, full_matrices=False)
    sigma_max = float(values.max()) if values.size else 0.0
    eps = np.finfo(float).eps
    rank_tol = max(factor.shape) * eps * sigma_max
    invertible_tol = float(np.sqrt(eps) * sigma_max)

    keep = values > rank_tol
    basis, gains = basis_full[:, keep], values[keep]
    coordinates = basis.T @ delta
    error_floor = float(np.linalg.norm(delta - basis @ coordinates))
    endpoint_atol = 64 * n * eps * float(np.linalg.norm(delta))
    subspace_reachable = error_floor <= endpoint_atol

    # Modes with sigma <= sqrt(eps) * sigma_max correspond to Gramian eigenvalues
    # lambda = sigma^2 <= eps * lambda_max and cannot be inverted safely in float64.
    inv_keep = values > invertible_tol
    inv_basis, inv_gains = basis_full[:, inv_keep], values[inv_keep]
    inv_coordinates = inv_basis.T @ delta
    inv_error_floor = float(np.linalg.norm(delta - inv_basis @ inv_coordinates))
    invertible_reachable = inv_error_floor <= endpoint_atol

    exact_energy = float(np.linalg.norm(inv_coordinates / inv_gains)**2) if invertible_reachable else None
    if reg == 0:
        if not subspace_reachable:
            raise ValueError("The exact target is outside the numerical reachable subspace")
        if not invertible_reachable:
            raise ValueError(
                "The exact target requires ill-conditioned Gramian modes below "
                "sqrt(eps) * sigma_max; use reg > 0 for numerically stable steering."
            )
        active_basis, active_gains, active_coords = inv_basis, inv_gains, inv_coordinates
        active_floor = inv_error_floor
    else:
        active_basis, active_gains, active_coords = basis, gains, coordinates
        active_floor = error_floor

    coefficients = active_coords / (active_gains**2 + reg)
    multiplier = active_basis @ coefficients
    input_energy = float(np.linalg.norm(active_gains * coefficients)**2)
    terminal_error = float(np.hypot(active_floor, np.linalg.norm(reg * coefficients)))
    terminal_penalty = terminal_error**2 / reg if reg > 0 else 0.0

    ts = np.linspace(0.0, horizon, n_steps + 1)
    dt = horizon / n_steps
    transition = expm(A * dt)
    step_gramian = compute_controllability_gramian(A, B, horizon=dt)
    costates = np.empty((n_steps + 1, n))
    costates[-1] = multiplier
    for idx in range(n_steps, 0, -1):
        costates[idx - 1] = transition.T @ costates[idx]
    xs = np.empty_like(costates)
    xs[0] = x0
    for idx in range(n_steps):
        xs[idx + 1] = transition @ xs[idx] + step_gramian @ costates[idx + 1]

    simulated_terminal_error = float(np.linalg.norm(xs[-1] - xf))
    ref_scale = max(1.0, float(np.linalg.norm(delta)), terminal_error)
    conditioning_ok = bool(abs(simulated_terminal_error - terminal_error) <= max(1e-5, 1e-3 * ref_scale))
    if reg == 0 and not conditioning_ok:
        raise ValueError(
            f"Simulated terminal error ({simulated_terminal_error:.3e}) diverged from "
            f"analytical residual ({terminal_error:.3e}) under reg=0 due to Gramian "
            "ill-conditioning; use reg > 0."
        )

    metric_reg = reg if reg > 0 else 1e-6
    return {
        "t": ts, "x": xs, "u": costates @ B,
        "energy": input_energy, "input_energy": input_energy,
        "terminal_error": terminal_error,
        "simulated_terminal_error": simulated_terminal_error,
        "terminal_penalty": terminal_penalty,
        "regularized_objective": input_energy + terminal_penalty,
        "reachability_rank": int(gains.size), "rank_tolerance": rank_tol,
        "invertible_rank": int(inv_gains.size), "invertible_tolerance": invertible_tol,
        "conditioning_ok": conditioning_ok,
        "exact_target_reachable": bool(invertible_reachable),
        "exact_target_energy": exact_energy,
        "minimum_terminal_error": error_floor, "endpoint_numerical_atol": endpoint_atol,
        "tolerance_comparison": [
            _matched_endpoint(tol, gains, coordinates, error_floor, endpoint_atol)
            for tol in endpoint_tolerances
        ],
        "gramian_metric_regularization": metric_reg,
        "gramian_metrics": gramian_metrics(factor @ factor.T, reg=metric_reg),
    }


def select_actuators_submodular(
    A: np.ndarray,
    budget_k: int,
    horizon: float = 2.0,
    reg: float = 1e-5,
    mandatory_nodes: List[int] | None = None,
    use_lazy: bool = True,
) -> Tuple[List[int], Dict[str, float]]:
    """
    Submodular greedy actuator selection maximizing the normalized Volumetric Controllability
    objective:
        tilde{F}(S) = log det(sum_{i in S} W_i(T) + reg * I) - log det(reg * I)
                    = log det(I + reg^{-1} W_c(S, T)) >= 0,   tilde{F}(emptyset) = 0.

    Because W_c(S, T) = sum_{i in S} W_i(T) is modular in S and X -> log det(X) is operator
    concave on the positive-definite cone, tilde{F}(S) is normalized, non-negative, monotone
    non-decreasing, and submodular (Summers, Cortesi & Lygeros, IEEE TCNS 2016). For an empty
    mandatory set, greedy attains tilde{F}(S_greedy) >= (1 - 1/e) tilde{F}(S*); when
    `mandatory_nodes` M is non-empty, the (1 - 1/e) approximation guarantee applies to the
    residual marginal gain tilde{F}(S cup M) - tilde{F}(M) over the remaining K - |M| slots.

    Uses CELF Lazy Greedy acceleration (Minoux, 1978) with a max-heap priority queue of
    marginal-gain upper bounds `Delta(i | S)` when `use_lazy=True`.
    """
    if not np.isfinite(reg) or reg <= 0.0:
        raise ValueError(f"reg must be finite and strictly positive, got {reg}")
    if not np.isfinite(horizon) or horizon < 0.0:
        raise ValueError(f"horizon must be finite and non-negative, got {horizon}")
    if budget_k < 0:
        raise ValueError(f"budget_k must be non-negative, got {budget_k}")

    n = A.shape[0]
    if mandatory_nodes:
        for node in mandatory_nodes:
            idx = int(node)
            if idx < 0 or idx >= n:
                raise ValueError(f"Mandatory node {idx} out of bounds for n={n}")

    budget_k = min(int(budget_k), n)
    if n == 0 or budget_k == 0:
        metrics = gramian_metrics(np.zeros((n, n), dtype=float), reg=reg)
        metrics["num_marginal_evals"] = 0.0
        return [], metrics

    single_gramians = [
        compute_controllability_gramian(A, build_input_matrix(n, [i]), horizon=horizon)
        for i in range(n)
    ]

    selected: List[int] = []
    W_sum = np.zeros((n, n), dtype=float)
    reg_eye = reg * np.eye(n, dtype=float)

    if mandatory_nodes:
        for node in mandatory_nodes:
            idx = int(node)
            if len(selected) < budget_k and idx not in selected:
                selected.append(idx)
                W_sum = W_sum + single_gramians[idx]

    def _logdet_psd(mat: np.ndarray) -> float:
        sign, val = np.linalg.slogdet(mat)
        return float(val) if sign > 0 else -1e9

    curr_val = _logdet_psd(W_sum + reg_eye)
    remaining = [i for i in range(n) if i not in selected]
    n_evals = 0

    if use_lazy and remaining and len(selected) < budget_k:
        # Min-heap over (-marginal_gain_upper_bound, candidate_node_idx, step_evaluated)
        heap: List[Tuple[float, int, int]] = []
        for cand in remaining:
            gain = _logdet_psd(W_sum + reg_eye + single_gramians[cand]) - curr_val
            n_evals += 1
            heapq.heappush(heap, (-gain, cand, 0))

        step_idx = 0
        while len(selected) < budget_k and heap:
            neg_gain, cand, eval_step = heapq.heappop(heap)
            if eval_step == step_idx:
                # Upper bound is exact at current step -> guaranteed argmax by submodularity!
                selected.append(cand)
                W_sum = W_sum + single_gramians[cand]
                curr_val = curr_val - neg_gain
                step_idx += 1
            else:
                new_val = _logdet_psd(W_sum + reg_eye + single_gramians[cand])
                n_evals += 1
                exact_gain = new_val - curr_val
                heapq.heappush(heap, (-exact_gain, cand, step_idx))
    else:
        while len(selected) < budget_k and remaining:
            best_node = remaining[0]
            best_val = -np.inf
            for cand in remaining:
                val = _logdet_psd(W_sum + reg_eye + single_gramians[cand])
                n_evals += 1
                if val > best_val:
                    best_val = val
                    best_node = cand
            selected.append(best_node)
            W_sum = W_sum + single_gramians[best_node]
            curr_val = best_val
            remaining.remove(best_node)

    metrics = gramian_metrics(W_sum, reg=reg)
    metrics["num_marginal_evals"] = float(n_evals)
    return selected, metrics


def select_actuators_baseline(
    G: nx.DiGraph,
    A: np.ndarray,
    budget_k: int,
    strategy: str = "out_degree",
    horizon: float = 2.0,
    reg: float = 1e-5,
    seed: int = 42,
) -> Tuple[List[Any], Dict[str, float]]:
    """
    Select k actuator nodes using classical network centrality heuristics
    ('out_degree', 'betweenness', 'pagerank', 'random') and evaluate Gramian metrics.
    Note: 'pagerank' runs on G.reverse() to rank upstream broadcast influence authority.
    """
    if not np.isfinite(reg) or reg <= 0.0:
        raise ValueError(f"reg must be finite and strictly positive, got {reg}")
    if not np.isfinite(horizon) or horizon < 0.0:
        raise ValueError(f"horizon must be finite and non-negative, got {horizon}")
    if budget_k < 0:
        raise ValueError(f"budget_k must be non-negative, got {budget_k}")

    nodes = _sorted_nodes(G)
    n = len(nodes)
    budget_k = min(int(budget_k), n)
    if n == 0 or budget_k == 0:
        return [], gramian_metrics(np.zeros((n, n), dtype=float), reg=reg)

    node_to_idx = {u: idx for idx, u in enumerate(nodes)}

    if strategy == "out_degree":
        scores = dict(G.out_degree(weight="weight"))
        ranked = sorted(nodes, key=lambda u: (-scores[u], node_to_idx[u]))
        selected = ranked[:budget_k]
    elif strategy == "betweenness":
        scores = nx.betweenness_centrality(G)
        ranked = sorted(nodes, key=lambda u: (-scores[u], node_to_idx[u]))
        selected = ranked[:budget_k]
    elif strategy == "pagerank":
        scores = nx.pagerank(G.reverse(copy=True))
        ranked = sorted(nodes, key=lambda u: (-scores[u], node_to_idx[u]))
        selected = ranked[:budget_k]
    elif strategy == "random":
        rng = np.random.default_rng(seed)
        chosen_idx = rng.choice(n, size=budget_k, replace=False).tolist()
        selected = [nodes[i] for i in chosen_idx]
    else:
        raise ValueError(f"Unknown baseline strategy: {strategy}")

    selected_idx = [node_to_idx[u] for u in selected]
    B = build_input_matrix(n, selected_idx)
    W = compute_controllability_gramian(A, B, horizon=horizon)
    out_nodes = [int(x) if isinstance(x, (int, np.integer)) else x for x in selected]
    return out_nodes, gramian_metrics(W, reg=reg)


def solve_lqr_controller(
    A: np.ndarray,
    B: np.ndarray,
    q_weight: float = 3.0,
    r_weight: float = 0.08,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Solve the continuous-time Algebraic Riccati Equation (CARE):
        A^T P + P A - P B R^{-1} B^T P + Q = 0
    and return feedback gain matrix K = R^{-1} B^T P (where u = -K x) and cost matrix P.
    """
    n = A.shape[0]
    m = B.shape[1]
    Q = q_weight * np.eye(n)
    R = r_weight * np.eye(m)
    P = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ P)
    return K, P
