from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import wilcoxon

from scripts.compute_holdout_inference import _wilcoxon_two_sided, compute_holdout_inference

ROOT = Path(__file__).resolve().parents[1]


def test_archived_holdouts_and_weights_untouched_and_inference_consistent(tmp_path: Path):
    holdout_path = ROOT / "results" / "neural_pinning_holdouts.json"
    weights_path = ROOT / "results" / "neural_feedback_weights.npz"
    inf_path = ROOT / "results" / "holdout_paired_inference.json"
    bench_path = ROOT / "results" / "benchmark_summary.json"

    assert holdout_path.exists() and weights_path.exists() and inf_path.exists() and bench_path.exists()
    holdouts = json.loads(holdout_path.read_text(encoding="utf-8"))
    assert hashlib.sha256(weights_path.read_bytes()).hexdigest() == holdouts["protocol"]["weights_sha256"]
    assert holdouts["protocol"]["pbh_controllable_pinned"] is True
    assert holdouts["protocol"]["pbh_rank_pinned"] == 28

    inf = json.loads(inf_path.read_text(encoding="utf-8"))
    assert inf["metadata"]["source_holdout_sha256"] == hashlib.sha256(holdout_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

    # Exp 1 exact LSB cavity theory and accurate source-SCC counts
    ds = inf["benchmark_exact_summaries"]["driver_scaling_120"]
    assert ds["er_k4_observed_mean"] == pytest.approx(0.03, abs=1e-9)
    assert ds["lsb_cavity_exact_k4"] == pytest.approx(0.022159688, abs=1e-6)
    assert ds["exp_neg_k_ref_k4"] == pytest.approx(0.018315639, abs=1e-6)
    assert ds["n_trials_with_nonsingleton_source_scc"] == 23
    assert ds["n_trials_with_positive_beta_minus_alpha"] == 11
    assert ds["n_trials_with_dedicated_gt_shared"] == 0

    # Exp 4 paired contrasts: exact Wilcoxon, non-zero full-precision Holm p-values
    c80 = {c["contrast_id"]: c for c in inf["paired_contrasts"]["additional_80"]["total_j"]}
    assert c80["gnn_minus_local_linear"]["win_fraction_a_lower"] == "80/80"
    assert c80["gnn_minus_local_linear"]["mean_diff"] < -50.0
    assert c80["gnn_minus_local_affine"]["win_fraction_a_lower"] == "80/80"
    assert c80["gnn_minus_local_affine"]["mean_diff"] < -30.0
    assert c80["gnn_minus_self_only"]["win_fraction_a_lower"] == "80/80"
    assert c80["gnn_minus_finite_lqr"]["win_fraction_a_lower"] == "80/80"
    assert c80["gnn_minus_care"]["win_fraction_a_lower"] == "80/80"
    assert c80["proportional_minus_random_proportional"]["win_fraction_a_lower"] == "80/80"

    # Zero exact-0.0 Holm p-values across EVERY contrast family in the entire JSON
    for split_key in ("additional_80", "pooled_90"):
        for metric_key in ("total_j", "applied_input_energy"):
            for rec in inf["paired_contrasts"][split_key][metric_key]:
                assert rec["wilcoxon_method"] == "exact"
                assert rec["wilcoxon_p_raw"] > 0.0
                assert rec["wilcoxon_p_holm"] > 0.0
    for rec in inf["forest_vs_local_linear_80"]:
        assert rec["wilcoxon_method"] == "exact"
        assert rec["wilcoxon_p_raw"] > 0.0
        assert rec["wilcoxon_p_holm"] > 0.0

    # T=20 long-horizon & OOD evaluations present and zero divergences
    assert "long_horizon_T20" in inf and "policies" in inf["long_horizon_T20"]
    for pol_stats in inf["long_horizon_T20"]["policies"].values():
        assert pol_stats["diverged_count"] == 0
    for ood_name in ("ood_small", "ood_large", "ood_negative", "ood_mixed_sign"):
        assert ood_name in inf["ood_policy_summaries"]
        assert "local_affine" in inf["ood_policy_summaries"][ood_name]

    # Verify read-only recomputation without touching repo results/
    before_mtime = inf_path.stat().st_mtime_ns
    recomputed = compute_holdout_inference(ROOT / "results", write=False)
    assert inf_path.stat().st_mtime_ns == before_mtime
    assert recomputed["paired_contrasts"] == inf["paired_contrasts"]

    # Also test write=True safely inside tmp_path
    shutil.copy2(holdout_path, tmp_path / holdout_path.name)
    shutil.copy2(bench_path, tmp_path / bench_path.name)
    written = compute_holdout_inference(tmp_path, write=True)
    assert (tmp_path / "holdout_paired_inference.json").exists()
    assert written["paired_contrasts"] == inf["paired_contrasts"]


def test_readme_has_zero_math_leaks():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    # Remove fenced code blocks before checking inline math spans
    stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    # Remove valid GitHub $`...`$ inline math spans
    without_valid = re.sub(r"\$`[^`\n]+`\$", "", stripped)
    assert "$" not in without_valid, f"Stray '$' found in README.md: {without_valid}"


def test_wilcoxon_two_sided_is_scale_invariant_for_tiny_differences():
    diff = np.array([1.0, -2.0, 3.0, 4.0, 5.0, 6.0])
    expected = wilcoxon(diff, alternative="two-sided", method="exact")
    ref_stat, ref_p, ref_method = _wilcoxon_two_sided(diff)
    assert ref_method == "exact"
    assert ref_stat == pytest.approx(float(expected.statistic))
    assert ref_p == pytest.approx(float(expected.pvalue))

    for scale in (1e-6, 1e-8, 1e-9, 1e-12):
        stat, p_value, method = _wilcoxon_two_sided(diff * scale)
        assert p_value == pytest.approx(ref_p)
        assert stat == pytest.approx(ref_stat)
        assert method == "exact"


def test_wilcoxon_two_sided_distinguishes_exact_zeros_from_tiny_nonzeros():
    unit_stat, unit_p, _ = _wilcoxon_two_sided(np.arange(1, 11, dtype=float))
    stat, p_value, method = _wilcoxon_two_sided(np.arange(1, 11, dtype=float) * 1e-9)
    assert p_value == pytest.approx(unit_p)
    assert p_value == pytest.approx(2.0 / 2**10)
    assert stat == pytest.approx(unit_stat)
    assert method == "exact"

    # Only exact all-zero input is degenerate.
    assert _wilcoxon_two_sided(np.zeros(5)) == (0.0, 1.0, "degenerate_zero")

    # Exact zeros mixed with tiny non-zero entries behave like their scaled version.
    mixed = np.array([0.0, 1.0, -2.0, 3.0, -4.0])
    ref_stat, ref_p, ref_method = _wilcoxon_two_sided(mixed)
    tiny_stat, tiny_p, tiny_method = _wilcoxon_two_sided(mixed * 1e-9)
    assert tiny_method == ref_method == "asymptotic_normal"
    assert tiny_stat == pytest.approx(ref_stat)
    assert tiny_p == pytest.approx(ref_p)
