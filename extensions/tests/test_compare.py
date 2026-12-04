"""compare.py: field partition, exact comparison, reference validation logic (synthetic, fast)."""

import json

import numpy as np

import edgeslide_ext  # noqa: F401
from edgeslide_ext import compare

from reproduce.common import read_reference


def test_partition():
    assert compare.classify("filter_ms") == "timing_excluded"
    assert compare.classify("controller_compute_ms") == "timing_excluded"
    assert compare.classify("mu_post_std") == compare.classify("friction_segments") == "expected_to_differ"
    assert compare.classify("controller_id") == "identifier"
    for key in ("mu_hat", "h_coast", "controller_h_coast", "filter_h_before", "filter_bound", "constraint_bound"):
        assert compare.classify(key) == "filter_derived_mu_hat"
    for key in ("slab_pose_true", "u_applied", "event", "filter_status"):
        assert compare.classify(key) == "physical_action_event"
    desc = compare.partition_description()
    assert desc["tolerance"]["atol"] == 0.0 and desc["tolerance"]["rtol"] == 0.0


def test_field_comparison_exact():
    a = np.arange(10, dtype=float).reshape(5, 2)
    assert compare.field_comparison(a, a.copy())["equal"]
    b = a.copy()
    b[3, 1] += 1e-15 * 0 + np.spacing(b[3, 1])
    r = compare.field_comparison(a, b)
    assert not r["equal"] and r["first_divergence_step"] == 3 and r["max_abs_diff"] > 0
    n = np.array([np.nan, 1.0])
    assert compare.field_comparison(n, n.copy())["equal"]
    s = np.array(["a", "b", "c"])
    r = compare.field_comparison(s, np.array(["a", "x", "c"]))
    assert not r["equal"] and r["first_divergence_step"] == 1
    r = compare.field_comparison(np.ones(4), np.ones(3))
    assert not r["equal"] and r["first_divergence_step"] == 3


def _write_run(path, rows, arrays, family="mppi", variant="adaptive"):
    path.mkdir()
    (path / "summary.json").write_text(json.dumps({"episodes": rows, "coverage_passed": True, "max_steps": None}))
    (path / "protocol.json").write_text(json.dumps({"family": family, "variant": variant}))
    for row in rows:
        np.savez_compressed(path / f"{row['case_id']}.npz", **arrays[row["case_id"]])


def test_compare_variants_synthetic(tmp_path):
    base = {"t": np.arange(4) * .04, "slab_pose_true": np.zeros((4, 3)), "mu_hat": np.full(4, .05),
            "mu_post_std": np.full(4, .1), "filter_ms": np.random.rand(4), "controller_id": np.array(["N2"] * 4),
            "filter_status": np.array(["unchanged"] * 4)}
    row = {"case_id": "c1", "split": "eval_id", "seed": 1, "controller": "N2", "event": "timeout", "steps": 4,
           "wall_seconds": 1.0, "ablation_variant": "a"}
    fixed = {**base, "mu_post_std": np.zeros(4), "filter_ms": np.random.rand(4)}
    moved = {k: v.copy() for k, v in fixed.items()}
    moved["slab_pose_true"][2, 0] = 1e-9
    _write_run(tmp_path / "a", [row, {**row, "case_id": "c2"}], {"c1": base, "c2": base})
    _write_run(tmp_path / "f", [{**row, "ablation_variant": "f", "wall_seconds": 2.0},
                                {**row, "case_id": "c2", "ablation_variant": "f", "event": "fall"}],
               {"c1": fixed, "c2": moved}, variant="fixed005")
    report = compare.compare_variants(tmp_path / "a", tmp_path / "f")
    c1, c2 = report["per_case"]
    assert c1["physical_identical"] and c1["rows_identical"] and c1["differing_expected_fields"] == ["mu_post_std"]
    assert not c2["physical_identical"] and c2["differing_physical_fields"] == ["slab_pose_true"]
    assert c2["first_divergence_step"] == 2 and c2["max_abs_diff"] == 1e-9
    assert not c2["rows_identical"] and any("event" in d for d in c2["row_differences"])
    assert not report["all_physical_identical"] and report["cases_physical_identical"] == 1
    compare.write_csv(tmp_path / "out.csv", report["per_case"])
    assert (tmp_path / "out.csv").read_text().count("\n") == 3


def test_validate_reference_row_logic(tmp_path):
    reference = read_reference("baseline")
    ref_row = next(r for r in reference["episodes"] if r["case_id"] == "main_N2_eval_id_3000_nominal")
    run = tmp_path / "run"
    run.mkdir()
    rows = [{**ref_row, "ablation_variant": "x", "wall_seconds": -1.0, "npz_sha256": "zz"},
            {**ref_row, "case_id": "main_N2_eval_id_3001_nominal"}]
    (run / "summary.json").write_text(json.dumps({"episodes": rows, "coverage_passed": True}))
    report = compare.validate_reference(run, "mppi")
    first, second = report["per_case"]
    assert first["row_differences"] == [] and first["trajectory_differences"] == ["missing trajectory"]
    assert second["row_differences"]  # copied row of another case differs from that case's reference
    assert not report["passed"]
