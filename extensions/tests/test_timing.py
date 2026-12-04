"""Synthetic checks for edgeslide_ext.timing (no simulation)."""
import json

import numpy as np
import pytest

from edgeslide_ext import timing


def test_budget_is_40ms_from_env_config():
    assert timing.control_budget_ms() == 40.0


def test_budget_assertion_on_other_period(tmp_path):
    p = tmp_path / "env.yaml"
    p.write_text("sim:\n  timestep: 0.002\n  frame_skip: 25\n")
    with pytest.raises(AssertionError):
        timing.control_budget_ms(p)


def test_strict_exceedance_and_percentiles():
    v = np.array([10.0, 40.0, 40.0, 40.000001, 50.0])
    s = timing.stats(v, 40.0)
    assert s["controls_over_budget"] == 2 and s["fraction_over_budget"] == pytest.approx(0.4)
    s = timing.stats(np.arange(1, 101, dtype=float))
    assert s["p50_ms"] == pytest.approx(50.5)
    assert s["p95_ms"] == pytest.approx(95.05)
    assert s["p99_ms"] == pytest.approx(99.01)
    assert s["max_ms"] == 100.0 and s["mean_ms"] == pytest.approx(50.5)
    assert timing.stats([])["controls"] == 0


def _make_run(tmp_path, name, protocol_extra, plan, filt, qp, core):
    d = tmp_path / name
    d.mkdir()
    cid = "main_N2_eval_id_3000_nominal"
    total = (np.asarray(plan) + np.asarray(filt) + np.asarray(qp)).tolist()
    row = {"suite": "main", "controller": "N2", "split": "eval_id", "seed": 3000, "training_seed": None,
           "case_id": cid, "event": "timeout", "steps": len(plan), "controller_times_ms": total,
           "ablation_variant": "adaptive"}
    (d / "protocol.json").write_text(json.dumps({"variant": "adaptive", "family": "mppi",
                                                 "declared_cases": [{k: row[k] for k in ("suite", "controller", "split",
                                                                                         "seed", "case_id")}],
                                                 **protocol_extra}))
    (d / "summary.json").write_text(json.dumps({"episodes": [row]}))
    np.savez(d / f"{cid}.npz", plan_ms=np.asarray(plan), filter_ms=np.asarray(filt), qp_ms=np.asarray(qp),
             core_ms=np.asarray(core))
    return d


def test_compute_is_plan_filter_qp_excluding_core(tmp_path):
    d = _make_run(tmp_path, "r", {"host": {"cpu_model": "X", "nproc": 8}, "workers": 2, "rollout_threads": 4},
                  plan=[30.0, 39.0, 20.0], filt=[5.0, 0.5, 1.0], qp=[5.0, 0.5, 1.0], core=[500.0, 500.0, 500.0])
    rows, samples = timing.build([(str(d), None)], [], 40.0)
    assert len(rows) == 1
    r = rows[0]
    np.testing.assert_allclose(samples[r["group_id"]], [40.0, 40.0, 22.0])
    assert r["controls_over_budget"] == 0  # 40.0 is not > 40 (strict); core_ms ignored
    assert r["component_sum_vs_row_max_abs_diff_ms"] == pytest.approx(0.0)
    assert r["plan_ms_mean"] == pytest.approx(89.0 / 3)
    assert r["cpu_model"] == "X" and r["nproc"] == 8 and r["workers"] == 2 and r["rollout_threads"] == 4
    assert r["concurrent_batches"] == "unknown"


def test_sources_not_pooled(tmp_path):
    d1 = _make_run(tmp_path, "h1", {"workers": 2, "rollout_threads": 4}, [50.0], [0.0], [0.0], [0.0])
    d2 = _make_run(tmp_path, "h2", {"workers": 8, "rollout_threads": 1}, [10.0], [0.0], [0.0], [0.0])
    rows, samples = timing.build([(str(d1), None), (str(d2), None)], [], 40.0)
    assert len(rows) == 2
    assert {r["source_label"] for r in rows} == {"fresh-local-w2-rt4-cbunknown-npunknown",
                                                 "fresh-local-w8-rt1-cbunknown-npunknown"}
    assert sorted(r["controls"] for r in rows) == [1, 1]
    # explicit labels stay separate even when identical config
    rows, _ = timing.build([(str(d1), "A"), (str(d2), "B")], [], 40.0)
    assert sorted(r["source_label"] for r in rows) == ["A", "B"]


def test_cli_writes_interpretation_limits(tmp_path):
    d = _make_run(tmp_path, "r", {}, [41.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0])
    out = tmp_path / "out"
    assert timing.main(["--run", str(d), "--output", str(out)]) == 0
    data = json.loads((out / "timing_table.json").read_text())
    assert data["meta"]["budget_ms"] == 40.0
    assert any("real-time" in s for s in data["meta"]["interpretation_limits"])
    assert any("safety" in s for s in data["meta"]["interpretation_limits"])
    assert data["rows"][0]["fraction_over_budget"] == pytest.approx(0.5)
    assert (out / "timing_samples.npz").is_file() and (out / "timing_table.csv").is_file()
