"""Synthetic checks for edgeslide_ext.matched (no simulation, no archived data)."""
import csv
import json

import pytest

from edgeslide_ext import matched


def _row(controller, split, seed, event, ts=None, steps=10, inter=0, obj=0, arm=0, pe=0.01, variant="adaptive"):
    suite = f"trained_seed_{ts}" if ts is not None else "main"
    cid = f"{suite}_{controller}_{split}_{seed}" + ("" if ts is not None else "_nominal")
    return {"suite": suite, "controller": controller, "split": split, "seed": seed, "training_seed": ts,
            "case_id": cid, "event": event, "success": event == "success", "fell": event == "fall",
            "steps": steps, "placement_error": pe, "filter_interventions": inter, "object_conflicts": obj,
            "arm_conflicts": arm, "controller_times_ms": [1.0] * steps, "wall_seconds": 0.1,
            "ablation_variant": variant}


def _run(tmp_path, name, family, variant, rows, declared):
    d = tmp_path / name
    d.mkdir()
    manifest = [{k: r[k] for k in ("suite", "controller", "split", "seed", "training_seed", "case_id")} for r in declared]
    (d / "protocol.json").write_text(json.dumps({"variant": variant, "family": family, "declared_cases": manifest,
                                                 "workers": 2}))
    (d / "summary.json").write_text(json.dumps({"episodes": rows, "expected_episodes": len(manifest)}))
    return d


def _ppo_pair(tmp_path, b_events):
    """Same 2 scenes x 3 policies; a: all success."""
    declared, a_rows, b_rows = [], [], []
    it = iter(b_events)
    for ts in (12100, 12101, 12102):
        for split, seed in (("eval_id", 3000), ("eval_ood", 4000)):
            r = _row("N3", split, seed, "success", ts=ts)
            declared.append(r)
            a_rows.append(r)
            ev = next(it)
            if ev != "missing":
                b_rows.append(_row("N3", split, seed, ev, ts=ts, variant="fixed005"))
    a = _run(tmp_path, "a", "ppo", "adaptive", a_rows, declared)
    b = _run(tmp_path, "b", "ppo", "fixed005", b_rows, declared)
    return matched.load_run(a, "adaptive"), matched.load_run(b, "fixed005")


def test_matching_key_includes_training_seed(tmp_path):
    a, b = _ppo_pair(tmp_path, ["success", "fall", "success", "success", "success", "success"])
    cases = matched.paired_rows(a, b, "x")
    assert len(cases) == 6  # same scene seed under 3 policies -> 3 distinct keys per scene
    keys = {(c["split"], c["seed"], c["training_seed"]) for c in cases}
    assert len(keys) == 6
    fall = [c for c in cases if c["event_b"] == "fall"]
    assert len(fall) == 1 and fall[0]["training_seed"] == 12100 and fall[0]["split"] == "OOD"


def test_missing_and_execution_error_stay_in_denominators(tmp_path):
    a, b = _ppo_pair(tmp_path, ["missing", "execution_error", "success", "success", "success", "success"])
    cases, agg, meta = matched.compare([(a, b)])
    assert {c["event_b"] for c in cases} >= {"missing", "execution_error"}
    total = [r for r in agg if r["level"] == "pooled_training_seeds_total"][0]
    assert total["n_declared"] == 6
    assert total["missing_b"] == 1 and total["execution_errors_b"] == 1
    assert total["successes_b"] == 4 and total["successes_lost"] == 2
    s = [r for r in agg if r["level"] == "per_training_seed" and r["training_seed"] == 12100]
    assert [r["n_declared"] for r in s] == [1, 1]


def test_manifest_required_not_inferred_from_rows(tmp_path):
    d = tmp_path / "r"
    d.mkdir()
    (d / "protocol.json").write_text(json.dumps({"variant": "adaptive", "family": "mppi"}))
    (d / "summary.json").write_text(json.dumps({"episodes": [_row("N2", "eval_id", 3000, "success")],
                                                "expected_episodes": 1}))
    with pytest.raises(ValueError, match="manifest"):
        matched.load_run(d)


def test_gained_lost_prevented_introduced_arithmetic(tmp_path):
    pairs = [("success", "success"), ("success", "timeout"), ("success", "fall"), ("fall", "success"),
             ("fall", "timeout"), ("timeout", "fall"), ("timeout", "success"), ("fall", "fall"),
             ("timeout", "timeout"), ("success", "execution_error")]
    declared, ra, rb = [], [], []
    for i, (ea, eb) in enumerate(pairs):
        r = _row("N2", "eval_id", 3000 + i, ea, steps=10, inter=i, obj=1 if i == 0 else 0, pe=0.001 * i)
        declared.append(r)
        ra.append(r)
        rb.append(_row("N2", "eval_id", 3000 + i, eb, steps=20, inter=0, pe=0.002 * i, variant="fixed005"))
    a = matched.load_run(_run(tmp_path, "a", "mppi", "adaptive", ra, declared), "adaptive")
    b = matched.load_run(_run(tmp_path, "b", "mppi", "fixed005", rb, declared), "fixed005")
    cases, agg, _ = matched.compare([(a, b)])
    row = [r for r in agg if r["level"] == "family_split"][0]
    assert row["successes_a"] == 4 and row["successes_b"] == 3
    assert row["successes_gained"] == 2  # fall->success, timeout->success
    assert row["successes_lost"] == 3    # success->timeout/fall/execution_error
    assert row["net_success_change_b_minus_a"] == row["successes_b"] - row["successes_a"]
    assert row["falls_prevented"] == 2   # fall->success, fall->timeout
    assert row["falls_introduced"] == 2  # success->fall, timeout->fall
    assert row["falls_b"] - row["falls_a"] == row["falls_introduced"] - row["falls_prevented"]
    assert row["execution_errors_b"] == 1
    assert row["controls_a"] == 100 and row["interventions_a"] == 45
    assert row["interventions_per_1000_controls_a"] == pytest.approx(450.0)
    assert row["object_conflicts_per_1000_controls_a"] == pytest.approx(10.0)
    assert row["episodes_with_object_conflict_a"] == 1
    assert row["placement_error_mean_mm_a"] == pytest.approx(4.5)
    assert row["placement_error_cases_a"] == 10
    assert row["paired_placement_delta_mean_mm_b_minus_a"] == pytest.approx(4.5)
    assert row["transition_counts"]["success->execution_error"] == 1
    total = [r for r in agg if r["level"] == "family_total"][0]
    assert total["split"] == matched.TOTAL_LABEL


def test_identical_variants_show_explicit_zeros(tmp_path):
    a, b = _ppo_pair(tmp_path, ["success"] * 6)
    cases, agg, meta = matched.compare([(a, b)])
    assert len(agg) == 3 * 3 + 3  # per seed: ID, OOD, total; pooled: ID, OOD, total
    for r in agg:
        assert r["successes_gained"] == 0 and r["successes_lost"] == 0
        assert r["falls_prevented"] == 0 and r["falls_introduced"] == 0
        assert r["identical_outcomes"] is True
    matched.write_outputs(tmp_path / "out", cases, agg, meta)
    with open(tmp_path / "out" / "matched_aggregate.csv") as h:
        csv_rows = list(csv.DictReader(h))
    assert len(csv_rows) == len(agg)
    assert all(r["successes_gained"] == "0" for r in csv_rows)


def test_ppo_seeds_not_treated_as_independent(tmp_path):
    a, b = _ppo_pair(tmp_path, ["success", "fall", "success", "success", "success", "success"])
    _, agg, meta = matched.compare([(a, b)])
    per_seed = [r for r in agg if r["level"] == "per_training_seed"]
    assert sorted({r["training_seed"] for r in per_seed}) == [12100, 12101, 12102]
    pooled = [r for r in agg if r["level"].startswith("pooled")]
    assert pooled and all(matched.pooled_label(3) in r["aggregation_note"] for r in pooled)
    assert matched.pooled_label(3) == "descriptive pooled over 3 dependent policies on shared scenes"
    for r in agg:
        assert not any(("ci" in k.lower().split("_")) or "wilson" in k.lower() or "p_value" in k.lower()
                       or "bootstrap" in k.lower() for k in r)


def test_cli_end_to_end(tmp_path):
    a, b = _ppo_pair(tmp_path, ["success", "timeout", "success", "success", "success", "success"])
    out = tmp_path / "cli"
    assert matched.main(["--adaptive", a.meta["path"], "--fixed", b.meta["path"], "--output", str(out)]) == 0
    for name in ("paired_cases.csv", "paired_cases.json", "matched_aggregate.csv", "matched_aggregate.json"):
        assert (out / name).is_file()


def test_figures_render_from_tables(tmp_path):
    from edgeslide_ext import figures
    a, b = _ppo_pair(tmp_path, ["success", "fall", "missing", "success", "success", "success"])
    cases, agg, meta = matched.compare([(a, b)])
    matched.write_outputs(tmp_path / "m", cases, agg, meta)
    assert figures.main(["--matched", str(tmp_path / "m"), "--output", str(tmp_path / "f")]) == 0
    assert (tmp_path / "f" / "outcome_matched.png").stat().st_size > 1000
    assert (tmp_path / "f" / "exposure_matched.png").stat().st_size > 1000
