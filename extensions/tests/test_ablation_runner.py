"""Ablation runner: original manifests, in-worker substitution, retained failures, tiny end-to-end runs."""

import json

import numpy as np
import pytest

import edgeslide_ext  # noqa: F401
from edgeslide_ext import ablation
from edgeslide_ext.compare import compare_variants, validate_reference
from edgeslide_ext.fixed_friction import FIXED_EFFECTIVE_MU, FixedFrictionRotationFilter
from edgeslide_ext.freeze import freeze_manifest

from eval import run_eval, trained_ppo


def flaky_runner(spec, output):
    """Module-level (spawn-importable) runner: one declared case raises inside the worker."""
    if spec["seed"] == 4000:
        raise RuntimeError("simulated worker failure")
    return ablation.run_case(spec, output)


def test_manifests_cover_all_declared_cases():
    specs, declared, _, _ = ablation.build_manifest("mppi")
    assert len(specs) == len(declared) == 80
    assert {s["controller"] for s in specs} == {"N2"} and {s["suite"] for s in specs} == {"main"}
    assert len({s["case_id"] for s in specs}) == 80
    assert {s["split"] for s in specs} == {"eval_id", "eval_ood"}
    specs, declared, initargs, _ = ablation.build_manifest("ppo")
    assert len(specs) == len(declared) == 240
    assert {s["controller"] for s in specs} == {"N3"} and len({s["case_id"] for s in specs}) == 240
    assert {s["training_seed"] for s in specs} == {12100, 12101, 12102}
    small, _, initargs, _ = ablation.build_manifest("ppo", "eval_ood", [4000, 4001], [12100])
    assert [s["case_id"] for s in small] == ["trained_seed_12100_N3_eval_ood_4000", "trained_seed_12100_N3_eval_ood_4001"]
    assert set(initargs[1]["policies"]) == {"12100"}
    with pytest.raises(ValueError):
        ablation.build_manifest("mppi", training_seeds=[12100])


def test_in_process_substitution_mppi(monkeypatch):
    monkeypatch.setattr(run_eval, "AdaptiveRotationCoastFilter", run_eval.AdaptiveRotationCoastFilter)
    specs, _, initargs, _ = ablation.build_manifest("mppi", "eval_id", [3000])
    ablation.worker_initializer("mppi", "fixed005", False, (*initargs, 3))
    assert run_eval.AdaptiveRotationCoastFilter is FixedFrictionRotationFilter
    _, safety, _ = run_eval.make_controller("N2", specs[0]["episode"], None, run_eval._parameters)
    assert isinstance(safety, FixedFrictionRotationFilter) and safety.mu_hat == FIXED_EFFECTIVE_MU
    safety.close()
    ablation.worker_initializer("mppi", "adaptive", False, (*initargs, 3))
    assert ablation.ORIGINAL_ADAPTIVE_CLASS.__module__ == "eval.run_eval"


def test_in_process_substitution_ppo(monkeypatch):
    monkeypatch.setattr(trained_ppo, "AdaptiveRotationCoastFilter", trained_ppo.AdaptiveRotationCoastFilter)
    _, _, initargs, _ = ablation.build_manifest("ppo", "eval_id", [3000], [12100])
    ablation.worker_initializer("ppo", "fixed005", False, (*initargs, 3))
    safety = trained_ppo.make_safety("N3", initargs[0], trained_ppo._parameters)
    assert isinstance(safety, FixedFrictionRotationFilter)
    assert run_eval.AdaptiveRotationCoastFilter is ablation.ORIGINAL_ADAPTIVE_CLASS  # other module untouched
    safety.close()


def test_refuses_existing_output_and_mismatched_freeze(tmp_path):
    with pytest.raises(FileExistsError):
        ablation.run("mppi", "adaptive", tmp_path, seeds=[3000], max_steps=1)
    frozen = freeze_manifest("test")
    frozen["files"][next(iter(frozen["files"]))] = "0" * 64
    path = tmp_path / "freeze.json"
    path.write_text(json.dumps(frozen))
    with pytest.raises(RuntimeError, match="freeze"):
        ablation.run("mppi", "adaptive", tmp_path / "out", seeds=[3000], max_steps=1, freeze=path)
    assert not (tmp_path / "out").exists()


def test_execution_failures_stay_in_denominators(tmp_path):
    out, summary, code = ablation.run("mppi", "fixed005", tmp_path / "run", seeds=[3000, 4000], max_steps=2,
                                      episode_runner=flaky_runner)
    assert code == 1
    assert summary["expected_episodes"] == len(summary["episodes"]) == 2 and summary["coverage_passed"]
    assert summary["errors"] == 1
    assert sum(t["episodes"] for t in summary["tables"]) == 2
    assert sum(t["errors"] for t in summary["tables"]) == 1
    failed = [r for r in summary["episodes"] if r["event"] == "execution_error"]
    assert failed[0]["seed"] == 4000 and "simulated worker failure" in failed[0]["error"]
    assert (out / "protocol.json").is_file() and (out / "summary.json").is_file()


@pytest.mark.parametrize("family,selection", [("mppi", {"seeds": [4001]}),
                                              ("ppo", {"seeds": [3001], "training_seeds": [12102]})])
def test_tiny_end_to_end_both_variants(tmp_path, family, selection):
    runs = {}
    for variant in ("adaptive", "fixed005"):
        out, summary, code = ablation.run(family, variant, tmp_path / variant, max_steps=5, workers=1, **selection)
        assert code == 0 and summary["errors"] == 0 and summary["coverage_passed"]
        assert summary["source_hashes_unchanged"]
        protocol = json.loads((out / "protocol.json").read_text())
        assert protocol["variant"] == variant and protocol["family"] == family
        assert protocol["extension"]["file_hashes"] and protocol["source_hashes"]
        row = summary["episodes"][0]
        assert row["ablation_variant"] == ablation.VARIANTS[variant]
        assert row["controller"] == ablation.FAMILIES[family]["controller"] and row["steps"] == 5
        with np.load(out / f"{row['case_id']}.npz") as arrays:
            assert np.all(arrays["mu_hat"] == FIXED_EFFECTIVE_MU)
            assert (np.all(arrays["mu_post_std"] == 0) if variant == "fixed005"
                    else np.all(arrays["mu_post_std"] > 0))
        runs[variant] = out
    report = compare_variants(runs["adaptive"], runs["fixed005"])
    assert report["cases_paired"] == 1 and report["all_physical_identical"] and report["all_rows_identical"]
    case = report["per_case"][0]
    assert case["differing_expected_fields"] == ["mu_post_std"] and case["first_divergence_step"] is None
    # a 5-step run must not validate against the full-horizon reference
    validation = validate_reference(runs["adaptive"], family)
    assert validation["cases"] == 1 and not validation["passed"]


def test_fixedmu_argument_validation(tmp_path):
    with pytest.raises(ValueError):
        ablation.run("mppi", "fixedmu", tmp_path / "a", seeds=[3000], max_steps=1)
    with pytest.raises(ValueError):
        ablation.run("mppi", "fixed005", tmp_path / "b", seeds=[3000], max_steps=1, fixed_mu=0.1)
    with pytest.raises(ValueError):
        ablation.run("mppi", "fixedmu", tmp_path / "c", seeds=[3000], max_steps=1, fixed_mu=-1.0)
    assert not any(tmp_path.iterdir())
    assert ablation.variant_label("fixedmu", 0.08) == "fixed_mu_0p080"
    assert ablation.variant_label("fixed005") == ablation.VARIANTS["fixed005"]


@pytest.mark.parametrize("family,selection", [("mppi", {"seeds": [4001]}),
                                              ("ppo", {"seeds": [3001], "training_seeds": [12102]})])
def test_tiny_fixedmu_run(tmp_path, family, selection):
    out, summary, code = ablation.run(family, "fixedmu", tmp_path / "fixedmu", max_steps=5, fixed_mu=0.1,
                                      **selection)
    assert code == 0 and summary["errors"] == 0 and summary["fixed_effective_mu"] == 0.1
    protocol = json.loads((out / "protocol.json").read_text())
    assert protocol["fixed_effective_mu"] == 0.1 and protocol["ablation_variant"] == "fixed_mu_0p100"
    assert "FixedFrictionRotationFilter_mu0p100" in protocol["variant_definition"]["filter_class"]
    row = summary["episodes"][0]
    assert row["ablation_variant"] == "fixed_mu_0p100" and row["steps"] == 5
    with np.load(out / f"{row['case_id']}.npz") as arrays:
        assert np.all(arrays["mu_hat"] == 0.1) and np.all(arrays["mu_post_std"] == 0)
        assert np.all(arrays["friction_segments"] == 0)
    adaptive, _, _ = ablation.run(family, "adaptive", tmp_path / "adaptive", max_steps=5, **selection)
    report = compare_variants(adaptive, out)
    case = report["per_case"][0]
    assert report["fixed_effective_mu"] == 0.1 and report["fixed_variant"] == "fixed_mu_0p100"
    assert "mu_hat" in case["differing_filter_derived_fields"]
    assert case["event_changed"] in (True, False) and "->" in case["event_transition"]
