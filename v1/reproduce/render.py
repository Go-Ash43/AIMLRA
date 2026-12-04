"""Render verified fixed-cohort episodes with the unmodified evaluation runners.

Frames are read after complete control intervals; rendering never advances physics.
Temporary evaluation files live in the system temporary directory. Scientific
metrics and every non-timing trajectory array must match the preserved reference.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import tempfile

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from env.scene import REPO_ROOT
from reproduce.common import array_digest, differences, read_reference, verify_inputs


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def render_case(code, split, seed, training_seed, directory, width, height):
    from eval import run_eval as baseline

    gate = baseline.load_controller_config()
    if code in ("B3", "B5", "N3"):
        from eval import trained_ppo as runner
        cfg = runner.load_config()
        index = {"policies": {str(training_seed): str(REPO_ROOT / "policies" / f"seed_{training_seed}")}}
        cfg["policies"] = [{"seed": training_seed}]
        cfg["expected_episodes"] = 240
        manifest = runner.make_manifest(cfg, index)
        reference = read_reference("ppo")
        runner.worker_init(gate, index)
    else:
        import yaml
        runner = baseline
        cfg = yaml.safe_load(baseline.CONFIG.read_text())
        manifest = baseline.make_manifest(cfg)
        reference = read_reference("baseline")
        runner.worker_init(gate["controller_coast_parameters"], gate)
    spec = next(row for row in manifest if row["controller"] == code and row["split"] == split
                and row["seed"] == seed and row["suite"] != "sweep")
    core = runner._core
    frames = []
    renderer = None
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    # One fixed view of the arm, counter edge and object, shared by all examples.
    camera.azimuth, camera.elevation, camera.distance = 135., -30., 1.65
    camera.lookat[:] = [.43, 0., .16]

    def capture(time, event):
        renderer.update_scene(core.data, camera=camera)
        frames.append((round(time, 8), event, float(core.last_record.get("overhang_true", core.true_info()["overhang"])),
                       Image.fromarray(renderer.render().copy())))

    original_reset, original_step = core.reset, core.step

    def reset(*args, **kwargs):
        nonlocal renderer
        state = original_reset(*args, **kwargs)
        renderer = mujoco.Renderer(core.model, height=height, width=width)
        capture(0., "start")
        return state

    def step(*args, **kwargs):
        transition = original_step(*args, **kwargs)
        capture(transition.state["t"], transition.info["event"])
        return transition

    core.reset, core.step = reset, step
    try:
        row = runner.run_episode(spec, directory)
    finally:
        core.reset, core.step = original_reset, original_step
        if renderer is not None:
            renderer.close()
        for policy in getattr(runner, "_policies", {}).values():
            policy.close()
    expected = next(r for r in reference["episodes"] if r["case_id"] == spec["case_id"])
    changed = differences(row, expected)
    with np.load(Path(directory) / (spec["case_id"] + ".npz"), allow_pickle=False) as arrays:
        fields = reference["trajectories"][spec["case_id"]]
        if {key for key in arrays.files if not key.endswith("_ms")} != set(fields):
            changed.append("trajectory field set differs")
        for key, record in fields.items():
            if array_digest(arrays[key]) != record["sha256"]:
                changed.append("trajectory differs: " + key)
    if changed:
        raise RuntimeError("Rendered episode differs from reference: " + repr(changed))
    print(json.dumps({"controller": code, "seed": seed, "training_seed": row.get("training_seed"),
                      "event": row["event"], "steps": row["steps"],
                      "placement_error_mm": row["placement_error"] * 1000,
                      "verified_arrays": len(fields)}), flush=True)
    return spec, row, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controllers", nargs="+", required=True,
                        choices=("S0", "B1", "B2", "B6", "N1", "N2", "Oracle", "B3", "B5", "N3"))
    parser.add_argument("--split", required=True, choices=("eval_id", "eval_ood"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--training-seed", type=int, default=12100, choices=(12100, 12101, 12102))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.controllers) > 2 or len(set(args.controllers)) != len(args.controllers):
        parser.error("choose one controller or two distinct controllers")
    if args.output.suffix.lower() != ".gif":
        parser.error("output must end in .gif")
    verify_inputs()
    width, height = 480, 360
    with tempfile.TemporaryDirectory(prefix="edge-slide-render-") as directory:
        cases = [render_case(code, args.split, args.seed, args.training_seed, directory, width, height)
                 for code in args.controllers]
    stop = max(frames[-1][0] for _, _, frames in cases)
    # 80 ms per display frame = 12.5 fps at 1x. Retain every terminal instant.
    times = sorted(set([round(float(t), 8) for t in np.arange(0., stop + 1e-8, .08)]
                       + [frames[-1][0] for _, _, frames in cases]))
    images = []
    for time in times:
        canvas = Image.new("RGB", (width * len(cases), height + 104), "#f8fafc")
        draw = ImageDraw.Draw(canvas)
        for panel, (spec, row, frames) in enumerate(cases):
            index = max(0, bisect_right([f[0] for f in frames], time + 1e-9) - 1)
            actual_time, event, overhang, frame = frames[index]
            x = panel * width
            canvas.paste(frame, (x, 64))
            policy = f" | PPO {row['training_seed']}" if "training_seed" in row else ""
            draw.text((x + 12, 8), spec["controller"] + policy, fill="#102c46", font=font(18))
            status = "running" if event in ("none", "start") else event
            held = " (final frame held)" if time > frames[-1][0] + 1e-9 else ""
            draw.text((x + 12, 34), f"t={actual_time:.2f} s | {status}{held}", fill="#102c46", font=font(14))
            draw.text((x + 12, height + 70), f"{args.split} {args.seed} | overhang {overhang*1000:.1f} mm | 1x",
                      fill="#102c46", font=font(14))
        images.append(canvas)
    durations = [int(round((b-a)*1000)) for a, b in zip(times, times[1:])] + [1000]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(args.output, save_all=True, append_images=images[1:], duration=durations,
                   loop=0, optimize=True, disposal=2)
    with Image.open(args.output) as gif:
        assert gif.n_frames == len(images)
        assert gif.size == (width * len(cases), height + 104)
    print(json.dumps({"output": str(args.output), "frames": len(images), "simulation_seconds": stop,
                      "playback": "1x; final frame held 1 s", "bytes": args.output.stat().st_size}), flush=True)


if __name__ == "__main__":
    main()
