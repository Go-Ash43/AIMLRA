"""Static figures from the matched.py / timing.py tables (PNG, 150 dpi).

Usage::

    python -m edgeslide_ext.figures [--matched MATCHED_DIR] [--comparison 'adaptive->fixed005']
        [--timing TIMING_DIR] --output FIG_DIR

(a) outcome_matched.png    per family/split (PPO: per training seed) counts of success/fall/timeout/
                           error+missing for a vs b, with gained/lost/prevented/introduced annotations.
(b) exposure_matched.png   filter interventions and object-QP conflicts per 1,000 controls (separate panels;
                           arm conflicts stated in the title).
(c) timing_ecdf.png        ECDF of per-control controller compute, one panel per source host/config,
                           40 ms control-period reference line; log x axis.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

# Validated categorical slots (blue, orange, aqua) from a colorblind-checked palette; grey for archive.
COLORS = {"a": "#257de0", "b": "#f47230"}
VARIANT_COLORS = {"adaptive": "#257de0", "fixed005": "#f47230", "archived_original": "#6b6b6b",
                  "archived_reference": "#6b6b6b"}
FALLBACK = ["#00b894", "#6a4ce2", "#ee7fac", "#008a17"]
SEED_STYLES = ["-", "--", ":", "-."]
TEXT = "#191919"
MUTED = "#666666"
DPI = 150

plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "legend.fontsize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
                     "axes.grid": False, "figure.facecolor": "white"})


def _color_for(label, i):
    return VARIANT_COLORS.get(label, FALLBACK[i % len(FALLBACK)])


def load_matched(matched_dir, comparison=None):
    data = json.loads((Path(matched_dir) / "matched_aggregate.json").read_text())
    rows = data["rows"]
    comps = list(dict.fromkeys(r["comparison"] for r in rows))
    if comparison is None:
        comparison = next((c for c in comps if not c.startswith("archived_reference")), comps[0])
    if comparison not in comps:
        raise ValueError(f"comparison {comparison!r} not in {comps}")
    return [r for r in rows if r["comparison"] == comparison], comparison


def panel_rows(rows):
    """Per-split rows, MPPI first, then PPO per training seed; pooled/total rows are not plotted."""
    keep = [r for r in rows if r["level"] in ("family_split", "per_training_seed")]
    return sorted(keep, key=lambda r: (r["family"] != "mppi", str(r["training_seed"]),
                                       {"ID": 0, "OOD": 1}.get(r["split"], 2)))


def _title(r):
    head = "MPPI (N2)" if r["family"] == "mppi" else f"PPO (N3) seed {r['training_seed']}"
    return f"{head} · {r['split']} (n={r['n_declared']})"


def outcome_figure(rows, comparison, path):
    prow = panel_rows(rows)
    a_label, b_label = rows[0]["a_label"], rows[0]["b_label"]
    ncol = 2
    nrow = int(np.ceil(len(prow) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(9.6, 2.55 * nrow + 0.9), squeeze=False)
    cats = [("success", "Success"), ("fall", "Fall"), ("timeout", "Timeout"), ("other", "Error /\nmissing")]
    x = np.arange(len(cats))
    w = 0.36
    for ax, r in zip(axes.flat, prow):
        for j, side in enumerate(("a", "b")):
            vals = [r[f"successes_{side}"], r[f"falls_{side}"], r[f"timeouts_{side}"],
                    r[f"execution_errors_{side}"] + r[f"missing_{side}"] + r[f"link_collisions_{side}"]]
            xs = x + (j - 0.5) * (w + 0.03)
            ax.bar(xs, vals, width=w, color=COLORS[side], label=r[f"{side}_label"], zorder=2)
            for xi, v in zip(xs, vals):
                ax.text(xi, v + r["n_declared"] * 0.015, str(v), ha="center", va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, [c[1] for c in cats])
        ax.set_ylim(0, r["n_declared"] * 1.18)
        ax.set_ylabel("episodes")
        ax.set_title(_title(r), loc="left")
        ax.yaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
        note = (f"success +{r['successes_gained']} / −{r['successes_lost']}   "
                f"falls prevented {r['falls_prevented']} / introduced {r['falls_introduced']}")
        ax.text(0.99, 0.97, note, transform=ax.transAxes, ha="right", va="top", fontsize=7.8, color=MUTED)
    for ax in list(axes.flat)[len(prow):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"Matched outcomes, {a_label} → {b_label} (same declared scenes; counts, no intervals)",
                 x=0.01, ha="left", fontsize=11)
    fig.text(0.01, 0.005, "+gained/−lost: successes in b not a / in a not b. PPO seeds share scenes "
             "(dependent; shown separately).", fontsize=7.8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def exposure_figure(rows, comparison, path):
    prow = panel_rows(rows)
    labels = [("MPPI" if r["family"] == "mppi" else f"PPO s{r['training_seed']}") + f" {r['split']}" for r in prow]
    y = np.arange(len(prow))[::-1]
    h = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(prow) + 1.7), sharey=True)
    metrics = [("interventions_per_1000_controls", "Filter interventions per 1,000 controls"),
               ("object_conflicts_per_1000_controls", "Object-QP conflicts per 1,000 controls")]
    for ax, (metric, title) in zip(axes, metrics):
        vmax = max([r[f"{metric}_{s}"] or 0 for r in prow for s in "ab"] + [1e-9])
        for j, side in enumerate(("a", "b")):
            vals = [r[f"{metric}_{side}"] or 0.0 for r in prow]
            ys = y + (0.5 - j) * (h + 0.02)
            ax.barh(ys, vals, height=h, color=COLORS[side], label=prow[0][f"{side}_label"], zorder=2)
            for yi, v in zip(ys, vals):
                ax.text(v + vmax * 0.01, yi, f"{v:.1f}", va="center", fontsize=7.5, color=TEXT)
        ax.set_xlim(0, vmax * 1.15 if vmax > 1e-6 else 1)
        ax.set_title(title, loc="left")
        ax.set_xlabel("events per 1,000 control intervals")
        ax.xaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
    axes[0].set_yticks(y, labels)
    arm = sum((r["arm_conflicts_a"] or 0) + (r["arm_conflicts_b"] or 0) for r in prow)
    axes[1].legend(frameon=False, loc="lower right")
    fig.suptitle(f"Exposure, {prow[0]['a_label']} vs {prow[0]['b_label']} "
                 f"(arm-QP conflicts in plotted rows: {arm})", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def timing_figure(timing_dir, path):
    t = Path(timing_dir)
    data = json.loads((t / "timing_table.json").read_text())
    rows = [r for r in data["rows"] if r["training_seed"] != "all_seeds_within_source"]
    budget = data["meta"]["budget_ms"]
    samples = np.load(t / "timing_samples.npz")
    panels = list(dict.fromkeys((r["source_label"], r["host_config"]) for r in rows))
    fig, axes = plt.subplots(len(panels), 1, figsize=(8.6, 2.9 * len(panels) + 0.5), squeeze=False, sharex=True)
    lo = min([float(samples[r["group_id"]].min()) for r in rows if samples[r["group_id"]].size] + [budget])
    hi = max([float(samples[r["group_id"]].max()) for r in rows if samples[r["group_id"]].size] + [budget])
    for ax, (label, host) in zip(axes[:, 0], panels):
        sub = [r for r in rows if (r["source_label"], r["host_config"]) == (label, host)]
        seeds = sorted({str(r["training_seed"]) for r in sub if r["family"] == "ppo"})
        for i, r in enumerate(sub):
            v = np.sort(samples[r["group_id"]])
            if v.size == 0:
                continue
            ecdf = np.arange(1, v.size + 1) / v.size
            name = (f"{r['controller']} {r['variant']}"
                    + (f" seed {r['training_seed']}" if r["family"] == "ppo" else "")
                    + (f" [{r['suite']} suite]" if r["suite"] not in ("main", "run") else "")
                    + f": {100 * r['fraction_over_budget']:.1f}% > {budget:g} ms (n={r['controls']:,})")
            color = "#a8a8a8" if r["suite"] == "sweep" else _color_for(r["variant"], i)
            ls = SEED_STYLES[seeds.index(str(r["training_seed"])) % len(SEED_STYLES)] if r["family"] == "ppo" else "-"
            ax.step(np.maximum(v, 1e-3), ecdf, where="post", lw=1.6, color=color, ls=ls, label=name)
        ax.axvline(budget, color=TEXT, lw=1.0, ls="--", zorder=0)
        ax.text(budget * 1.05, 0.04, f"{budget:g} ms\ncontrol period", fontsize=8, color=TEXT)
        ax.set_xscale("log")
        ax.set_xlim(lo / 1.3, hi * 1.3)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("fraction of controls ≤ x")
        host_short = host if len(host) < 95 else host[:92] + "..."
        ax.set_title(f"{label}\n{host_short}", loc="left", fontsize=8.8)
        ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.47, 0.5), fontsize=7.8)
        ax.xaxis.grid(True, which="major", color="#e6e6e6", lw=0.6)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    axes[-1, 0].set_xlabel("controller compute per control (plan + filter + arm QP), ms, log scale")
    fig.suptitle("Controller compute ECDF per source (sources not pooled; offline timing, not a real-time claim)",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def sensitivity_panels(rows):
    """Use ID/OOD per-policy rows only; never pool policies or attach Oracle to the mu curve."""
    keep = [r for r in rows if r["split"] in ("ID", "OOD")]
    panels = sorted({(r["family"], r["training_seed"], r["split"]) for r in keep},
                    key=lambda k: (k[0] != "mppi", str(k[1]), k[2] != "ID"))
    return [(key, [r for r in keep if (r["family"], r["training_seed"], r["split"]) == key])
            for key in panels]


def sensitivity_figure(sensitivity_dir, path):
    data = json.loads((Path(sensitivity_dir) / "sensitivity.json").read_text())
    panels = sensitivity_panels(data["rows"])
    if not panels:
        raise ValueError("no ID/OOD sensitivity rows")
    fig, axes = plt.subplots(int(np.ceil(len(panels) / 2)), 2,
                             figsize=(11, 2.9 * np.ceil(len(panels) / 2) + 1.1), squeeze=False)
    for ax, ((family, seed, split), rows) in zip(axes.flat, panels):
        fixed = sorted([r for r in rows if isinstance(r["mu"], (float, int))], key=lambda r: r["mu"])
        for metric, color, symbol in (("successes", "#257de0", "o"), ("falls", "#f47230", "s"),
                                       ("timeouts", "#6a4ce2", "^"), ("other", "#555555", "x")):
            values = [(r["link_collisions"] + r["execution_errors"] + r["missing"])
                      if metric == "other" else r[metric] for r in fixed]
            ax.plot([r["mu"] for r in fixed], [100 * v / r["n_declared"] for v, r in zip(values, fixed)],
                    marker=symbol, ms=4, color=color,
                    label="Collision / error / missing" if metric == "other" else metric.capitalize())
        adaptive = [r for r in rows if r["mu"] == "n/a" and "Oracle" not in r["method"]]
        for r in adaptive:
            ax.axhline(100 * r["successes"] / r["n_declared"], color="#257de0", ls=":", lw=1.1,
                       label="Adaptive success")
        for r in rows:
            if "Oracle" in r["method"]:
                # Separate method and location: this is not a fixed-mu point or interpolation.
                ax.scatter([0.245], [100 * r["successes"] / r["n_declared"]], marker="D", color="#555555",
                           s=33, label="Archived Oracle success")
        ticks = sorted({r["mu"] for r in fixed})
        labels = [f"{v:g}" for v in ticks]
        if any("Oracle" in r["method"] for r in rows):
            ticks += [0.245]; labels += ["Oracle\n(separate)"]
        ax.set_xticks(ticks, labels, rotation=45, ha="right", fontsize=9)
        ax.set_ylim(-3, 103)
        ax.set_ylabel("declared episodes (%)")
        ax.set_xlabel("fixed effective mu (declared values)")
        count = sorted({r["n_declared"] for r in rows})
        head = "MPPI" if family == "mppi" else f"PPO seed {seed}"
        ax.set_title(f"{head} · {split} (n={','.join(map(str, count))} per method)", loc="left")
        ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Declared fixed-mu sensitivity (no selection, intervals or significance tests)", x=0.01,
                 ha="left", fontsize=11)
    fig.text(0.01, 0.005, "Lines connect declared settings only. PPO policies share scenes and are shown separately. "
             "Oracle uses privileged mapped friction and is a different method. Errors/missing remain in denominators.",
             fontsize=7.5)
    fig.tight_layout(rect=(0, 0.025, 1, 0.92))
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matched", help="output dir of edgeslide_ext.matched")
    parser.add_argument("--comparison", default=None, help="comparison name (default: first non-reference)")
    parser.add_argument("--timing", help="output dir of edgeslide_ext.timing")
    parser.add_argument("--sensitivity", help="output dir of matched sensitivity")
    parser.add_argument("--output", required=True)
    parser.add_argument("--prefix", default="")
    args = parser.parse_args(argv)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    if args.matched:
        rows, comparison = load_matched(args.matched, args.comparison)
        for name, fn in (("outcome_matched.png", outcome_figure), ("exposure_matched.png", exposure_figure)):
            fn(rows, comparison, out / f"{args.prefix}{name}")
            written.append(out / f"{args.prefix}{name}")
    if args.timing:
        timing_figure(args.timing, out / f"{args.prefix}timing_ecdf.png")
        written.append(out / f"{args.prefix}timing_ecdf.png")
    if args.sensitivity:
        sensitivity_figure(args.sensitivity, out / f"{args.prefix}sensitivity.png")
        written.append(out / f"{args.prefix}sensitivity.png")
    for p in written:
        print(p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
