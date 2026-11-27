"""Create publication figures for repeated random-gap experiments."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--input", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

datasets = {
    "KITTI 05, frames 405–555": "05_405",
    "KITTI 07, frames 700–850": "07_700",
}
records = {}
reports = {}
for title, key in datasets.items():
    table = np.genfromtxt(
        args.input / f"random_{key}_per_gap.csv",
        delimiter=",", names=True, dtype=None, encoding="utf-8",
    )
    records[title] = table
    reports[title] = json.loads(
        (args.input / f"random_{key}_report.json").read_text()
    )


def mask_means(table, missing, field):
    selected = table[table["missing_frames"] == missing]
    return np.asarray([
        selected[selected["mask_id"] == mask][field].mean()
        for mask in np.unique(selected["mask_id"])
    ])


def interval(values, rng, repetitions=10000):
    samples = rng.choice(values, size=(repetitions, len(values)), replace=True)
    means = samples.mean(axis=1)
    center = values.mean()
    return center, center - np.quantile(means, 0.025), np.quantile(means, 0.975) - center


plt.rcParams.update({
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.2), sharex=True)
x = np.arange(2, 7) / 10.0
styles = {
    "OpenVO": ("direct", "#d97706", "o"),
    "OpenVO-GapGuard": ("guarded", "#2563eb", "s"),
}
rng = np.random.default_rng(9221)
for column, (title, table) in enumerate(records.items()):
    for row, (metric, ylabel) in enumerate((
        ("translation_m", "Local translation error (m)"),
        ("rotation_deg", "Local rotation error (deg)"),
    )):
        axis = axes[row, column]
        for label, (prefix, color, marker) in styles.items():
            centers, lower, upper = [], [], []
            for missing in range(1, 6):
                values = mask_means(table, missing, f"{prefix}_{metric}")
                center, low, high = interval(values, rng)
                centers.append(center)
                lower.append(low)
                upper.append(high)
            axis.errorbar(
                x, centers, yerr=np.asarray([lower, upper]), label=label,
                color=color, marker=marker, linewidth=1.8, markersize=4.5,
                capsize=2.5,
            )
        axis.axvline(0.25, color="#6b7280", linestyle="--", linewidth=1.0,
                     label="2.5-period trigger" if row == 0 and column == 0 else None)
        axis.set_title(title if row == 0 else "")
        axis.set_ylabel(ylabel)
        axis.set_xticks(x)
        axis.set_xlim(0.17, 0.63)
        if row == 1:
            axis.set_xlabel("Observed gap duration (s)")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 1.015))
fig.suptitle("Frozen OpenVO-GapGuard under 20 balanced random drop masks",
             y=1.055, fontsize=12)
fig.tight_layout()
fig.savefig(args.output / "random_gap_local_errors.png", dpi=220,
            bbox_inches="tight")
fig.savefig(args.output / "random_gap_local_errors.pdf", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1), sharey=False)
for axis, (title, report) in zip(axes, reports.items()):
    masks = report["masks"]
    values = [
        [item["ATE_direct_m"] for item in masks],
        [item["ATE_translation_guard_m"] for item in masks],
        [item["ATE_pose_guard_m"] for item in masks],
    ]
    boxes = axis.boxplot(
        values, labels=["OpenVO", "Translation\nonly", "6-DoF\nGapGuard"],
        patch_artist=True, widths=0.55, showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white",
                   "markeredgecolor": "#111827", "markersize": 4},
    )
    for patch, color in zip(boxes["boxes"], ("#f59e0b", "#9ca3af", "#3b82f6")):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axis.set_title(title)
    axis.set_ylabel("ATE (m)")
fig.suptitle("Trajectory error across 20 paired random drop masks", fontsize=12)
fig.tight_layout()
fig.savefig(args.output / "random_gap_ate_distribution.png", dpi=220,
            bbox_inches="tight")
fig.savefig(args.output / "random_gap_ate_distribution.pdf", bbox_inches="tight")
plt.close(fig)

print("Wrote figures to", args.output)
