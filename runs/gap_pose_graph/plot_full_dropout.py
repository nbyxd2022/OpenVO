"""Render paper-ready figures from the frozen full-dropout analysis."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--analysis", type=Path, required=True)
parser.add_argument("--output", type=Path)
args = parser.parse_args()

output = args.output or args.analysis / "figures"
output.mkdir(parents=True, exist_ok=True)
summary = json.loads((args.analysis / "summary.json").read_text())


def read_csv(name):
    with (args.analysis / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def save(figure, name):
    figure.tight_layout()
    for suffix in ("png", "pdf"):
        figure.savefig(output / f"{name}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(figure)


def label(method):
    return method.replace("directional_", "dir. ").replace("_", " ")


ablation = read_csv("ablation.csv")
methods = [row["method"] for row in ablation]
x = np.arange(len(methods))
width = 0.37
figure, axis = plt.subplots(figsize=(9.0, 4.5))
axis.bar(
    x - width / 2,
    [float(row["clean_t_rel_percent"]) for row in ablation],
    width,
    label="Clean",
    color="#4C78A8",
)
axis.bar(
    x + width / 2,
    [float(row["dropout_t_rel_percent"]) for row in ablation],
    width,
    label="20% irregular block dropout",
    color="#F58518",
)
axis.set_ylabel(r"Translation drift $t_{rel}$ (%)")
axis.set_xticks(x, [label(method) for method in methods], rotation=18, ha="right")
axis.legend(frameon=False)
axis.grid(axis="y", alpha=0.25)
save(figure, "ablation_translation_drift")


complete = "directional_combined"
per_sequence = [
    row for row in read_csv("per_sequence.csv") if row["method"] == complete
]
per_sequence.sort(key=lambda row: row["sequence"])
gains = 100.0 * np.asarray([float(row["dropout_t_rel_gain"]) for row in per_sequence])
figure, axis = plt.subplots(figsize=(8.0, 4.1))
colors = np.where(gains >= 0, "#54A24B", "#E45756")
axis.bar([row["sequence"] for row in per_sequence], gains, color=colors)
axis.axhline(0, color="black", linewidth=0.8)
axis.set_xlabel("KITTI sequence")
axis.set_ylabel(r"Dropout $t_{rel}$ improvement (%)")
axis.grid(axis="y", alpha=0.25)
save(figure, "complete_method_per_sequence")


gap_rows = read_csv("gap_by_length.csv")
shown_methods = ("baseline", "local", "directional_graph", complete)
lengths = sorted({
    int(row["missing_frames"])
    for row in gap_rows
    if row["missing_frames"] != "all"
})
figure, axes = plt.subplots(1, 2, figsize=(10.0, 4.1))
for method in shown_methods:
    selected = {
        int(row["missing_frames"]): row
        for row in gap_rows
        if row["method"] == method and row["missing_frames"] != "all"
    }
    axes[0].plot(
        lengths,
        [float(selected[length]["gap_translation_m_mean"]) for length in lengths],
        marker="o",
        label=label(method),
    )
    axes[1].plot(
        lengths,
        [float(selected[length]["gap_rotation_deg_mean"]) for length in lengths],
        marker="o",
        label=label(method),
    )
axes[0].set_ylabel("Gap translation error (m)")
axes[1].set_ylabel("Gap rotation error (deg)")
for axis in axes:
    axis.set_xlabel("Consecutively missing frames")
    axis.set_xticks(lengths)
    axis.grid(alpha=0.25)
axes[1].legend(frameon=False, fontsize=8)
save(figure, "gap_error_by_length")


degradation = []
for method in methods:
    values = summary["methods"][method]["degradation"]["translation_percent"]
    degradation.append(100.0 * values["method_relative_degradation"])
figure, axis = plt.subplots(figsize=(9.0, 4.2))
axis.bar(x, degradation, color="#B279A2")
axis.axhline(0, color="black", linewidth=0.8)
axis.set_ylabel(r"Clean-to-dropout $t_{rel}$ degradation (%)")
axis.set_xticks(x, [label(method) for method in methods], rotation=18, ha="right")
axis.grid(axis="y", alpha=0.25)
save(figure, "clean_to_dropout_degradation")

print(json.dumps({
    "output": str(output),
    "figures": sorted(path.name for path in output.glob("*.png")),
}, indent=2))
