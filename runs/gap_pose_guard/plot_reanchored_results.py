"""Plot multiscale and ATE results for permanent and re-anchored GapGuard."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reports", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)

sequences = ("05", "07", "09", "10")
horizons = np.array([0.5, 1.0, 2.0, 5.0, 10.0])
reports = {
    sequence: json.loads((args.reports / f"reanchored_{sequence}.json").read_text())
    for sequence in sequences
}

fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.2), sharex=True)
for axis, sequence in zip(axes.flat, sequences):
    report = reports[sequence]
    for method, color, label in (
        ("global_guard", "#4472C4", "Permanent correction"),
        ("reanchor_0.5", "#ED7D31", "0.5 s re-anchoring"),
    ):
        translation = [
            100.0 * report["horizons"][str(value)][method]["translation"]
            ["relative_mean_improvement"]
            for value in horizons
        ]
        rotation = [
            100.0 * report["horizons"][str(value)][method]["rotation"]
            ["relative_mean_improvement"]
            for value in horizons
        ]
        axis.plot(horizons, translation, "o-", color=color, label=f"{label}, translation")
        axis.plot(horizons, rotation, "s--", color=color, alpha=0.8,
                  label=f"{label}, rotation")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xscale("log")
    axis.set_xticks(horizons, [str(value) for value in horizons])
    axis.grid(True, alpha=0.25)
    axis.set_title(f"KITTI {sequence}")
    axis.set_ylabel("Relative error improvement (%)")
    axis.set_xlabel("Evaluation horizon (s)")

handles, labels = axes[0, 0].get_legend_handles_labels()
fig.suptitle("GapGuard benefit versus evaluation horizon", y=0.99, fontsize=16)
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95),
           ncol=2, frameon=False)
fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.87))
for suffix in ("png", "pdf"):
    fig.savefig(args.output / f"reanchored_multiscale.{suffix}", dpi=220,
                bbox_inches="tight")
plt.close(fig)

direct = [reports[sequence]["ATE"]["global_guard"]["direct_mean_m"]
          for sequence in sequences]
permanent = [reports[sequence]["ATE"]["global_guard"]["estimate_mean_m"]
             for sequence in sequences]
reanchored = [reports[sequence]["ATE"]["reanchor_0.5"]["estimate_mean_m"]
              for sequence in sequences]

fig, axis = plt.subplots(figsize=(9.5, 5.4))
x = np.arange(len(sequences))
width = 0.25
axis.bar(x - width, direct, width, label="OpenVO", color="#A5A5A5")
axis.bar(x, permanent, width, label="Permanent GapGuard", color="#4472C4")
axis.bar(x + width, reanchored, width, label="0.5 s re-anchored", color="#ED7D31")
axis.set_xticks(x, [f"KITTI {sequence}" for sequence in sequences])
axis.set_ylabel("ATE (m)")
axis.set_title("Trajectory error across 20 paired random-drop masks")
axis.grid(axis="y", alpha=0.25)
axis.legend(frameon=False, ncol=3, loc="upper center")
fig.tight_layout()
for suffix in ("png", "pdf"):
    fig.savefig(args.output / f"reanchored_ate.{suffix}", dpi=220,
                bbox_inches="tight")
plt.close(fig)
