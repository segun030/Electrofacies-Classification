import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LITHOLOGY_NAMES = {
    30000: "Sandstone",
    65030: "Sandstone/Shale",
    65000: "Shale",
    80000: "Marl",
    74000: "Dolomite",
    70000: "Limestone",
    70032: "Chalk",
    88000: "Halite",
    86000: "Anhydrite",
    99000: "Tuff",
    90000: "Coal",
    93000: "Basement",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot real logs with reference and K-means-predicted lithology."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="docs/real_well_validation.png")
    return parser


def add_track(ax, depth, values, title, xlabel, log_scale=False):
    ax.plot(values, depth, color="#172b4d", linewidth=0.7)
    if log_scale:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.25)


def add_class_track(ax, depth, names, title, palette):
    for name in sorted(set(names)):
        mask = np.asarray(names) == name
        ax.scatter(
            np.zeros(mask.sum()),
            np.asarray(depth)[mask],
            s=14,
            color=palette.get(name, "#999999"),
            marker="s",
            label=name,
        )
    ax.set_xlim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_title(title)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.25)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(1.02, 0),
        fontsize=7,
        frameon=True,
    )


def main() -> None:
    args = parse_args().parse_args()
    data = pd.read_csv(args.input)
    depth = data["DEPTH_MD"].to_numpy()

    palette = {
        "Sandstone": "#d8b365",
        "Sandstone/Shale": "#f5dfb3",
        "Shale": "#7a9d54",
        "Marl": "#b2df8a",
        "Limestone": "#8da0cb",
        "Chalk": "#e0e0e0",
        "Tuff": "#ccebc5",
        "Coal": "#3b3b3b",
        "Dolomite": "#80b1d3",
        "Halite": "#fb8072",
        "Anhydrite": "#bc80bd",
        "Basement": "#984ea3",
        "Unmapped": "#bbbbbb",
    }

    reference = [
        LITHOLOGY_NAMES.get(int(code), f"Code {code}")
        for code in data["FORCE_2020_LITHOFACIES_LITHOLOGY"]
    ]

    fig, axes = plt.subplots(
        1, 6, figsize=(15, 9), sharey=True, constrained_layout=True
    )
    add_track(axes[0], depth, data["GR"], "Gamma Ray", "GR\nAPI")
    add_track(axes[1], depth, data["RHOB"], "Bulk Density", "RHOB\ng/cm3")
    add_track(axes[2], depth, data["NPHI"], "Neutron Porosity", "NPHI\nv/v")
    add_track(
        axes[3],
        depth,
        data["RDEP"],
        "Deep Resistivity",
        "RDEP\nohm-m",
        log_scale=True,
    )
    add_class_track(
        axes[4],
        depth,
        reference,
        "Reference Lithology",
        palette,
    )
    add_class_track(
        axes[5],
        depth,
        data["kmeans_predicted_lithology"].astype(str),
        "K-means Predicted",
        palette,
    )
    axes[0].set_ylabel("Measured depth (m)")
    fig.suptitle(
        "Real FORCE 2020 Well: Logs, Reference Lithology, and K-means Prediction",
        fontsize=14,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved validation illustration: {output}")


if __name__ == "__main__":
    main()
