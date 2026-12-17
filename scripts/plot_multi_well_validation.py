import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LITHOLOGY_COLORS = {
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

USER_CLUSTER_LABELS = {
    0: ("Shale - 1", LITHOLOGY_COLORS["Shale"]),
    1: ("Sand - 2", LITHOLOGY_COLORS["Sandstone"]),
    2: ("Limestone - 3", LITHOLOGY_COLORS["Limestone"]),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot held-out real well logs with predicted and reference classes."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--well-id", required=True)
    parser.add_argument(
        "--output",
        default="docs/multi_well_validation.png",
    )
    return parser


def add_track(ax, depth, values, title, xlabel, log_scale=False):
    ax.plot(values, depth, color="#172b4d", linewidth=0.7)
    if log_scale:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()
    ax.grid(True, alpha=0.25)


def add_class_track(ax, depth, names, title):
    for name in sorted(set(names)):
        mask = np.asarray(names) == name
        ax.scatter(
            np.zeros(mask.sum()),
            np.asarray(depth)[mask],
            s=14,
            color=LITHOLOGY_COLORS.get(name, "#999999"),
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


def add_cluster_track(ax, depth, cluster_ids, title):
    ids = sorted(np.unique(cluster_ids))
    cmap = plt.cm.tab10
    for cluster_id in ids:
        mask = np.asarray(cluster_ids) == cluster_id
        display_name, color = USER_CLUSTER_LABELS.get(
            int(cluster_id),
            (f"Cluster {int(cluster_id)}", cmap(int(cluster_id) % 10)),
        )
        ax.scatter(
            np.zeros(mask.sum()),
            np.asarray(depth)[mask],
            s=14,
            color=color,
            marker="s",
            label=display_name,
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
    data = data.loc[data["well_id"] == args.well_id].copy()
    if data.empty:
        raise ValueError(f"No predictions found for well_id={args.well_id}")
    data = data.sort_values("depth_m")

    depth = data["depth_m"].to_numpy()
    fig, axes = plt.subplots(
        1, 6, figsize=(16, 9), sharey=True, constrained_layout=True
    )
    add_track(axes[0], depth, data["GR"], "Gamma Ray", "GR\nAPI")
    add_track(axes[1], depth, data["RHOB"], "Bulk Density", "RHOB\ng/cm3")
    add_track(axes[2], depth, data["NPHI"], "Neutron Porosity", "NPHI\nv/v")
    add_class_track(
        axes[3],
        depth,
        data["reference_lithology"].astype(str),
        "Reference Lithology",
    )
    add_cluster_track(
        axes[4],
        depth,
        data["kmeans_cluster_id"].to_numpy(),
        "K-means Classes*",
    )
    if "random_forest_predicted_lithology" in data:
        add_class_track(
            axes[5],
            depth,
            data["random_forest_predicted_lithology"].astype(str),
            "Random Forest Predicted",
        )
    axes[0].set_ylabel("Measured depth (m)")
    fig.suptitle(
        f"Held-Out Well {args.well_id}: Real Logs and K-means Prediction\n"
        "*User-defined cluster interpretation",
        fontsize=14,
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved multi-well validation image: {output}")


if __name__ == "__main__":
    main()
