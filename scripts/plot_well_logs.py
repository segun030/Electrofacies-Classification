import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot synthetic or real well logs with classified facies."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--well-id", required=True)
    parser.add_argument("--classified-column", default="classified_facies")
    parser.add_argument("--output", default="docs/well_log_illustration.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.input)
    if "well_id" not in data or "depth_m" not in data:
        raise ValueError("Input must contain well_id and depth_m columns")
    well = data.loc[data["well_id"].astype(str) == args.well_id].copy()
    if well.empty:
        raise ValueError(f"No rows found for well_id={args.well_id}")
    if args.classified_column not in well:
        raise ValueError(f"Missing column: {args.classified_column}")
    well = well.sort_values("depth_m")

    facies = sorted(well[args.classified_column].astype(str).unique())
    colors = dict(zip(facies, plt.cm.tab10.colors[:len(facies)]))

    fig, axes = plt.subplots(
        1,
        5,
        figsize=(12, 8),
        sharey=True,
        constrained_layout=True,
    )
    tracks = [
        ("gamma_ray", "Gamma Ray"),
        ("bulk_density", "Bulk Density"),
        ("neutron_porosity", "Neutron Porosity"),
        ("deep_resistivity", "Deep Resistivity"),
        ("photoelectric_factor", "Photoelectric Factor"),
    ]
    for ax, (column, title) in zip(axes, tracks):
        if column not in well:
            ax.axis("off")
            continue
        ax.plot(well[column], well["depth_m"], color="black", linewidth=0.8)
        ax.set_title(title)
        ax.set_xlabel(column)
        ax.invert_yaxis()
        ax.grid(True, alpha=0.25)

    facies_ax = axes[-1].twinx()
    for facies_name in facies:
        mask = well[args.classified_column].astype(str) == facies_name
        facies_ax.scatter(
            well.loc[mask, "photoelectric_factor"],
            well.loc[mask, "depth_m"],
            s=18,
            color=colors[facies_name],
            label=facies_name,
        )
    facies_ax.set_xticks([])
    facies_ax.set_ylabel("Classified Facies")
    facies_ax.legend(loc="lower left", bbox_to_anchor=(1.05, 0.0), fontsize=8)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"Well {args.well_id}: Logs and Classified Facies")
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved well-log illustration: {output}")


if __name__ == "__main__":
    main()
