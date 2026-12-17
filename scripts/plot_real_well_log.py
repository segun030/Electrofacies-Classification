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
        description="Plot a real FORCE 2020 well-log sample."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--well", default="15/9-23")
    parser.add_argument("--top", type=float)
    parser.add_argument("--bottom", type=float)
    parser.add_argument("--output", default="docs/well_log_illustration.png")
    return parser


def main() -> None:
    args = parse_args().parse_args()
    data = pd.read_csv(args.input)
    well = data.loc[data["WELL"].astype(str) == args.well].copy()
    if well.empty:
        raise ValueError(f"No rows found for well={args.well}")

    well = well.sort_values("DEPTH_MD")
    if args.top is not None:
        well = well.loc[well["DEPTH_MD"] >= args.top]
    if args.bottom is not None:
        well = well.loc[well["DEPTH_MD"] <= args.bottom]
    if well.empty:
        raise ValueError("No rows remain in the requested depth interval")

    depth = well["DEPTH_MD"].to_numpy()
    lithology_code = well["FORCE_2020_LITHOFACIES_LITHOLOGY"].to_numpy()
    lithology = np.asarray(
        [LITHOLOGY_NAMES.get(int(code), f"Code {int(code)}")
         if pd.notna(code) else "Unknown"
         for code in lithology_code]
    )
    colors = {
        "Sandstone": "#d8b365",
        "Sandstone/Shale": "#f5dfb3",
        "Shale": "#7a9d54",
        "Marl": "#b2df8a",
        "Dolomite": "#80b1d3",
        "Limestone": "#8da0cb",
        "Chalk": "#e0e0e0",
        "Halite": "#fb8072",
        "Anhydrite": "#bc80bd",
        "Tuff": "#ccebc5",
        "Coal": "#3b3b3b",
        "Basement": "#984ea3",
    }

    fig, axes = plt.subplots(
        1, 5, figsize=(13, 9), sharey=True, constrained_layout=True
    )
    tracks = [
        ("GR", "Gamma Ray", "API", None),
        ("RHOB", "Bulk Density", "g/cm3", None),
        ("NPHI", "Neutron Porosity", "v/v", None),
        ("RDEP", "Deep Resistivity", "ohm-m", "log"),
        ("FORCE_2020_LITHOFACIES_LITHOLOGY", "Lithology", "", "lithology"),
    ]
    for ax, (column, title, unit, scale) in zip(axes, tracks):
        if scale == "lithology":
            unique = list(dict.fromkeys(lithology.tolist()))
            y = depth
            for name in unique:
                mask = lithology == name
                ax.scatter(
                    np.zeros(mask.sum()),
                    y[mask],
                    s=18,
                    color=colors.get(name, "#999999"),
                    label=name,
                    marker="s",
                )
            ax.set_xlim(-0.5, 0.5)
            ax.set_xticks([])
        else:
            values = well[column].to_numpy(dtype=float)
            ax.plot(values, depth, color="#172b4d", linewidth=0.7)
            if scale == "log":
                ax.set_xscale("log")
            ax.set_xlabel(f"{column}\n{unit}")
        ax.set_title(title)
        ax.invert_yaxis()
        ax.grid(True, alpha=0.25)

    axes[-1].legend(
        loc="lower left",
        bbox_to_anchor=(1.02, 0),
        fontsize=8,
        frameon=True,
    )
    fig.suptitle(
        f"Well {args.well}: Real FORCE 2020 Logs and Reference Lithology",
        fontsize=14,
    )
    axes[0].set_ylabel("Measured depth (m)")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved real-well-log illustration: {output}")


if __name__ == "__main__":
    main()
