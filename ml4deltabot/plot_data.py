"""Plot Deltabot voltage and position data.

Usage:
    python plot_data.py path/to/data.txt
    python plot_data.py path/to/data_1.txt path/to/data_2.txt --output-dir plots
    python plot_data.py path/to/data.txt --range 100:500
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler


COLUMNS = [
    "timestep",
    "voltage_x_reg",
    "voltage_x",
    "voltage_y_reg",
    "voltage_y",
    "voltage_z_reg",
    "voltage_z",
    "x_out",
    "y_out",
    "z_out",
]


def parse_plot_range(value):
    """Parse an inclusive-exclusive row range in the form M:N."""
    parts = value.split(":")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("range must be formatted as M:N")

    try:
        start, stop = (int(part) for part in parts)
    except ValueError as error:
        raise argparse.ArgumentTypeError("range bounds must be integers") from error

    if start < 0 or stop < 0 or start > stop:
        raise argparse.ArgumentTypeError(
            "range bounds must be nonnegative with M less than or equal to N"
        )
    return start, stop


def load_data(path):
    """Load one whitespace-delimited Deltabot recording."""
    data = pd.read_csv(path, sep=r"\s+", header=None)
    if data.shape[1] != len(COLUMNS):
        raise ValueError(
            f"{path} contains {data.shape[1]} columns; "
            f"expected {len(COLUMNS)}."
        )
    data.columns = COLUMNS
    
    # Z axis was dominating the scale with an offset, so scale values along each axis.
    # in_scaler = StandardScaler()
    # out_scaler = StandardScaler()

    # data[["voltage_x", "voltage_y", "voltage_z"]] = in_scaler.fit_transform(data[["voltage_x", "voltage_y", "voltage_z"]])
    # data[["x_out", "y_out", "z_out"]] = out_scaler.fit_transform(data[["x_out", "y_out", "z_out"]])
    # print(f"Loaded {path} with {len(data)} rows.")
    return data


def plot_recording(data, title, output_path=None, show=False):
    """Plot direct input/output comparisons without smoothing."""
    figure, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    for i, axis in enumerate(["x", "y", "z"]):
        input_col = f"voltage_{axis}"
        output_col = f"{axis}_out"

        axes[i].plot(
            data["timestep"],
            data[input_col],
            color="tab:green",
            label=f"voltage_{axis}",
            linewidth=2,
        )
        axes[i].plot(
            data["timestep"],
            data[output_col],
            color="tab:blue",
            label=f"{axis}_out",
            linewidth=2,
        )
        axes[i].set_title(f"{axis.upper()} input vs output")
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(loc="upper right")
        axes[i].set_ylabel("Value")

    axes[-1].set_xlabel("Timestep")
    figure.suptitle(title)
    figure.tight_layout()

    if output_path is not None:
        figure.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="Data file(s) or a directory containing .txt files to plot",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for PNG plots; omit to display plots interactively",
    )
    parser.add_argument(
        "--range",
        dest="plot_range",
        type=parse_plot_range,
        metavar="M:N",
        help="Plot rows M through N-1; by default, plot the entire recording",
    )
    args = parser.parse_args()

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    files_to_plot = []
    for path in args.paths:
        if path.is_dir():
            files_to_plot.extend(sorted(path.glob("*.txt")))
        elif path.suffix.lower() in {".txt", ".dat"}:
            files_to_plot.append(path)
        else:
            raise ValueError(f"Unsupported input: {path}. Use .txt/.dat files or a directory.")

    for path in files_to_plot:
        data = load_data(path)
        if args.plot_range is not None:
            start, stop = args.plot_range
            data = data.iloc[start:stop]
        output_path = None
        if args.output_dir is not None:
            output_path = args.output_dir / f"{path.stem}.png"
        plot_recording(
            data,
            title=path.name,
            output_path=output_path,
            show=args.output_dir is None,
        )
        if output_path is not None:
            print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
