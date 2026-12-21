#!/usr/bin/env python3
"""Train one global plant model on every campaign segment at once.

Differences from lstm_plant.py:

* Global scaling. lstm_plant/load_dataset standardise every recording on its
  own, which erases the absolute scale (a 20 um move and a 200 um move, or the
  `low` and `high` segments, become identical). Here the raw signals are
  loaded, the derivatives are taken in physical units, and ONE fixed scaler
  (--scaler, default results/global_plant.scaler.json) is applied instead of
  refitting one every run. It is copied next to the model as
  <filename>.scaler.json and must be reused by the controller and by any
  closed-loop simulation.

* Pooled segments. The segments (quiet_start, low, high, mimo, positions,
  noise, moves, sweep, full_odd, quiet_end) are different excitations of the
  same system, so they are combined to train a single plant. Each window
  remembers its segment so the test error can be reported per segment.

* Balancing. --max-train-windows-per-segment caps how many training windows a
  segment contributes, so a long segment does not dominate.

* Segment weights. --segment-weights mimo=3 moves=3 quiet_start=0.2 scales
  each segment's windows in the training (and validation) loss, so the more
  informative excitations count for more. Unlisted segments get weight 1.

* Hold-out check. --holdout-segments drops segments from training and
  validation but keeps them in the test report: a leave-one-segment-out test
  of whether the other excitations cover that behaviour.

Usage:
    python ml4deltabot/lstm_global.py \
        --input-directory /dls/science/users/twy76392/ML/latest \
        --lookback 50 --memoryunits 64 --batchsize 1024 --epochs 55 \
        --stride 10 --filename global_plant
"""

import argparse
import csv
import json
import math as mt
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from load_dataset import create_sequences
from lstm_plant import (
    STATE_FEATURES,
    MOTION_FEATURES,
    VOLTAGE_FEATURES,
    POSITION_FEATURES,
    channel_loss_weights,
    check_model_exists,
    log_timestamp,
    plot_true_vs_predicted,
    plot_zoom,
    prediction_plot_dirs,
    prepare_ml_model,
)

ALL_SEGMENTS = [
    "quiet_start",
    "low",
    "high",
    "mimo",
    "positions",
    "noise",
    "moves",
    "sweep",
    "full_odd",
    "quiet_end",
]

AXES = ("x", "y", "z")
SAMPLE_DT = 1 / 40000  # PandA capture period, as in load_dataset.load_h5_file
DERIVATIVES = ("velocity", "accel", "jerk")
SCALED_COLUMNS = (
    VOLTAGE_FEATURES
    + POSITION_FEATURES
    + [f"{d}_{ax}" for d in DERIVATIVES for ax in AXES]
)

TRAIN_FRACTION = 0.60
TEST_FRACTION = 0.80  # train | test | validation = 60 | 20 | 20, per recording

# Fixed plant scaler, reused by every new model (see --scaler)
DEFAULT_PLANT_SCALER = Path(__file__).resolve().parent / "results" / "global_plant.scaler.json"


# -----------------------------------------------
# Loading (raw, physical units)
# -----------------------------------------------
def load_raw_h5_file(h5_file):
    """Like load_dataset.load_h5_file, but without per-file standardisation.

    Positions stay in encoder counts, voltages in PGEN units, and the
    derivatives are taken from the raw position, so they are comparable
    between recordings.
    """
    with open(h5_file.with_suffix(".json")) as f:
        pgens = json.load(f).get("pgens", {})

    with h5py.File(h5_file, "r") as f:
        data = {
            "timestep": f["PCAP.TS_START.Value"][:],
            "position_x": f["INENC1.VAL.Value"][:],
            "position_y": f["INENC2.VAL.Value"][:],
            "position_z": f["INENC3.VAL.Value"][:],
        }
        for ax in AXES:
            pgen = pgens.get(ax)
            data[f"voltage_{ax}"] = (
                f[f"{pgen}.OUT.Value"][:] if pgen is not None else 0.0
            )
    df = pd.DataFrame(data)

    for ax in AXES:
        signal = df[f"position_{ax}"].to_numpy(dtype=np.float64)
        for name in DERIVATIVES:
            signal = np.gradient(signal, SAMPLE_DT)
            df[f"{name}_{ax}"] = signal

    return df


def load_segments(input_dir, segments):
    """Load every recording of every segment.

    Returns a list of dicts {"segment", "file", "data"} (data unscaled).
    """
    recordings = []
    for segment in segments:
        files = sorted((input_dir / segment).glob("*.h5"))
        print(f"Segment {segment:12s}: {len(files)} recording(s)")
        if not files:
            print(f"  WARNING: no .h5 files in {input_dir / segment}")
        for h5_file in files:
            recordings.append(
                {"segment": segment, "file": h5_file.name, "data": load_raw_h5_file(h5_file)}
            )
    if not recordings:
        raise FileNotFoundError(f"No recordings found under {input_dir}")
    return recordings


# -----------------------------------------------
# Global scaler
# -----------------------------------------------
def fit_global_scaler(recordings, exclude_segments=()):
    """Mean/std per column over the training part of every recording.

    Only the first TRAIN_FRACTION of each recording is used (no leakage from
    test/validation), and held-out segments are excluded.
    """
    parts = [
        rec["data"][SCALED_COLUMNS].iloc[: int(len(rec["data"]) * TRAIN_FRACTION)]
        for rec in recordings
        if rec["segment"] not in exclude_segments
    ]
    stacked = pd.concat(parts, ignore_index=True).to_numpy(dtype=np.float64)
    mean = stacked.mean(axis=0)
    std = stacked.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return {
        col: {"mean": float(m), "std": float(s)}
        for col, m, s in zip(SCALED_COLUMNS, mean, std)
    }


def apply_scaler(df, scaler):
    out = df.copy()
    for col, stats in scaler.items():
        out[col] = (df[col] - stats["mean"]) / stats["std"]
    return out


def scaler_conversion(from_scaler, to_scaler, columns):
    """(scale, offset) with x_to = x_from * scale + offset, per column.

    Both scalers standardise the same raw signal, so
    raw = x_from * std_from + mean_from = x_to * std_to + mean_to.
    """
    scale = np.array(
        [from_scaler[c]["std"] / to_scaler[c]["std"] for c in columns], dtype=np.float32
    )
    offset = np.array(
        [(from_scaler[c]["mean"] - to_scaler[c]["mean"]) / to_scaler[c]["std"] for c in columns],
        dtype=np.float32,
    )
    return scale, offset


def scaler_path_for(model_path):
    model_path = Path(model_path)
    return model_path.with_name(f"{model_path.stem}.scaler.json")


def save_scaler(scaler, path):
    with open(path, "w") as f:
        json.dump(scaler, f, indent=2)
    print(f"Scaler saved to {path}")


def load_scaler(path):
    with open(path) as f:
        return json.load(f)


# -----------------------------------------------
# Windows
# -----------------------------------------------
def build_windows(
    recordings,
    scaler,
    features,
    targets,
    reference_features,
    look_back,
    stride=1,
    holdout_segments=(),
    max_train_windows_per_segment=None,
    max_validation_windows_per_segment=None,
    max_test_windows_per_segment=None,
    seed=0,
):
    """Scale every recording with the global scaler and window it.

    Each recording is split 60/20/20 in time (train/test/validation) before
    windowing, as in load_dataset.create_training_dataset, so no window
    crosses a split or a recording boundary.

    Returns {"train"|"test"|"validation": (history, reference, target, segment)}
    where segment is an array with the segment name of every window. Held-out
    segments appear only in "test". The training set is shuffled (prepare_ml_model
    fits with shuffle=False, and the pooled windows are ordered by segment).
    """
    rng = np.random.default_rng(seed)
    horizon = mt.ceil(look_back / 3)
    splits = {name: ([], [], [], []) for name in ("train", "test", "validation")}

    for rec in recordings:
        data = apply_scaler(rec["data"], scaler)
        inputs = data[features].to_numpy()
        outputs = data[targets].to_numpy()
        reference = data[reference_features].to_numpy()

        n = len(data)
        bounds = {
            "train": (0, int(n * TRAIN_FRACTION)),
            "test": (int(n * TRAIN_FRACTION), int(n * TEST_FRACTION)),
            "validation": (int(n * TEST_FRACTION), n),
        }
        held_out = rec["segment"] in holdout_segments
        for name, (start, end) in bounds.items():
            if held_out and name != "test":
                continue
            history, ref, target = create_sequences(
                inputs[start:end], outputs[start:end], look_back, stride,
                reference[start:end],
            )
            parts = splits[name]
            parts[0].append(history)
            parts[1].append(ref)
            parts[2].append(target)
            parts[3].append(np.full(len(history), rec["segment"], dtype=object))

    result = {}
    for name, (history, ref, target, segment) in splits.items():
        if not history:
            raise ValueError(f"No {name} windows (every segment held out?)")
        result[name] = [
            np.concatenate(history),
            np.concatenate(ref),
            np.concatenate(target),
            np.concatenate(segment),
        ]

    # Balance and shuffle the training set
    history, ref, target, segment = result["train"]
    keep = []
    for name in np.unique(segment):
        idx = np.flatnonzero(segment == name)
        if max_train_windows_per_segment and len(idx) > max_train_windows_per_segment:
            idx = rng.choice(idx, max_train_windows_per_segment, replace=False)
        keep.append(idx)
    keep = rng.permutation(np.concatenate(keep))
    result["train"] = [history[keep], ref[keep], target[keep], segment[keep]]

    # Balance validation and test the same way, so val_loss (early stopping,
    # best weights) and the overall test error are not dominated by the
    # longest segments. Both stay in time order (random subset, sorted).
    for name, cap in (
        ("validation", max_validation_windows_per_segment),
        ("test", max_test_windows_per_segment),
    ):
        if not cap:
            continue
        history, ref, target, segment = result[name]
        keep = []
        for seg in np.unique(segment):
            idx = np.flatnonzero(segment == seg)
            if len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            keep.append(idx)
        keep = np.sort(np.concatenate(keep))
        result[name] = [history[keep], ref[keep], target[keep], segment[keep]]

    for name, (history, ref, target, segment) in result.items():
        names, counts = np.unique(segment, return_counts=True)
        print(
            f"{name:10s}: history {history.shape}, reference {ref.shape}, "
            f"target {target.shape}"
        )
        print("            " + ", ".join(f"{s}={c}" for s, c in zip(names, counts)))
    assert result["train"][2].shape[1] == horizon

    return {name: tuple(parts) for name, parts in result.items()}


# -----------------------------------------------
# Segment weights
# -----------------------------------------------
def parse_segment_weights(items, segments):
    """Turn ["mimo=3", "quiet_start=0.2"] into {segment: weight}.

    Segments that are not listed get weight 1. A weight of 0 removes the
    segment from the loss (its windows still cost training time; drop it
    from --dataset-segments instead to skip it entirely).
    """
    weights = {segment: 1.0 for segment in segments}
    for item in items or []:
        name, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--segment-weights entry '{item}' is not NAME=WEIGHT")
        if name not in weights:
            raise ValueError(f"--segment-weights: unknown segment '{name}' (have {segments})")
        weight = float(value)
        if weight < 0 or not np.isfinite(weight):
            raise ValueError(f"--segment-weights: weight for '{name}' must be >= 0, got {value}")
        weights[name] = weight
    return weights


def print_segment_share(segment, sample_weight, split_name, weights=None):
    """Print each segment's window count and share of the split's loss.

    weights=None marks an unweighted split (the test report): every window
    counts 1 and the share is just the segment's share of the windows.
    """
    if sample_weight is None:
        sample_weight = np.ones(len(segment), dtype=np.float32)
    sample_weight = np.ravel(sample_weight)
    total = sample_weight.sum()
    print(f"Loss share per segment ({split_name}):")
    for name in np.unique(segment):
        mask = segment == name
        share = sample_weight[mask].sum() / total
        weight = f"weight {weights[name]:6.3f}  " if weights is not None else ""
        print(f"  {name:12s} {weight}windows {int(mask.sum()):9d}  share {100 * share:5.1f}%")


def segment_sample_weights(segment, weights, split_name=None):
    """Per-window loss weight for Keras fit(sample_weight=...), shape (N, 1).

    Each window gets the weight of its segment, normalised so the mean
    weight over the split is 1. The loss then keeps its usual scale (same
    learning rate behaviour as unweighted training); only the balance
    between segments changes.

    A segment's share of the loss is weight x number of windows, so combine
    with --max-train-windows-per-segment if the segments differ in length.
    """
    raw = np.array([weights[s] for s in segment], dtype=np.float32)
    total = raw.sum()
    if total <= 0:
        raise ValueError("All segment weights are 0 for this split")
    sample_weight = raw * (len(raw) / total)

    if split_name is not None:
        print_segment_share(segment, sample_weight, split_name, weights)
    # Shape (N, 1): WeightedMSE returns one loss per window AND horizon step,
    # (batch, horizon). A (N,) weight would broadcast against the horizon
    # axis instead of the batch axis; (N, 1) applies it to every step.
    return sample_weight[:, None]


# -----------------------------------------------
# Per-segment evaluation
# -----------------------------------------------
def per_segment_report(
    prediction, target, segment, targets, loss_weights, scaler,
    csv_path=None, title="Per-segment test error",
):
    """Print and save the error of every segment (and overall).

    wMSE is the training loss (scaled units). Position RMSE is also given in
    raw encoder counts, using the global scaler, so it is comparable between
    segments and runs.
    """
    weights = np.ones(len(targets)) if loss_weights is None else np.asarray(loss_weights)
    position_idx = [targets.index(p) for p in POSITION_FEATURES if p in targets]

    rows = []
    groups = [(name, segment == name) for name in np.unique(segment)]
    groups.append(("ALL", np.ones(len(segment), dtype=bool)))
    for name, mask in groups:
        pred = prediction[mask].astype(np.float64)
        true = target[mask].astype(np.float64)
        squared = (pred - true) ** 2
        row = {
            "segment": name,
            "windows": int(mask.sum()),
            "weighted_mse": float(np.mean((squared * weights).sum(-1) / weights.sum())),
        }
        for i, t in enumerate(targets):
            rmse = float(np.sqrt(squared[..., i].mean()))
            variance = true[..., i].var()
            row[f"rmse_{t}"] = rmse
            row[f"r2_{t}"] = float(1 - squared[..., i].mean() / variance) if variance > 1e-12 else float("nan")
            if t in scaler:
                row[f"rmse_{t}_raw"] = rmse * scaler[t]["std"]
        rows.append(row)

    print(f"\n{title}")
    header = f"{'segment':12s} {'windows':>9s} {'wMSE':>10s}"
    header += "".join(f" {'RMSE ' + targets[i] + ' [cnt]':>22s}" for i in position_idx)
    print(header)
    print("-" * len(header))
    for row in rows:
        line = f"{row['segment']:12s} {row['windows']:9d} {row['weighted_mse']:10.5f}"
        line += "".join(f" {row[f'rmse_{targets[i]}_raw']:22.3f}" for i in position_idx)
        print(line)

    if csv_path is not None:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Per-segment metrics saved to {csv_path}")
    return rows


def plot_per_segment(prediction, target, segment, targets, run_name, model_kind, zoom=None):
    """True vs predicted plots, one folder per segment:
    plots/<run_name>/<segment>/<model_kind>/{full,zoom_*}/<target>.png
    """
    for name in np.unique(segment):
        mask = segment == name
        pred, true = prediction[mask], target[mask]
        full_dir, zoom_dir = prediction_plot_dirs(f"{run_name}/{name}", model_kind, zoom)
        for i, t in enumerate(targets):
            true_flat = true[:, :, i].flatten()
            plot_true_vs_predicted(
                np.arange(len(true_flat)),
                true_flat,
                pred[:, :, i].flatten(),
                t,
                f"{t} - {name}",
                "Time step",
                full_dir / f"{t}.png",
            )
            if zoom_dir is not None:
                plot_zoom(true, pred, i, t, zoom, zoom_dir / f"{t}.png")
    print(f"Plots saved under {full_dir.parents[2]}")


# -----------------------------------------------
# Main
# -----------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--input-directory", type=str, required=True,
                        help="Directory containing one sub-directory per segment")
    parser.add_argument("--dataset-segments", type=str, nargs="+", default=ALL_SEGMENTS,
                        help=f"Segments to pool (default: {' '.join(ALL_SEGMENTS)})")
    parser.add_argument("--holdout-segments", type=str, nargs="*", default=[],
                        help="Segments excluded from training/validation but kept in the test report")
    parser.add_argument("--max-train-windows-per-segment", type=int, default=None,
                        help="Cap on training windows per segment (balancing)")
    parser.add_argument("--max-validation-windows-per-segment", type=int, default=None,
                        help="Cap on validation windows per segment (balances val_loss)")
    parser.add_argument("--max-test-windows-per-segment", type=int, default=None,
                        help="Cap on test windows per segment (balances the test report)")
    parser.add_argument("--segment-weights", type=str, nargs="*", default=[],
                        metavar="SEGMENT=WEIGHT",
                        help="Loss weight per segment, e.g. mimo=3 moves=3 quiet_start=0.2 "
                             "(unlisted segments = 1)")
    parser.add_argument("--scaler", type=str, default=str(DEFAULT_PLANT_SCALER),
                        help="Fixed plant scaler JSON for new models (default: %(default)s)")
    parser.add_argument("--lookback", type=int, required=True)
    parser.add_argument("--memoryunits", type=int, required=True)
    parser.add_argument("--batchsize", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--stride", type=int, default=1,
                        help="Keep every N-th window (1 = all windows)")
    parser.add_argument("--velocity-weight", type=float, default=1.0,
                        help="Loss weight for velocity targets (position = 1)")
    parser.add_argument("--accel-weight", type=float, default=0.1)
    parser.add_argument("--jerk-weight", type=float, default=0.01)
    parser.add_argument("--zoom", type=int, nargs=2, metavar=("START", "END"), default=None,
                        help="Also save plots zoomed to test windows START..END")
    parser.add_argument("--filename", type=str, required=True,
                        help="Model name; saved as results/<filename>.keras")
    args = parser.parse_args()

    unknown = set(args.holdout_segments) - set(args.dataset_segments)
    if unknown:
        parser.error(f"--holdout-segments not in --dataset-segments: {sorted(unknown)}")
    try:
        segment_weights = parse_segment_weights(args.segment_weights, args.dataset_segments)
    except ValueError as err:
        parser.error(str(err))

    input_dir = Path(args.input_directory)
    look_back = args.lookback
    features = STATE_FEATURES
    targets = MOTION_FEATURES
    reference_features = VOLTAGE_FEATURES  # future voltages only, never future motion
    loss_weights = channel_loss_weights(
        targets, args.accel_weight, args.jerk_weight, args.velocity_weight
    )

    print(f"Segments           : {args.dataset_segments}")
    print(f"Held out           : {args.holdout_segments or 'none'}")
    print(f"History features   : {features}")
    print(f"Reference features : {reference_features}")
    print(f"Targets            : {targets}")
    print(f"Loss weights       : {dict(zip(targets, loss_weights))}")
    print(f"Segment weights    : {segment_weights}")

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(exist_ok=True)
    model_path = results_dir / f"{args.filename}.keras"
    scaler_path = scaler_path_for(model_path)

    # Resolve the scaler before the (slow) dataset load.
    # Reuse the scaler of an existing model, otherwise its inputs change units
    scaler_source = Path(args.scaler) if args.scaler else DEFAULT_PLANT_SCALER
    fit_new_scaler = False
    if model_path.exists() and scaler_path.exists():
        scaler = load_scaler(scaler_path)
        print(f"Using existing scaler {scaler_path}")
    elif model_path.exists():
        raise FileNotFoundError(
            f"{model_path} exists but its scaler {scaler_path} does not; "
            "retrain under a new --filename."
        )
    elif scaler_source.is_file():
        scaler = load_scaler(scaler_source)
        missing = sorted((set(features) | set(targets) | set(reference_features)) - set(scaler))
        if missing:
            raise KeyError(f"Plant scaler {scaler_source} lacks columns: {missing}")
        print(f"Using fixed scaler {scaler_source}")
        # Keep a copy next to the model so the model and its units travel together
        if scaler_source.resolve() != scaler_path.resolve():
            save_scaler(scaler, scaler_path)
    else:
        # No fixed scaler yet: fit one on the training split once the data is
        # loaded, and save it as the fixed scaler for every later run.
        fit_new_scaler = True
        print(f"Plant scaler not found: {scaler_source}; fitting a new one from this dataset")

    recordings = load_segments(input_dir, args.dataset_segments)

    if fit_new_scaler:
        scaler = fit_global_scaler(recordings, exclude_segments=args.holdout_segments)
        scaler_source.parent.mkdir(parents=True, exist_ok=True)
        save_scaler(scaler, scaler_source)
        if scaler_source.resolve() != scaler_path.resolve():
            save_scaler(scaler, scaler_path)
        print("WARNING: new plant scaler. Models trained with an earlier "
              "global_plant.scaler.json use different units and cannot share it.")

    windows = build_windows(
        recordings, scaler, features, targets, reference_features, look_back,
        stride=args.stride,
        holdout_segments=args.holdout_segments,
        max_train_windows_per_segment=args.max_train_windows_per_segment,
        max_validation_windows_per_segment=args.max_validation_windows_per_segment,
        max_test_windows_per_segment=args.max_test_windows_per_segment,
    )
    del recordings
    X_train, X_ref_train, Y_train, segment_train = windows["train"]
    X_validation, X_ref_validation, Y_validation, segment_validation = windows["validation"]
    X_test, X_ref_test, Y_test, segment_test = windows["test"]

    # Validation is weighted too, so early stopping / LR reduction follow the
    # same objective as training. The test report below stays unweighted.
    weight_train = segment_sample_weights(segment_train, segment_weights, "train")
    weight_validation = segment_sample_weights(segment_validation, segment_weights, "validation")
    print_segment_share(segment_test, None, "test, unweighted")

    if not check_model_exists(model_path):
        prepare_ml_model(
            model_path,
            features,
            targets,
            X_train,
            X_ref_train,
            Y_train,
            X_validation,
            X_ref_validation,
            Y_validation,
            args.epochs,
            args.batchsize,
            len(VOLTAGE_FEATURES),
            len(POSITION_FEATURES),
            look_back,
            args.memoryunits,
            tcn_kernel_size=5,
            model_seed=50,
            model_dropout=0.05,
            loss_weights=loss_weights,
            sample_weight_train=weight_train,
            sample_weight_validation=weight_validation,
        )

    from tensorflow.keras.models import load_model

    log_timestamp("Evaluating on the test split")
    model = load_model(model_path)
    prediction = model.predict([X_test, X_ref_test], batch_size=args.batchsize, verbose=0)
    if not np.all(np.isfinite(prediction)):
        print("Predictions contain non-finite values; skipping metrics and plots.")
        return

    per_segment_report(
        prediction, Y_test, segment_test, targets, loss_weights, scaler,
        csv_path=results_dir / f"{args.filename}.per_segment.csv",
        title="Plant: per-segment test error (measured voltages -> predicted motion)",
    )
    plot_per_segment(prediction, Y_test, segment_test, targets, args.filename, "plant", args.zoom)


if __name__ == "__main__":
    main()
