#!/usr/bin/env python3
"""Train one global inverse controller through a global plant (lstm_global.py).

The controller network and training loop are the ones in controller.py
(run_controller); this script feeds them pooled, globally scaled data:

* The controller works in its own units, given by a fixed scaler file
  (--scaler, default results/global_controller.scaler.json) instead of one
  refitted every run. It is copied next to the controller as
  <filename>.scaler.json; use that scaler (not the plant's) when deploying it.
* The plant still works in its own units (<plant>.scaler.json, written by
  lstm_global.py). Fixed conversions between the two scalers sit around the
  frozen plant in the closed loop, so the plant always sees its own units.
* Look-back is read from the plant, so the two always match.
* The test report is per segment, and compares the closed loop
  (controller voltages -> plant) with the plant driven by the voltages that
  were really applied. The controller should get close to, or beat, that
  baseline; if it is much worse, it has not learned the inverse.

Usage:
    python ml4deltabot/controller_global.py \
        --plant-model ml4deltabot/results/global_plant.keras \
        --input-directory /dls/science/users/twy76392/ML/campaign \
        --stride 10 --filename global_plant_controller
"""

import argparse
import math as mt
from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

from controller import run_controller
from lstm_global import (
    ALL_SEGMENTS,
    build_windows,
    fit_global_scaler,
    load_scaler,
    load_segments,
    parse_segment_weights,
    per_segment_report,
    plot_per_segment,
    save_scaler,
    scaler_conversion,
    scaler_path_for,
    print_segment_share,
    segment_sample_weights,
)
from lstm_plant import (
    MOTION_FEATURES,
    STATE_FEATURES,
    VOLTAGE_FEATURES,
    channel_loss_weights,
    log_timestamp,
)

# Fixed controller scaler, reused by every run (see --scaler)
DEFAULT_CONTROLLER_SCALER = Path(__file__).resolve().parent / "results" / "global_controller.scaler.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plant-model", type=str, required=True,
                        help="Global plant from lstm_global.py (its .scaler.json must sit next to it)")
    parser.add_argument("--scaler", type=str, default=str(DEFAULT_CONTROLLER_SCALER),
                        help="Fixed controller scaler JSON (default: %(default)s)")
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
    parser.add_argument("--stride", type=int, default=1,
                        help="Keep every N-th window (1 = all windows)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Maximum training epochs (early stopping may end sooner)")
    parser.add_argument("--batchsize", type=int, default=64,
                        help="Global batch size (split across the GPUs)")
    parser.add_argument("--velocity-weight", type=float, default=1.0,
                        help="Loss weight for velocity targets (position = 1)")
    parser.add_argument("--accel-weight", type=float, default=0.1)
    parser.add_argument("--jerk-weight", type=float, default=0.01)
    parser.add_argument("--zoom", type=int, nargs=2, metavar=("START", "END"), default=None,
                        help="Also save plots zoomed to test windows START..END")
    parser.add_argument("--filename", type=str, default=None,
                        help="Controller name, saved next to the plant as <filename>.keras "
                             "(default: <plant>_controller)")
    args = parser.parse_args()

    unknown = set(args.holdout_segments) - set(args.dataset_segments)
    if unknown:
        parser.error(f"--holdout-segments not in --dataset-segments: {sorted(unknown)}")
    try:
        segment_weights = parse_segment_weights(args.segment_weights, args.dataset_segments)
    except ValueError as err:
        parser.error(str(err))

    plant_path = Path(args.plant_model)
    plant_scaler_path = scaler_path_for(plant_path)
    # Fail before the (slow) dataset load
    if not plant_path.is_file():
        raise FileNotFoundError(f"Plant model not found: {plant_path}")
    if not plant_scaler_path.is_file():
        raise FileNotFoundError(
            f"Plant scaler not found: {plant_scaler_path}. Train the plant with lstm_global.py."
        )
    plant_scaler = load_scaler(plant_scaler_path)
    scaler_source = Path(args.scaler) if args.scaler else DEFAULT_CONTROLLER_SCALER
    # No fixed controller scaler yet: fit one on the training split once the
    # data is loaded, and save it as the fixed scaler for every later run.
    fit_new_scaler = not scaler_source.is_file()
    if fit_new_scaler:
        scaler = None
        print(f"Controller scaler not found: {scaler_source}; fitting a new one from this dataset")
    else:
        scaler = load_scaler(scaler_source)
        missing = sorted((set(STATE_FEATURES) | set(VOLTAGE_FEATURES) | set(MOTION_FEATURES))
                         - set(scaler))
        if missing:
            raise KeyError(f"Controller scaler {scaler_source} lacks columns: {missing}")
    filename = (args.filename or f"{plant_path.stem}_controller").removesuffix(".keras")
    controller_path = plant_path.parent / f"{filename}.keras"
    controller_scaler_path = scaler_path_for(controller_path)

    plant = load_model(plant_path)
    look_back = int(plant.inputs[0].shape[1])
    del plant
    horizon = mt.ceil(look_back / 3)

    targets = MOTION_FEATURES
    loss_weights = channel_loss_weights(
        targets, args.accel_weight, args.jerk_weight, args.velocity_weight
    )
    print(f"Plant        : {plant_path}")
    print(f"Plant scaler : {plant_scaler_path}")
    print(f"Ctrl scaler  : {scaler_source}{' (new, fitted below)' if fit_new_scaler else ''} "
          f"(copied to {controller_scaler_path})")
    print(f"Look back    : {look_back}")
    print(f"Horizon      : {horizon}")
    print(f"Stride       : {args.stride}")
    print(f"Batch size   : {args.batchsize}")
    print(f"Epochs       : {args.epochs}")
    print(f"Segments     : {args.dataset_segments}")
    print(f"Held out     : {args.holdout_segments or 'none'}")
    print(f"Loss weights : {dict(zip(targets, loss_weights))}")
    print(f"Seg. weights : {segment_weights}")

    # Reference = desired future motion, plus the measured future voltages,
    # which are split off and only used for the baseline in the report.
    n_motion = len(MOTION_FEATURES)
    recordings = load_segments(Path(args.input_directory), args.dataset_segments)

    if fit_new_scaler:
        scaler = fit_global_scaler(recordings, exclude_segments=args.holdout_segments)
        scaler_source.parent.mkdir(parents=True, exist_ok=True)
        save_scaler(scaler, scaler_source)
        print("WARNING: new controller scaler. Controllers trained with an earlier "
              "global_controller.scaler.json use different units and cannot share it.")

    # Keep a copy next to the controller so the model and its units travel together
    if scaler_source.resolve() != controller_scaler_path.resolve():
        save_scaler(scaler, controller_scaler_path)

    # Fixed maps between controller units and plant units (see run_controller)
    plant_units = {
        "state": scaler_conversion(scaler, plant_scaler, STATE_FEATURES),
        "voltage": scaler_conversion(scaler, plant_scaler, VOLTAGE_FEATURES),
        "motion": scaler_conversion(plant_scaler, scaler, MOTION_FEATURES),
    }

    windows = build_windows(
        recordings, scaler, STATE_FEATURES, targets,
        MOTION_FEATURES + VOLTAGE_FEATURES, look_back,
        stride=args.stride,
        holdout_segments=args.holdout_segments,
        max_train_windows_per_segment=args.max_train_windows_per_segment,
        max_validation_windows_per_segment=args.max_validation_windows_per_segment,
        max_test_windows_per_segment=args.max_test_windows_per_segment,
    )
    del recordings

    state_train, ref_train, target_train, segment_train = windows["train"]
    state_val, ref_val, target_val, segment_val = windows["validation"]
    # Validation is weighted like training; the per-segment test report is not.
    weight_train = segment_sample_weights(segment_train, segment_weights, "train")
    weight_val = segment_sample_weights(segment_val, segment_weights, "validation")
    state_test, ref_test, target_test, segment_test = windows["test"]
    print_segment_share(segment_test, None, "test, unweighted")
    voltage_test = ref_test[..., n_motion:]
    ref_train, ref_val, ref_test = (
        r[..., :n_motion] for r in (ref_train, ref_val, ref_test)
    )

    controller = run_controller(
        model_path=plant_path,
        look_back=look_back,
        horizon=horizon,
        state_train=state_train,
        ref_train=ref_train,
        target_train=target_train,
        state_test=state_test,
        ref_test=ref_test,
        target_test=target_test,
        state_validation=state_val,
        ref_validation=ref_val,
        target_validation=target_val,
        loss_weights=loss_weights,
        filename=filename,
        targets=None,  # plots are made per segment below
        batch_size=args.batchsize,
        plant_units=plant_units,
        sample_weight_train=weight_train,
        sample_weight_validation=weight_val,
        epochs=args.epochs,
    )

    # -----------------------------------------------------
    # Per-segment report (everything in controller units)
    # -----------------------------------------------------
    log_timestamp("Evaluating closed loop on the test split")
    plant = load_model(plant_path)

    def convert(x, key):
        scale, offset = plant_units[key]
        return x * scale + offset

    def run_plant(voltage):
        """Plant on controller-unit inputs; prediction back in controller units."""
        motion = plant.predict(
            [convert(state_test, "state"), convert(voltage, "voltage")],
            batch_size=args.batchsize, verbose=0,
        )
        return convert(motion, "motion")

    voltages = controller.predict([state_test, ref_test], batch_size=args.batchsize, verbose=0)
    closed_loop = run_plant(voltages)
    measured = run_plant(voltage_test)

    if not np.all(np.isfinite(closed_loop)):
        print("Closed-loop predictions contain non-finite values; skipping report.")
        return

    results_dir = plant_path.parent
    per_segment_report(
        measured, target_test, segment_test, targets, loss_weights, scaler,
        csv_path=results_dir / f"{filename}.baseline_per_segment.csv",
        title="Baseline: plant driven by the MEASURED voltages",
    )
    per_segment_report(
        closed_loop, target_test, segment_test, targets, loss_weights, scaler,
        csv_path=results_dir / f"{filename}.per_segment.csv",
        title="Closed loop: plant driven by the CONTROLLER voltages",
    )
    plot_per_segment(closed_loop, target_test, segment_test, targets, filename, "controller", args.zoom)


if __name__ == "__main__":
    main()
