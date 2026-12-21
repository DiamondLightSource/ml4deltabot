#!/usr/bin/env python3

import os
import math as mt
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Input,
    Dense,
    Flatten,
    Concatenate,
    Reshape,
    Rescaling,
)

from load_dataset import load_h5_dataset
from load_dataset import(
    load_h5_dataset,
    create_training_dataset,
)
from lstm_plant import(
    TemporalAttention,
    WeightedMSE,
    channel_loss_weights,
    get_strategy,
    trim_to_batch,
    plot_true_vs_predicted,
    plot_zoom,
    prediction_plot_dirs,
    VOLTAGE_FEATURES,
    STATE_FEATURES,
    MOTION_FEATURES,
)

N_VOLTAGE = len(VOLTAGE_FEATURES)


def plot_controller_predictions(
    closed_loop_model, state_test, ref_test, target_test, targets, segment,
    zoom=None, batch_size=64,
):
    """Desired motion vs the motion the frozen plant predicts for the
    controller's voltages, one plot per target (same layout as lstm_plant)."""
    prediction = closed_loop_model.predict(
        [state_test, ref_test], batch_size=batch_size, verbose=0
    )
    print(f"Test results: {prediction.shape}")
    if not np.all(np.isfinite(prediction)):
        print(
            f" Predictions contain {np.count_nonzero(~np.isfinite(prediction))} "
            "non-finite values; training diverged. Skipping metrics and plots."
        )
        return
    full_dir, zoom_dir = prediction_plot_dirs(segment, "controller", zoom)

    for i, target in enumerate(targets):
        true_flat = target_test[:, :, i].flatten()
        predicted_flat = prediction[:, :, i].flatten()
        absolute_errors = np.abs(true_flat - predicted_flat)
        p50, p90, p95, p99 = np.percentile(absolute_errors, [50, 90, 95, 99])
        print(f" Target: {target}")
        print(f" MSE: {mean_squared_error(true_flat, predicted_flat):.6f}")
        print(f" MAE: {mean_absolute_error(true_flat, predicted_flat):.6f}")
        print(
            " Absolute error percentiles "
            f"(P50/P90/P95/P99): {p50:.6f} / {p90:.6f} / {p95:.6f} / {p99:.6f}"
        )
        print(f" R²: {r2_score(true_flat, predicted_flat):.6f}")

        plot_true_vs_predicted(
            np.arange(len(true_flat)),
            true_flat,
            predicted_flat,
            target,
            f"{target} (desired vs closed-loop)",
            "Time step",
            full_dir / f"{target}.png",
        )

        if zoom_dir is not None:
            plot_zoom(
                target_test, prediction, i, target, zoom,
                zoom_dir / f"{target}.png",
            )

    print(f"Plots saved to {full_dir.parent}")


def run_controller(
    model_path,
    look_back,
    horizon,
    state_train,
    ref_train,
    target_train,
    state_test,
    ref_test,
    target_test,
    state_validation,
    ref_validation,
    target_validation,
    loss_weights=None,
    filename=None,
    targets=None,
    segment="unknown",
    zoom=None,
    batch_size=64,
    plant_units=None,
    sample_weight_train=None,
    sample_weight_validation=None,
    epochs=50,
):
    """
    Train an inverse controller through a frozen plant model.

    Controller:
        [state_history  (STATE_FEATURES),
         desired_motion (future MOTION_FEATURES)]
                ->
         voltage_sequence

    Frozen Plant:
         [state_history,
          voltage_sequence]
                ->
         predicted_motion

    Loss:
         MSE(predicted_motion, desired_motion)

    The plant only sees voltages as its future input, so the only way to
    lower the loss is to choose voltages that produce the desired motion.

    plant_units: optional {"state", "voltage", "motion": (scale, offset)},
    used when the controller's data is scaled with its own scaler.
    "state" and "voltage" map controller units -> plant units; "motion" maps
    the plant's prediction back to controller units. None = same units.

    sample_weight_train / sample_weight_validation: optional per-window loss
    weights (e.g. per segment, see lstm_global.segment_sample_weights).
    None = every window counts 1. The test loss is always unweighted.
    """

    print(f"Loading plant model from {model_path}")

    # Voltages are standardised in load_dataset, so the plant only knows
    # inputs within the range seen in the data. Limit the controller to it;
    # a fixed ±10 is ~10 std devs out of distribution and makes the
    # (mixed_float16) plant overflow, which turns the loss into NaN.
    voltage_idx = [STATE_FEATURES.index(v) for v in VOLTAGE_FEATURES]
    voltage_limit = float(np.max(np.abs(state_train[..., voltage_idx])))
    print(f"Voltage limit (standardised units): ±{voltage_limit:.3f}")

    # Plant, controller, optimizer and loss are all created inside the scope
    # so their variables are mirrored on every GPU.
    strategy = get_strategy()
    with strategy.scope():
        # -----------------------------------------------------
        # Load and freeze plant
        # -----------------------------------------------------
        plant_model = load_model(
            model_path,
            custom_objects={
                "TemporalAttention": TemporalAttention
            }
        )

        plant_model.trainable = False

        for layer in plant_model.layers:
            layer.trainable = False

        print("Plant model loaded and frozen")

        plant_state_shape = tuple(plant_model.inputs[0].shape[1:])
        plant_reference_width = plant_model.inputs[1].shape[-1]
        if plant_state_shape != tuple(state_train.shape[1:]):
            raise ValueError(
                f"Plant history input {plant_state_shape} does not match the "
                f"dataset {tuple(state_train.shape[1:])}. Train the plant with "
                f"the same features and look-back."
            )
        if plant_reference_width != N_VOLTAGE:
            raise ValueError(
                f"Plant future input has {plant_reference_width} channels; "
                f"expected {N_VOLTAGE} (voltages only). Retrain the plant with "
                f"the current lstm_plant.py so it cannot copy the future motion."
            )

        # -----------------------------------------------------
        # Controller inputs
        # -----------------------------------------------------
        state_input = Input(
            shape=state_train.shape[1:],
            name="state_history",
        )

        ref_input = Input(
            shape=ref_train.shape[1:],
            name="future_reference",
        )

        # -----------------------------------------------------
        # FPGA-friendly controller
        # -----------------------------------------------------
        state_features = Flatten()(state_input)

        ref_features = Flatten()(ref_input)

        x = Concatenate()([
            state_features,
            ref_features,
        ])

        x = Dense(
            64,
            activation="relu",
            name="controller_dense_1",
        )(x)

        x = Dense(
            64,
            activation="relu",
            name="controller_dense_2",
        )(x)

        # -----------------------------------------------------
        # Predict future voltage sequence
        # -----------------------------------------------------
        voltage_output = Dense(
            horizon * N_VOLTAGE,
            activation="tanh",
            name="controller_voltage",
        )(x)

        voltage_output = Reshape(
            (horizon, N_VOLTAGE),
            name="voltage_sequence",
        )(voltage_output)

        # -----------------------------------------------------
        # Scale actuator limits to the voltage range of the data
        # -----------------------------------------------------
        voltage_output = Rescaling(
            voltage_limit,
            name="voltage_limit",
        )(voltage_output)

        # -----------------------------------------------------
        # Frozen plant
        # -----------------------------------------------------
        # The controller may work in different scaled units from the plant
        # (its own scaler). Convert what goes into the plant to the plant's
        # units, and the plant's prediction back to the controller's. These
        # are fixed affine maps, only in the closed loop, never trained.
        plant_state, plant_voltage = state_input, voltage_output
        if plant_units is not None:
            scale, offset = plant_units["state"]
            plant_state = state_input * scale + offset
            scale, offset = plant_units["voltage"]
            plant_voltage = voltage_output * scale + offset

        predicted_motion = plant_model([
            plant_state,
            plant_voltage,
        ])

        if plant_units is not None:
            scale, offset = plant_units["motion"]
            predicted_motion = predicted_motion * scale + offset

        # -----------------------------------------------------
        # Controller + Plant
        # -----------------------------------------------------
        closed_loop_model = Model(
            inputs=[state_input, ref_input],
            outputs=predicted_motion,
            name="inverse_controller",
        )

        closed_loop_model.summary()

        closed_loop_model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=1e-3,
                clipnorm=1.0,
            ),
            loss="mse" if loss_weights is None else WeightedMSE(loss_weights),
            metrics=["mae"],
        )

    # Whole batches only, so no GPU replica gets an empty slice
    if sample_weight_train is None:
        state_train, ref_train, target_train = trim_to_batch(
            batch_size, state_train, ref_train, target_train
        )
    else:
        state_train, ref_train, target_train, sample_weight_train = trim_to_batch(
            batch_size, state_train, ref_train, target_train, sample_weight_train
        )
    if sample_weight_validation is None:
        state_validation, ref_validation, target_validation = trim_to_batch(
            batch_size, state_validation, ref_validation, target_validation
        )
        validation_data = ([state_validation, ref_validation], target_validation)
    else:
        (state_validation, ref_validation, target_validation,
         sample_weight_validation) = trim_to_batch(
            batch_size, state_validation, ref_validation, target_validation,
            sample_weight_validation,
        )
        validation_data = (
            [state_validation, ref_validation],
            target_validation,
            sample_weight_validation,
        )
    state_test, ref_test, target_test = trim_to_batch(
        batch_size, state_test, ref_test, target_test
    )

    history = closed_loop_model.fit(
        [state_train, ref_train],
        target_train,
        sample_weight=sample_weight_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=2,
        callbacks=[
            tf.keras.callbacks.TerminateOnNaN(),
            # Same early exit as the plant (lstm_plant.early_stop); a fresh
            # instance so its best-weights state is not shared.
            EarlyStopping(
                monitor="val_mae",
                patience=10,
                restore_best_weights=True,
            ),
        ],
    )

    test_loss = closed_loop_model.evaluate(
        [state_test, ref_test],
        target_test,
        batch_size=batch_size,
        verbose=2,
    )

    print(f"Test Loss: {test_loss}")

    if targets is not None:
        plot_controller_predictions(
            closed_loop_model, state_test, ref_test, target_test, targets,
            segment, zoom, batch_size,
        )

    # -----------------------------------------------------
    # Extract controller only
    # -----------------------------------------------------
    controller_model = Model(
        inputs=[state_input, ref_input],
        outputs=voltage_output,
        name="controller_only",
    )

    # Saved next to the plant: <filename>.keras, or the old default name
    if filename is None:
        filename = f"controller_lb{look_back}_hz{horizon}"
    filename = filename.removesuffix(".keras")
    controller_path = model_path.parent / f"{filename}.keras"

    controller_model.save(controller_path)

    print(
        f"Controller saved to {controller_path}"
    )

    return controller_model


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--plant-model",
        type=str,
        required=True,
        help="Path to trained plant model",
    )

    parser.add_argument(
        "--input-directory",
        type=str,
        required=True,
        help="HDF5 dataset directory",
    )

    parser.add_argument(
        "--dataset-segment",
        type=str,
        required=True,
        help="Dataset segment",
    )

    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Keep every N-th training window (1 = all windows)",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Maximum training epochs (early stopping may end sooner)",
    )

    parser.add_argument(
        "--batchsize",
        type=int,
        default=64,
        help="Global batch size (split across the GPUs)",
    )

    parser.add_argument(
        "--filename",
        type=str,
        default=None,
        help="Controller model name, saved next to the plant as <filename>.keras "
             "(default: controller_lb<look_back>_hz<horizon>)",
    )

    parser.add_argument(
        "--velocity-weight",
        type=float,
        default=1.0,
        help="Loss weight for velocity tracking (position = 1)",
    )

    parser.add_argument(
        "--accel-weight",
        type=float,
        default=0.1,
        help="Loss weight for acceleration tracking (position = 1)",
    )

    parser.add_argument(
        "--jerk-weight",
        type=float,
        default=0.01,
        help="Loss weight for jerk tracking (position = 1)",
    )

    parser.add_argument(
        "--zoom",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="Also save prediction plots zoomed to test windows START..END",
    )

    args = parser.parse_args()

    model_path = Path(args.plant_model)
    # Fail before the (slow) dataset load if the plant is missing
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Plant model not found: {model_path}"
        )
    input_dir = Path(args.input_directory)
    dataset_segment = args.dataset_segment
    stride = args.stride

    # -----------------------------------------------------
    # Hyperparameters
    # -----------------------------------------------------
    look_back = 50

    horizon = mt.ceil(
        look_back / 3
    )

    print(f"Look Back : {look_back}")
    print(f"Horizon   : {horizon}")
    print(f"Stride    : {stride}")
    print(f"Epochs    : {args.epochs}")

    # -----------------------------------------------------
    # Features
    # -----------------------------------------------------
    # Same layout as the plant (lstm_plant.py). The reference and the target
    # are both the desired future motion.
    features = STATE_FEATURES
    targets = MOTION_FEATURES

    loss_weights = channel_loss_weights(
        targets, args.accel_weight, args.jerk_weight, args.velocity_weight
    )
    print(f"Loss weights: {dict(zip(targets, loss_weights))}")

    # -----------------------------------------------------
    # Load dataset
    # -----------------------------------------------------
    train_dataset = load_h5_dataset(
        input_dir,
        dataset_segment,
    )

    (
        state_train,
        ref_train,
        target_train,
        state_test,
        ref_test,
        target_test,
        state_validation,
        ref_validation,
        target_validation,
    ) = create_training_dataset(
        train_dataset,
        features,
        targets,
        look_back,
        stride,
        reference_features=MOTION_FEATURES,
    )

    print(f"state_train: {state_train.shape}")
    print(f"ref_train: {ref_train.shape}")
    print(f"target_train: {target_train.shape}")

    run_controller(
        model_path=model_path,
        look_back=look_back,
        horizon=horizon,
        state_train=state_train,
        ref_train=ref_train,
        target_train=target_train,
        state_test=state_test,
        ref_test=ref_test,
        target_test=target_test,
        state_validation=state_validation,
        ref_validation=ref_validation,
        target_validation=target_validation,
        loss_weights=loss_weights,
        filename=args.filename,
        targets=targets,
        segment=dataset_segment,
        zoom=args.zoom,
        batch_size=args.batchsize,
        epochs=args.epochs,
    )


if __name__ == "__main__":
    main()