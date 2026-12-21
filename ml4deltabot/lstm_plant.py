from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # no display on Slurm nodes; we only savefig
import matplotlib.pyplot as plt
import h5py
import json
from pathlib import Path
import time
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Bidirectional,
    Conv1D,
    Dense,
    Dropout,
    LayerNormalization,
    LSTM,
    Reshape,
)
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os
from tensorflow.keras.models import load_model
from sklearn.metrics import r2_score

from tensorflow.keras import (
    Layer,
    Input, 
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from load_dataset import(
    load_h5_dataset,
    create_training_dataset,
)
import math as mt
from tensorflow.keras import mixed_precision

# mixed_precision.set_global_policy('mixed_float16')

# -----------------------------------------------
# Feature layout, shared with controller.py and run_trajectories.py
# -----------------------------------------------
VOLTAGE_FEATURES = ["voltage_x", "voltage_y", "voltage_z"]
POSITION_FEATURES = ["position_x", "position_y", "position_z"]
DERIVED_FEATURES = [
    "velocity_x", "velocity_y", "velocity_z",
    "accel_x", "accel_y", "accel_z",
    "jerk_x", "jerk_y", "jerk_z",
]
# History input for both plant and controller
STATE_FEATURES = VOLTAGE_FEATURES + POSITION_FEATURES + DERIVED_FEATURES
# What the plant predicts, and what the controller is asked to track
MOTION_FEATURES = POSITION_FEATURES + DERIVED_FEATURES
# -----------------------------------------------
# Additional Functions
# -----------------------------------------------

def log_timestamp(message):
    """Print a timezone-aware timestamp for long-running training phases."""
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)


_STRATEGY = None


def get_strategy():
    """MirroredStrategy over every visible GPU (data parallel, one process).

    Created once and shared, so the plant and controller use the same devices.
    Falls back to the default single-device strategy without multiple GPUs.
    """
    global _STRATEGY
    if _STRATEGY is None:
        gpus = tf.config.list_physical_devices("GPU")
        if len(gpus) > 1:
            _STRATEGY = tf.distribute.MirroredStrategy()
        else:
            _STRATEGY = tf.distribute.get_strategy()
        print(f"GPUs visible: {len(gpus)}; replicas in sync: {_STRATEGY.num_replicas_in_sync}")
    return _STRATEGY


def trim_to_batch(batch_size, *arrays):
    """Drop the trailing windows that would form a partial last batch.

    MirroredStrategy splits every batch across the GPUs. A last batch with
    fewer windows than GPUs leaves some replicas empty, and the cuDNN LSTM
    then fails with "max_seq_length <= 0". Keeping a whole number of batches
    avoids that; at most batch_size - 1 windows are dropped.
    """
    n = len(arrays[0]) // batch_size * batch_size
    if n == 0:
        raise ValueError(f"Fewer than one batch ({batch_size}) of windows: {len(arrays[0])}")
    dropped = len(arrays[0]) - n
    if dropped:
        print(f"Dropped {dropped} trailing window(s) to fill whole batches of {batch_size}")
    return tuple(a[:n] for a in arrays)

# -----------------------------------------------
# Model
# -----------------------------------------------

class ValidationTimingCallback(tf.keras.callbacks.Callback):
    """Log wall-clock start and end times for validation at every epoch."""

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch = epoch + 1

    def on_test_begin(self, logs=None):
        self.validation_started = time.perf_counter()
        log_timestamp(f"Validation started (epoch {self.epoch}).")

    def on_test_end(self, logs=None):
        duration = time.perf_counter() - self.validation_started
        log_timestamp(
            f"Validation ended (epoch {self.epoch}); duration: {duration:.2f} seconds."
        )


@tf.keras.utils.register_keras_serializable(package="ml4deltabot")
class TemporalAttention(Layer):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.score = Dense(1, activation="tanh")

    def build(self, input_shape):
        self.score.build(input_shape)
        super().build(input_shape)

    def call(self, inputs):
        scores = self.score(inputs)
        weights = tf.nn.softmax(scores, axis=1)
        weights = tf.cast(weights, inputs.dtype)
        return tf.reduce_sum(inputs * weights, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2])

    def get_config(self):
        return super().get_config()


@tf.keras.utils.register_keras_serializable(package="ml4deltabot")
class WeightedMSE(tf.keras.losses.Loss):
    """MSE with a weight per output channel, normalised by the total weight.

    Saved with the model, so load_model() restores it without custom_objects.
    """

    def __init__(self, channel_weights, name="weighted_mse", **kwargs):
        super().__init__(name=name, **kwargs)
        self.channel_weights = [float(w) for w in channel_weights]

    def call(self, y_true, y_pred):
        weights = tf.constant(self.channel_weights, dtype=tf.float32)
        squared_error = tf.square(tf.cast(y_true, tf.float32) - tf.cast(y_pred, tf.float32))
        return tf.reduce_sum(squared_error * weights, axis=-1) / tf.reduce_sum(weights)

    def get_config(self):
        return {**super().get_config(), "channel_weights": self.channel_weights}


def channel_loss_weights(targets, accel_weight=1.0, jerk_weight=1.0, velocity_weight=1.0):
    """Loss weight per target: velocity, acceleration and jerk scaled, position 1."""
    weights = []
    for name in targets:
        if name.startswith("velocity_"):
            weights.append(velocity_weight)
        elif name.startswith("accel_"):
            weights.append(accel_weight)
        elif name.startswith("jerk_"):
            weights.append(jerk_weight)
        else:
            weights.append(1.0)
    return weights


def tcn_residual_block(inputs, filters, kernel_size, dilation_rate, block, dropout, seed):
    """Apply a causal dilated convolutional residual block."""
    shortcut = inputs
    if inputs.shape[-1] != filters:
        shortcut = Conv1D(
            filters,
            kernel_size=1,
            padding="same",
            name=f"tcn_projection_{block}",
        )(shortcut)

    x = Conv1D(
        filters,
        kernel_size=kernel_size,
        padding="causal",
        dilation_rate=dilation_rate,
        activation="gelu",
        name=f"tcn_conv_{block}_a",
    )(inputs)
    x = LayerNormalization(name=f"tcn_norm_{block}_a")(x)
    x = Dropout(dropout, seed=seed + block, name=f"tcn_dropout_{block}_a")(x)
    x = Conv1D(
        filters,
        kernel_size=kernel_size,
        padding="causal",
        dilation_rate=dilation_rate,
        activation="gelu",
        name=f"tcn_conv_{block}_b",
    )(x)
    x = LayerNormalization(name=f"tcn_norm_{block}_b")(x)
    return Add(name=f"tcn_residual_add_{block}")([shortcut, x])

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

reduce_learning = ReduceLROnPlateau(
    monitor="val_loss",
    factor = 0.2, 
    patience=5,
    min_lr = 1e-5
)

def lstm_block(inputs, dropout, recurrent_dropout, seed, memory_units):
    x = LSTM(
        memory_units,
        return_sequences=True,
        dropout=dropout,
        recurrent_dropout=recurrent_dropout,
        seed=seed,
        name="lstm_1",
    )(inputs)
    x = LayerNormalization(name="lstm_norm_1")(x)
    return x


def prepare_ml_model(
    model_path,
    features,
    targets,
    X_train,
    X_ref_train,
    Y_train,
    X_validation,
    X_ref_validation,
    Y_validation,
    epochs,
    batch_size,
    n_voltage,
    n_position,
    look_back,
    memory_units,
    tcn_kernel_size,
    model_seed,
    model_dropout,
    loss_weights=None,
    sample_weight_train=None,
    sample_weight_validation=None,
):
    # sample_weight_*: optional per-window loss weights (e.g. per segment,
    # see lstm_global.segment_sample_weights). None = every window counts 1.
    # Variables (model, optimizer, loss) must be created inside the scope so
    # they are mirrored on every GPU. fit() splits each batch across replicas.
    strategy = get_strategy()
    with strategy.scope():
        # Late-fusion ensemble: the TCN extracts trajectory information  and the LSTM learns plant state.
        model_input = Input(shape=(look_back, len(features)), name="model_input")
        horizon = mt.ceil(look_back/3)
        # Reference width comes from the data: voltages only for the plant,
        # desired motion for the direct controller.
        model_ref_input = Input(shape=(horizon, X_ref_train.shape[-1]), name="model_ref_input")
        tcn_input = model_ref_input
        lstm_input = model_input

        for block, dilation_rate in enumerate((1, 2, 4, 8), start=1):
            tcn_input = tcn_residual_block(
                tcn_input,
                filters=memory_units,
                kernel_size=tcn_kernel_size,
                dilation_rate=dilation_rate,
                block=block,
                dropout=model_dropout,
                seed=model_seed
            )
        tcn_output = TemporalAttention(name="tcn_attention")(tcn_input)

        lstm_output = lstm_block(
            lstm_input,
            dropout=model_dropout,
            recurrent_dropout=0.0,
            seed=model_seed, 
            memory_units=memory_units
        )
        print(tf.config.list_physical_devices("GPU"))
        lstm_output = TemporalAttention(name="lstm_attention")(lstm_output)

        ensemble_model = tf.keras.layers.Concatenate(name="ensemble_fusion")([tcn_output, lstm_output])
        ensemble_model = Dense(512, activation="gelu", name="ensemble_dense")(ensemble_model)
        ensemble_model = Dropout(model_dropout + 0.05, seed=model_seed + 30, name="ensemble_dropout")(ensemble_model)
        ensemble_model = Dense(256, activation="gelu", name="projection_dense")(ensemble_model)
        ensemble_model = Dropout(model_dropout + 0.1, seed=model_seed + 60, name="final_dropout")(ensemble_model)
        outputs = Dense(horizon * len(targets))(ensemble_model)
        outputs = Reshape((horizon, len(targets)))(outputs)
        model = Model(inputs= [model_input, model_ref_input], outputs=outputs)
        compile_started = time.perf_counter()
        log_timestamp("Model compilation started.")
        loss = "mean_squared_error" if loss_weights is None else WeightedMSE(loss_weights)
        model.compile(loss=loss, optimizer="adam")
    log_timestamp(
        f"Model compilation ended; duration: {time.perf_counter() - compile_started:.2f} seconds."
    )
    if sample_weight_train is None:
        X_train, X_ref_train, Y_train = trim_to_batch(batch_size, X_train, X_ref_train, Y_train)
    else:
        X_train, X_ref_train, Y_train, sample_weight_train = trim_to_batch(
            batch_size, X_train, X_ref_train, Y_train, sample_weight_train
        )
    if sample_weight_validation is None:
        X_validation, X_ref_validation, Y_validation = trim_to_batch(
            batch_size, X_validation, X_ref_validation, Y_validation
        )
        validation_data = ([X_validation, X_ref_validation], Y_validation)
    else:
        X_validation, X_ref_validation, Y_validation, sample_weight_validation = trim_to_batch(
            batch_size, X_validation, X_ref_validation, Y_validation, sample_weight_validation
        )
        validation_data = (
            [X_validation, X_ref_validation], Y_validation, sample_weight_validation
        )
    model.fit(
        [X_train, X_ref_train],
        Y_train,
        sample_weight=sample_weight_train,
        validation_data=validation_data,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=[
            ValidationTimingCallback(),
            early_stop, 
            reduce_learning],
        verbose=2
    )
    model.save(model_path)
    # model.save_weights("weights.h5")
    print(f"Model saved to {model_path}.")
    print("Model trained.")
    model.summary()    

# -----------------------------------------------
# Check if Model exists, train if doesnt
# -----------------------------------------------
def check_model_exists(model_path):
    if os.path.exists(model_path):
        model = load_model(model_path)
        log_timestamp(f"Existing model found at {model_path}")
        model.summary()
        return True
    return False

# -----------------------------------------------
# Prediction
# -----------------------------------------------
PLOT_ROOT = Path(__file__).resolve().parent / "plots"


def prediction_plot_dirs(segment, model_kind, zoom=None):
    """Plot folders for one run, created if missing:

        plots/<segment>/<model_kind>/full/
        plots/<segment>/<model_kind>/zoom_<start>_<end>/   (only with zoom)

    model_kind is "plant" or "controller". Returns (full_dir, zoom_dir);
    zoom_dir is None when zoom is None.
    """
    base = PLOT_ROOT / segment / model_kind
    full_dir = base / "full"
    full_dir.mkdir(parents=True, exist_ok=True)
    zoom_dir = None
    if zoom is not None:
        zoom_dir = base / f"zoom_{zoom[0]}_{zoom[1]}"
        zoom_dir.mkdir(parents=True, exist_ok=True)
    return full_dir, zoom_dir


def plot_true_vs_predicted(x, true, predicted, target, title, xlabel, output_path):
    """True vs predicted on top, difference (predicted - true) underneath."""
    difference = predicted - true
    figure, (ax_signal, ax_diff) = plt.subplots(
        2, 1,
        figsize=(10, 6),
        sharex=True,
        gridspec_kw={"height_ratios": (2, 1)},
    )

    ax_signal.plot(x, true, label="True", linewidth=1)
    ax_signal.plot(x, predicted, label="Predicted", linewidth=1)
    ax_signal.set_title(title)
    ax_signal.set_ylabel(target)
    ax_signal.legend()
    ax_signal.grid(True)

    ax_diff.plot(x, difference, color="tab:red", linewidth=1)
    ax_diff.axhline(0, color="black", linewidth=0.8)
    ax_diff.set_ylabel("Predicted - True")
    ax_diff.set_xlabel(xlabel)
    ax_diff.grid(True)

    figure.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_zoom(Y_test, prediction, i, target, zoom, output_path):
    """Plot true vs predicted for test windows zoom[0]..zoom[1].

    Uses the first horizon step of each window, so consecutive points are
    consecutive (strided) samples in time. The full plot flattens every
    overlapping horizon, which repeats samples and isn't a real time axis.
    """
    start, end = zoom
    end = min(end, len(Y_test))
    if not 0 <= start < end:
        print(f" Zoom {zoom} is outside the {len(Y_test)} test windows; skipped.")
        return

    plot_true_vs_predicted(
        np.arange(start, end),
        Y_test[start:end, 0, i],
        prediction[start:end, 0, i],
        target,
        f"{target} (windows {start}-{end}, first horizon step)",
        "Test window",
        output_path,
    )


def make_predictions(
    model_path, X_test, X_ref_test, Y_test, targets, segment, zoom=None
):
    if os.path.exists(model_path):
        full_dir, zoom_dir = prediction_plot_dirs(segment, "plant", zoom)
        model = load_model(model_path)
        prediction = model.predict(
            [X_test, X_ref_test],
            verbose=0,
        )

        print(f"Test results: {prediction.shape}")
        for i, target in enumerate(targets):
            absolute_errors = np.abs(Y_test[:, i] - prediction[:, i])
            error_percentiles = np.percentile(absolute_errors, [50, 90, 95, 99])
            mse = mean_squared_error(Y_test[:, i], prediction[:, i])
            mae = mean_absolute_error(Y_test[:, i], prediction[:, i])
            r2 = r2_score(Y_test[:, i], prediction[:, i])
            print(f" Target: {target}")
            print(f" MSE: {mse:.6f}")
            print(f" MAE: {mae:.6f}")
            print(
                " Absolute error percentiles "
                f"(P50/P90/P95/P99): {error_percentiles[0]:.6f} / "
                f"{error_percentiles[1]:.6f} / {error_percentiles[2]:.6f} / "
                f"{error_percentiles[3]:.6f}"
            )

            print(f" R²: {r2:.6f}")

            true_flat = Y_test[:, :, i].flatten()
            plot_true_vs_predicted(
                np.arange(len(true_flat)),
                true_flat,
                prediction[:, :, i].flatten(),
                target,
                target,
                "Time step",
                full_dir / f"{target}.png",
            )

            if zoom_dir is not None:
                plot_zoom(
                    Y_test, prediction, i, target, zoom,
                    zoom_dir / f"{target}.png",
                )

        print(f"Plots saved to {full_dir.parent}")

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-directory",
        type=str,
        required=True,
        help="Input HDF5 file diretory"
    )
    parser.add_argument(    
        "--dataset-segment",
        type=str,
        required=True,
        help="Segment of campaign"
    )
    parser.add_argument(
        "--model-type",
        choices=["plant", "controller"],
        default="plant"
    )
    parser.add_argument(
        "--lookback",
        type=int,
        required=True,
        help="Size of look_back"
    )
    parser.add_argument(
        "--memoryunits",
        type=int,
        required=True,
        help="Size of memory_units"
    )
    parser.add_argument(
        "--batchsize",
        type=int,
        required=True,
        help="Size of batch_size"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        required=True,
        help="Size of epochs"
    )
    parser.add_argument(
        "--zoom",
        type=int,
        nargs=2,
        metavar=("START", "END"),
        default=None,
        help="Also save prediction plots zoomed to test windows START..END",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Keep every N-th training window (1 = all windows)"
    )
    parser.add_argument(
        "--velocity-weight",
        type=float,
        default=1.0,
        help="Loss weight for velocity targets (position = 1)"
    )
    parser.add_argument(
        "--accel-weight",
        type=float,
        default=0.1,
        help="Loss weight for acceleration targets (position = 1)"
    )
    parser.add_argument(
        "--jerk-weight",
        type=float,
        default=0.01,
        help="Loss weight for jerk targets (position = 1)"
    )
    parser.add_argument(
        "--filename",
        type=str,
        required=True,
        help="Name of the plant model"
    )

    args = parser.parse_args()

    input_dir = Path(args.input_directory)
    dataset_segment = args.dataset_segment
    filename = args.filename
    
    print(input_dir)
    print(dataset_segment)

    # -----------------------------------------------
    # Hyperparameters
    # -----------------------------------------------
    look_back = args.lookback
    memory_units = args.memoryunits
    batch_size = args.batchsize
    epochs=args.epochs
    stride = args.stride

    tcn_kernel_size = 5
    model_dropout = 0.20
    model_seed = 50
    
    print(
        f"""
    look_back = {look_back}
    memory_units = {memory_units}
    batch_size = {batch_size}
    stride = {stride}
    tcn_kernel_size = {tcn_kernel_size}
    model_dropout = {model_dropout}
    model_seed = {model_seed}
    epochs = {epochs}
    """
    )

    features = STATE_FEATURES
    if args.model_type == "plant":
        print("Training plant model")
        # Future voltages -> future motion. The future motion must not be
        # an input, or the plant just copies it and ignores the voltages.
        targets = MOTION_FEATURES
        reference_features = VOLTAGE_FEATURES

    elif args.model_type == "controller":
        print("Training controller model")
        # Desired future motion -> future voltages
        targets = VOLTAGE_FEATURES
        reference_features = MOTION_FEATURES

    print(f"History features   : {features}")
    print(f"Reference features : {reference_features}")
    print(f"Targets            : {targets}")

    loss_weights = channel_loss_weights(
        targets, args.accel_weight, args.jerk_weight, args.velocity_weight
    )
    print(f"Loss weights       : {dict(zip(targets, loss_weights))}")

    n_voltage = len(VOLTAGE_FEATURES)
    n_position = len(POSITION_FEATURES)

    # -----------------------------------------------
    # Load Dataset
    # -----------------------------------------------

    train_dataset = load_h5_dataset(input_dir, dataset_segment)
    (
        X_train,
        X_ref_train,
        Y_train,
        X_test,
        X_ref_test,
        Y_test,
        X_validation,
        X_ref_validation,
        Y_validation,
    ) = create_training_dataset(
        train_dataset, features, targets, look_back, stride, reference_features
    )

    model_path = os.path.join(os.path.dirname(__file__), "results", f"{filename}.keras")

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
            epochs,
            batch_size,
            n_voltage,
            n_position,
            look_back,
            memory_units,
            tcn_kernel_size,
            model_seed,
            model_dropout,
            loss_weights,
        )
    make_predictions(
        model_path, X_test, X_ref_test, Y_test, targets,
        dataset_segment, zoom=args.zoom,
    )

if __name__ == "__main__":
    main()