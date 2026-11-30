#!/usr/bin/env python3
"""Closed-loop simulation: trained controller + frozen plant on simulated trajectories.

For each trajectory (.npz from simulated_trajectory.py):
  1. Resample to the plant's 40 kHz rate and normalise the same way
     load_dataset.load_h5_file does (standardise position, then velocity,
     acceleration and jerk as successive gradients, each standardised).
  2. Every `horizon` samples:
       controller([last look_back samples, next horizon desired]) -> voltages
       plant([last look_back samples, voltages])                  -> motion
     The predicted motion and the voltages are appended to the history, so the
     controller sees the plant's response, not the ideal trajectory.
  3. Convert positions back to µm and report tracking error.

All trajectories run together as one batch.

--voltage-check reruns with zero and random voltages. If those track about as
well as the controller, the plant is ignoring its voltage input.

Usage:
    python ml4deltabot/run_trajectories.py \
        --controller ml4deltabot/results/controller_lb50_hz17.keras \
        --plant ml4deltabot/results/mimo_20261130_50_BS1024_MU64_LB50_S10.keras \
        [--duration 1.0]
"""

import argparse
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import keras

from lstm_plant import (  # noqa: F401  (TemporalAttention registers the custom layer)
    TemporalAttention,
    VOLTAGE_FEATURES,
    MOTION_FEATURES,
)

PLANT_DT = 1 / 40000  # sample period used to build the plant's training data
N_VOLTAGE = len(VOLTAGE_FEATURES)
N_MOTION = len(MOTION_FEATURES)  # position + successive derivatives, 3 axes each
AXES = ("x", "y", "z")


def standardise(values):
    """Per-column z-score, like sklearn's StandardScaler (std 0 -> 1)."""
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    return (values - mean) / std, mean, std


def prepare(path, duration):
    """Load a trajectory and return the desired motion in plant units (MOTION_FEATURES order)."""
    data = np.load(path)
    t_src, pos_src = data["t"], data["position"]

    t_end = t_src[-1] if duration is None else min(duration, t_src[-1])
    t = np.arange(0.0, t_end, PLANT_DT)
    pos_um = np.column_stack([np.interp(t, t_src, pos_src[:, k]) for k in range(3)])

    pos_n, pos_mean, pos_std = standardise(pos_um)

    # Position, then velocity, acceleration, jerk... as in load_h5_file
    columns = [pos_n]
    derivative = pos_n
    while sum(c.shape[1] for c in columns) < N_MOTION:
        derivative = np.gradient(derivative, PLANT_DT, axis=0)
        columns.append(standardise(derivative)[0])

    return {
        "name": path.stem,
        "t": t,
        "position_um": pos_um,
        "desired": np.hstack(columns).astype(np.float32),
        "pos_mean": pos_mean,
        "pos_std": pos_std,
    }


def simulate(controller, plant, trajectories, look_back, horizon):
    """Closed-loop rollout of every trajectory in parallel."""
    n_steps = max(len(tr["t"]) for tr in trajectories)
    n_steps = look_back + int(np.ceil((n_steps - look_back) / horizon)) * horizon
    batch = len(trajectories)

    # Pad shorter trajectories by holding their last desired value
    desired = np.zeros((batch, n_steps + horizon, N_MOTION), np.float32)
    for b, tr in enumerate(trajectories):
        d = tr["desired"]
        desired[b, :len(d)] = d
        desired[b, len(d):] = d[-1]

    # History: [voltage, motion] (STATE_FEATURES order).
    # Start on the trajectory with zero (= mean) voltage.
    history = np.zeros((batch, n_steps, N_VOLTAGE + N_MOTION), np.float32)
    history[:, :look_back, N_VOLTAGE:] = desired[:, :look_back]

    @tf.function(reduce_retracing=True)
    def step(state, future):
        voltage = tf.cast(controller([state, future], training=False), tf.float32)
        motion = tf.cast(plant([state, voltage], training=False), tf.float32)
        return voltage, motion

    started = time.perf_counter()
    starts = range(look_back, n_steps, horizon)
    for i, k in enumerate(starts):
        voltage, motion = step(history[:, k - look_back:k], desired[:, k:k + horizon])
        history[:, k:k + horizon, :N_VOLTAGE] = voltage.numpy()
        history[:, k:k + horizon, N_VOLTAGE:] = motion.numpy()
        if i % 500 == 0:
            print(f"  step {i + 1}/{len(starts)} ({time.perf_counter() - started:.0f} s)", flush=True)

    results = []
    for b, tr in enumerate(trajectories):
        n = len(tr["t"])
        achieved_um = history[b, :n, N_VOLTAGE:N_VOLTAGE + 3] * tr["pos_std"] + tr["pos_mean"]
        results.append({
            **tr,
            "voltage": history[b, :n, :N_VOLTAGE],
            "achieved_um": achieved_um,
        })
    return results


def plot(result, look_back, output_path):
    t_ms = result["t"] * 1e3
    desired, achieved = result["position_um"], result["achieved_um"]
    error = achieved - desired
    colours = ("#257de0", "#f47230", "#00b894")

    figure, (ax_pos, ax_err, ax_volt) = plt.subplots(
        3, 1, figsize=(11, 9), sharex=True,
        gridspec_kw={"height_ratios": (2, 1, 1)}, layout="constrained",
    )
    for k, (axis, colour) in enumerate(zip(AXES, colours)):
        ax_pos.plot(t_ms, desired[:, k], color=colour, linewidth=1, linestyle="--", alpha=0.8)
        ax_pos.plot(t_ms, achieved[:, k], color=colour, linewidth=1.2, label=axis)
        ax_err.plot(t_ms, error[:, k], color=colour, linewidth=1, label=axis)
        ax_volt.plot(t_ms, result["voltage"][:, k], color=colour, linewidth=1, label=axis)

    for ax in (ax_pos, ax_err, ax_volt):
        ax.axvspan(0, t_ms[min(look_back, len(t_ms) - 1)], color="0.9", zorder=0)
        ax.grid(True, color="0.9")
        ax.legend(loc="upper right", ncol=3, frameon=False)
    ax_err.axhline(0, color="black", linewidth=0.8)

    rms = np.sqrt((error[look_back:] ** 2).mean(axis=0))
    ax_pos.set_title(
        f"{result['name']}: desired (dashed) vs achieved (solid)    "
        f"RMS error x/y/z = {rms[0]:.1f} / {rms[1]:.1f} / {rms[2]:.1f} µm",
        loc="left",
    )
    ax_pos.set_ylabel("position (µm)")
    ax_err.set_ylabel("achieved - desired (µm)")
    ax_volt.set_ylabel("voltage (standardised)")
    ax_volt.set_xlabel("time (ms)    [grey = initial history, not controlled]")
    figure.savefig(output_path, dpi=130, facecolor="white")
    plt.close(figure)
    return rms


class FixedVoltage:
    """Stand-in controller for --voltage-check: zero or random voltages."""

    def __init__(self, kind, horizon, scale=3.0):
        self.kind, self.horizon, self.scale = kind, horizon, scale

    def __call__(self, inputs, training=False):
        shape = (tf.shape(inputs[0])[0], self.horizon, N_VOLTAGE)
        if self.kind == "zero":
            return tf.zeros(shape)
        return self.scale * tf.random.normal(shape)


def check_models(controller, plant):
    """Fail early with a clear message if the models don't fit this layout."""
    expected = {
        "controller history": (controller.inputs[0].shape[-1], N_VOLTAGE + N_MOTION),
        "controller reference": (controller.inputs[1].shape[-1], N_MOTION),
        "plant history": (plant.inputs[0].shape[-1], N_VOLTAGE + N_MOTION),
        "plant reference (voltages only)": (plant.inputs[1].shape[-1], N_VOLTAGE),
        "plant output": (plant.output.shape[-1], N_MOTION),
    }
    wrong = {k: v for k, v in expected.items() if v[0] != v[1]}
    if wrong:
        details = "\n".join(f"  {k}: model has {a}, expected {b}" for k, (a, b) in wrong.items())
        raise ValueError(
            "Models don't match the feature layout in lstm_plant.py:\n" + details +
            "\nRetrain the plant and controller with the current code."
        )


def rms_error(results, look_back):
    return np.array([
        np.sqrt(((r["achieved_um"] - r["position_um"])[look_back:] ** 2).mean())
        for r in results
    ])


def main():
    here = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--controller", type=Path, default=here / "results" / "controller_lb50_hz17.keras")
    parser.add_argument("--plant", type=Path, required=True)
    parser.add_argument("--trajectories", type=Path, default=here / "trajectories")
    parser.add_argument("--output-directory", type=Path, default=here / "results" / "trajectory_runs")
    parser.add_argument("--duration", type=float, default=1.0,
                        help="Seconds of each trajectory to simulate (0 = full length)")
    parser.add_argument("--voltage-check", action="store_true",
                        help="Also run with zero and random voltages to check the plant responds to voltage")
    args = parser.parse_args()

    controller = keras.models.load_model(args.controller, safe_mode=False)  # has a Lambda layer
    plant = keras.models.load_model(args.plant)
    look_back = controller.inputs[0].shape[1]
    horizon = controller.output.shape[1]
    print(f"Controller: {args.controller.name}  look_back={look_back} horizon={horizon}")
    print(f"Plant     : {args.plant.name}")
    check_models(controller, plant)

    paths = sorted(args.trajectories.glob("*.npz"))
    trajectories = [prepare(p, args.duration or None) for p in paths]
    print(f"{len(trajectories)} trajectories, up to {max(len(tr['t']) for tr in trajectories)} samples at 40 kHz")

    results = simulate(controller, plant, trajectories, look_back, horizon)

    args.output_directory.mkdir(parents=True, exist_ok=True)
    print(f"\n{'trajectory':<22}{'RMS x':>9}{'RMS y':>9}{'RMS z':>9}   (µm, after initial history)")
    for result in results:
        rms = plot(result, look_back, args.output_directory / f"{result['name']}.png")
        np.savez(
            args.output_directory / f"{result['name']}.npz",
            t=result["t"],
            desired_um=result["position_um"],
            achieved_um=result["achieved_um"],
            voltage=result["voltage"],
        )
        print(f"{result['name']:<22}{rms[0]:9.2f}{rms[1]:9.2f}{rms[2]:9.2f}")
    print(f"\nPlots and .npz results in {args.output_directory}")

    if args.voltage_check:
        print("\nVoltage check: overall RMS error (µm) per trajectory")
        rows = {"controller": rms_error(results, look_back)}
        for kind in ("zero", "random"):
            print(f" running with {kind} voltages...")
            stand_in = FixedVoltage(kind, horizon)
            rows[f"{kind} volts"] = rms_error(
                simulate(stand_in, plant, trajectories, look_back, horizon), look_back
            )
        names = [tr["name"] for tr in trajectories]
        print(f"{'':<16}" + "".join(f"{n[:11]:>12}" for n in names))
        for label, values in rows.items():
            print(f"{label:<16}" + "".join(f"{v:12.2f}" for v in values))
        print("If zero/random volts track about as well as the controller, "
              "the plant is ignoring voltage.")


if __name__ == "__main__":
    main()
