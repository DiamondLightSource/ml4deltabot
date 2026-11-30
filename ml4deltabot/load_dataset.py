import os
from datetime import datetime
import numpy as np
import pandas as pd
import h5py
import json
from pathlib import Path
import time
from sklearn.preprocessing import StandardScaler
import math as mt
from numpy.lib.stride_tricks import sliding_window_view

# -----------------------------------------------
# Load Dataset
# -----------------------------------------------
def load_csv_file(path):
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df.columns = [
        "timestep",
        "voltage_x_reg", "voltage_x",
        "voltage_y_reg", "voltage_y",
        "voltage_z_reg", "voltage_z",
        "position_x", "position_y", "position_z",
    ]

    df[["voltage_x", "voltage_y", "voltage_z"]] = StandardScaler().fit_transform(df[["voltage_x", "voltage_y", "voltage_z"]])
    df[["position_x", "position_y", "position_z"]] = StandardScaler().fit_transform(df[["position_x", "position_y", "position_z"]])
    axes = ["x", "y", "z"]
    for ax in axes:
        # Derivatives
        df[f"velocity_{ax}"] = np.gradient(df[f"position_{ax}"], df["timestep"])
        df[f"accel_{ax}"] = np.gradient(df[f"velocity_{ax}"], df["timestep"])
        df[f"jerk_{ax}"] = np.gradient(df[f"accel_{ax}"], df["timestep"])
    
        cols = [
            f"velocity_{ax}", 
            f"accel_{ax}", 
            f"jerk_{ax}",
        ]

        # Scale
        scaler = StandardScaler()
        df[cols] = scaler.fit_transform(df[cols])
    
    return df

def load_h5_file(h5_file):
    json_file = h5_file.with_suffix(".json")
    with open(json_file) as f:
        data = json.load(f)
        pgen_ydata = data.get("pgens", {}).get("y")
        pgen_xdata = data.get("pgens", {}).get("x")
        pgen_zdata = data.get("pgens", {}).get("z")
        # capture_rate = data.get("capture_rate_hz")
        # print(f"Capture rate is {capture_rate}")

    with h5py.File(h5_file, "r") as f:
        df = pd.DataFrame({
            "timestep": f["PCAP.TS_START.Value"][:],
            "position_x": f["INENC1.VAL.Value"][:],
            "position_y": f["INENC2.VAL.Value"][:],
            "position_z": f["INENC3.VAL.Value"][:],
            "voltage_x": f[f"{pgen_xdata}.OUT.Value"][:] if pgen_xdata is not None else 0,
            "voltage_y": f[f"{pgen_ydata}.OUT.Value"][:] if pgen_ydata is not None else 0,
            "voltage_z": f[f"{pgen_zdata}.OUT.Value"][:] if pgen_zdata is not None else 0,
        })

    df[["voltage_x", "voltage_y", "voltage_z"]] = StandardScaler().fit_transform(df[["voltage_x", "voltage_y", "voltage_z"]])
    df[["position_x", "position_y", "position_z"]] = StandardScaler().fit_transform(df[["position_x", "position_y", "position_z"]])

    axes = ["x", "y", "z"]
    dt = 1/40000 
    for ax in axes:
        # Derivatives
        df[f"velocity_{ax}"] = np.gradient(df[f"position_{ax}"], dt)
        df[f"accel_{ax}"] = np.gradient(df[f"velocity_{ax}"], dt)
        df[f"jerk_{ax}"] = np.gradient(df[f"accel_{ax}"], dt)
    
        cols = [
            f"velocity_{ax}", 
            f"accel_{ax}", 
            f"jerk_{ax}",
        ]

        # Scale
        scaler = StandardScaler()
        df[cols] = scaler.fit_transform(df[cols])
        
    return df
    
#    Load CSV file
def load_csv_dataset():
    datasets = {
        "1V_1": load_csv_file("/dls/science/users/twy76392/ML/DiamondML/deltabot_data/1V_all_axis_1.txt"),
        "1V_2": load_csv_file("/dls/science/users/twy76392/ML/DiamondML/deltabot_data/1V_all_axis_2.txt"),
        "2p5V_1": load_csv_file("/dls/science/users/twy76392/ML/DiamondML/deltabot_data/2'5V_all_axis_1.txt"),
        "3V_1": load_csv_file("/dls/science/users/twy76392/ML/DiamondML/deltabot_data/3V_all_axis_1.txt"),
        "3V_2": load_csv_file("/dls/science/users/twy76392/ML/DiamondML/deltabot_data/3V_y_axis_only.txt"),
        "4V_1": load_csv_file("/dls/science/users/twy76392/ML/DiamondML/deltabot_data/4V_all_axis_1.txt"),
        "4V_2": load_csv_file("/dls/science/users/twy76392/ML/DiamondML/deltabot_data/4V_all_axis_2.txt"),
        "4p5V_1": load_csv_file("/dls/science/users/twy76392/ML/DiamondML/deltabot_data/4'5V_all_axis_1.txt"),
        "4p5V_2": load_csv_file("/dls/science/users/twy76392/ML/DiamondML/deltabot_data/4'5V_all_axis_2.txt"),
    }
    return datasets

def load_h5_dataset(input_dir, segment):
    
    dataset_dir = input_dir / segment
    print(f"\nSegment: {segment}")
    print(f"Directory: {dataset_dir}")

    datasets = []

    for h5_file in dataset_dir.glob("*.h5"):
        data = load_h5_file(h5_file)
        datasets.append(data)

    # Number of datasets
    print("Number of datasets:", len(datasets))

    return datasets


def create_sequences(features, targets, look_back, stride=1, reference=None):
    """Window a recording into (history, future reference, future target).

    Vectorised equivalent of looping t over range(look_back, len - horizon,
    stride). Uses strided views, so only the selected windows are copied,
    and returns float32 (half the memory of float64, and what the GPU uses).

    reference: columns for the future-reference window (defaults to features).
    """
    horizon = mt.ceil(look_back/3)
    features = np.asarray(features, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    reference = features if reference is None else np.asarray(reference, dtype=np.float32)

    starts = np.arange(look_back, len(features) - horizon, stride)
    if len(starts) == 0:
        return (
            np.empty((0, look_back, features.shape[1]), np.float32),
            np.empty((0, horizon, reference.shape[1]), np.float32),
            np.empty((0, horizon, targets.shape[1]), np.float32),
        )

    # sliding_window_view puts the window axis last: (n_windows, n_cols, window)
    history_windows = sliding_window_view(features, look_back, axis=0)
    future_windows = sliding_window_view(reference, horizon, axis=0)
    target_windows = sliding_window_view(targets, horizon, axis=0)

    features_history = history_windows[starts - look_back].transpose(0, 2, 1)
    features_reference = future_windows[starts].transpose(0, 2, 1)
    target_reference = target_windows[starts].transpose(0, 2, 1)

    return (
        np.ascontiguousarray(features_history),
        np.ascontiguousarray(features_reference),
        np.ascontiguousarray(target_reference),
    )


# features_train = history input (N, look_back, features)
# features_ref_train = future reference trajectory (N, horizon)
# targets_train = target control signal/position
def create_training_dataset(train_dataset, features, targets, look_back, stride=1, reference_features=None):
    # reference_features: columns for the future-reference input. None = all
    # features. The plant should get only future voltages, otherwise it can
    # copy the future motion it is meant to predict.
    # stride > 1 keeps every stride-th window. At 40 kHz neighbouring windows
    # are near-identical, so this cuts epoch time ~stride-fold.
    # Split and window each recording independently so no window crosses a
    # recording boundary and every split contains samples from every recording.
    train_X = []
    train_Y = []
    train_features_ref=[]
    test_X = []
    test_Y = []
    test_features_ref=[]
    validation_X = []
    validation_Y = []
    validation_features_ref=[]
    for data in train_dataset:
        inputdata = data[features].values
        outputdata = data[targets].values
        referencedata = data[reference_features or features].values

        train_end = int(len(data) * 0.60)
        test_end = int(len(data) * 0.80)

        features_train_dataset, features_ref_train_dataset, targets_train_dataset,  = create_sequences(
            inputdata[:train_end], outputdata[:train_end], look_back, stride,
            referencedata[:train_end]
        )
        features_test_dataset, features_ref_test_dataset, targets_test_dataset = create_sequences(
            inputdata[train_end:test_end], outputdata[train_end:test_end], look_back, stride,
            referencedata[train_end:test_end]
        )
        features_validation_dataset, features_ref_validation_dataset, targets_validation_dataset = create_sequences(
            inputdata[test_end:], outputdata[test_end:], look_back, stride,
            referencedata[test_end:]
        )

        train_X.append(features_train_dataset)
        train_features_ref.append(features_ref_train_dataset)
        train_Y.append(targets_train_dataset)
        test_X.append(features_test_dataset)
        test_features_ref.append(features_ref_test_dataset)
        test_Y.append(targets_test_dataset)
        validation_X.append(features_validation_dataset)
        validation_features_ref.append(features_ref_validation_dataset)
        validation_Y.append(targets_validation_dataset)

    features_train = np.concatenate(train_X, axis=0)
    features_ref_train = np.concatenate(train_features_ref, axis=0)
    targets_train = np.concatenate(train_Y, axis=0)

    features_test = np.concatenate(test_X, axis=0)
    features_ref_test = np.concatenate(test_features_ref, axis=0)
    targets_test = np.concatenate(test_Y, axis=0)

    features_validation = np.concatenate(validation_X, axis=0)
    features_ref_validation = np.concatenate(validation_features_ref, axis=0)
    targets_validation = np.concatenate(validation_Y, axis=0)

    print("features_train:", features_train.shape)
    print("features_ref_train:", features_ref_train.shape)
    print("targets_train:", targets_train.shape)

    print("features_test:", features_test.shape)
    print("features_ref_test:", features_ref_test.shape)
    print("targets_test:", targets_test.shape)

    print("features_validation:", features_validation.shape)
    print("features_ref_validation:", features_ref_validation.shape)
    print("targets_validation:", targets_validation.shape)

    return (
        features_train,
        features_ref_train,
        targets_train,
        features_test,
        features_ref_test,
        targets_test,
        features_validation,
        features_ref_validation,
        targets_validation,
    )
