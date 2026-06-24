# build_tabular_dataset.py

import os
import numpy as np


INPUT_LEN = 12
PRED_LEN = 1
NUM_NODES = 28
GPS_DIM = 6
ETC_DIM = 4

FEATURE_DIM = {
    "full": INPUT_LEN * GPS_DIM + INPUT_LEN * ETC_DIM + 1,   # 121
    "gps": INPUT_LEN * GPS_DIM + 1,                           # 73
    "etc": INPUT_LEN * ETC_DIM + 1,                           # 49
}


def build_row_features(x_gps, x_etc, node_idx, mode="full"):
    """
    x_gps: (12, F_gps), x_etc: (12, F_etc)
    """
    gps_flat = x_gps.reshape(-1)
    etc_flat = x_etc.reshape(-1)

    if mode == "full":
        return np.concatenate([gps_flat, etc_flat, [node_idx]])
    if mode == "gps":
        return np.concatenate([gps_flat, [node_idx]])
    if mode == "etc":
        return np.concatenate([etc_flat, [node_idx]])
    raise ValueError(f"Unknown mode: {mode}")


def build_tabular_from_npz(X_gps, X_etc, Y, days, mode="full"):
    """
    X_gps: (D, T, N, F_gps)  # 默认 F_gps=16（统计量 + 10 桶直方图）
    X_etc: (D, T, N, F_etc)  # 默认 F_etc=14
    Y:     (D, T, N, 1)
    """
    D, T, N, _ = Y.shape

    rows_x = []
    rows_y = []
    meta_day = []
    meta_slot = []
    meta_node = []

    for d in range(D):
        for t in range(T - INPUT_LEN - PRED_LEN + 1):
            pred_slot = t + INPUT_LEN
            for n in range(N):
                x_gps = X_gps[d, t:t + INPUT_LEN, n, :]
                x_etc = X_etc[d, t:t + INPUT_LEN, n, :]
                y = float(Y[d, pred_slot, n, 0])

                rows_x.append(build_row_features(x_gps, x_etc, n, mode=mode))
                rows_y.append(y)
                meta_day.append(str(days[d]))
                meta_slot.append(pred_slot)
                meta_node.append(n)

    X_tab = np.array(rows_x, dtype=np.float32)
    Y_tab = np.array(rows_y, dtype=np.float32)

    return (
        X_tab,
        Y_tab,
        np.array(meta_day),
        np.array(meta_slot, dtype=np.int32),
        np.array(meta_node, dtype=np.int32),
    )


def build_tabular_dataset(input_path, output_path, mode="full"):
    data = np.load(input_path, allow_pickle=True)

    X_gps = data["X_gps"]
    X_etc = data["X_etc"]
    Y = data["Y"]
    days = data["days"]

    X_tab, Y_tab, meta_day, meta_slot, meta_node = build_tabular_from_npz(
        X_gps, X_etc, Y, days, mode=mode
    )

    np.savez_compressed(
        output_path,
        X=X_tab,
        Y=Y_tab,
        meta_day=meta_day,
        meta_slot=meta_slot,
        meta_node=meta_node,
    )

    valid = int(((~np.isnan(Y_tab)) & (Y_tab > 0)).sum())
    print(f"[INFO] Saved: {output_path}")
    print(f"       X shape: {X_tab.shape}  (expected F={FEATURE_DIM[mode]})")
    print(f"       Y shape: {Y_tab.shape}")
    print(f"       valid labels: {valid} / {len(Y_tab)}")


def build_all(data_dir, output_dir, mode="full"):
    os.makedirs(output_dir, exist_ok=True)

    for split in ["train", "val", "test"]:
        input_path = os.path.join(data_dir, f"{split}.npz")
        output_path = os.path.join(output_dir, f"{split}_{mode}.npz")
        build_tabular_dataset(input_path, output_path, mode)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument(
        "--mode", type=str, default="full", choices=["full", "gps", "etc"]
    )

    args = parser.parse_args()
    build_all(data_dir=args.data_dir, output_dir=args.output_dir, mode=args.mode)
